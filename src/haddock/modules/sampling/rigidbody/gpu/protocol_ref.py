"""Reference (NumPy, float64, one model at a time) rigid-body docking protocol.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

This is the executable description of what ``rigidbody.cns`` (HADDOCK3 at
3105ef38, CNS 1.3) does for one model with two molecules, written so that the
GPU implementation can be checked against it and it against CNS. It is slow
(minutes per model) and is used only in tests and parity checks.

Behaviour of the CNS binary that this code reproduces, each established by a
probe run of the CNS binary (gpu_agent/runs/rigidbody/dev/probe):

* random numbers: Lehmer generator x <- 16807 x mod (2^31 - 1), u = x/(2^31-1),
  seeded with ``set seed`` (= iniseed + model number);
* ``noe part npart``: restraint k (file order) goes to partition
  1 + int(npart * u_k); ``noe cv npart`` leaves partition npart out of the energy;
* separate.cns: each molecule in turn, the whole system is centred on and
  rotated to the principal axes of that molecule (largest variance on x; the
  sign of axis x and y chosen so that its x resp. y component is >= 0, z = x X y),
  and that molecule's coordinates are kept; then the molecule with the larger
  of two random numbers goes to +spacing*v, the other to -spacing*v, then each
  gets a uniform +-5 A jitter; random_rotations.cns then rotates each molecule
  about its centroid by a random unit quaternion (Karney);
* ``minimize rigid``: ZXCGR (see zxcgr_ref.py) on, per group, three rotation
  angles in degrees (R = Rz Ry Rx about the group centroid at the start of the
  call) and, if translating, three translations in A; DROP default 1.0;
  convergence when sum(g^2) <= 3 * NMOL * TOLE^2 with NMOL the number of
  molecules in the system (2), NOT the number of minimised groups: the
  one-group rigmin phases converge at 6*TOLE^2 like the two-group phases
  (measured: from CNS's own start poses, 38/40 PeNi4 models reproduce CNS's
  ten rigmin minimisations call for call with this rule, 2/40 with
  3*ngroups; two-group phases from bit-identical starts follow CNS's energy
  trace and stopping call, dev/engine/t_rigmin.py, t_rb.py); TOLE default 0.01;
  with ``translation=false`` only the LAST group loses its translation;
  at the NSTEP limit the LAST evaluated point is kept.
"""
import numpy as np

from . import energy_ref as er
from .zxcgr_ref import zxcgr

D2R = np.pi / 180.0
V_TRANS = np.array([0.792331, -0.526604, -0.308059])   # trans_vector_2


class CNSRandom:
    """CNS random(): Lehmer / Park-Miller minimal standard."""

    def __init__(self, seed):
        self.s = int(seed)

    def __call__(self):
        self.s = (16807 * self.s) % 2147483647
        return self.s / 2147483647.0


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def euler(phi_deg):
    p = np.asarray(phi_deg) * D2R
    return rz(p[2]) @ ry(p[1]) @ rx(p[0])


def orient_frame(x):
    """(centre, axes) of CNS ``coor orient`` for coordinates x (unweighted)."""
    c = x.mean(0)
    y = x - c
    _, v = np.linalg.eigh(y.T @ y)
    v = v[:, ::-1].copy()
    if v[0, 0] < 0:
        v[:, 0] *= -1
    if v[1, 1] < 0:
        v[:, 1] *= -1
    v[:, 2] = np.cross(v[:, 0], v[:, 1])
    return c, v


def random_quat_matrix(rnd):
    while True:
        e1, e2 = rnd() * 2 - 1, rnd() * 2 - 1
        s1 = e1 * e1 + e2 * e2
        if s1 < 1:
            break
    while True:
        e3, e4 = rnd() * 2 - 1, rnd() * 2 - 1
        s2 = e3 * e3 + e4 * e4
        if s2 < 1:
            break
    q0, q1 = e1, e2
    f = np.sqrt((1 - s1) / s2)
    q2, q3 = e3 * f, e4 * f
    return np.array([
        [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3]])


class System:
    """Two rigid molecules (segid A = index 0, segid B = index 1)."""

    def __init__(self, xin, sel_a, sel_b, types, charges, A, B, restraints,
                 npart=2, randremoval=True):
        self.xin = np.asarray(xin, float)
        self.sels = [np.asarray(sel_a), np.asarray(sel_b)]
        self.t = np.asarray(types)
        self.q = np.asarray(charges, float)
        self.A, self.B = A, B
        self.rest = restraints
        self.npart = npart
        self.randremoval = randremoval and len(restraints) >= npart
        # separate.cns: orient the whole system by each molecule in turn
        xs = self.xin.copy()
        self.xcomp = np.empty_like(xs)
        for s in self.sels:
            c, v = orient_frame(xs[s])
            xs = (xs - c) @ v
            self.xcomp[s] = xs[s]
        ext = max((self.xcomp[s].max(0) - self.xcomp[s].min(0)).max() for s in self.sels)
        self.spacing = 25.0 + ext

    # ----------------------------------------------------------------- energy
    def energy(self, x, terms, scale, active):
        a, b = self.sels
        e = 0.0
        g = np.zeros_like(x)
        parts = {}
        if "vdw" in terms or "elec" in terms:
            v, el, ga, gb = er.nonbonded_grad(
                x[a], x[b], self.t[a], self.t[b], self.q[a], self.q[b], self.A, self.B,
                wvdw=float("vdw" in terms), welec=float("elec" in terms))
            e += v * ("vdw" in terms) + el * ("elec" in terms)
            g[a] += ga
            g[b] += gb
            parts.update(vdw=v, elec=el)
        if "noe" in terms:
            ea, gaa = er.air_grad(x, self.rest, scale, active)
            e += ea
            g += gaa
            parts["air"] = ea
        return e, g, parts

    def minimize(self, x, groups, translation, terms, scale, active, nstep,
                 drop=1.0, tole=0.01):
        """CNS minimize rigid. groups: list of molecule indices."""
        sels = [self.sels[k] for k in groups]
        tflags = [True] * len(sels)
        if not translation:
            tflags[-1] = False            # CNS: only the last group loses it
        c0 = [x[s].mean(0) for s in sels]
        x0 = x.copy()

        def unpack(X):
            out, k = [], 0
            for tf in tflags:
                ph = X[k:k + 3]
                k += 3
                t = X[k:k + 3] if tf else np.zeros(3)
                k += 3 if tf else 0
                out.append((ph, t))
            return out

        def coords(X):
            xx = x0.copy()
            for s, c, (ph, t) in zip(sels, c0, unpack(X)):
                xx[s] = (x0[s] - c) @ euler(ph).T + c + t
            return xx

        def funct(X):
            xx = coords(X)
            e, g, _ = self.energy(xx, terms, scale, active)
            G = []
            for s, c, (ph, t), tf in zip(sels, c0, unpack(X), tflags):
                p = ph * D2R
                tau = np.cross(xx[s] - (c + t), g[s]).sum(0)
                axes = (rz(p[2]) @ ry(p[1]) @ np.array([1.0, 0, 0]),
                        rz(p[2]) @ np.array([0.0, 1, 0]), np.array([0.0, 0, 1]))
                G += [float(tau @ ax) * D2R for ax in axes]
                if tf:
                    G += list(g[s].sum(0))
            return e, np.array(G)

        n = sum(6 if tf else 3 for tf in tflags)
        acc = 3 * len(self.sels) * tole * tole     # 3 * NMOL, see module docstring
        X, f, _, ier, nc = zxcgr(funct, np.zeros(n), acc, nstep, drop)
        return coords(X), ier, nc

    # --------------------------------------------------------------- protocol
    def initial(self, seed):
        rnd = CNSRandom(seed)
        if self.randremoval:
            part = np.array([1 + int(self.npart * rnd()) for _ in self.rest])
            active = part != self.npart
        else:
            active = np.ones(len(self.rest), bool)
        x = self.xcomp.copy()
        r = [rnd(), rnd()]
        first = 0 if r[0] >= r[1] else 1          # gets +spacing*v
        x[self.sels[first]] += self.spacing * V_TRANS
        x[self.sels[1 - first]] -= self.spacing * V_TRANS
        for s in self.sels:
            x[s] += np.array([10.0 * (0.5 - rnd()) for _ in range(3)])
        for s in self.sels:
            c = x[s].mean(0)
            x[s] = (x[s] - c) @ random_quat_matrix(rnd).T + c
        return x, active

    def bestener(self, x, active, w):
        _, _, p = self.energy(x, ("vdw", "elec", "noe"), 50.0, active)
        etot = w["w_vdw"] * p["vdw"] + w["w_elec"] * p["elec"] + w["w_air"] * p["air"]
        return etot, p

    def run(self, seed, w, log=None):
        """Returns (best coordinates, final energies dict, active mask)."""
        x, active = self.initial(seed)
        full = ("vdw", "elec", "noe")
        scale = 1.0
        for _ in range(5):
            for k in (0, 1):
                x, ier, nc = self.minimize(x, [k], False, ("noe",), scale, active,
                                           500, drop=10.0, tole=0.1)
                if log is not None:
                    log.append(("rigmin", k, scale, ier, nc))
            scale = min(scale * 2, 50.0)
        for nstep, trans in ((1000, False), (500, True), (500, True)):
            x, ier, nc = self.minimize(x, [0, 1], trans, full, scale, active, nstep)
            if log is not None:
                log.append(("rigidtrans", trans, scale, ier, nc))
        best_e, best_p = self.bestener(x, active, w)
        best_x = x.copy()
        # rotation180.cns
        a, b = self.sels
        d = np.sqrt(((x[a][:, None, :] - x[b][None, :, :]) ** 2).sum(-1))
        near_a = (d < 5.0).any(1)
        near_b = (d < 5.0).any(0)
        xa = x[a][near_a].mean(0) if near_a.any() else np.zeros(3)
        xb = x[b][near_b].mean(0) if near_b.any() else np.zeros(3)
        axis = xa - xb
        if (axis ** 2).sum() > 0:
            u = axis / np.linalg.norm(axis)
            R = 2.0 * np.outer(u, u) - np.eye(3)           # 180 degrees about u
            x = x.copy()
            x[b] = (x[b] - xa) @ R.T + xa
            for _ in range(2):
                x, ier, nc = self.minimize(x, [0, 1], True, full, scale, active, 250)
                if log is not None:
                    log.append(("rot180", ier, nc))
        e2, p2 = self.bestener(x, active, w)
        if e2 < best_e:
            best_e, best_p, best_x = e2, p2, x.copy()
        return best_x, best_p, active
