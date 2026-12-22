"""Batched PyTorch energy and forces of the CNS force field used by flexref.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. These are energy
terms and restraint potentials (AI-POLICY.md): every formula below is the
agent's reading of CNS 1.3 as configured by ``flexref.cns``, checked against
the CNS binary on the same coordinates (energies and forces, see
``check_cns.py``), but a scientist must review them.

Shapes: X (B, N, 3) float64/float32, B models of the same system.

Terms (energies in kcal/mol, angles in radians):

bond    k (r - b0)^2
angle   k (theta - theta0)^2 [+ kub (r13 - s0)^2, unused by allhdg]
dihe    n > 0: k (1 + cos(n phi + delta))   (sign measured on CNS)
        n = 0: k (dphi)^2, dphi = phi - delta wrapped to (-pi, pi]
impr    same as dihe
vdw     (A/r^12 - B/r^6) S(r)  pairs not 1-2/1-3 excluded; 1-4 pairs use
        A14/B14 (OPLSX eps14/sigma14)
elec    332.0636 q_i q_j / (eps r^2) S(r)  (rdie); 1-4 pairs x e14fac
        S: CNS switch between ctonnb and ctofnb; r below the INHIbit distance
        is replaced by it for energy AND dE/dr2 (force = dE/dr2(capped) x 2d,
        measured on the CNS binary during the rigidbody stage)
        Pair weights: igroup "interaction" weights (intra-segment 1,
        inter-segment kinter in scale_inter.cns)
noe     HADDOCK AIRs: sum-averaged r^-6 distance, soft-square potential with
        per-stage rswitch / mrswitch / asymptote / masymptote, class scale
cdih    scale * k * (|dphi| - err)^2 for |dphi| > err (exponent 2)
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

CNS_ELEC_CONST = 332.0636


def _t(a, dev, dt=None):
    a = np.asarray(a)
    if dt is not None and a.dtype.kind == "f":
        return torch.as_tensor(a, device=dev, dtype=dt)
    return torch.as_tensor(a, device=dev)


def capped_r2(r2, rmin2):
    """Value max(r2, rmin2) whose gradient is always d(r2)/dx (CNS INHIbit)."""
    return r2 + (torch.clamp(rmin2 - r2, min=0.0)).detach()


def switch(r2, ron2, roff2):
    s = (roff2 - r2) ** 2 * (roff2 + 2 * r2 - 3 * ron2) / (roff2 - ron2) ** 3
    one = torch.ones_like(r2)
    return torch.where(r2 <= ron2, one, torch.where(r2 >= roff2, 0 * one, s))


def dihedral_angle(x1, x2, x3, x4):
    """IUPAC dihedral (radians, (-pi, pi]) of point quadruples (..., 3):
    atan2(|b2| b1.(b2 x b3), (b1 x b2).(b2 x b3))."""
    b1 = x2 - x1
    b2 = x3 - x2
    b3 = x4 - x3
    n1 = torch.cross(b1, b2, dim=-1)
    n2 = torch.cross(b2, b3, dim=-1)
    y = b2.norm(dim=-1) * (b1 * n2).sum(-1)
    x = (n1 * n2).sum(-1)
    return torch.atan2(y, x)


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


@dataclass
class NBSettings:
    ron: float = 6.5
    roff: float = 8.5
    eps: float = 1.0
    e14fac: float = 0.4
    inhibit: float = 0.25
    # Electrostatics model (CNS ``parameter nbonds``):
    #   "rdie_switch" (flexref, default): E = qq / (eps r^2) * SWITCH(r), the
    #       r-dependent dielectric with the CNS switch between ron and roff.
    #   "cdie_shift" (emref): E = qq / (eps r) * (1 - r^2/roff^2)^2, the
    #       constant dielectric with the CNS shifted-potential truncation at
    #       roff (= ctofnb). No INHIBIT cap on r for electrostatics, and NOT
    #       switched. Verified against an emref REMARK (elec -334.27 vs the
    #       CNS -334.20 for PeNi4 model 1; runs/emref/dev/probe/elec_probe.py).
    # Van der Waals is CNS-switched (ron..roff) with the INHIBIT rmin cap in
    # BOTH modes; this was confirmed for emref from the same probe.
    elec_mode: str = "rdie_switch"


class ForceFieldTorch:
    """Device copy of a forcefield.ForceField + nonbonded tables."""

    def __init__(self, ff, A, B, A14, B14, type_index, device="cpu", dtype=torch.float64,
                 nb=NBSettings()):
        self.ff = ff
        self.dev = torch.device(device)
        self.dt = dtype
        d, t = self.dev, dtype
        top = ff.top
        self.N = len(top)
        self.bonds = _t(top.bonds, d)
        self.bk, self.bb = _t(ff.bond_k, d, t), _t(ff.bond_b0, d, t)
        self.angles = _t(top.angles, d)
        self.ak, self.at = _t(ff.angle_k, d, t), _t(ff.angle_t0, d, t)
        self.diheds = _t(top.diheds, d)
        self.dk, self.dn, self.dd = _t(ff.dihe_k, d, t), _t(ff.dihe_n, d), _t(ff.dihe_d, d, t)
        self.imprs = _t(top.imprs, d)
        self.ik, self.inn, self.idd = _t(ff.impr_k, d, t), _t(ff.impr_n, d), _t(ff.impr_d, d, t)
        if np.any(ff.angle_kub != 0):
            raise NotImplementedError("Urey-Bradley angle terms")
        self.nb = nb
        self.ron2, self.roff2 = nb.ron ** 2, nb.roff ** 2
        ti = np.asarray(type_index)
        self.ti = _t(ti, d)
        self.T = A.shape[0]
        self.A, self.B = _t(A, d, t), _t(B, d, t)
        self.A14, self.B14 = _t(A14, d, t), _t(B14, d, t)

        def rmin2(A_, B_):
            with np.errstate(divide="ignore", invalid="ignore"):
                sig = np.where(B_ > 0, (A_ / np.where(B_ > 0, B_, 1.0)) ** (1.0 / 6.0), 0.0)
            return (nb.inhibit * 2.0 ** (1.0 / 6.0) * sig) ** 2
        self.rmin2 = _t(rmin2(A, B), d, t)
        self.rmin2_14 = _t(rmin2(A14, B14), d, t)
        self.q = _t(np.asarray(top.atoms.charge, float), d, t)
        self.seg = np.array(top.atoms.segid)
        self.p14 = _t(ff.pairs14, d)
        self.excl = ff.pairs12_13

    # ---------------------------------------------------------------- bonded
    def bonded(self, X):
        """dict of (B,) energies: bond, angle, dihe, impr."""
        out = {}
        b = self.bonds
        r = (X[:, b[:, 0]] - X[:, b[:, 1]]).norm(dim=-1)
        out["bond"] = (self.bk * (r - self.bb) ** 2).sum(-1)
        a = self.angles
        u = X[:, a[:, 0]] - X[:, a[:, 1]]
        v = X[:, a[:, 2]] - X[:, a[:, 1]]
        cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
        th = torch.acos(torch.clamp(cos, -1.0, 1.0))
        out["angle"] = (self.ak * (th - self.at) ** 2).sum(-1)
        out["dihe"] = self._torsion(X, self.diheds, self.dk, self.dn, self.dd)
        out["impr"] = self._torsion(X, self.imprs, self.ik, self.inn, self.idd)
        return out

    @staticmethod
    def _torsion(X, q, k, n, d):
        phi = dihedral_angle(X[:, q[:, 0]], X[:, q[:, 1]], X[:, q[:, 2]], X[:, q[:, 3]])
        nf = n.to(X.dtype)
        per = k * (1.0 + torch.cos(nf * phi + d))
        harm = k * wrap(phi - d) ** 2
        return torch.where(n > 0, per, harm).sum(-1)

    # ------------------------------------------------------------- nonbonded
    def pair_list(self, x, cut=None, pairs_mask=None):
        """All non-excluded pairs (i < j) within `cut` of ONE model x (N, 3).

        Returns (i, j, is14) int64/bool tensors on the device."""
        cut = self.nb.roff + 1.0 if cut is None else cut
        xn = x.detach().double().cpu().numpy()
        from scipy.spatial import cKDTree
        pr = cKDTree(xn).query_pairs(cut, output_type="ndarray")
        if len(pr) == 0:
            pr = np.zeros((0, 2), int)
        i, j = pr[:, 0], pr[:, 1]
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        key = lo.astype(np.int64) * self.N + hi
        ex = np.fromiter((a * self.N + b for a, b in self.excl), np.int64, len(self.excl))
        keep = ~np.isin(key, ex)
        lo, hi = lo[keep], hi[keep]
        p14 = self.ff.pairs14
        k14 = p14[:, 0].astype(np.int64) * self.N + p14[:, 1]
        is14 = np.isin(lo.astype(np.int64) * self.N + hi, k14)
        if pairs_mask is not None:
            m = pairs_mask(lo, hi)
            lo, hi, is14 = lo[m], hi[m], is14[m]
        d = self.dev
        return (torch.as_tensor(lo, device=d), torch.as_tensor(hi, device=d),
                torch.as_tensor(is14, device=d))

    def nonbonded(self, X, pairs, w_vdw, w_elec):
        """(vdw, elec) per model for an explicit pair list.

        pairs: (i, j, is14); w_vdw / w_elec: per-pair weights (P,) tensors
        (igroup interaction weights)."""
        i, j, is14 = pairs
        d = X[:, i] - X[:, j]
        r2 = (d * d).sum(-1)
        ti, tj = self.ti[i], self.ti[j]
        A = torch.where(is14, self.A14[ti, tj], self.A[ti, tj])
        B = torch.where(is14, self.B14[ti, tj], self.B[ti, tj])
        rm2 = torch.where(is14, self.rmin2_14[ti, tj], self.rmin2[ti, tj])
        inr = (r2 < self.roff2).to(X.dtype)
        r2m = capped_r2(r2, rm2)
        sw = switch(r2m, self.ron2, self.roff2) * inr
        inv2 = 1.0 / r2m
        inv6 = inv2 ** 3
        qq = CNS_ELEC_CONST * self.q[i] * self.q[j] / self.nb.eps
        qq = torch.where(is14, qq * self.nb.e14fac, qq)
        vdw = ((A * inv6 - B) * inv6 * sw * w_vdw).sum(-1)
        if self.nb.elec_mode == "cdie_shift":
            # constant dielectric, CNS shifted-potential truncation at roff;
            # true r (no INHIBIT cap), not switched. See NBSettings.elec_mode.
            inr_e = (r2 < self.roff2).to(X.dtype)
            invr = r2.clamp(min=1e-12).rsqrt()
            shift = torch.clamp(1.0 - r2 / self.roff2, min=0.0) ** 2
            elec = (qq * invr * shift * inr_e * w_elec).sum(-1)
        else:
            elec = (qq * inv2 * sw * w_elec).sum(-1)
        return vdw, elec


# --------------------------------------------------------------------------
# restraints
# --------------------------------------------------------------------------
class AIR:
    """HADDOCK ambiguous restraints (one class), batched.

    Soft-square (CNS ``potential soft``, sqexponent 2, soexponent 1,
    msoexponent 1, sqconstant 1, sqoffset 0) on the sum-averaged distance
    R = (sum r^-6)^(-1/6):
        upper violation  u = R - (d + dplus) > 0:
            u <= rsw:  u^2
            u >  rsw:  a + b/u + asym*u,  b = (asym - 2 rsw) rsw^2,
                                           a = rsw^2 - b/rsw - asym rsw
        lower violation  l = (d - dminus) - R > 0: same with mrswitch and
            masymptote
    times the class scale. CNS ``ceiling c`` caps the energy CONSTANT, i.e.
    the effective scale is min(scale, c) (measured on the binary: scale 5000
    with ceiling 1000 gives exactly 1000/50 x the scale-50 energy); with
    flexref's scales (<= 50) it never acts.
    """

    def __init__(self, restraints, device="cpu", dtype=torch.float64):
        self.dev, self.dt = torch.device(device), dtype
        pk, pi, pj = [], [], []
        for k, r in enumerate(restraints):
            ii, jj = np.meshgrid(r.sel1, r.sel2, indexing="ij")
            pk.append(np.full(ii.size, k))
            pi.append(ii.ravel())
            pj.append(jj.ravel())
        self.K = len(restraints)
        if self.K:
            self.pk = _t(np.concatenate(pk), self.dev)
            self.pi = _t(np.concatenate(pi), self.dev)
            self.pj = _t(np.concatenate(pj), self.dev)
        else:
            # NUMNOE=0 still has a well-defined (B, 0) distance table.
            self.pk = self.pi = self.pj = torch.empty(0, device=self.dev, dtype=torch.long)
        self.up = _t([r.d + r.dplus for r in restraints], self.dev, dtype)
        self.lo = _t([r.d - r.dminus for r in restraints], self.dev, dtype)

    def distances(self, X):
        d = X[:, self.pi] - X[:, self.pj]
        inv6 = (d * d).sum(-1).pow(-3)
        S = torch.zeros(X.shape[0], self.K, device=X.device, dtype=X.dtype)
        S = S.index_add(1, self.pk, inv6)
        return S.pow(-1.0 / 6.0)

    @staticmethod
    def _soft(delta, rsw, asym):
        b = (asym - 2.0 * rsw) * rsw * rsw
        a = rsw * rsw - b / rsw - asym * rsw
        safe = torch.clamp(delta, min=1e-12)
        return torch.where(delta <= rsw, delta * delta, a + b / safe + asym * delta)

    def energy(self, X, active, scale, rsw=1.0, asym=2.0, mrsw=1.0, masym=-0.1,
               ceiling=None, per_restraint=False):
        R = self.distances(X)
        u = R - self.up
        l = self.lo - R
        e = torch.where(u > 0, self._soft(u, rsw, asym), torch.zeros_like(R))
        e = e + torch.where(l > 0, self._soft(l, mrsw, masym), torch.zeros_like(R))
        if ceiling is not None:
            scale = min(scale, ceiling)
        e = scale * e
        e = e * active.to(X.dtype)
        return e if per_restraint else e.sum(-1)


class CDIH:
    """CNS dihedral-angle restraints: scale * k * (|dphi| - err)^2 beyond err."""

    def __init__(self, quads, k, phi0_deg, err_deg, device="cpu", dtype=torch.float64):
        self.q = _t(np.asarray(quads, int).reshape(-1, 4), device)
        self.k = _t(k, device, dtype)
        self.phi0 = _t(np.deg2rad(phi0_deg), device, dtype)
        self.err = _t(np.deg2rad(err_deg), device, dtype)

    def energy(self, X, scale):
        if len(self.q) == 0:
            return torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
        q = self.q
        phi = dihedral_angle(X[:, q[:, 0]], X[:, q[:, 1]], X[:, q[:, 2]], X[:, q[:, 3]])
        dphi = wrap(phi - self.phi0).abs()
        v = torch.clamp(dphi - self.err, min=0.0)
        return scale * (self.k * v * v).sum(-1)
