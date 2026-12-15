"""Reference (NumPy, float64) CNS accessible surface, BSA and desolvation.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. The surface algorithm
below was reverse-engineered from the CNS 1.3 binary shipped with HADDOCK3
(its ``surfac.f`` source is not in this repository) by probing CNS with single
atoms, atom pairs, atom triples and whole complexes; it reproduces CNS per atom
to the print precision of the probes (see the rigidbody stage report). It feeds
the desolvation energy and the HADDOCK score, so a human must review it
(AI-POLICY.md).

CNS ``surface mode=access accu=<a> rh2o=<p> sele=(S) end`` as reproduced here:

* atom radius      R_i = sigma_i / 2 + p      (CNS prints "half the sigma
  value being used for atomic radii"; sigma_i = (A_ii / B_ii)^(1/6))
* the atoms of the selection S are the only atoms present (neighbours outside S
  are ignored), as in Lee & Richards (1971);
* ONE set of slicing planes perpendicular to z is shared by all atoms of S:
      dz    = 2 * min_{j in S}(R_j) * a
      z_k   = min_{j in S}(z_j - R_j) + k * dz,   k = 1, 2, ...
  atom i uses the planes with |z_k - z_i| < R_i;
* each plane cuts sphere i in a circle; the arc of that circle lying inside no
  other sphere of S is "exposed" (angle phi_ik, radians). If the circle lies
  entirely inside a neighbour's circle the plane contributes nothing;
* the slice weight is Lee & Richards' D = dz/2 + min(dz/2, R_i - |z_k - z_i|);
* area_i = R_i * sum_k phi_ik * D_ik    (Archimedes: a sphere zone of height h
  has area 2 pi R h, so arc angle x R x height is exact per slice).

Consequences worth knowing: the half-slice at the bottom pole of every sphere
is never counted, so an isolated sphere gets 4 pi R^2 (1 - a/2) instead of
4 pi R^2 (-3.75 % at a = 0.075); and because the planes are fixed in the lab
frame, the result depends on the orientation of the molecule (BSA of a
rigidbody model changes by up to ~1 % when CNS re-orients it before writing).

BSA and desolvation (``print_coorheader.cns`` / ``bsa.cns``):
    bsa    = sum_chains SASA(chain alone) - SASA(complex)
    desolv = sum_i asp_i SASA_i(complex) - sum_chains sum_i asp_i SASA_i(chain)
with asp_i = store1 from ``def_solv_param.cns`` (Fernandez-Recio et al. 2004).
"""
import fnmatch

import numpy as np

# --------------------------------------------------------------------------
# radii and atomic solvation parameters
# --------------------------------------------------------------------------


def surface_radii(type_index, A, B, rh2o=1.4):
    """R_i = sigma_i / 2 + rh2o, sigma_i from the diagonal Lennard-Jones
    coefficients of atom i's type (A = 4 eps sigma^12, B = 4 eps sigma^6)."""
    t = np.asarray(type_index)
    sigma = (A[t, t] / B[t, t]) ** (1.0 / 6.0)
    return sigma / 2.0 + rh2o


AROFAC, ALIFAC, POLFAC = 6.26, 1.27, 2.30

# (value, predicate on (name, resname, charge)); applied in order, later
# assignments overwrite earlier ones, exactly as the ``do (store1 = ...)``
# statements of def_solv_param.cns. All-atom entries only: the coarse-grained
# bead entries (BB, SC*, SCD*) and SHA select no atom of an all-atom protein.
_AROMATIC = ("PHE", "TYR", "HIS", "TRP")


def _m(name, *pats):
    """CNS wildcard name match ('*' any string, '%' any single character)."""
    return any(fnmatch.fnmatchcase(name, p.replace("%", "?")) for p in pats)


_ASP_RULES = (
    (0.0151 * ALIFAC, lambda n, r, q: _m(n, "C*")),
    (0.0176 * AROFAC, lambda n, r, q: _m(n, "CG*", "CD*", "CE*", "CH*", "CZ*") and r in _AROMATIC),
    (-0.0170 * POLFAC, lambda n, r, q: _m(n, "N*")),
    (-0.0548 * POLFAC, lambda n, r, q: _m(n, "NT*") or (_m(n, "NZ*") and r == "LYS")),
    (-0.0273 * POLFAC, lambda n, r, q: _m(n, "NH*") and r == "ARG"),
    (-0.0136 * POLFAC, lambda n, r, q: _m(n, "O*")),
    (-0.0185 * POLFAC, lambda n, r, q: _m(n, "OG*") or n == "OH"),
    (-0.0299 * POLFAC, lambda n, r, q: (_m(n, "OD*") and r == "ASP") or (_m(n, "OE*") and r == "GLU")),
    (0.0112 * POLFAC, lambda n, r, q: _m(n, "S*")),
    (0.0022 * POLFAC, lambda n, r, q: (_m(n, "S*") and q == -0.3) or (n == "SD" and r == "MET")),
    (0.0, lambda n, r, q: n == "SHA"),
)


def asp_cns(top):
    """Per-atom atomic solvation parameter (CNS store1) for a Topology."""
    out = np.zeros(len(top))
    for i in range(len(top)):
        n, r, q = top.name[i].upper(), top.resname[i].upper(), top.charge[i]
        if _m(n, "BB", "SC*"):
            raise NotImplementedError("coarse-grained beads not supported")
        for val, pred in _ASP_RULES:
            if pred(n, r, q):
                out[i] = val
    return out


# --------------------------------------------------------------------------
# CNS surface (Lee & Richards slicing, global planes)
# --------------------------------------------------------------------------


def _union_length(s, e, valid):
    """Total length of the union of intervals [s, e] (rows independent).

    s, e, valid: (rows, m). Invalid intervals are ignored."""
    big = np.inf
    s = np.where(valid, s, big)
    e = np.where(valid, e, big)
    order = np.argsort(s, axis=1)
    s = np.take_along_axis(s, order, 1)
    e = np.take_along_axis(e, order, 1)
    ok = np.isfinite(s)
    e_ok = np.where(ok, e, -big)
    prev_max = np.maximum.accumulate(e_ok, axis=1)
    prev_max = np.concatenate([np.full((s.shape[0], 1), -big), prev_max[:, :-1]], 1)
    s_ok = np.where(ok, s, 0.0)
    seg = np.where(ok, np.maximum(0.0, np.where(ok, e, 0.0) - np.maximum(s_ok, prev_max)), 0.0)
    return seg.sum(1)


def cns_surface(xyz, rad, accu=0.075):
    """Per-atom accessible surface area, CNS ``surface mode=access``.

    xyz: (N, 3) coordinates of the selected atoms only; rad: (N,) radii
    including the probe radius. Returns (N,) areas in A^2."""
    xyz = np.asarray(xyz, float)
    rad = np.asarray(rad, float)
    n = len(xyz)
    dz = 2.0 * rad.min() * accu
    zorg = (xyz[:, 2] - rad).min()
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    rmax = rad.max()
    out = np.zeros(n)
    two_pi = 2.0 * np.pi
    for i in range(n):
        R = rad[i]
        x0, y0, z0 = xyz[i]
        cand = np.array(tree.query_ball_point(xyz[i], R + rmax), dtype=int)
        cand = cand[cand != i]
        d = np.linalg.norm(xyz[cand] - xyz[i], axis=1)
        nb = cand[d < R + rad[cand]]
        # planes strictly inside sphere i
        k_lo = int(np.floor((z0 - R - zorg) / dz)) + 1
        k_hi = int(np.ceil((z0 + R - zorg) / dz)) - 1
        ks = np.arange(max(k_lo, 1), k_hi + 1)
        z = zorg + ks * dz
        z = z[(z > z0 - R) & (z < z0 + R)]
        if z.size == 0:
            continue
        dzi = np.abs(z - z0)
        D = dz / 2.0 + np.minimum(dz / 2.0, R - dzi)
        r = np.sqrt(R * R - dzi * dzi)                          # (S,)
        if nb.size == 0:
            out[i] = R * np.sum(two_pi * D)
            continue
        nr2 = rad[nb][None, :] ** 2 - (z[:, None] - xyz[nb, 2][None, :]) ** 2   # (S, M)
        cut = nr2 > 0
        nr = np.sqrt(np.where(cut, nr2, 0.0))
        dx = (xyz[nb, 0] - x0)[None, :]
        dy = (xyz[nb, 1] - y0)[None, :]
        dd = np.hypot(dx, dy) * np.ones_like(nr)
        rr = r[:, None] * np.ones_like(nr)
        inter = cut & (dd < rr + nr)                       # circles overlap
        inside_nb = inter & (dd <= np.abs(rr - nr)) & (nr >= rr)   # ours inside theirs
        nb_inside = inter & (dd <= np.abs(rr - nr)) & (nr < rr)    # theirs inside ours
        cross = inter & ~inside_nb & ~nb_inside
        with np.errstate(invalid="ignore", divide="ignore"):
            cosa = (dd * dd + rr * rr - nr * nr) / (2.0 * dd * rr)
        alpha = np.arccos(np.clip(np.where(cross, cosa, 1.0), -1.0, 1.0))
        beta = np.arctan2(dy, dx) * np.ones_like(nr)
        a0 = np.mod(beta - alpha, two_pi)
        a1 = a0 + 2.0 * alpha
        wrap = cross & (a1 > two_pi)
        # split wrapping arcs into [a0, 2pi] and [0, a1 - 2pi]
        s = np.concatenate([a0, np.zeros_like(a0)], 1)
        e = np.concatenate([np.where(wrap, two_pi, a1), np.where(wrap, a1 - two_pi, 0.0)], 1)
        v = np.concatenate([cross, wrap], 1)
        buried = _union_length(s, e, v)
        phi = np.where(inside_nb.any(1), 0.0, two_pi - buried)
        out[i] = R * np.sum(phi * D)
    return out


def bsa_desolv(xyz, chains, rad, asp, accu=0.075):
    """(bsa, desolv, sasa_complex, sasa_free) as print_coorheader.cns.

    chains: list of index arrays, one per molecule (segid)."""
    allidx = np.concatenate(chains)
    s_cplx = np.zeros(len(xyz))
    s_cplx[allidx] = cns_surface(xyz[allidx], rad[allidx], accu)
    s_free = np.zeros(len(xyz))
    for c in chains:
        s_free[c] = cns_surface(xyz[c], rad[c], accu)
    bsa = s_free[allidx].sum() - s_cplx[allidx].sum()
    desolv = float((asp[allidx] * s_cplx[allidx]).sum() - (asp[allidx] * s_free[allidx]).sum())
    return float(bsa), desolv, s_cplx, s_free
