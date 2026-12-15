"""Reference (NumPy, float64) rigid-body energy terms, for parity checks.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. These formulas are
the agent's reading of CNS 1.3 as configured by ``rigidbody.cns``; every one
of them is checked against the CNS binary in the parity harness, but they
encode scientific choices that a human must review (AI-POLICY.md).

Terms (intermolecular only, as selected by ``scale_inter_*.cns``):

vdw   sum_ij (A_ij / r^12 - B_ij / r^6) * S(r)
elec  sum_ij C q_i q_j / (eps r^2) * S(r)      ("rdie", eps = 10)
air   sum_k scale * soft(R_k),  R_k = (sum_{i in s1, j in s2} r_ij^-6)^(-1/6)

S(r) is the CNS switching function between ctonnb (6.5) and ctofnb (8.5):
    S = 1                                                   r <= ron
    S = (roff^2-r^2)^2 (roff^2+2r^2-3ron^2) / (roff^2-ron^2)^3  ron < r < roff
    S = 0                                                   r >= roff
soft() is the CNS soft-square potential with sqexponent 2, soexponent 1,
rswitch 1, asymptote 2 (upper side) and masymptote -0.1 (lower side).
"""
import numpy as np

CNS_ELEC_CONST = 332.0636  # kcal mol^-1 A e^-2; matches the CNS binary to 1e-6


def switch(r2, ron, roff):
    ron2, roff2 = ron * ron, roff * roff
    s = (roff2 - r2) ** 2 * (roff2 + 2 * r2 - 3 * ron2) / (roff2 - ron2) ** 3
    return np.where(r2 <= ron2, 1.0, np.where(r2 >= roff2, 0.0, s))


def nonbonded(xa, xb, ta, tb, qa, qb, A, B, ron=6.5, roff=8.5, eps=10.0,
              const=CNS_ELEC_CONST, chunk=512):
    """(vdw, elec) between atom sets a and b. ta/tb: type indices into A/B."""
    vdw = elec = 0.0
    roff2 = roff * roff
    for s in range(0, len(xa), chunk):
        d = xa[s:s + chunk, None, :] - xb[None, :, :]
        r2 = (d * d).sum(-1)
        m = r2 < roff2
        ii, jj = np.nonzero(m)
        r2m = r2[ii, jj]
        sw = switch(r2m, ron, roff)
        ia, ib = ta[s:s + chunk][ii], tb[jj]
        inv6 = 1.0 / r2m ** 3
        vdw += float(((A[ia, ib] * inv6 - B[ia, ib]) * inv6 * sw).sum())
        elec += float((const * qa[s:s + chunk][ii] * qb[jj] / (eps * r2m) * sw).sum())
    return vdw, elec


def soft_square(delta, rsw=1.0, asym=2.0, sqc=1.0):
    """CNS soft-square for a positive violation delta (exponents 2 and 1)."""
    b = (asym - 2.0 * rsw) * rsw * rsw
    a = rsw * rsw - b / rsw - asym * rsw
    return sqc * np.where(delta <= rsw, delta * delta, a + b / np.maximum(delta, 1e-12)
                          + asym * delta)


def air_distances(x, restraints):
    """Effective (sum-averaged, r^-6) distance of each restraint."""
    out = np.empty(len(restraints))
    for k, r in enumerate(restraints):
        d = x[r.sel1][:, None, :] - x[r.sel2][None, :, :]
        r2 = (d * d).sum(-1)
        out[k] = (1.0 / r2 ** 3).sum() ** (-1.0 / 6.0)
    return out


def air_energy(x, restraints, scale=50.0, active=None, ceiling=None):
    """AIR energy. ``active``: boolean mask of restraints in the working set."""
    R = air_distances(x, restraints)
    up = np.array([r.d + r.dplus for r in restraints])
    lo = np.array([r.d - r.dminus for r in restraints])
    e = np.where(R > up, soft_square(R - up), 0.0)
    e = e + np.where(R < lo, soft_square(lo - R, asym=-0.1), 0.0)
    e = scale * e
    if ceiling is not None:
        e = np.minimum(e, ceiling)
    if active is not None:
        e = e[active]
    return float(e.sum()), R
