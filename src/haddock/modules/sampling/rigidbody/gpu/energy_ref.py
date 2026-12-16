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
        ia, ib = ta[s:s + chunk][ii], tb[jj]
        r2m = np.maximum(r2[ii, jj], inhibit_r2(A, B)[ia, ib])
        sw = switch(r2m, ron, roff)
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


def switch_deriv(r2, ron, roff):
    """dS/d(r^2) of the CNS switching function."""
    ron2, roff2 = ron * ron, roff * roff
    den = (roff2 - ron2) ** 3
    ds = (-2 * (roff2 - r2) * (roff2 + 2 * r2 - 3 * ron2) + 2 * (roff2 - r2) ** 2) / den
    return np.where((r2 <= ron2) | (r2 >= roff2), 0.0, ds)


def inhibit_r2(A, B, inhibit=0.25):
    """Squared CNS INHIbit distance per type pair: inhibit * 2^(1/6) * sigma_ij,
    sigma_ij = (A/B)^(1/6). Below it CNS evaluates vdw AND elec at this
    distance: constant energy, but a NONZERO force dE/dr2(capped) * 2 d (see
    nonbonded_grad). Both measured on the CNS binary."""
    with np.errstate(divide="ignore", invalid="ignore"):
        sig = np.where(B > 0, (A / np.where(B > 0, B, 1.0)) ** (1.0 / 6.0), 0.0)
    return (inhibit * 2.0 ** (1.0 / 6.0) * sig) ** 2


def nonbonded_grad(xa, xb, ta, tb, qa, qb, A, B, ron=6.5, roff=8.5, eps=10.0,
                   const=CNS_ELEC_CONST, wvdw=1.0, welec=1.0, inhibit=0.25):
    """(vdw, elec, grad_a, grad_b): energies and dE/dx for E = wvdw*vdw + welec*elec."""
    d = xa[:, None, :] - xb[None, :, :]
    r2 = (d * d).sum(-1)
    m = r2 < roff * roff
    ii, jj = np.nonzero(m)
    r2raw = r2[ii, jj]
    rmin2 = inhibit_r2(A, B, inhibit)[ta[ii], tb[jj]]
    capped = r2raw < rmin2
    r2m = np.where(capped, rmin2, r2raw)
    sw = switch(r2m, ron, roff)
    dsw = switch_deriv(r2m, ron, roff)
    ia, ib = ta[ii], tb[jj]
    inv2 = 1.0 / r2m
    inv6 = inv2 ** 3
    lj = (A[ia, ib] * inv6 - B[ia, ib]) * inv6
    dlj = (-6.0 * A[ia, ib] * inv6 + 3.0 * B[ia, ib]) * inv6 * inv2   # d(lj)/d(r^2)
    el = const * qa[ii] * qb[jj] / eps * inv2
    del_ = -el * inv2                                                  # d(el)/d(r^2)
    vdw = float((lj * sw).sum())
    elec = float((el * sw).sum())
    dEdr2 = wvdw * (dlj * sw + lj * dsw) + welec * (del_ * sw + el * dsw)
    # INHIbit: CNS evaluates energy AND dE/dr2 at the capped distance but
    # multiplies by the actual displacement, so capped pairs exert a force
    # although their energy is locally constant (measured on the CNS binary:
    # gpu_agent/runs/rigidbody/dev/cnstrace/gradprobe, ligand gradient to 3e-3
    # with this rule vs 73 % off with zero force).
    gpair = 2.0 * dEdr2[:, None] * d[ii, jj]
    ga = np.zeros_like(xa)
    gb = np.zeros_like(xb)
    np.add.at(ga, ii, gpair)
    np.add.at(gb, jj, -gpair)
    return vdw, elec, ga, gb


def air_grad(x, restraints, scale=1.0, active=None):
    """(energy, grad) of the AIR term over the active restraints."""
    g = np.zeros_like(x)
    etot = 0.0
    for k, r in enumerate(restraints):
        if active is not None and not active[k]:
            continue
        d = x[r.sel1][:, None, :] - x[r.sel2][None, :, :]
        r2 = (d * d).sum(-1)
        inv6 = 1.0 / r2 ** 3
        S = inv6.sum()
        R = S ** (-1.0 / 6.0)
        up, lo = r.d + r.dplus, r.d - r.dminus
        if R > up:
            delta = R - up
            e, de = _soft_e_de(delta, 1.0, 2.0)
        elif R < lo:
            delta = lo - R
            e, de = _soft_e_de(delta, 1.0, -0.1)
            de = -de
        else:
            continue
        etot += scale * e
        dRdS = -1.0 / 6.0 * S ** (-7.0 / 6.0)
        dSdr2 = -3.0 * inv6 / r2
        gp = (scale * de * dRdS) * 2.0 * dSdr2[..., None] * d
        np.add.at(g, r.sel1, gp.sum(1))
        np.add.at(g, r.sel2, -gp.sum(0))
    return etot, g


def _soft_e_de(delta, rsw, asym):
    b = (asym - 2.0 * rsw) * rsw * rsw
    a = rsw * rsw - b / rsw - asym * rsw
    if delta <= rsw:
        return delta * delta, 2.0 * delta
    return a + b / delta + asym * delta, -b / delta ** 2 + asym
