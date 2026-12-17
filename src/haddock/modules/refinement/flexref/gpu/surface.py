"""Buried surface area and desolvation for the flexref REMARKs, faster.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Scoring term
(AI-POLICY.md). Same arithmetic as the rigidbody stage's
``energy_gpu.RigidScorer.surface`` / ``bsa_desolv`` (Gate 1 for both stages),
with one exact shortcut, the one ``protocol_gpu.SurfaceBatch`` uses:

  CNS ``surface`` slices each atom's sphere with planes z = zorg + k dz,
  zorg = min(z - r) over the atom set and dz = 2 min(r) accu. If a chain has
  the same zorg and dz alone as in the complex, each of its atoms that has no
  neighbour (|x_i - x_j| < r_i + r_j) in another chain sees the same planes
  and the same neighbour set in both calculations, so its area is identical
  and cancels in bsa = sum(free) - sum(complex) and in desolv =
  sum(asp complex) - sum(asp free). Only the other atoms are computed.

``bsa_desolv(scorer, xyz, chains)`` returns the same (bsa, desolv) as
``scorer.bsa_desolv`` (checked in scripts/cnstad/t_surface.py).
"""
import math

import torch


def surface_subset(sc, xyz, idx, which, atom_chunk=2048):
    """RigidScorer.surface(xyz, idx) restricted to the atoms idx[which]
    (neighbour lists and slicing planes over ALL of idx). Returns the areas of
    idx[which] (same arithmetic, line by line)."""
    x = xyz[idx]
    rad = sc.rad[idx]
    n = x.shape[0]
    two_pi = 2.0 * math.pi
    dz = 2.0 * rad.min() * sc.accu
    zorg = (x[:, 2] - rad).min()
    dmat = torch.cdist(x[which], x, compute_mode="donot_use_mm_for_euclid_dist")
    nbm = (dmat < rad[which][:, None] + rad[None, :])
    nbm[torch.arange(len(which), device=x.device), which] = False
    K = int(nbm.sum(1).max().item()) if n > 1 and len(which) else 0
    K = max(K, 1)
    order = torch.argsort(nbm.to(torch.int8), dim=1, descending=True, stable=True)[:, :K]
    nbv = torch.gather(nbm, 1, order)
    S = int(torch.ceil(2.0 * rad.max() / dz).item()) + 2
    m_all = len(which)
    out = torch.zeros(m_all, device=sc.dev, dtype=sc.dt)
    for c0 in range(0, m_all, atom_chunk):
        c1 = min(m_all, c0 + atom_chunk)
        xi, Ri = x[which[c0:c1]], rad[which[c0:c1]]
        k_lo = torch.floor((xi[:, 2] - Ri - zorg) / dz) + 1.0
        k = k_lo[:, None] + torch.arange(S, device=sc.dev, dtype=sc.dt)[None, :]
        z = zorg + k * dz
        dzi = (z - xi[:, 2:3]).abs()
        pv = (z > xi[:, 2:3] - Ri[:, None]) & (z < xi[:, 2:3] + Ri[:, None]) & (k >= 1)
        D = dz / 2.0 + torch.minimum(dz / 2.0 + 0 * dzi, Ri[:, None] - dzi)
        r = torch.sqrt(torch.clamp(Ri[:, None] ** 2 - dzi ** 2, min=0.0))
        o = order[c0:c1]
        v = nbv[c0:c1]
        xn = x[o]
        rn = rad[o]
        nr2 = rn[:, None, :] ** 2 - (z[:, :, None] - xn[:, None, :, 2]) ** 2
        cut = (nr2 > 0) & v[:, None, :]
        nr = torch.sqrt(torch.clamp(nr2, min=0.0))
        dx = (xn[:, :, 0] - xi[:, 0:1])[:, None, :]
        dy = (xn[:, :, 1] - xi[:, 1:2])[:, None, :]
        dd = torch.sqrt(dx * dx + dy * dy).expand_as(nr)
        rr = r[:, :, None].expand_as(nr)
        inter = cut & (dd < rr + nr)
        enclosed = dd <= (rr - nr).abs()
        inside_nb = inter & enclosed & (nr >= rr)
        cross = inter & ~enclosed
        cosa = (dd * dd + rr * rr - nr * nr) / torch.clamp(2.0 * dd * rr, min=1e-30)
        alpha = torch.arccos(torch.clamp(torch.where(cross, cosa, torch.ones_like(cosa)),
                                         -1.0, 1.0))
        beta = torch.atan2(dy, dx).expand_as(nr)
        a0 = torch.remainder(beta - alpha, two_pi)
        a1 = a0 + 2.0 * alpha
        wrap = cross & (a1 > two_pi)
        s_ = torch.cat([a0, torch.zeros_like(a0)], -1)
        e_ = torch.cat([torch.where(wrap, torch.full_like(a1, two_pi), a1),
                        torch.where(wrap, a1 - two_pi, torch.zeros_like(a1))], -1)
        ok = torch.cat([cross, wrap], -1)
        big = torch.full_like(s_, 1e9)
        s_ = torch.where(ok, s_, big)
        s_sorted, srt = torch.sort(s_, dim=-1)
        e_sorted = torch.gather(torch.where(ok, e_, -big), -1, srt)
        ok_sorted = torch.gather(ok, -1, srt)
        prev = torch.cummax(e_sorted, dim=-1).values
        prev = torch.cat([torch.full_like(prev[..., :1], -1e9), prev[..., :-1]], -1)
        seg = torch.where(ok_sorted,
                          torch.clamp(e_sorted - torch.maximum(s_sorted, prev), min=0.0),
                          torch.zeros_like(s_sorted))
        buried = seg.sum(-1)
        phi = torch.where(inside_nb.any(-1), torch.zeros_like(buried), two_pi - buried)
        out[c0:c1] = Ri * (phi * D * pv).sum(-1)
    return out


def bsa_desolv(sc, xyz, chains):
    """(bsa, desolv) of one model, = sc.bsa_desolv(xyz, chains)."""
    allidx = torch.cat(chains)
    rad = sc.rad
    zc = (xyz[allidx, 2] - rad[allidx]).min()
    dzc = rad[allidx].min()
    # per chain: may its non-interface atoms be skipped?
    skip = []
    for a, c in enumerate(chains):
        other = torch.cat([chains[b] for b in range(len(chains)) if b != a])
        same = bool(((xyz[c, 2] - rad[c]).min() == zc) & (rad[c].min() == dzc))
        if same:
            d = torch.cdist(xyz[c], xyz[other], compute_mode="donot_use_mm_for_euclid_dist")
            iface = (d < rad[c][:, None] + rad[other][None, :]).any(1)
            skip.append(~iface)
        else:
            skip.append(torch.zeros(len(c), dtype=torch.bool, device=xyz.device))
    keep_all = ~torch.cat(skip)
    w_all = torch.nonzero(keep_all).ravel()
    s_cplx = surface_subset(sc, xyz, allidx, w_all)
    e_cplx = (sc.asp[allidx[w_all]] * s_cplx).sum()
    sa_free = torch.zeros((), device=sc.dev, dtype=sc.dt)
    e_free = torch.zeros((), device=sc.dev, dtype=sc.dt)
    for c, sk in zip(chains, skip):
        w = torch.nonzero(~sk).ravel()
        s = surface_subset(sc, xyz, c, w)
        sa_free = sa_free + s.sum()
        e_free = e_free + (sc.asp[c[w]] * s).sum()
    return sa_free - s_cplx.sum(), e_cplx - e_free
