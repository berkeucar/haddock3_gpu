"""Batched PyTorch (GPU) rigid-body scoring terms: vdw, elec, air, bsa, desolv.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Every formula here is
the same as in the NumPy references ``energy_ref.py`` (vdw, elec, air) and
``solvation_ref.py`` (CNS surface, bsa, desolv), which document where each
choice comes from; this file only reorganises them for batched evaluation on
a GPU. A human must review both (AI-POLICY.md). Gate 1 of the campaign
compares the output of THIS file with the CNS binary on the same coordinates.

Shapes: B models, N atoms (PSF order), chains A (Na atoms) and B (Nb atoms).
"""
import math

import numpy as np
import torch

from .energy_ref import CNS_ELEC_CONST, inhibit_r2


class RigidScorer:
    """Static per-system data on the device + batched energy functions."""

    def __init__(self, sel_a, sel_b, types, charges, A, B, restraints, radii, asp,
                 device="cuda", dtype=torch.float32, ron=6.5, roff=8.5, eps=10.0,
                 inhibit=0.25, accu=0.075):
        self.dev, self.dt = torch.device(device), dtype
        f = dict(device=self.dev, dtype=dtype)
        self.ia = torch.as_tensor(np.asarray(sel_a), device=self.dev)
        self.ib = torch.as_tensor(np.asarray(sel_b), device=self.dev)
        t = np.asarray(types)
        ta, tb = t[np.asarray(sel_a)], t[np.asarray(sel_b)]
        q = np.asarray(charges, float)
        qa, qb = q[np.asarray(sel_a)], q[np.asarray(sel_b)]
        self.Aab = torch.as_tensor(A[ta[:, None], tb[None, :]], **f)
        self.Bab = torch.as_tensor(B[ta[:, None], tb[None, :]], **f)
        self.rmin2 = torch.as_tensor(inhibit_r2(A, B, inhibit)[ta[:, None], tb[None, :]], **f)
        self.qq = torch.as_tensor(CNS_ELEC_CONST * qa[:, None] * qb[None, :] / eps, **f)
        self.ron2, self.roff2 = ron * ron, roff * roff
        # AIR: flattened (restraint, i, j) pair list
        pk, pi, pj = [], [], []
        for k, r in enumerate(restraints):
            ii, jj = np.meshgrid(r.sel1, r.sel2, indexing="ij")
            pk.append(np.full(ii.size, k)); pi.append(ii.ravel()); pj.append(jj.ravel())
        self.nrest = len(restraints)
        if self.nrest:
            self.pk = torch.as_tensor(np.concatenate(pk), device=self.dev)
            self.pi = torch.as_tensor(np.concatenate(pi), device=self.dev)
            self.pj = torch.as_tensor(np.concatenate(pj), device=self.dev)
            self.up = torch.as_tensor([r.d + r.dplus for r in restraints], **f)
            self.lo = torch.as_tensor([r.d - r.dminus for r in restraints], **f)
        self.rad = torch.as_tensor(np.asarray(radii, float), **f)
        self.asp = torch.as_tensor(np.asarray(asp, float), **f)
        self.accu = accu

    # ------------------------------------------------------------ nonbonded
    def _switch(self, r2):
        ron2, roff2 = self.ron2, self.roff2
        s = (roff2 - r2) ** 2 * (roff2 + 2 * r2 - 3 * ron2) / (roff2 - ron2) ** 3
        return torch.where(r2 <= ron2, torch.ones_like(r2),
                           torch.where(r2 >= roff2, torch.zeros_like(r2), s))

    def nonbonded(self, X):
        """X: (B, N, 3) -> (vdw (B,), elec (B,)), intermolecular A-B only."""
        xa, xb = X[:, self.ia], X[:, self.ib]
        r2 = ((xa[:, :, None, :] - xb[:, None, :, :]) ** 2).sum(-1)   # (B, Na, Nb)
        inr = r2 < self.roff2
        r2m = torch.maximum(r2, self.rmin2)
        sw = self._switch(r2m) * inr
        inv2 = 1.0 / r2m
        inv6 = inv2 ** 3
        vdw = ((self.Aab * inv6 - self.Bab) * inv6 * sw).sum((1, 2))
        elec = (self.qq * inv2 * sw).sum((1, 2))
        return vdw, elec

    # ------------------------------------------------------------------ air
    @staticmethod
    def _soft(delta, rsw, asym):
        b = (asym - 2.0 * rsw) * rsw * rsw
        a = rsw * rsw - b / rsw - asym * rsw
        return torch.where(delta <= rsw, delta * delta,
                           a + b / torch.clamp(delta, min=1e-12) + asym * delta)

    def air(self, X, active, scale=50.0):
        """X: (B, N, 3); active: (B, K) bool working-set mask -> (B,)."""
        if not self.nrest:
            return torch.zeros(X.shape[0], device=self.dev, dtype=self.dt)
        d = X[:, self.pi] - X[:, self.pj]
        inv6 = (d * d).sum(-1).pow(-3)
        S = torch.zeros(X.shape[0], self.nrest, device=self.dev, dtype=self.dt)
        S.index_add_(1, self.pk, inv6)
        R = S.pow(-1.0 / 6.0)
        e = torch.where(R > self.up, self._soft(R - self.up, 1.0, 2.0), torch.zeros_like(R))
        e = e + torch.where(R < self.lo, self._soft(self.lo - R, 1.0, -0.1), torch.zeros_like(R))
        return scale * (e * active.to(self.dt)).sum(1)

    # ------------------------------------------------------------ surface
    def surface(self, xyz, idx, atom_chunk=2048):
        """Per-atom CNS accessible surface of the atoms ``idx`` alone.

        xyz: (N, 3) one model. Returns (len(idx),)."""
        x = xyz[idx]
        rad = self.rad[idx]
        n = x.shape[0]
        two_pi = 2.0 * math.pi
        dz = 2.0 * rad.min() * self.accu
        zorg = (x[:, 2] - rad).min()
        # neighbour lists (padded)
        dmat = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
        nbm = (dmat < rad[:, None] + rad[None, :])
        nbm.fill_diagonal_(False)
        K = int(nbm.sum(1).max().item()) if n > 1 else 0
        K = max(K, 1)
        # top-K by mask: sort mask descending
        order = torch.argsort(nbm.to(torch.int8), dim=1, descending=True, stable=True)[:, :K]
        nbv = torch.gather(nbm, 1, order)                         # (n, K) valid
        S = int(torch.ceil(2.0 * rad.max() / dz).item()) + 2
        out = torch.zeros(n, device=self.dev, dtype=self.dt)
        for c0 in range(0, n, atom_chunk):
            c1 = min(n, c0 + atom_chunk)
            xi, Ri = x[c0:c1], rad[c0:c1]
            k_lo = torch.floor((xi[:, 2] - Ri - zorg) / dz) + 1.0
            k = k_lo[:, None] + torch.arange(S, device=self.dev, dtype=self.dt)[None, :]
            z = zorg + k * dz                                    # (m, S)
            dzi = (z - xi[:, 2:3]).abs()
            pv = (z > xi[:, 2:3] - Ri[:, None]) & (z < xi[:, 2:3] + Ri[:, None]) & (k >= 1)
            D = dz / 2.0 + torch.minimum(dz / 2.0 + 0 * dzi, Ri[:, None] - dzi)
            r = torch.sqrt(torch.clamp(Ri[:, None] ** 2 - dzi ** 2, min=0.0))   # (m, S)
            o = order[c0:c1]
            v = nbv[c0:c1]
            xn = x[o]                                             # (m, K, 3)
            rn = rad[o]                                           # (m, K)
            nr2 = rn[:, None, :] ** 2 - (z[:, :, None] - xn[:, None, :, 2]) ** 2    # (m,S,K)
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
            alpha = torch.arccos(torch.clamp(torch.where(cross, cosa, torch.ones_like(cosa)), -1.0, 1.0))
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
            buried = seg.sum(-1)                                  # (m, S)
            phi = torch.where(inside_nb.any(-1), torch.zeros_like(buried), two_pi - buried)
            out[c0:c1] = Ri * (phi * D * pv).sum(-1)
        return out

    def bsa_desolv(self, xyz, chains):
        """xyz (N, 3) one model; chains: list of index tensors. -> (bsa, desolv)."""
        allidx = torch.cat(chains)
        s_cplx = self.surface(xyz, allidx)
        e_cplx = (self.asp[allidx] * s_cplx).sum()
        sa_free = torch.zeros((), device=self.dev, dtype=self.dt)
        e_free = torch.zeros((), device=self.dev, dtype=self.dt)
        for c in chains:
            s = self.surface(xyz, c)
            sa_free = sa_free + s.sum()
            e_free = e_free + (self.asp[c] * s).sum()
        return sa_free - s_cplx.sum(), e_cplx - e_free
