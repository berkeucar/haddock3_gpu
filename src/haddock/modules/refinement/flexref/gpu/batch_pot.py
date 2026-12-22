"""Batched flexref potential: energies AND forces for B models of one system,
each with its own coordinates, AIR partition, ssdihed restraint set and
(for TAD) its own rigid-group map. GPU-oriented.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Energy terms and
restraint potentials (AI-POLICY.md). Every formula is energy.py's (checked
against the CNS binary, TAD_NOTES item 2); this file only (a) builds pair lists
on the GPU for many models at once and (b) evaluates the nonbonded forces
analytically (dE/dr2 written out) instead of by autograd, to keep memory flat.
Checked against em.MDPotential model by model (scripts/cnstad/t_batch_pot.py).

Pair lists (``build_pairs``) default to CNS's 9.5 A list cutoff and 8.5 A
interaction cutoff. BatchFlexref requests a wider 10.5 A list, retaining
the 0.5 A CNS tolerance at each accepted TAD force position.
* mode "tad": pairs of atoms in DIFFERENT rigid groups only -- pairs inside a
  rigid group exert equal and opposite forces on one rigid body, which have
  zero generalized force (and constant energy); dropping them is exact for the
  dynamics. The TAD energy is therefore the cross-group part only (reported
  energies are recomputed in full for the output).
* mode "em": every pair with at least one FREE atom (fixed-fixed pairs are
  constant during a minimisation; their energy is added once as a constant
  so that minimiser energies equal the full energy).
Exclusions: CNS nbxmod=5 1-2/1-3 excluded, 1-4 pairs with A14/B14, e14fac.

Nonbonded pair energy (energy.py, CNS): s = max(r^2, rmin^2) (INHIbit; the
derivative is taken at s but applied along the true d, as CNS does),
  E = [w_v (A s^-6 - B s^-3) + w_e qq/s] * Sw(s) * [r^2 < roff^2]
  dE/ds = [w_v(-6A s^-7 + 3B s^-4) - w_e qq s^-2] Sw + [w_v LJ + w_e qq/s] dSw/ds
  dSw/ds = -6 (roff2 - s)(s - ron2)/(roff2 - ron2)^3 on (ron2, roff2), else 0
  F_i = -2 dE/ds d,  F_j = +2 dE/ds d,  d = x_i - x_j.
"""
import os

import numpy as np
import torch

from .energy import CNS_ELEC_CONST, dihedral_angle, wrap


# ---------------------------------------------------------------------------
# Analytic bonded / dihedral-restraint forces (no autograd). Formulas:
#   bond   E = k (r - b0)^2,           dE/dr = 2 k (r - b0),  dr/dx1 = d/r (d = x1 - x2)
#   angle  E = k (th - th0)^2,         dE/dth = 2 k (th - th0)
#          u = x1 - x2, v = x3 - x2, c = cos th:
#          dth/dx1 = -(v^/|u| ... ) = -(v/(|u||v|) - c u/|u|^2) / sin th
#          dth/dx3 = -(u/(|u||v|) - c v/|v|^2) / sin th,  dth/dx2 = -(dth/dx1 + dth/dx3)
#   torsion (energy.dihedral_angle convention, b1 = x2-x1, b2 = x3-x2, b3 = x4-x3,
#          n1 = b1 x b2, n2 = b2 x b3, L = |b2|, p = b1.b2/L^2, q = b3.b2/L^2):
#          dphi/dx1 = -L n1/|n1|^2,  dphi/dx4 = L n2/|n2|^2,
#          dphi/dx2 = -(1 + p) dphi/dx1 + q dphi/dx4,
#          dphi/dx3 = p dphi/dx1 - (1 + q) dphi/dx4
#          (cf. Blondel & Karplus 1996; the four gradients sum to zero;
#          signs checked against autograd of dihedral_angle)
#          periodic E = k(1 + cos(n phi + d)): dE/dphi = -k n sin(n phi + d)
#          harmonic E = k wrap(phi - d)^2:     dE/dphi = 2 k wrap(phi - d)
#   cdih   E = s k v^2, v = max(|wrap(phi - phi0)| - err, 0):
#          dE/dphi = 2 s k v sign(wrap(phi - phi0))
# Forces F = -dE/dx. Every term is checked against autograd of the energy.py
# expressions in scripts/cnstad/t_batch_pot.py.
# ---------------------------------------------------------------------------
def _cross(a, b):
    return torch.cross(a, b, dim=-1)


def _dot(a, b):
    return (a * b).sum(-1)


def dihedral_and_grad(x1, x2, x3, x4):
    b1, b2, b3 = x2 - x1, x3 - x2, x4 - x3
    n1, n2 = _cross(b1, b2), _cross(b2, b3)
    L2 = _dot(b2, b2)
    L = L2.sqrt()
    phi = torch.atan2(L * _dot(b1, n2), _dot(n1, n2))
    g1 = -(L / _dot(n1, n1))[..., None] * n1
    g4 = (L / _dot(n2, n2))[..., None] * n2
    p = (_dot(b1, b2) / L2)[..., None]
    q = (_dot(b3, b2) / L2)[..., None]
    g2 = -(1.0 + p) * g1 + q * g4
    g3 = p * g1 - (1.0 + q) * g4
    return phi, (g1, g2, g3, g4)


def _scatter(F, idx, contribs):
    """F (B, N, 3) += contribs[k] at atoms idx[:, k] (idx (T, 4|3|2))."""
    for k, c in enumerate(contribs):
        F.index_add_(1, idx[:, k], c)


class BatchCDIH:
    """ssdihed restraints of B models (different sets): E_b = scale *
    sum_r k (|dphi| - err)^2 for |dphi| > err (energy.CDIH, per model)."""

    def __init__(self, sets, device, dtype):
        q, k, p0, er, mb = [], [], [], [], []
        for b, (qq, kk, pp, ee) in enumerate(sets):
            qq = np.asarray(qq, int).reshape(-1, 4)
            q.append(qq)
            k.append(np.asarray(kk, float))
            p0.append(np.deg2rad(np.asarray(pp, float)))
            er.append(np.deg2rad(np.asarray(ee, float)))
            mb.append(np.full(len(qq), b))
        self.B = len(sets)
        f = dict(device=device)
        self.q = torch.as_tensor(np.concatenate(q), **f)
        self.k = torch.as_tensor(np.concatenate(k), dtype=dtype, **f)
        self.phi0 = torch.as_tensor(np.concatenate(p0), dtype=dtype, **f)
        self.err = torch.as_tensor(np.concatenate(er), dtype=dtype, **f)
        self.mb = torch.as_tensor(np.concatenate(mb), **f)

    def energy(self, X, scale):
        if len(self.q) == 0:
            return torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
        q, b = self.q, self.mb
        phi = dihedral_angle(X[b, q[:, 0]], X[b, q[:, 1]], X[b, q[:, 2]], X[b, q[:, 3]])
        v = torch.clamp(wrap(phi - self.phi0).abs() - self.err, min=0.0)
        e = scale * self.k * v * v
        return torch.zeros(X.shape[0], device=X.device, dtype=X.dtype).index_add(0, b, e)

    def energy_forces(self, X, scale):
        B, N = X.shape[0], X.shape[1]
        F = torch.zeros(B * N, 3, device=X.device, dtype=X.dtype)
        if len(self.q) == 0:
            return torch.zeros(B, device=X.device, dtype=X.dtype), F.reshape(B, N, 3)
        q, b = self.q, self.mb
        phi, gs = dihedral_and_grad(X[b, q[:, 0]], X[b, q[:, 1]], X[b, q[:, 2]], X[b, q[:, 3]])
        dw = wrap(phi - self.phi0)
        v = torch.clamp(dw.abs() - self.err, min=0.0)
        e = scale * self.k * v * v
        dE = 2.0 * scale * self.k * v * torch.sign(dw)
        for k in range(4):
            F.index_add_(0, b * N + q[:, k], -dE[:, None] * gs[k])
        E = torch.zeros(B, device=X.device, dtype=X.dtype).index_add(0, b, e)
        return E, F.reshape(B, N, 3)


class BatchAIR:
    """HADDOCK ambiguous restraints (energy.AIR), energies AND analytic forces
    for B models with per-model working sets. Pairs of restraint k are the
    contiguous block bounds[k]:bounds[k+1] (energy.AIR builds them in order).

      S_k = sum_p r_p^-6 (fp64 segment sums of fp32 r^-6), R_k = S_k^(-1/6)
      E = min(scale, ceiling) * sum_k active_k [soft(R_k - up_k; rsw, asym)
                                               + soft(lo_k - R_k; mrsw, masym)]
      soft(x) = x^2 (x <= sw) | a + b/x + asy x (x > sw), 0 for x <= 0
      dR/dr_p^2 = (-1/6) S^(-7/6) * (-3) r^-8 = 0.5 S^(-7/6) r^-8
      F_i = -2 (dE/dR)(dR/dr^2) d,  F_j = -F_i,  d = x_i - x_j.
    Checked against energy.AIR + autograd in t_batch_pot.py.
    """

    def __init__(self, air, active, device, dtype, pair_dtype):
        self.dev, self.dt, self.pdt = device, dtype, pair_dtype
        self.K = air.K
        if not self.K:
            return
        pk = air.pk.cpu().numpy()
        if np.any(np.diff(pk) < 0):
            raise ValueError("AIR pairs not grouped by restraint")
        cnt = np.bincount(pk, minlength=self.K)
        self.bounds = torch.as_tensor(np.concatenate([[0], np.cumsum(cnt)]), device=device)
        self.pk = air.pk.to(device)
        self.pi, self.pj = air.pi.to(device), air.pj.to(device)
        self.up, self.lo = air.up.to(device, dtype), air.lo.to(device, dtype)
        self.active = torch.as_tensor(np.asarray(active), device=device).to(dtype)
        self.use_triton = False        # set by BatchPotential
        # tile form of the pairs (kernels_triton.air_tiles): restraint k's
        # pairs are sel1_k x sel2_k in meshgrid order; None if not
        self.sel = None
        pi_np, pj_np = air.pi.cpu().numpy(), air.pj.cpu().numpy()
        b = np.concatenate([[0], np.cumsum(cnt)])
        s1s, s2s, ok = [], [], True
        for k in range(self.K):
            i_blk, j_blk = pi_np[b[k]:b[k + 1]], pj_np[b[k]:b[k + 1]]
            s1 = i_blk[np.sort(np.unique(i_blk, return_index=True)[1])]
            s2 = j_blk[np.sort(np.unique(j_blk, return_index=True)[1])]
            mi, mj = np.meshgrid(s1, s2, indexing="ij")
            if mi.size != len(i_blk) or not (np.array_equal(mi.ravel(), i_blk)
                                             and np.array_equal(mj.ravel(), j_blk)):
                ok = False
                break
            s1s.append(s1)
            s2s.append(s2)
        if ok:
            M1 = max(1, max(len(v) for v in s1s))
            M2 = max(1, max(len(v) for v in s2s))
            S1 = np.zeros((self.K, M1), np.int32)
            S2 = np.zeros((self.K, M2), np.int32)
            for k in range(self.K):
                S1[k, :len(s1s[k])] = s1s[k]
                S2[k, :len(s2s[k])] = s2s[k]
            T = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
            self.sel = (T(S1), T(S2), T(np.array([len(v) for v in s1s], np.int32)),
                        T(np.array([len(v) for v in s2s], np.int32)))

    @staticmethod
    def _soft(x, sw, asy):
        b = (asy - 2.0 * sw) * sw * sw
        a = sw * sw - b / sw - asy * sw
        pos = x > 0
        xs = torch.where(pos, x, torch.ones_like(x))
        quad = xs <= sw
        e = torch.where(quad, xs * xs, a + b / xs + asy * xs)
        de = torch.where(quad, 2.0 * xs, -b / (xs * xs) + asy)
        return torch.where(pos, e, torch.zeros_like(x)), torch.where(pos, de, torch.zeros_like(x))

    def energy_forces(self, X, sc, forces=True):
        B, N = X.shape[0], X.shape[1]
        if not self.K:
            return torch.zeros(B, device=self.dev, dtype=self.dt), None
        tri = self.use_triton
        tiles = tri and self.sel is not None
        if tiles:
            from .kernels_triton import air_tiles
            S = air_tiles(X, self.sel, self.K, self.pdt).to(self.dt)
        elif tri:
            from .kernels_triton import air_forces, air_sums
            S = air_sums(X, self.pi, self.pj, self.bounds, self.K, self.pdt).to(self.dt)
        else:
            d = (X[:, self.pi] - X[:, self.pj]).to(self.pdt)               # (B, P, 3)
            r2 = (d * d).sum(-1)
            inv2 = 1.0 / r2
            inv6 = inv2 * inv2 * inv2
            cs = torch.nn.functional.pad(torch.cumsum(inv6.to(torch.float64), dim=1), (1, 0))
            S = (cs[:, self.bounds[1:]] - cs[:, self.bounds[:-1]]).to(self.dt)   # (B, K)
        R = S.pow(-1.0 / 6.0)
        eu, du = self._soft(R - self.up, sc.air_rsw, sc.air_asym)
        el, dl = self._soft(self.lo - R, sc.air_mrsw, sc.air_masym)
        scale = min(sc.air_scale, sc.air_ceiling)
        E = scale * ((eu + el) * self.active).sum(-1)
        if not forces:
            return E, None
        dEdR = scale * self.active * (du - dl)
        coef = (dEdR * 0.5 * S.pow(-7.0 / 6.0)).to(self.pdt)          # (B, K)
        if tiles:
            F = air_tiles(X, self.sel, self.K, self.pdt, coef=coef)
            return E, F.reshape(B, N, 3).to(self.dt)
        if tri:
            F = air_forces(X, self.pi, self.pj, self.bounds, coef, self.K, self.pdt)
            return E, F.reshape(B, N, 3).to(self.dt)
        dEdr2 = coef[:, self.pk] * inv6 * inv2                           # (B, P)
        f = (-2.0 * dEdr2)[..., None] * d                                # force on i
        F = torch.zeros(B * N, 3, device=self.dev, dtype=self.pdt)
        off = (torch.arange(B, device=self.dev) * N)[:, None]
        F.index_add_(0, (off + self.pi).reshape(-1), f.reshape(-1, 3))
        F.index_add_(0, (off + self.pj).reshape(-1), -f.reshape(-1, 3))
        return E, F.reshape(B, N, 3).to(self.dt)


class BatchPotential:
    def __init__(self, fft, air, cdih_sets, active, device="cuda", dtype=torch.float64,
                 pair_dtype=None, cutnb=9.5):
        """fft: energy.ForceFieldTorch (any device; tables are copied);
        air: energy.AIR; cdih_sets: per-model (quads, k, phi0_deg, err_deg);
        active: (B, K) bool AIR working-set mask per model."""
        self.dev = torch.device(device)
        self.dt = dtype
        self.pdt = pair_dtype or dtype
        d, t, pt = self.dev, dtype, self.pdt
        self.fft = fft
        self.N = N = fft.N
        self.B = len(cdih_sets)
        self.cutnb2 = cutnb * cutnb
        self.ron2, self.roff2 = fft.ron2, fft.roff2
        self.den = (fft.roff2 - fft.ron2) ** 3
        self.e14 = fft.nb.e14fac
        self.eps = fft.nb.eps
        self.ti = fft.ti.to(d)
        self.T = fft.T
        self.A = fft.A.to(d, pt).reshape(-1)
        self.Bt = fft.B.to(d, pt).reshape(-1)
        self.A14 = fft.A14.to(d, pt).reshape(-1)
        self.B14 = fft.B14.to(d, pt).reshape(-1)
        self.rm2 = fft.rmin2.to(d, pt).reshape(-1)
        self.rm2_14 = fft.rmin2_14.to(d, pt).reshape(-1)
        self.qc = (fft.q.to(d, pt) * (CNS_ELEC_CONST / self.eps) ** 0.5)
        # packed table rows (A, B, rmin2, A14, B14, rmin2_14) for the Triton kernel
        self.tab6 = torch.stack([self.A, self.Bt, self.rm2, self.A14, self.B14, self.rm2_14],
                                -1).reshape(-1).contiguous()
        self.ti32 = self.ti.to(torch.int32).contiguous()
        self._prm = {}
        # symmetric pair lists for the Triton kernel (see build_pairs)
        self.sym_lists = True
        # electrostatics model (energy.NBSettings.elec_mode): "rdie_switch"
        # (flexref) or "cdie_shift" (emref); both the PyTorch path and the
        # Triton kernel (its CDIE switch) implement both.
        self.elec_mode = getattr(fft.nb, "elec_mode", "rdie_switch")
        if self.elec_mode not in ("rdie_switch", "cdie_shift"):
            raise ValueError(f"unknown elec_mode {self.elec_mode!r}")
        # fused Triton pair kernel on CUDA (H3GPU_NO_TRITON=1 -> PyTorch path;
        # H3GPU_TRITON=1 forces it, e.g. on a CPU under TRITON_INTERPRET=1)
        self._use_triton = (
            os.environ.get("H3GPU_TRITON") == "1" or (
                self.dev.type == "cuda" and os.environ.get("H3GPU_NO_TRITON") != "1"))
        # compact pair lists (build_pairs_compact: int32 indices, built and
        # filtered chunk by chunk -> a fraction of the peak memory). Off by
        # default (flexref keeps its validated build_pairs); emref turns it on.
        self.compact_pairs = False
        segs = sorted(set(fft.seg))
        self.segi = torch.as_tensor([segs.index(s) for s in fft.seg], device=d)
        ex = np.array(sorted(a * N + b for a, b in fft.excl), dtype=np.int64)
        self.excl = torch.as_tensor(ex if len(ex) else np.array([-1], np.int64), device=d)
        p14 = fft.ff.pairs14
        k14 = np.sort(p14[:, 0].astype(np.int64) * N + p14[:, 1].astype(np.int64))
        self.k14 = torch.as_tensor(k14 if len(k14) else np.array([-1], np.int64), device=d)
        # bonded topology on this device
        self.bonds = fft.bonds.to(d)
        self.bk, self.bb = fft.bk.to(d, t), fft.bb.to(d, t)
        self.angles = fft.angles.to(d)
        self.ak, self.at = fft.ak.to(d, t), fft.at.to(d, t)
        self.diheds, self.dk, self.dn, self.dd = (fft.diheds.to(d), fft.dk.to(d, t),
                                                  fft.dn.to(d), fft.dd.to(d, t))
        self.imprs, self.ik, self.inn, self.idd = (fft.imprs.to(d), fft.ik.to(d, t),
                                                   fft.inn.to(d), fft.idd.to(d, t))
        self.air = air
        self.air_dev = _air_to(air, d, t)
        self.bair = BatchAIR(air, active, d, t, pt)
        self.bair.use_triton = self._use_triton
        self._sub = None
        self.cdih = BatchCDIH(cdih_sets, d, t)
        self.active = torch.as_tensor(np.asarray(active), device=d)

    @property
    def use_triton(self):
        return self._use_triton

    @use_triton.setter
    def use_triton(self, on):
        """Fused Triton kernels (nonbonded + AIR) on/off."""
        self._use_triton = bool(on)
        self.bair.use_triton = bool(on)

    # ------------------------------------------------------------ pair lists
    def _search_points(self, X, mode):
        """Choose search precision independently of the force kernels."""
        mm = "use_mm_for_euclid_dist_if_necessary"
        if mode != "tad":
            return X.detach().to(self.pdt), mm
        # A large common translation can round away a close pair in FP32.
        # Center each model and use FP64 for the candidate search only.
        # For extreme spreads, avoid cancellation in |x|²+|y|²-2x.y
        # altogether by subtracting the original coordinates directly.
        points = X.detach().double()
        local = points - points[:, :1]
        if float(local.abs().amax()) > 1.e6:
            return points, "donot_use_mm_for_euclid_dist"
        return local, mm

    def build_pairs(self, X, mode, group=None, free=None, max_elems=1.5e8):
        """Pair list for all B models: dict(b, i, j, is14, intra) tensors.

        mode "tad": group (B, N) long, pairs with group[i] != group[j];
        mode "em" : free (B, N) bool, pairs with free[i] | free[j]."""
        if self.compact_pairs:
            return self.build_pairs_compact(X, mode, group=group, free=free,
                                            max_elems=max_elems)
        B, N, dev = X.shape[0], self.N, self.dev
        if mode == "tad":
            # source atoms: every atom NOT in its model's largest group (all
            # cross-group pairs have at least one such atom)
            cnt = torch.zeros(B, group.max().item() + 1, device=dev, dtype=torch.long)
            cnt.scatter_add_(1, group, torch.ones_like(group))
            big = cnt.argmax(1)
            src = group != big[:, None]
        elif mode == "em":
            src = free.to(dev).bool()
        else:
            raise ValueError(mode)
        ns = src.sum(1)
        S = int(ns.max().item())
        # padded source index lists (B, S)
        order = torch.argsort((~src).to(torch.int8), dim=1, stable=True)[:, :S]
        smask = torch.arange(S, device=dev)[None, :] < ns[:, None]
        out = []
        bc = max(1, int(max_elems // max(1, S * N)))
        Xp, search = self._search_points(X, mode)
        for b0 in range(0, B, bc):
            b1 = min(B, b0 + bc)
            sidx = order[b0:b1]
            Xs = torch.gather(Xp[b0:b1], 1, sidx[..., None].expand(-1, -1, 3))
            D2 = torch.cdist(Xs, Xp[b0:b1], compute_mode=search).square_()
            ok = (D2 < self.cutnb2) & smask[b0:b1, :, None]
            jj = torch.arange(N, device=dev)
            ok &= sidx[..., None] != jj[None, None, :]
            # each unordered pair once: if j is also a source atom keep s < j
            insrc = src[b0:b1]
            ok &= ~(insrc[:, None, :] & (jj[None, None, :] < sidx[..., None]))
            if mode == "tad":
                g = group[b0:b1]
                gs = torch.gather(g, 1, sidx)
                ok &= gs[..., None] != g[:, None, :]
            bb, si, j = torch.nonzero(ok, as_tuple=True)
            i = sidx[bb, si]
            out.append((bb + b0, i, j))
            del D2, ok
        b = torch.cat([o[0] for o in out])
        i = torch.cat([o[1] for o in out])
        j = torch.cat([o[2] for o in out])
        lo, hi = torch.minimum(i, j), torch.maximum(i, j)
        key = lo * N + hi
        pos = torch.searchsorted(self.excl, key).clamp(max=len(self.excl) - 1)
        keep = self.excl[pos] != key
        b, i, j, key = b[keep], i[keep], j[keep], key[keep]
        pos = torch.searchsorted(self.k14, key).clamp(max=len(self.k14) - 1)
        is14 = self.k14[pos] == key
        intra = self.segi[i] == self.segi[j]
        sym = bool(self.sym_lists and self._use_triton)
        if sym:
            # symmetric list: every unordered pair as (i, j) AND (j, i), sorted
            # by (model, i); the Triton kernel then adds each pair's force to
            # its i atom only (in-block segmented sums, one atomic per run of
            # one atom) and half its energy -- no scattered j-side atomics,
            # which made the one-sided list ~30x slower (try 6)
            key = torch.cat([b * N + i, b * N + j])
            order = torch.argsort(key, stable=True)
            b, i, j = torch.cat([b, b])[order], torch.cat([i, j])[order], torch.cat([j, i])[order]
            is14 = torch.cat([is14, is14])[order]
            intra = torch.cat([intra, intra])[order]
        bounds = torch.searchsorted(b.contiguous(), torch.arange(B + 1, device=dev))
        # i = the source atom (pairs sorted by model, then i, so the i of
        # consecutive pairs repeats in runs -- the Triton kernel relies on
        # it); every term is symmetric in (i, j)
        return dict(b=b, i=i, j=j, is14=is14, intra=intra, X0=X.detach().clone(),
                    bounds=bounds, n=len(b), sym=sym)

    def build_pairs_compact(self, X, mode, group=None, free=None, max_elems=1.5e8):
        """build_pairs with the same pairs in the same order, at a fraction of
        the peak memory: exclusion/1-4 filtering and the symmetric doubling
        are done per chunk of models (chunks are model ranges, so the
        concatenation is still sorted by (model, i) and the stable per-chunk
        sort equals build_pairs' global one), and the Triton path gets int32
        b/i/j. bounds come from per-chunk counts."""
        B, N, dev = X.shape[0], self.N, self.dev
        if mode == "tad":
            cnt = torch.zeros(B, group.max().item() + 1, device=dev, dtype=torch.long)
            cnt.scatter_add_(1, group, torch.ones_like(group))
            big = cnt.argmax(1)
            src = group != big[:, None]
        elif mode == "em":
            src = free.to(dev).bool()
        else:
            raise ValueError(mode)
        ns = src.sum(1)
        S = int(ns.max().item())
        order = torch.argsort((~src).to(torch.int8), dim=1, stable=True)[:, :S]
        smask = torch.arange(S, device=dev)[None, :] < ns[:, None]
        sym = bool(self.sym_lists and self._use_triton)
        idt = torch.int32 if self._use_triton else torch.long
        outs, counts = [], []
        bc = max(1, int(max_elems // max(1, S * N)))
        Xp, search = self._search_points(X, mode)
        jj = torch.arange(N, device=dev)
        for b0 in range(0, B, bc):
            b1 = min(B, b0 + bc)
            sidx = order[b0:b1]
            Xs = torch.gather(Xp[b0:b1], 1, sidx[..., None].expand(-1, -1, 3))
            D2 = torch.cdist(Xs, Xp[b0:b1], compute_mode=search).square_()
            ok = (D2 < self.cutnb2) & smask[b0:b1, :, None]
            del D2
            ok &= sidx[..., None] != jj[None, None, :]
            insrc = src[b0:b1]
            ok &= ~(insrc[:, None, :] & (jj[None, None, :] < sidx[..., None]))
            if mode == "tad":
                g = group[b0:b1]
                gs = torch.gather(g, 1, sidx)
                ok &= gs[..., None] != g[:, None, :]
            bb, si, j = torch.nonzero(ok, as_tuple=True)
            del ok
            i = sidx[bb, si]
            b = bb + b0
            del bb, si
            lo, hi = torch.minimum(i, j), torch.maximum(i, j)
            key = lo * N + hi
            del lo, hi
            pos = torch.searchsorted(self.excl, key).clamp(max=len(self.excl) - 1)
            keep = self.excl[pos] != key
            b, i, j, key = b[keep], i[keep], j[keep], key[keep]
            pos = torch.searchsorted(self.k14, key).clamp(max=len(self.k14) - 1)
            is14 = self.k14[pos] == key
            del pos, key, keep
            intra = self.segi[i] == self.segi[j]
            if sym:
                k2 = torch.cat([b * N + i, b * N + j])
                o2 = torch.argsort(k2, stable=True)
                del k2
                b, i, j = torch.cat([b, b])[o2], torch.cat([i, j])[o2], torch.cat([j, i])[o2]
                is14 = torch.cat([is14, is14])[o2]
                intra = torch.cat([intra, intra])[o2]
                del o2
            counts.append(torch.bincount(b - b0, minlength=b1 - b0))
            outs.append((b.to(idt), i.to(idt), j.to(idt), is14, intra))
            del b, i, j, is14, intra
        b = torch.cat([o[0] for o in outs])
        i = torch.cat([o[1] for o in outs])
        j = torch.cat([o[2] for o in outs])
        is14 = torch.cat([o[3] for o in outs])
        intra = torch.cat([o[4] for o in outs])
        del outs
        bounds = torch.nn.functional.pad(torch.cumsum(torch.cat(counts), 0), (1, 0))
        return dict(b=b, i=i, j=j, is14=is14, intra=intra, X0=X.detach().clone(),
                    bounds=bounds, n=len(b), sym=sym)

    def to_static(self, pairs, static=None, headroom=1.3):
        """Copy a pair list into fixed-capacity buffers (for CUDA graphs).
        Padding pairs are (b=0, i=0, j=1) with valid=0 -> zero energy/force
        (atoms 0 and 1 are distinct, so r^2 > 0 and nothing is inf/NaN).
        Returns (static, reallocated)."""
        P = len(pairs["b"])
        realloc = static is None or static["cap"] < P
        if realloc:
            cap = int(P * headroom) + 1024
            dev = self.dev
            static = dict(cap=cap,
                          b=torch.zeros(cap, dtype=torch.long, device=dev),
                          i=torch.zeros(cap, dtype=torch.long, device=dev),
                          j=torch.ones(cap, dtype=torch.long, device=dev),
                          is14=torch.zeros(cap, dtype=torch.bool, device=dev),
                          intra=torch.ones(cap, dtype=torch.bool, device=dev),
                          valid=torch.zeros(cap, dtype=self.pdt, device=dev))
        for k in ("b", "i", "is14", "intra"):
            static[k][:P].copy_(pairs[k])
        static["j"][:P].copy_(pairs["j"])
        static["valid"][:P] = 1.0
        if P < static["cap"]:
            static["b"][P:] = 0
            static["i"][P:] = 0
            static["j"][P:] = 1
            static["is14"][P:] = False
            static["intra"][P:] = True
            static["valid"][P:] = 0.0
        static["X0"] = pairs["X0"]
        static["sym"] = pairs.get("sym", False)
        static["n"] = P
        static["bounds"] = pairs["bounds"]
        return static, realloc

    def needs_rebuild(self, X, pairs, tol=0.5):
        """CNS's criterion: some atom moved more than tol since the build."""
        return bool(((X.detach() - pairs["X0"]).square().sum(-1) > tol * tol).any())

    # --------------------------------------------------------------- energies
    def nonbonded(self, X, pairs, kinter, forces=True, energy=True, chunk=2e7):
        """(vdw + elec) per model (B,) (or None if energy=False) and forces
        (B, N, 3) (or None). Pairs are sorted by model; per-model energies are
        fp64 segment sums of the pair energies (no atomic contention), forces
        are accumulated in the pair dtype."""
        B, N = X.shape[0], self.N
        P = len(pairs["b"])
        n = pairs.get("n", P)
        if self.use_triton:
            from .kernels_triton import pair_nonbonded
            prm = self.nb_prm(kinter)
            e_all, F = pair_nonbonded(
                X, pairs["b"], pairs["i"], pairs["j"], pairs["is14"], pairs["intra"],
                pairs.get("valid"), self.ti32, self.qc, self.tab6, self.T, prm, B, N,
                self.pdt, energy=energy, forces=forces, jside=not pairs.get("sym", False),
                cdie=(self.elec_mode == "cdie_shift"))
            return self._segment_energy(e_all, pairs, B, n) if energy else None, (
                F.reshape(B, N, 3).to(self.dt) if forces else None)
        T = self.T
        Xf = X.reshape(-1, 3)
        F = torch.zeros(B * N, 3, device=self.dev, dtype=self.pdt) if forces else None
        e_all = torch.zeros(P, device=self.dev, dtype=torch.float64) if energy else None
        ch = int(chunk)
        for p0 in range(0, P, ch):
            sl = slice(p0, min(P, p0 + ch))
            b, i, j = pairs["b"][sl].long(), pairs["i"][sl].long(), pairs["j"][sl].long()
            is14, intra = pairs["is14"][sl], pairs["intra"][sl]
            valid = pairs["valid"][sl] if "valid" in pairs else None
            ii, jg = b * N + i, b * N + j
            dvec = (Xf[ii] - Xf[jg]).to(self.pdt)
            r2 = (dvec * dvec).sum(-1)
            tix = self.ti[i] * T + self.ti[j]
            A = torch.where(is14, self.A14[tix], self.A[tix])
            Bc = torch.where(is14, self.B14[tix], self.Bt[tix])
            rm2 = torch.where(is14, self.rm2_14[tix], self.rm2[tix])
            qq = self.qc[i] * self.qc[j]
            qq = torch.where(is14, qq * self.e14, qq)
            w = torch.where(intra, torch.ones_like(r2), torch.full_like(r2, float(kinter)))
            if valid is not None:
                w = w * valid
            if pairs.get("sym", False):        # each pair listed twice
                w = 0.5 * w
            inr = r2 < self.roff2
            s = torch.maximum(r2, rm2)
            inv = 1.0 / s
            inv3 = inv * inv * inv
            lj = (A * inv3 - Bc) * inv3
            x = self.roff2 - s
            mid = s > self.ron2
            sw = torch.where(mid, x * x * (self.roff2 + 2.0 * s - 3.0 * self.ron2) / self.den,
                             torch.ones_like(s))
            sw = torch.where(inr, sw, torch.zeros_like(s))
            if self.elec_mode == "cdie_shift":
                # vdw: switched + rmin-capped (s); elec: constant dielectric,
                # shifted truncation on the TRUE r^2 (no cap), not switched.
                inr_e = (r2 < self.roff2).to(r2.dtype)
                invr = r2.clamp(min=1e-12).rsqrt()
                sh = torch.clamp(1.0 - r2 / self.roff2, min=0.0) ** 2
                e_vdw = w * lj * sw
                e_el = w * qq * invr * sh * inr_e
                if energy:
                    e_all[sl] = (e_vdw + e_el).to(torch.float64)
                if forces:
                    dlj = (-6.0 * A * inv3 + 3.0 * Bc) * inv3 * inv
                    dsw = torch.where(mid & inr, -6.0 * x * (s - self.ron2) / self.den,
                                      torch.zeros_like(s))
                    dEds_vdw = w * (dlj * sw + lj * dsw)
                    # d/d(r^2) of qq r^-1 (1 - r^2/roff^2)^2
                    invu = 1.0 / r2.clamp(min=1e-12)
                    dEdu_el = w * qq * inr_e * (
                        -0.5 * invr * invu * sh
                        + invr * 2.0 * (1.0 - r2 / self.roff2) * (-1.0 / self.roff2))
                    dEds = dEds_vdw + dEdu_el
                    f = (-2.0 * dEds)[:, None] * dvec
                    F.index_add_(0, ii, f)
                    F.index_add_(0, jg, -f)
            else:
                el = qq * inv
                e = w * (lj + el)
                if energy:
                    e_all[sl] = (e * sw).to(torch.float64)
                if forces:
                    dlj = (-6.0 * A * inv3 + 3.0 * Bc) * inv3 * inv
                    del_ = -el * inv
                    dsw = torch.where(mid & inr, -6.0 * x * (s - self.ron2) / self.den,
                                      torch.zeros_like(s))
                    dEds = (w * (dlj + del_) * sw + e * dsw)
                    f = (-2.0 * dEds)[:, None] * dvec
                    F.index_add_(0, ii, f)
                    F.index_add_(0, jg, -f)
        E = self._segment_energy(e_all, pairs, B, n) if energy else None
        return E, (F.reshape(B, N, 3).to(self.dt) if forces else None)

    def nb_prm(self, kinter):
        """The Triton kernel's scalar block for this kinter (cached). Creating
        it is a host->device copy: batch_md calls this before any capture."""
        key = float(kinter)
        prm = self._prm.get(key)
        if prm is None:
            from .kernels_triton import nb_params
            prm = self._prm[key] = nb_params(self.ron2, self.roff2, self.den, self.e14, key,
                                             self.pdt, self.dev)
        return prm

    def _segment_energy(self, e_all, pairs, B, n):
        """Per-model sums of the pair energies (pairs sorted by model)."""
        cs = torch.nn.functional.pad(torch.cumsum(e_all[:n], 0), (1, 0))
        bnd = pairs.get("bounds")
        if bnd is None:
            bnd = torch.searchsorted(pairs["b"][:n].contiguous(),
                                     torch.arange(B + 1, device=self.dev))
        return (cs[bnd[1:]] - cs[bnd[:-1]]).to(self.dt)

    def set_tad_subset(self, group):
        """Restrict the TAD bonded terms to those whose atoms are not all in
        one rigid group in at least one model of the batch (the others are
        constant and exert no generalized force). Bonds and angles spanning a
        joint are constant too (their generalized force is zero up to
        round-off) but are kept: a bond CUT to open a closed loop (a disulfide,
        see tad_topology.build_tree) changes length, and its bond/angle terms
        hold the loop together, as in CNS (all terms are evaluated in CNS)."""
        sub = {}
        for name, q in (("bond", self.bonds), ("angle", self.angles),
                        ("dihe", self.diheds), ("impr", self.imprs)):
            if not len(q):
                sub[name] = torch.zeros(0, dtype=torch.long, device=self.dev)
                continue
            g = group[:, q]                                           # (B, T, 4)
            nonconst = (g != g[..., :1]).any(-1).any(0)
            sub[name] = torch.nonzero(nonconst).ravel()
        self._sub = sub

    def bonded(self, X, terms=("bond", "angle", "dihe", "impr"), subset=False):
        e = torch.zeros(X.shape[0], device=self.dev, dtype=self.dt)
        sub = self._sub if subset else None
        if "bond" in terms:
            ix = sub["bond"] if sub is not None else slice(None)
            b = self.bonds[ix]
            r = (X[:, b[:, 0]] - X[:, b[:, 1]]).norm(dim=-1)
            e = e + (self.bk[ix] * (r - self.bb[ix]) ** 2).sum(-1)
        if "angle" in terms:
            ix = sub["angle"] if sub is not None else slice(None)
            a = self.angles[ix]
            u = X[:, a[:, 0]] - X[:, a[:, 1]]
            v = X[:, a[:, 2]] - X[:, a[:, 1]]
            cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
            th = torch.acos(torch.clamp(cos, -1.0, 1.0))
            e = e + (self.ak[ix] * (th - self.at[ix]) ** 2).sum(-1)
        if "dihe" in terms:
            if sub is None:
                e = e + _torsion(X, self.diheds, self.dk, self.dn, self.dd)
            else:
                k = sub["dihe"]
                e = e + _torsion(X, self.diheds[k], self.dk[k], self.dn[k], self.dd[k])
        if "impr" in terms:
            if sub is None:
                e = e + _torsion(X, self.imprs, self.ik, self.inn, self.idd)
            else:
                k = sub["impr"]
                e = e + _torsion(X, self.imprs[k], self.ik[k], self.inn[k], self.idd[k])
        return e

    def bonded_forces(self, X, terms=("bond", "angle", "dihe", "impr"), subset=False):
        """Bonded energies (B,) and analytic forces (B, N, 3)."""
        B = X.shape[0]
        E = torch.zeros(B, device=self.dev, dtype=self.dt)
        F = torch.zeros_like(X)
        sub = self._sub if subset else None
        q, bk, bb = self.bonds, self.bk, self.bb
        if sub is not None and "bond" in terms:
            ix = sub["bond"]
            q, bk, bb = q[ix], bk[ix], bb[ix]
        if "bond" in terms and len(q):
            d = X[:, q[:, 0]] - X[:, q[:, 1]]
            r = d.norm(dim=-1)
            dr = r - bb
            E = E + (bk * dr * dr).sum(-1)
            f = -(2.0 * bk * dr / r)[..., None] * d
            _scatter(F, q, (f, -f))
        q, ak, at = self.angles, self.ak, self.at
        if sub is not None and "angle" in terms:
            ix = sub["angle"]
            q, ak, at = q[ix], ak[ix], at[ix]
        if "angle" in terms and len(q):
            u = X[:, q[:, 0]] - X[:, q[:, 1]]
            v = X[:, q[:, 2]] - X[:, q[:, 1]]
            lu, lv = u.norm(dim=-1), v.norm(dim=-1)
            c = torch.clamp(_dot(u, v) / (lu * lv), -1.0, 1.0)
            th = torch.acos(c)
            dth = th - at
            E = E + (ak * dth * dth).sum(-1)
            sn = torch.sqrt(torch.clamp(1.0 - c * c, min=1e-24))
            dEdth = 2.0 * ak * dth
            g1 = -((v / (lu * lv)[..., None]) - (c / (lu * lu))[..., None] * u) / sn[..., None]
            g3 = -((u / (lu * lv)[..., None]) - (c / (lv * lv))[..., None] * v) / sn[..., None]
            f1, f3 = -dEdth[..., None] * g1, -dEdth[..., None] * g3
            _scatter(F, q, (f1, -(f1 + f3), f3))
        for name in ("dihe", "impr"):
            if name not in terms:
                continue
            q, k, n, d0 = ((self.diheds, self.dk, self.dn, self.dd) if name == "dihe"
                           else (self.imprs, self.ik, self.inn, self.idd))
            if sub is not None:
                ix = sub[name]
                q, k, n, d0 = q[ix], k[ix], n[ix], d0[ix]
            if not len(q):
                continue
            phi, gs = dihedral_and_grad(X[:, q[:, 0]], X[:, q[:, 1]], X[:, q[:, 2]],
                                        X[:, q[:, 3]])
            nf = n.to(X.dtype)
            per = n > 0
            arg = nf * phi + d0
            dw = wrap(phi - d0)
            E = E + torch.where(per, k * (1.0 + torch.cos(arg)), k * dw * dw).sum(-1)
            dE = torch.where(per, -k * nf * torch.sin(arg), 2.0 * k * dw)
            _scatter(F, q, tuple(-dE[..., None] * g for g in gs))
        return E, F

    def cooling_energy(self, X, sc):
        """Full potential at the CNS cycle endpoint, without force buffers.

        A full neighbor list for the whole batch would coexist with the
        static TAD list. Bound the dense distance calculation to at most
        eight models and about 32M elements (at least one model).
        """
        chunk = max(1, min(8, 32_000_000 // (self.N * self.N)))
        nonbonded = []
        for points in X.split(chunk):
            free = torch.ones_like(points[..., 0], dtype=torch.bool)
            pairs = self.build_pairs_compact(points, "em", free=free)
            nonbonded.append(self.nonbonded(points, pairs, sc.kinter, forces=False)[0])
            del pairs
        # The remaining terms include model-specific restraint assignments.
        air, _ = self.bair.energy_forces(X, sc, forces=False)
        return self.bonded(X) + self.cdih.energy(X, sc.cdih_scale) + torch.cat(nonbonded) + air

    def energy_forces(self, X, pairs, sc, bonded_terms=("bond", "angle", "dihe", "impr"),
                      e_const=None, energy=True, bonded_subset=False):
        """Energy (B,) (None if energy=False) and forces (B, N, 3): nonbonded
        and AIR analytic, bonded + CDIH by autograd. sc: em.EMScales."""
        Enb, Fnb = self.nonbonded(X, pairs, sc.kinter, energy=energy)
        Eair, Fair = self.bair.energy_forces(X, sc)
        Ebd, Fbd = self.bonded_forces(X, bonded_terms, subset=bonded_subset)
        Ecd, Fcd = self.cdih.energy_forces(X, sc.cdih_scale)
        F = Fnb + Fbd + Fcd
        if Fair is not None:
            F = F + Fair
        if not energy:
            return None, F
        E = Ebd + Ecd + Enb + Eair
        if e_const is not None:
            E = E + e_const
        return E, F


def _torsion(X, q, k, n, d):
    phi = dihedral_angle(X[:, q[:, 0]], X[:, q[:, 1]], X[:, q[:, 2]], X[:, q[:, 3]])
    nf = n.to(X.dtype)
    per = k * (1.0 + torch.cos(nf * phi + d))
    harm = k * wrap(phi - d) ** 2
    return torch.where(n > 0, per, harm).sum(-1)


def _air_to(air, dev, dt):
    """A copy of energy.AIR on another device/dtype (same restraints)."""
    import copy
    a = copy.copy(air)
    a.dev, a.dt = dev, dt
    for k in ("pk", "pi", "pj"):
        setattr(a, k, getattr(air, k).to(dev))
    a.up, a.lo = air.up.to(dev, dt), air.lo.to(dev, dt)
    return a
