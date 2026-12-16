"""Batched flexref potential: energies AND forces for B models of one system,
each with its own coordinates, AIR partition, ssdihed restraint set and
(for TAD) its own rigid-group map. GPU-oriented.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Energy terms and
restraint potentials (AI-POLICY.md). Every formula is energy.py's (checked
against the CNS binary, TAD_NOTES item 2); this file only (a) builds pair lists
on the GPU for many models at once and (b) evaluates the nonbonded forces
analytically (dE/dr2 written out) instead of by autograd, to keep memory flat.
Checked against em.MDPotential model by model (scripts/cnstad/t_batch_pot.py).

Pair lists (``build_pairs``), cutoff ``cutnb`` (9.5 A, CNS's list cutoff with
1 A buffer over ctofnb 8.5; energies use ctofnb exactly, so a list is valid
until some atom moved > (cutnb-ctofnb)/2 = 0.5 A, CNS's TOLErance):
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
import numpy as np
import torch

from .energy import CNS_ELEC_CONST, dihedral_angle, wrap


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
        self.cdih = BatchCDIH(cdih_sets, d, t)
        self.active = torch.as_tensor(np.asarray(active), device=d)

    # ------------------------------------------------------------ pair lists
    def build_pairs(self, X, mode, group=None, free=None, max_elems=1.5e8):
        """Pair list for all B models: dict(b, i, j, is14, intra) tensors.

        mode "tad": group (B, N) long, pairs with group[i] != group[j];
        mode "em" : free (B, N) bool, pairs with free[i] | free[j]."""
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
        Xp = X.detach().to(self.pdt)
        for b0 in range(0, B, bc):
            b1 = min(B, b0 + bc)
            sidx = order[b0:b1]
            Xs = torch.gather(Xp[b0:b1], 1, sidx[..., None].expand(-1, -1, 3))
            D2 = torch.cdist(Xs, Xp[b0:b1]).square_()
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
        b, lo, hi, key = b[keep], lo[keep], hi[keep], key[keep]
        pos = torch.searchsorted(self.k14, key).clamp(max=len(self.k14) - 1)
        is14 = self.k14[pos] == key
        intra = self.segi[lo] == self.segi[hi]
        return dict(b=b, i=lo, j=hi, is14=is14, intra=intra, X0=X.detach().clone())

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
        static["n"] = P
        return static, realloc

    def needs_rebuild(self, X, pairs, tol=0.5):
        """CNS's criterion: some atom moved more than tol since the build."""
        return bool(((X.detach() - pairs["X0"]).square().sum(-1) > tol * tol).any())

    # --------------------------------------------------------------- energies
    def nonbonded(self, X, pairs, kinter, forces=True, chunk=2e7):
        """(vdw + elec) per model (B,) and forces (B, N, 3) (or None)."""
        B, N = X.shape[0], self.N
        E = torch.zeros(B, device=self.dev, dtype=self.dt)
        F = torch.zeros(B * N, 3, device=self.dev, dtype=self.dt) if forces else None
        P = len(pairs["b"])
        T = self.T
        Xf = X.reshape(-1, 3)
        ch = int(chunk)
        for p0 in range(0, P, ch):
            sl = slice(p0, min(P, p0 + ch))
            b, i, j = pairs["b"][sl], pairs["i"][sl], pairs["j"][sl]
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
            inr = r2 < self.roff2
            s = torch.maximum(r2, rm2)
            inv = 1.0 / s
            inv3 = inv * inv * inv
            lj = (A * inv3 - Bc) * inv3
            el = qq * inv
            x = self.roff2 - s
            mid = s > self.ron2
            sw = torch.where(mid, x * x * (self.roff2 + 2.0 * s - 3.0 * self.ron2) / self.den,
                             torch.ones_like(s))
            sw = torch.where(inr, sw, torch.zeros_like(s))
            e = w * (lj + el)
            E.index_add_(0, b, (e * sw).to(self.dt))
            if forces:
                dlj = (-6.0 * A * inv3 + 3.0 * Bc) * inv3 * inv
                del_ = -el * inv
                dsw = torch.where(mid & inr, -6.0 * x * (s - self.ron2) / self.den,
                                  torch.zeros_like(s))
                dEds = (w * (dlj + del_) * sw + e * dsw)
                f = (-2.0 * dEds)[:, None] * dvec
                f = f.to(self.dt)
                F.index_add_(0, ii, f)
                F.index_add_(0, jg, -f)
        return E, (F.reshape(B, N, 3) if forces else None)

    def bonded(self, X, terms=("bond", "angle", "dihe", "impr")):
        e = torch.zeros(X.shape[0], device=self.dev, dtype=self.dt)
        if "bond" in terms:
            b = self.bonds
            r = (X[:, b[:, 0]] - X[:, b[:, 1]]).norm(dim=-1)
            e = e + (self.bk * (r - self.bb) ** 2).sum(-1)
        if "angle" in terms:
            a = self.angles
            u = X[:, a[:, 0]] - X[:, a[:, 1]]
            v = X[:, a[:, 2]] - X[:, a[:, 1]]
            cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
            th = torch.acos(torch.clamp(cos, -1.0, 1.0))
            e = e + (self.ak * (th - self.at) ** 2).sum(-1)
        if "dihe" in terms:
            e = e + _torsion(X, self.diheds, self.dk, self.dn, self.dd)
        if "impr" in terms:
            e = e + _torsion(X, self.imprs, self.ik, self.inn, self.idd)
        return e

    def energy_forces(self, X, pairs, sc, bonded_terms=("bond", "angle", "dihe", "impr"),
                      e_const=None):
        """Total energy (B,) and forces (B, N, 3) = nonbonded (analytic) +
        bonded + AIR + CDIH (autograd). sc: em.EMScales (same for all B)."""
        Enb, Fnb = self.nonbonded(X, pairs, sc.kinter)
        Xr = X.detach().clone().requires_grad_(True)
        e = self.bonded(Xr, bonded_terms)
        if self.air.K:
            e = e + self.air_dev.energy(Xr, self.active, sc.air_scale, rsw=sc.air_rsw,
                                        asym=sc.air_asym, mrsw=sc.air_mrsw,
                                        masym=sc.air_masym, ceiling=sc.air_ceiling)
        e = e + self.cdih.energy(Xr, sc.cdih_scale)
        (g,) = torch.autograd.grad(e.sum(), Xr)
        E = e.detach() + Enb
        if e_const is not None:
            E = E + e_const
        return E, Fnb - g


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
