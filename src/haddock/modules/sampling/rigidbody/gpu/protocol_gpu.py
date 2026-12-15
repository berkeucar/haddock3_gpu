"""Batched GPU rigid-body docking: HADDOCK3 ``rigidbody.cns`` (it0) for many models at once.

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

What this reproduces, and from where (each item is documented and checked in
the reference modules named):

* random start (separate.cns + random_rotations.cns, CNS Lehmer RNG seeded with
  ``iniseed + model``) and the AIR cross-validation partition: ``protocol_ref``;
* the protocol: 5 x (AIR-only rotational minimisation of each molecule, scale
  doubling 1..16), 3 rigid minimisations with vdw+elec+AIR (scale 32), bestener,
  rotation180 + 2 minimisations, bestener: ``rigidbody.cns`` / ``protocol_ref.run``;
* the minimiser: ZXCGR, ``zxcgr_ref`` -> ``zxcgr_batch`` (identical arithmetic);
* the energy terms: same formulas as ``energy_ref``/``energy_gpu`` (Gate 1):
  intermolecular OPLSX vdw + rdie elec with CNS switching (6.5-8.5 A) and
  INHIbit, AIR soft-square sum-averaged restraints with CV partition;
* bestener's choice uses w_vdw*vdw + w_elec*elec + w_air*air only: the bsa
  and desolv terms of its etot are zero as CNS executes the script (see
  ``choose_best``).

How it differs from CNS in arithmetic, not in the function minimised:
energies and gradients are evaluated in float32 on the GPU (accumulated in
float64), the minimiser runs in float64 on the host. The rigid-body
minimisation is chaotic in the last bits (the same seed gives a different pose
with a different, equally valid, CNS parameter file), so models are not
expected to match CNS pose by pose; the campaign judges the ensemble (Gate 3).

Rigid-body bookkeeping: each molecule k has body coordinates y_k (its
separate.cns-oriented coordinates minus their centroid) and a pose (R_k, p_k):
x = y_k R_k^T + p_k. Energies depend only on A-B distances, so they are
evaluated with the ligand in the receptor's body frame,
z = y_B M^T + t, M = R_A^T R_B, t = R_A^T (p_B - p_A), and only dE/dz is needed:
the force and torque on A are minus those on B (all terms are sums of
functions of interatomic A-B distances).
"""
import math
import time

import numpy as np
import torch

from . import protocol_ref as pr
from .energy_ref import CNS_ELEC_CONST, inhibit_r2
from .zxcgr_batch import BatchZXCGR

D2R = math.pi / 180.0
TILE = 32
FAR = 1.0e4


# ----------------------------------------------------------------------------
# small rotation helpers (numpy, float64, batched)
# ----------------------------------------------------------------------------
def euler_b(phi_deg):
    """(S,3) degrees -> (S,3,3) Rz(p2) Ry(p1) Rx(p0)."""
    p = phi_deg * D2R
    c, s = np.cos(p), np.sin(p)
    cx, cy, cz = c[:, 0], c[:, 1], c[:, 2]
    sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
    R = np.empty((len(p), 3, 3))
    R[:, 0, 0] = cz * cy
    R[:, 0, 1] = cz * sy * sx - sz * cx
    R[:, 0, 2] = cz * sy * cx + sz * sx
    R[:, 1, 0] = sz * cy
    R[:, 1, 1] = sz * sy * sx + cz * cx
    R[:, 1, 2] = sz * sy * cx - cz * sx
    R[:, 2, 0] = -sy
    R[:, 2, 1] = cy * sx
    R[:, 2, 2] = cy * cx
    return R


def euler_grad_axes(phi_deg):
    """Axes a_x = Rz Ry e_x, a_y = Rz e_y, a_z = e_z with dE/dphi_i = D2R tau.a_i."""
    p = phi_deg * D2R
    cy, sy = np.cos(p[:, 1]), np.sin(p[:, 1])
    cz, sz = np.cos(p[:, 2]), np.sin(p[:, 2])
    ax = np.stack([cz * cy, sz * cy, -sy], 1)
    ay = np.stack([-sz, cz, np.zeros_like(cz)], 1)
    az = np.zeros_like(ax)
    az[:, 2] = 1.0
    return ax, ay, az


def spatial_order(y, tile=TILE):
    """Permutation grouping nearby atoms into consecutive tiles (median splits)."""
    out = []

    def rec(idx):
        if len(idx) <= tile:
            out.append(idx)
            return
        pts = y[idx]
        ax = int(np.argmax(pts.max(0) - pts.min(0)))
        o = idx[np.argsort(pts[:, ax], kind="stable")]
        # split at a multiple of the tile size so that tiles stay full
        h = int(math.ceil(len(o) / tile / 2.0)) * tile
        rec(o[:h])
        rec(o[h:])

    rec(np.arange(len(y)))
    return out


def tiled(y, groups, tile=TILE):
    """Padded (T*tile,) index map (-1 = pad), tile centres and radii."""
    T = len(groups)
    idx = -np.ones(T * tile, dtype=np.int64)
    cen = np.zeros((T, 3))
    rad = np.zeros(T)
    for t, g in enumerate(groups):
        idx[t * tile:t * tile + len(g)] = g
        cen[t] = y[g].mean(0)
        rad[t] = np.sqrt(((y[g] - cen[t]) ** 2).sum(1)).max()
    return idx, cen, rad


# ----------------------------------------------------------------------------
# static system on the device
# ----------------------------------------------------------------------------
class DockSystem:
    """Two rigid molecules (segid A = receptor, segid B = ligand) + restraints."""

    def __init__(self, xin, ia, ib, ti, q, A, B, restraints, rad, asp, params,
                 device="cuda", dtype=torch.float32, ron=6.5, roff=8.5, eps=10.0,
                 inhibit=0.25, accu=0.075):
        self.dev = torch.device(device)
        self.dt = dtype
        f = dict(device=self.dev, dtype=dtype)
        ia, ib = np.asarray(ia), np.asarray(ib)
        N = len(xin)
        if not (np.array_equal(ia, np.arange(len(ia)))
                and np.array_equal(ib, np.arange(len(ia), N))):
            raise NotImplementedError("expects segid A atoms first, then segid B")
        self.ia, self.ib, self.Na, self.Nb, self.N = ia, ib, len(ia), len(ib), N
        self.params = params
        self.npart = int(params.get("npart", 2))
        self.randremoval = bool(params.get("randremoval", True)) and len(restraints) >= self.npart
        self.ambig_scale = float(params.get("ambig_scale", 50.0))
        self.w = {k: float(params[f"w_{k}"]) for k in ("vdw", "elec", "air", "bsa", "desolv")}
        self.rest = restraints
        self.K = len(restraints)
        # separate.cns reference frame (protocol_ref.System does it, reuse)
        self.ref = pr.System(xin, ia, ib, ti, q, A, B, restraints, npart=self.npart,
                             randremoval=bool(params.get("randremoval", True)))
        xc = self.ref.xcomp
        self.m = [xc[ia].mean(0), xc[ib].mean(0)]
        self.y = [xc[ia] - self.m[0], xc[ib] - self.m[1]]     # body coordinates (f64)
        self.spacing = self.ref.spacing
        # ---------------- nonbonded tables
        ti = np.asarray(ti)
        q = np.asarray(q, float)
        self.ti, self.q = ti, q
        T = A.shape[0]
        self.T = T
        rmin2 = inhibit_r2(A, B, inhibit)
        tab = np.stack([A, B, rmin2], -1).reshape(T * T, 3)
        self.tab = torch.as_tensor(tab, **f)
        self.ron2, self.roff2, self.roff = ron * ron, roff * roff, roff
        self.den = (self.roff2 - self.ron2) ** 3
        self.qscale = math.sqrt(CNS_ELEC_CONST / eps)
        # receptor tiles (body frame of A)
        ga = spatial_order(self.y[0])
        idxA, cA, rA = tiled(self.y[0], ga)
        gb = spatial_order(self.y[1])
        idxB, cB, rB = tiled(self.y[1], gb)
        self.TA, self.TB = len(ga), len(gb)

        def padded(idx, ybody, tsel, qsel):
            ok = idx >= 0
            yy = np.full((len(idx), 3), FAR)
            yy[ok] = ybody[idx[ok]]
            tt = np.zeros(len(idx), dtype=np.int64)
            tt[ok] = tsel[idx[ok]]
            qq = np.zeros(len(idx))
            qq[ok] = qsel[idx[ok]] * self.qscale
            return yy, tt, qq

        yA_t, tA_t, qA_t = padded(idxA, self.y[0], ti[ia], q[ia])
        yB_t, tB_t, qB_t = padded(idxB, self.y[1], ti[ib], q[ib])
        self.yA_t = torch.as_tensor(yA_t, **f).view(self.TA, TILE, 3)
        self.tA_t = torch.as_tensor(tA_t, device=self.dev).view(self.TA, TILE)
        self.qA_t = torch.as_tensor(qA_t, **f).view(self.TA, TILE)
        self.yB_t = torch.as_tensor(yB_t, **f)                       # (NbP, 3)
        self.tB_t = torch.as_tensor(tB_t, device=self.dev).view(self.TB, TILE)
        self.qB_t = torch.as_tensor(qB_t, **f).view(self.TB, TILE)
        self.cA = torch.as_tensor(cA, **f)
        self.rA = torch.as_tensor(rA, **f)
        self.cB = torch.as_tensor(cB, **f)
        self.rB = torch.as_tensor(rB, **f)
        # ---------------- AIR pair lists (receptor index into y[0], ligand into y[1])
        pk, pi, pj = [], [], []
        for k, r in enumerate(restraints):
            s1, s2 = np.asarray(r.sel1), np.asarray(r.sel2)
            if np.all(s1 < self.Na) and np.all(s2 >= self.Na):
                a, b = s1, s2 - self.Na
            elif np.all(s2 < self.Na) and np.all(s1 >= self.Na):
                a, b = s2, s1 - self.Na
            else:
                raise NotImplementedError(f"restraint {k} is not between segid A and segid B")
            ii, jj = np.meshgrid(a, b, indexing="ij")
            pk.append(np.full(ii.size, k))
            pi.append(ii.ravel())
            pj.append(jj.ravel())
        self.npair_air = int(sum(len(v) for v in pk))
        self.pk = torch.as_tensor(np.concatenate(pk), device=self.dev)
        self.pi = torch.as_tensor(np.concatenate(pi), device=self.dev)
        self.pj = torch.as_tensor(np.concatenate(pj), device=self.dev)
        self.up = torch.as_tensor([r.d + r.dplus for r in restraints], **f)
        self.lo = torch.as_tensor([r.d - r.dminus for r in restraints], **f)
        self.yA = torch.as_tensor(self.y[0], **f)
        self.yB = torch.as_tensor(self.y[1], **f)
        counts = np.bincount(np.concatenate(pk), minlength=self.K)
        self.seg = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)]), device=self.dev,
                                   dtype=torch.int32)
        self.pi32 = self.pi.to(torch.int32)
        self.pj32 = self.pj.to(torch.int32)
        import os
        self.triton = (self.dev.type == "cuda" and dtype == torch.float32
                       and os.environ.get("H3GPU_NO_TRITON", "0") != "1")
        if os.environ.get("TRITON_INTERPRET", "0") == "1" and dtype == torch.float32:
            self.triton = os.environ.get("H3GPU_NO_TRITON", "0") != "1"
        if self.triton:
            from . import kernels_triton as kt
            self.kt = kt
            self.yA_flat = self.yA_t.reshape(-1, 3).contiguous()
            self.tA_flat = self.tA_t.reshape(-1).contiguous()
            self.qA_flat = self.qA_t.reshape(-1).contiguous()
            self.tB_flat = self.tB_t.reshape(-1).contiguous()
            self.qB_flat = self.qB_t.reshape(-1).contiguous()
            self.tab_flat = self.tab.reshape(-1).contiguous()
        # ---------------- surface
        self.surf = SurfaceBatch(self, rad, asp, accu)

    # ------------------------------------------------------------------ poses
    def initial(self, seed):
        """(active mask (K,), RA, pA, RB, pB) of the random start for ``seed``."""
        rnd = pr.CNSRandom(seed)
        if self.randremoval:
            part = np.array([1 + int(self.npart * rnd()) for _ in range(self.K)])
            active = part != self.npart
        else:
            active = np.ones(self.K, bool)
        r = [rnd(), rnd()]
        first = 0 if r[0] >= r[1] else 1
        shift = [None, None]
        shift[first] = self.spacing * pr.V_TRANS
        shift[1 - first] = -self.spacing * pr.V_TRANS
        p = [self.m[k] + shift[k] for k in (0, 1)]
        for k in (0, 1):
            p[k] = p[k] + np.array([10.0 * (0.5 - rnd()) for _ in range(3)])
        R = [pr.random_quat_matrix(rnd) for _ in (0, 1)]
        return active, R[0], p[0], R[1], p[1]

    def coords(self, RA, pA, RB, pB):
        """Lab-frame coordinates (N, 3), float64, one model."""
        return np.concatenate([self.y[0] @ RA.T + pA, self.y[1] @ RB.T + pB])

    # ---------------------------------------------------------------- energies
    def evaluate(self, M, t, wv, we, sair, active, grad=True, chunk=16384):
        """Batched energies in the receptor frame.

        M (S,3,3), t (S,3): ligand pose in the A frame (torch, device dtype);
        wv, we, sair (S,): weights of vdw, elec and the AIR scale (0 = term off);
        active (S,K) bool. Returns float64 (S, 9): vdw, elec, air (scaled,
        working set only), H = sum_j dE/dz_j (3), Tq = sum_j z_j x dE/dz_j (3)
        where E = wv*vdw + we*elec + air."""
        S = M.shape[0]
        out = torch.zeros(S, 9, device=self.dev, dtype=torch.float64)
        if S == 0:
            return out
        nb = torch.nonzero((wv != 0) | (we != 0)).flatten()
        if nb.numel():
            self._nonbonded(M[nb], t[nb], wv[nb], we[nb], nb, out, grad, chunk)
        ar = torch.nonzero(sair != 0).flatten()
        if ar.numel():
            step = max(1, int(2 ** 25 // max(1, self.npair_air)))   # bound (S, P) temporaries
            if self.triton:
                step = ar.numel()
            for a0 in range(0, ar.numel(), step):
                a = ar[a0:a0 + step]
                self._air(M[a], t[a], sair[a], active[a], a, out)
        return out

    def _nonbonded(self, M, t, wv, we, rows, out, grad, chunk):
        S = M.shape[0]
        z = torch.einsum("nj,sij->sni", self.yB_t, M) + t[:, None, :]       # (S, NbP, 3)
        z = z.view(S, self.TB, TILE, 3)
        cL = torch.einsum("nj,sij->sni", self.cB, M) + t[:, None, :]        # (S, TB, 3)
        dc = torch.cdist(cL.reshape(-1, 3), self.cA).view(S, self.TB, self.TA)
        lim = self.rB[None, :, None] + self.rA[None, None, :] + self.roff
        pairs = torch.nonzero(dc < lim)                                     # (P, 3)
        T = self.T
        if self.triton:
            W = torch.stack([wv, we], 1)
            r = self.kt.nonbonded_tiles(pairs, z.reshape(S, -1, 3), self.yA_flat, self.tB_flat,
                                        self.qB_flat, self.tA_flat, self.qA_flat, self.tab_flat,
                                        W, T, self.ron2, self.roff2, self.den, grad=grad)
            dst = rows[pairs[:, 0]]
            out[:, 0].index_add_(0, dst, r[:, 0].double())
            out[:, 1].index_add_(0, dst, r[:, 1].double())
            if grad:
                out[:, 3:9].index_add_(0, dst, r[:, 2:8].double())
            return
        for c0 in range(0, pairs.shape[0], chunk):
            pr_ = pairs[c0:c0 + chunk]
            s, lb, ra = pr_[:, 0], pr_[:, 1], pr_[:, 2]
            zt = z[s, lb]                                  # (P, 32, 3) ligand
            ya = self.yA_t[ra]                             # (P, 32, 3) receptor
            d = zt[:, :, None, :] - ya[:, None, :, :]      # (P, 32L, 32R, 3)  z - y
            r2 = (d * d).sum(-1)
            tix = self.tB_t[lb][:, :, None] * T + self.tA_t[ra][:, None, :]
            prm = self.tab[tix]                            # (P, 32, 32, 3)
            Aij, Bij, rm2 = prm[..., 0], prm[..., 1], prm[..., 2]
            inr = r2 < self.roff2
            capped = r2 < rm2
            r2m = torch.where(capped, rm2, r2)
            x = self.roff2 - r2m
            mid = (r2m > self.ron2) & inr
            sw = torch.where(mid, x * x * (self.roff2 + 2 * r2m - 3 * self.ron2) / self.den,
                             inr.to(r2m.dtype))
            inv2 = 1.0 / r2m
            inv6 = inv2 * inv2 * inv2
            lj = (Aij * inv6 - Bij) * inv6
            el = (self.qB_t[lb][:, :, None] * self.qA_t[ra][:, None, :]) * inv2
            vdw = (lj * sw).sum((1, 2)).double()
            elec = (el * sw).sum((1, 2)).double()
            dst = rows[s]
            out[:, 0].index_add_(0, dst, vdw)
            out[:, 1].index_add_(0, dst, elec)
            if not grad:
                continue
            dsw = torch.where(mid, (-2 * x * (self.roff2 + 2 * r2m - 3 * self.ron2)
                                    + 2 * x * x) / self.den, torch.zeros_like(r2m))
            dlj = (-6.0 * Aij * inv6 + 3.0 * Bij) * inv6 * inv2
            dele = -el * inv2
            wvs, wes = wv[s][:, None, None], we[s][:, None, None]
            dE = wvs * (dlj * sw + lj * dsw) + wes * (dele * sw + el * dsw)
            dE = torch.where(capped | ~inr, torch.zeros_like(dE), dE)
            h = 2.0 * (dE[..., None] * d).sum(2)           # (P, 32, 3) dE/dz_j
            H = h.sum(1).double()
            Tq = torch.cross(zt, h, dim=-1).sum(1).double()
            out[:, 3:6].index_add_(0, dst, H)
            out[:, 6:9].index_add_(0, dst, Tq)

    @staticmethod
    def _soft_e_de(delta, rsw, asym):
        b = (asym - 2.0 * rsw) * rsw * rsw
        a = rsw * rsw - b / rsw - asym * rsw
        dl = torch.clamp(delta, min=1e-12)
        e = torch.where(delta <= rsw, delta * delta, a + b / dl + asym * delta)
        de = torch.where(delta <= rsw, 2.0 * delta, -b / (dl * dl) + asym)
        return e, de

    def air_terms(self, M, t):
        """Per-restraint effective distance R (S, K) and the per-pair data."""
        z = torch.einsum("nj,sij->sni", self.yB, M) + t[:, None, :]          # (S, Nb, 3)
        zj = z[:, self.pj]                                                   # (S, P, 3)
        d = zj - self.yA[self.pi][None]
        r2 = (d * d).sum(-1)
        inv6 = 1.0 / (r2 * r2 * r2)
        Ssum = torch.zeros(M.shape[0], self.K, device=self.dev, dtype=self.dt)
        Ssum.index_add_(1, self.pk, inv6)
        return Ssum.pow(-1.0 / 6.0), Ssum, zj, d, r2, inv6

    def _air(self, M, t, sair, active, rows, out):
        if self.triton:
            z = (torch.einsum("nj,sij->sni", self.yB, M) + t[:, None, :]).contiguous()
            Ssum = self.kt.air_sums(z, self.yA, self.pi32, self.pj32, self.seg, self.K)
            R = Ssum.pow(-1.0 / 6.0)
            up, lo = self.up[None], self.lo[None]
            e_up, de_up = self._soft_e_de(R - up, 1.0, 2.0)
            e_lo, de_lo = self._soft_e_de(lo - R, 1.0, -0.1)
            hi, low = R > up, R < lo
            zero = torch.zeros_like(R)
            e = torch.where(hi, e_up, zero) + torch.where(low, e_lo, zero)
            dEdR = torch.where(hi, de_up, zero) - torch.where(low, de_lo, zero)
            sc = sair[:, None] * active.to(self.dt)
            out[:, 2].index_add_(0, rows, (sc * e).sum(1).double())
            c = sc * dEdR * (-1.0 / 6.0) * Ssum.pow(-7.0 / 6.0)
            g = self.kt.air_grads(z, self.yA, self.pi32, self.pj32, self.seg, c)
            out[:, 3:9].index_add_(0, rows, g.double())
            return
        R, Ssum, zj, d, r2, inv6 = self.air_terms(M, t)
        up, lo = self.up[None], self.lo[None]
        e_up, de_up = self._soft_e_de(R - up, 1.0, 2.0)
        e_lo, de_lo = self._soft_e_de(lo - R, 1.0, -0.1)
        hi, low = R > up, R < lo
        e = torch.where(hi, e_up, torch.zeros_like(R)) + torch.where(low, e_lo, torch.zeros_like(R))
        dEdR = torch.where(hi, de_up, torch.zeros_like(R)) - torch.where(low, de_lo, torch.zeros_like(R))
        act = active.to(self.dt)
        sc = sair[:, None] * act
        out[:, 2].index_add_(0, rows, (sc * e).sum(1).double())
        c = sc * dEdR * (-1.0 / 6.0) * Ssum.pow(-7.0 / 6.0)                 # (S, K)
        qp = c[:, self.pk] * (-3.0) * inv6 / r2 * 2.0                       # (S, P)
        h = qp[..., None] * d
        out[:, 3:6].index_add_(0, rows, h.sum(1).double())
        out[:, 6:9].index_add_(0, rows, torch.cross(zj, h, dim=-1).sum(1).double())

    def air_report(self, M, t, active):
        """CNS ``print threshold=0.3 noe`` for working and test sets:
        (rms, nviol, test_rms, test_nviol) per model (numpy)."""
        step = max(1, int(2 ** 25 // max(1, self.npair_air)))
        R = torch.cat([self.air_terms(M[a:a + step], t[a:a + step])[0]
                       for a in range(0, M.shape[0], step)]).double().cpu().numpy()
        up = self.up.double().cpu().numpy()
        lo = self.lo.double().cpu().numpy()
        viol = np.where(R > up, R - up, np.where(R < lo, lo - R, 0.0))
        out = []
        for v, a in zip(viol, np.asarray(active)):
            w, te = v[a], v[~a]
            out.append((float(np.sqrt((w ** 2).mean())) if w.size else 0.0, int((w > 0.3).sum()),
                        float(np.sqrt((te ** 2).mean())) if te.size else 0.0, int((te > 0.3).sum())))
        return out

    def interface_centres(self, M, t, cut=5.0):
        """rotation180.cns: mean position (A frame) of A atoms within ``cut`` of
        any B atom and of B atoms within ``cut`` of any A atom. Returns
        (xa (S,3), xb (S,3), ok (S,) bool) as numpy float64."""
        S = M.shape[0]
        z = torch.einsum("nj,sij->sni", self.yB, M) + t[:, None, :]
        xa = np.zeros((S, 3))
        xb = np.zeros((S, 3))
        ok = np.zeros(S, bool)
        step = 16
        for s0 in range(0, S, step):
            zz = z[s0:s0 + step]
            dm = torch.cdist(self.yA[None].expand(zz.shape[0], -1, -1), zz) < cut   # (s, Na, Nb)
            na = dm.any(2)
            nbm = dm.any(1)
            ca = (na.to(self.dt)[..., None] * self.yA[None]).sum(1)
            cb = (nbm.to(self.dt)[..., None] * zz).sum(1)
            cnt_a = na.sum(1)
            cnt_b = nbm.sum(1)
            good = (cnt_a > 0) & (cnt_b > 0)
            xa[s0:s0 + step] = (ca / cnt_a.clamp(min=1)[:, None].to(self.dt)).double().cpu().numpy()
            xb[s0:s0 + step] = (cb / cnt_b.clamp(min=1)[:, None].to(self.dt)).double().cpu().numpy()
            ok[s0:s0 + step] = good.cpu().numpy()
        return xa, xb, ok


# ----------------------------------------------------------------------------
# CNS surface, batched over models (same algorithm as energy_gpu.RigidScorer)
# ----------------------------------------------------------------------------
class SurfaceBatch:
    """CNS ``surface mode=access`` for many poses of the same two rigid bodies.

    Same arithmetic as ``energy_gpu.RigidScorer.surface`` (Gate 1); the
    intramolecular neighbour lists are computed once (the molecules are rigid),
    the intermolecular ones per pose."""

    def __init__(self, sysm, rad, asp, accu):
        self.s = sysm
        dev, dt = sysm.dev, sysm.dt
        self.accu = accu
        rad = np.asarray(rad, float)
        self.rad_np = rad
        self.rad = torch.as_tensor(rad, device=dev, dtype=dt)
        self.asp = torch.as_tensor(np.asarray(asp, float), device=dev, dtype=dt)
        Na = sysm.Na
        self.radA, self.radB = rad[:Na], rad[Na:]
        self.nbA = self._static_nb(sysm.y[0], self.radA)
        self.nbB = self._static_nb(sysm.y[1], self.radB) + 0
        self.dz = {k: 2.0 * float(v.min()) * accu
                   for k, v in (("A", self.radA), ("B", self.radB), ("C", rad))}

    def _static_nb(self, y, rad):
        from scipy.spatial import cKDTree

        tree = cKDTree(y)
        lists = []
        rmax = rad.max()
        for i in range(len(y)):
            c = np.array(tree.query_ball_point(y[i], rad[i] + rmax), dtype=np.int64)
            c = c[c != i]
            d = np.sqrt(((y[c] - y[i]) ** 2).sum(1))
            lists.append(np.sort(c[d < rad[i] + rad[c]]))
        K = max(1, max(len(v) for v in lists))
        nb = -np.ones((len(y), K), dtype=np.int64)
        for i, v in enumerate(lists):
            nb[i, :len(v)] = v
        return torch.as_tensor(nb, device=self.s.dev)

    def bsa_desolv(self, X, chunk_entries=8192, shortcut=True):
        """X: (M, N, 3) lab coordinates (device dtype). Returns float64 numpy
        (bsa, desolv) per model, as print_coorheader.cns (no bsa clamping).

        Exact shortcut (``shortcut=True``): when one molecule owns the lowest
        slicing plane of the complex (and the plane spacing is the same), the
        complex and that free molecule are sliced by identical planes, so each
        of its atoms without a neighbour in the other molecule gets a
        bit-identical area in both calculations and cancels in bsa and desolv.
        Only the remaining atoms are computed."""
        s = self.s
        Na, N = s.Na, s.N
        M = X.shape[0]
        dev = X.device
        zA = (X[:, :Na, 2] - self.rad[None, :Na]).min(1).values
        zB = (X[:, Na:, 2] - self.rad[None, Na:]).min(1).values
        zC = torch.minimum(zA, zB)
        dyn, ifA, ifB = self._inter_nb(X)
        ones_a = torch.ones(M, Na, dtype=torch.bool, device=dev)
        ones_b = torch.ones(M, s.Nb, dtype=torch.bool, device=dev)
        if shortcut:
            caseA = (zA <= zB) & (self.dz["A"] == self.dz["C"])
            caseB = (zB < zA) & (self.dz["B"] == self.dz["C"])
            full = ~(caseA | caseB)
            needA = (full | caseB)[:, None] | (caseA[:, None] & ifA)
            needB = (full | caseA)[:, None] | (caseB[:, None] & ifB)
        else:
            needA, needB = ones_a, ones_b
        ma, aa = torch.nonzero(needA, as_tuple=True)
        mb, bb = torch.nonzero(needB, as_tuple=True)
        bb = bb + Na
        # entries: free A, free B, complex A, complex B
        m_e = torch.cat([ma, mb, ma, mb])
        a_e = torch.cat([aa, bb, aa, bb])
        kind = torch.cat([torch.zeros_like(ma), torch.ones_like(mb),
                          torch.full_like(ma, 2), torch.full_like(mb, 2)])
        zo = torch.where(kind == 0, zA[m_e], torch.where(kind == 1, zB[m_e], zC[m_e]))
        dzt = torch.tensor([self.dz["A"], self.dz["B"], self.dz["C"]], device=dev, dtype=X.dtype)
        sa = self._surface_entries(X, m_e, a_e, zo, dzt[kind], kind == 2, dyn, chunk_entries)
        sign = torch.where(kind == 2, -1.0, 1.0).to(X.dtype)
        bsa = torch.zeros(M, device=dev, dtype=torch.float64)
        des = torch.zeros(M, device=dev, dtype=torch.float64)
        bsa.index_add_(0, m_e, (sign * sa).double())
        des.index_add_(0, m_e, (-sign * self.asp[a_e] * sa).double())
        return bsa.cpu().numpy(), des.cpu().numpy()

    def nbA_c(self):
        KA, KB = self.nbA.shape[1], self.nbB.shape[1]
        K = max(KA, KB)
        a = -torch.ones(self.nbA.shape[0], K, dtype=torch.int64, device=self.s.dev)
        a[:, :KA] = self.nbA
        return a

    def nbB_c(self):
        KA, KB = self.nbA.shape[1], self.nbB.shape[1]
        K = max(KA, KB)
        b = -torch.ones(self.nbB.shape[0], K, dtype=torch.int64, device=self.s.dev)
        b[:, :KB] = torch.where(self.nbB >= 0, self.nbB + self.s.Na, self.nbB)
        return b

    def _inter_nb(self, X):
        """(M, N, KI) complex-index neighbours across the interface (-1 pad)."""
        s = self.s
        Na = s.Na
        M = X.shape[0]
        rA, rB = self.rad[:Na], self.rad[Na:]
        out_masks = []
        KI = 1
        for m0 in range(0, M, 16):
            xa, xb = X[m0:m0 + 16, :Na], X[m0:m0 + 16, Na:]
            d = torch.cdist(xa, xb, compute_mode="donot_use_mm_for_euclid_dist")
            out_masks.append(d < rA[None, :, None] + rB[None, None, :])    # (m, Na, Nb)
            KI = max(KI, int(out_masks[-1].sum(2).max()), int(out_masks[-1].sum(1).max()))
        ifA = torch.cat([mk.any(2) for mk in out_masks])
        ifB = torch.cat([mk.any(1) for mk in out_masks])
        dyn = -torch.ones(M, s.N, KI, dtype=torch.int64, device=s.dev)
        m0 = 0
        ar_b = torch.arange(s.Nb, device=s.dev)
        ar_a = torch.arange(Na, device=s.dev)
        for mk in out_masks:
            m = mk.shape[0]
            # A atoms: partners in B (complex index Na + j)
            o = torch.argsort(mk.to(torch.int8), dim=2, descending=True, stable=True)[..., :KI]
            v = torch.gather(mk, 2, o)
            dyn[m0:m0 + m, :Na] = torch.where(v, ar_b[o] + Na, torch.full_like(o, -1))
            mt = mk.transpose(1, 2)
            o = torch.argsort(mt.to(torch.int8), dim=2, descending=True, stable=True)[..., :KI]
            v = torch.gather(mt, 2, o)
            dyn[m0:m0 + m, Na:] = torch.where(v, ar_a[o], torch.full_like(o, -1))
            m0 += m
        return dyn, ifA, ifB

    def _surface_entries(self, X, m_e, a_e, zo, dz_e, cplx, dyn, chunk):
        """CNS surface of atom a_e[i] of model m_e[i], sliced by the planes
        zo[i] + k dz_e[i]; neighbours: its own molecule (static lists) plus, if
        cplx[i], the other molecule (dyn). Same arithmetic as
        energy_gpu.RigidScorer.surface. Returns (E,)."""
        dev, dt = X.device, X.dtype
        rad = self.rad
        nbC = torch.cat([self.nbA_c(), self.nbB_c()], 0)                    # (N, Ks)
        KI = dyn.shape[2]
        two_pi = 2.0 * math.pi
        S = int(math.ceil(2.0 * float(rad.max()) / float(dz_e.min()))) + 2 if dz_e.numel() else 0
        E = m_e.numel()
        out = torch.zeros(E, device=dev, dtype=dt)
        ar = torch.arange(S, device=dev, dtype=dt)
        for c0 in range(0, E, chunk):
            c1 = min(E, c0 + chunk)
            mi, ai = m_e[c0:c1], a_e[c0:c1]
            xi, Ri = X[mi, ai], rad[ai]
            zor, dz = zo[c0:c1], dz_e[c0:c1]
            k_lo = torch.floor((xi[:, 2] - Ri - zor) / dz) + 1.0
            k = k_lo[:, None] + ar[None, :]
            z = zor[:, None] + k * dz[:, None]                               # (m, S)
            dzi = (z - xi[:, 2:3]).abs()
            pv = (z > xi[:, 2:3] - Ri[:, None]) & (z < xi[:, 2:3] + Ri[:, None]) & (k >= 1)
            hdz = (dz / 2.0)[:, None]
            D = hdz + torch.minimum(hdz.expand_as(dzi), Ri[:, None] - dzi)
            r = torch.sqrt(torch.clamp(Ri[:, None] ** 2 - dzi ** 2, min=0.0))
            dy_ = torch.where(cplx[c0:c1, None], dyn[mi, ai], torch.full((c1 - c0, KI), -1,
                                                                          dtype=torch.int64, device=dev))
            o = torch.cat([nbC[ai], dy_], 1)
            v = o >= 0
            oc = o.clamp(min=0)
            xn = X[mi[:, None], oc]                                          # (m, K, 3)
            rn = rad[oc]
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
            seg = torch.where(ok_sorted, torch.clamp(e_sorted - torch.maximum(s_sorted, prev), min=0.0),
                              torch.zeros_like(s_sorted))
            buried = seg.sum(-1)
            phi = torch.where(inside_nb.any(-1), torch.zeros_like(buried), two_pi - buried)
            out[c0:c1] = Ri * (phi * D * pv).sum(-1)
        return out


# ----------------------------------------------------------------------------
# the protocol driver
# ----------------------------------------------------------------------------
def build_phases(ambig_scale, ncomp=2):
    ministeps = 500 * int(round(ncomp / 6 + 1))
    ph = []
    s = 1.0
    for _ in range(5):
        for k in (0, 1):
            ph.append(dict(kind="min", groups=(k,), trans=False, full=False, scale=s,
                           nstep=ministeps, drop=10.0, tole=0.1))
        s = min(s * 2.0, ambig_scale)
    for nstep, trans in ((1000, False), (ministeps, True), (ministeps, True)):
        ph.append(dict(kind="min", groups=(0, 1), trans=trans, full=True, scale=s,
                       nstep=nstep, drop=1.0, tole=0.01))
    ph.append(dict(kind="best"))
    ph.append(dict(kind="rot180"))
    for _ in range(2):
        ph.append(dict(kind="min", groups=(0, 1), trans=True, full=True, scale=s,
                       nstep=250, drop=1.0, tole=0.01))
    ph.append(dict(kind="best"))
    return ph


def dof_mask(groups, trans):
    m = np.zeros(12)
    for k in groups:
        m[6 * k:6 * k + 3] = 1.0
        m[6 * k + 3:6 * k + 6] = 1.0
    if not trans:
        m[6 * groups[-1] + 3:6 * groups[-1] + 6] = 0.0     # CNS: only the last group
    return m


class Docker:
    """Run the rigidbody protocol for many models, ``nslots`` at a time.

    ``run(models)`` yields one dict per finished model (order of completion):
    model, seed, active, poses + energies of the two bestener candidates."""

    def __init__(self, sysm, nslots=1024, log=None):
        self.s = sysm
        self.P = nslots
        self.ph = build_phases(sysm.ambig_scale)
        self.zx = BatchZXCGR(nslots, 12)
        self.log = log or (lambda *a: None)
        self.stats = dict(rounds=0, evals=0, t_eval=0.0, t_host=0.0)

    def _pose_from_x(self, i):
        X = self.zx.x[i]
        RA = euler_b(X[:, 0:3]) @ self.R0[i, 0]
        RB = euler_b(X[:, 6:9]) @ self.R0[i, 1]
        pA = self.p0[i, 0] + X[:, 3:6]
        pB = self.p0[i, 1] + X[:, 9:12]
        return RA, pA, RB, pB

    def _rel(self, RA, pA, RB, pB):
        Mr = np.einsum("sji,sjk->sik", RA, RB)                 # RA^T RB
        tr = np.einsum("sji,sj->si", RA, pB - pA)              # RA^T (pB - pA)
        return Mr, tr

    def _to_dev(self, a):
        return torch.as_tensor(a, device=self.s.dev, dtype=self.s.dt)

    def run(self, models, seeds):
        s, P, zx = self.s, self.P, self.zx
        K = s.K
        queue = list(zip(models, seeds))[::-1]
        self.model = -np.ones(P, dtype=np.int64)
        self.seed = np.zeros(P, dtype=np.int64)
        self.phase = np.zeros(P, dtype=np.int64)
        self.active = np.zeros((P, K), bool)
        self.R = np.zeros((P, 2, 3, 3))
        self.p = np.zeros((P, 2, 3))
        self.R0 = np.zeros((P, 2, 3, 3))
        self.p0 = np.zeros((P, 2, 3))
        self.mask = np.zeros((P, 12))
        self.best = [[] for _ in range(P)]
        self.pending_best = np.zeros(P, bool)     # waiting for a bestener evaluation
        self.trace = [[] for _ in range(P)]       # (phase, ier, ncalls) per minimisation

        def load(i):
            if not queue:
                self.model[i] = -1
                return False
            m, sd = queue.pop()
            act, RA, pA, RB, pB = s.initial(sd)
            self.model[i], self.seed[i], self.active[i] = m, sd, act
            self.R[i] = (RA, RB)
            self.p[i] = (pA, pB)
            self.phase[i] = -1
            self.best[i] = []
            self.trace[i] = []
            return True

        def enter(i):
            """Advance slot i to its next phase until it needs the GPU."""
            while True:
                self.phase[i] += 1
                if self.phase[i] >= len(self.ph):
                    return "done"
                ph = self.ph[self.phase[i]]
                if ph["kind"] == "min":
                    self.R0[i] = self.R[i]
                    self.p0[i] = self.p[i]
                    self.mask[i] = dof_mask(ph["groups"], ph["trans"])
                    ng = len(ph["groups"])
                    zx.start([i], 3 * ng * ph["tole"] ** 2, ph["nstep"], ph["drop"],
                             int(self.mask[i].sum()))
                    return "min"
                if ph["kind"] == "best":
                    self.pending_best[i] = True
                    return "best"
                if ph["kind"] == "rot180":
                    return "rot180"

        for i in range(P):
            if load(i):
                enter(i)
        finished = []
        stall = 0
        while True:
            t0 = time.time()
            # ---- slots that need a rotation180 step (batched geometry)
            rot = np.nonzero((self.model >= 0) & ~self.pending_best
                             & (zx.lab != -1) & self._is_kind("rot180"))[0]
            if rot.size:
                self._rot180(rot)
                for i in rot:
                    enter(i)
            # ---- requests for this round
            mins = np.nonzero((self.model >= 0) & (zx.lab == -1) & self._is_kind("min"))[0]
            bests = np.nonzero((self.model >= 0) & self.pending_best)[0]
            if mins.size == 0 and bests.size == 0:
                if not (self.model >= 0).any():
                    break
                stall += 1
                if stall > 3:
                    raise RuntimeError("rigidbody GPU driver stalled")
                continue
            stall = 0
            idx = np.concatenate([mins, bests])
            nm = mins.size
            RA, pA, RB, pB = self._pose_from_x(mins) if nm else (np.zeros((0, 3, 3)),) * 4
            if nm:
                self.R[mins, 0], self.p[mins, 0], self.R[mins, 1], self.p[mins, 1] = RA, pA, RB, pB
            RA = self.R[idx, 0]
            RB = self.R[idx, 1]
            pA = self.p[idx, 0]
            pB = self.p[idx, 1]
            Mr, tr = self._rel(RA, pA, RB, pB)
            full = np.array([self.ph[self.phase[i]].get("full", True) for i in idx])
            scale = np.array([self.ph[self.phase[i]].get("scale", s.ambig_scale)
                              if self.ph[self.phase[i]]["kind"] == "min" else s.ambig_scale
                              for i in idx])
            wv = full.astype(float)
            t1 = time.time()
            res = s.evaluate(self._to_dev(Mr), self._to_dev(tr), self._to_dev(wv), self._to_dev(wv),
                             self._to_dev(scale), torch.as_tensor(self.active[idx], device=s.dev),
                             grad=True).cpu().numpy()
            t2 = time.time()
            self.stats["t_eval"] += t2 - t1
            self.stats["rounds"] += 1
            self.stats["evals"] += len(idx)
            # ---- minimisation results -> gradients in the minimiser's variables
            if nm:
                r = res[:nm]
                fval = r[:, 0] * wv[:nm] + r[:, 1] * wv[:nm] + r[:, 2]
                H, Tq = r[:, 3:6], r[:, 6:9]
                RAm = self.R[mins, 0]
                FB = np.einsum("sij,sj->si", RAm, H)
                tauB = np.einsum("sij,sj->si", RAm, Tq - np.cross(tr[:nm], H))
                tauA = -np.einsum("sij,sj->si", RAm, Tq)
                X = zx.x[mins]
                G = np.zeros((nm, 12))
                for k, (tau, F) in enumerate(((tauA, -FB), (tauB, FB))):
                    ax, ay, az = euler_grad_axes(X[:, 6 * k:6 * k + 3])
                    G[:, 6 * k + 0] = D2R * (tau * ax).sum(1)
                    G[:, 6 * k + 1] = D2R * (tau * ay).sum(1)
                    G[:, 6 * k + 2] = D2R * (tau * az).sum(1)
                    G[:, 6 * k + 3:6 * k + 6] = F
                G *= self.mask[mins]
                zx.put(mins, fval, G)
                ended = zx.advance()
                for i in ended:
                    self.trace[i].append((int(self.phase[i]), int(zx.ier[i]), int(zx.ncalls[i])))
                    RA_, pA_, RB_, pB_ = self._pose_from_x(np.array([i]))
                    self.R[i] = (RA_[0], RB_[0])
                    self.p[i] = (pA_[0], pB_[0])
                    if enter(i) == "done":
                        finished.append(i)
            # ---- bestener evaluations
            for a, i in enumerate(bests):
                r = res[nm + a]
                self.best[i].append(dict(R=self.R[i].copy(), p=self.p[i].copy(),
                                         vdw=r[0], elec=r[1], air=r[2]))
                self.pending_best[i] = False
                if enter(i) == "done":
                    finished.append(i)
            for i in finished:
                yield dict(model=int(self.model[i]), seed=int(self.seed[i]),
                           active=self.active[i].copy(), best=self.best[i],
                           trace=self.trace[i])
                if load(i):
                    enter(i)
            finished = []
            self.stats["t_host"] += time.time() - t0 - (t2 - t1)

    def _is_kind(self, kind):
        ph = np.clip(self.phase, 0, len(self.ph) - 1)
        kinds = np.array([p["kind"] for p in self.ph])
        return kinds[ph] == kind

    def _rot180(self, idx):
        s = self.s
        RA, pA, RB, pB = self.R[idx, 0], self.p[idx, 0], self.R[idx, 1], self.p[idx, 1]
        Mr, tr = self._rel(RA, pA, RB, pB)
        xa, xb, ok = s.interface_centres(self._to_dev(Mr), self._to_dev(tr))
        for a, i in enumerate(idx):
            if not ok[a]:
                # no contacts: CNS skips the rotation and the two minimisations;
                # the second bestener sees the same pose.
                self.phase[i] += 2
                continue
            xa_l = RA[a] @ xa[a] + pA[a]
            xb_l = RA[a] @ xb[a] + pA[a]
            u = xa_l - xb_l
            u = u / np.linalg.norm(u)
            R180 = 2.0 * np.outer(u, u) - np.eye(3)
            self.R[i, 1] = R180 @ RB[a]
            self.p[i, 1] = R180 @ (pB[a] - xa_l) + xa_l


def choose_best(sysm, cands):
    """bestener.cns: the first candidate is kept unless a later one has a
    strictly lower etot = w_vdw*vdw + w_elec*elec + w_air*air.

    The bsa and desolvation terms of bestener's etot are ZERO as the CNS
    script executes: bestener.cns sets $bsa = $desolv = 0 and then inlines
    bsa.cns, which stores its results in $saburied and $edesolv (it assigns
    $bsa/$desolv only when there is a single molecule). A first GPU version
    that used the real bsa/desolv here gave a visibly different ensemble on a
    dev pair (desolvation median -1.3 lower, AIR and elec worse; KS p ~ 1e-29),
    which is how this was found. Returns the index of the kept candidate."""
    w = sysm.w
    best, bi = None, 0
    for k, c in enumerate(cands):
        e = w["vdw"] * c["vdw"] + w["elec"] * c["elec"] + w["air"] * c["air"]
        if best is None or e < best:
            best, bi = e, k
    return bi
