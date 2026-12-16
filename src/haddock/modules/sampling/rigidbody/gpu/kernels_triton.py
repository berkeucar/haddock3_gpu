"""Fused Triton kernels for the rigid-body energy terms (vdw + elec, AIR).

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN.

These compute exactly the formulas of ``protocol_gpu.DockSystem._nonbonded``
and ``DockSystem._air`` (PyTorch, the readable version; itself checked against
energy_ref / Gate 1), only without materialising per-pair temporaries in
global memory. ``protocol_gpu`` uses them when running on CUDA; the PyTorch
path stays available (``H3GPU_NO_TRITON=1``) and the two are compared by
``t_gpu.py`` on every GPU try. They can also be checked on a CPU with
``TRITON_INTERPRET=1``.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _nb_kernel(PS, PL, PR, ZH, ZL, WZ, YH, YL, TB, QB, TA, QA, TAB, W, OUT,
               NbP, T, ron2, roff2, den,
               BL: tl.constexpr, BR: tl.constexpr, GRAD: tl.constexpr, FP64: tl.constexpr):
    # FP64: ZH, YH, WZ, QB, QA, TAB are float64 and all pair arithmetic is
    # float64 (as CNS). Otherwise float32 pair arithmetic on z - y obtained from
    # float64 coordinates split in float32 hi + lo parts: the float32
    # subtraction of the hi parts is exact up to half an ulp of the
    # DIFFERENCE, and the lo parts restore what the hi parts dropped.
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int64)
    lb = tl.load(PL + p).to(tl.int64)
    ra = tl.load(PR + p).to(tl.int64)
    jl = lb * BL + tl.arange(0, BL)
    ir = ra * BR + tl.arange(0, BR)
    zo = s * NbP * 3 + jl * 3
    yo = ir * 3
    if FP64:
        dx = tl.load(ZH + zo)[:, None] - tl.load(YH + yo)[None, :]
        dy = tl.load(ZH + zo + 1)[:, None] - tl.load(YH + yo + 1)[None, :]
        dz = tl.load(ZH + zo + 2)[:, None] - tl.load(YH + yo + 2)[None, :]
    else:
        dx = (tl.load(ZH + zo)[:, None] - tl.load(YH + yo)[None, :]) \
            + (tl.load(ZL + zo)[:, None] - tl.load(YL + yo)[None, :])
        dy = (tl.load(ZH + zo + 1)[:, None] - tl.load(YH + yo + 1)[None, :]) \
            + (tl.load(ZL + zo + 1)[:, None] - tl.load(YL + yo + 1)[None, :])
        dz = (tl.load(ZH + zo + 2)[:, None] - tl.load(YH + yo + 2)[None, :]) \
            + (tl.load(ZL + zo + 2)[:, None] - tl.load(YL + yo + 2)[None, :])
    tb = tl.load(TB + jl)
    qb = tl.load(QB + jl)
    ta = tl.load(TA + ir)
    qa = tl.load(QA + ir)
    r2 = dx * dx + dy * dy + dz * dz
    tix = (tb[:, None] * T + ta[None, :]) * 3
    Aij = tl.load(TAB + tix)
    Bij = tl.load(TAB + tix + 1)
    rm2 = tl.load(TAB + tix + 2)
    inr = r2 < roff2
    capped = r2 < rm2
    r2m = tl.where(capped, rm2, r2)
    x = roff2 - r2m
    mid = (r2m > ron2) & inr
    poly = roff2 + 2.0 * r2m - 3.0 * ron2
    sw = tl.where(mid, x * x * poly / den, tl.where(inr, 1.0, 0.0))
    inv2 = 1.0 / r2m
    inv6 = inv2 * inv2 * inv2
    lj = (Aij * inv6 - Bij) * inv6
    el = (qb[:, None] * qa[None, :]) * inv2
    vdw = tl.sum(tl.sum(lj * sw, axis=1).to(tl.float64), axis=0)
    elec = tl.sum(tl.sum(el * sw, axis=1).to(tl.float64), axis=0)
    o = OUT + p * 8
    tl.store(o, vdw)
    tl.store(o + 1, elec)
    if GRAD:
        wv = tl.load(W + s * 2)
        we = tl.load(W + s * 2 + 1)
        dsw = tl.where(mid, (-2.0 * x * poly + 2.0 * x * x) / den, 0.0)
        dlj = (-6.0 * Aij * inv6 + 3.0 * Bij) * inv6 * inv2
        dele = -el * inv2
        dE = wv * (dlj * sw + lj * dsw) + we * (dele * sw + el * dsw)
        # INHIbit-capped pairs keep the force dE/dr2(capped r2) * 2 d, as the
        # CNS binary does (its energy is constant there; measured, dev/cnstrace/gradprobe)
        dE = tl.where(r2 >= roff2, 0.0, dE)
        hx = 2.0 * tl.sum(dE * dx, axis=1)
        hy = 2.0 * tl.sum(dE * dy, axis=1)
        hz = 2.0 * tl.sum(dE * dz, axis=1)
        wx = tl.load(WZ + zo)
        wy = tl.load(WZ + zo + 1)
        wz = tl.load(WZ + zo + 2)
        tl.store(o + 2, tl.sum(hx.to(tl.float64), axis=0))
        tl.store(o + 3, tl.sum(hy.to(tl.float64), axis=0))
        tl.store(o + 4, tl.sum(hz.to(tl.float64), axis=0))
        tl.store(o + 5, tl.sum((wy * hz - wz * hy).to(tl.float64), axis=0))
        tl.store(o + 6, tl.sum((wz * hx - wx * hz).to(tl.float64), axis=0))
        tl.store(o + 7, tl.sum((wx * hy - wy * hx).to(tl.float64), axis=0))


def nonbonded_tiles(pairs, z_hi, z_lo, wz, yA_hi, yA_lo, tB, qB, tA, qA, tab, w, T, ron2, roff2,
                    den, grad=True, fp64=False):
    """pairs (P,3) int (slot, ligand tile, receptor tile); z_hi/z_lo (S, NbP, 3)
    float32 parts of the float64 ligand coordinates (A frame) -- or, with
    fp64=True, z_hi/yA_hi/wz/q/tab in float64 (z_lo, yA_lo unused); wz (S, NbP, 3)
    ligand coordinates relative to its centroid (torque arms); yA_hi/yA_lo
    (NaP, 3); tB/qB (NbP,), tA/qA (NaP,); tab (T*T*3,); w (S, 2).
    Returns (P, 8) float64: vdw, elec, H(3), Tq(3) per tile pair."""
    P = pairs.shape[0]
    out = torch.zeros(P, 8, device=z_hi.device, dtype=torch.float64)
    if P == 0:
        return out
    ps = pairs[:, 0].contiguous()
    pl = pairs[:, 1].contiguous()
    pr = pairs[:, 2].contiguous()
    _nb_kernel[(P,)](ps, pl, pr, z_hi.contiguous(), z_lo.contiguous(), wz.contiguous(), yA_hi,
                     yA_lo, tB, qB, tA, qA, tab, w.contiguous(), out, z_hi.shape[1], T,
                     float(ron2), float(roff2), float(den), BL=32, BR=32, GRAD=grad,
                     FP64=fp64, num_warps=4)
    return out


@triton.jit
def _air_s_kernel(Z, YA, PI, PJ, SEG, SOUT, NbZ, K, BLOCK: tl.constexpr):
    # float64 throughout (Z, YA float64)
    s = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    p0 = tl.load(SEG + k)
    p1 = tl.load(SEG + k + 1)
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    zb = Z + s * NbZ * 3
    for start in range(p0, p1, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < p1
        i = tl.load(PI + offs, mask=m, other=0)
        j = tl.load(PJ + offs, mask=m, other=0)
        dx = tl.load(zb + j * 3, mask=m, other=0.0) - tl.load(YA + i * 3, mask=m, other=0.0)
        dy = tl.load(zb + j * 3 + 1, mask=m, other=0.0) - tl.load(YA + i * 3 + 1, mask=m, other=0.0)
        dz = tl.load(zb + j * 3 + 2, mask=m, other=0.0) - tl.load(YA + i * 3 + 2, mask=m, other=0.0)
        r2 = tl.where(m, dx * dx + dy * dy + dz * dz, 1.0)
        acc += tl.where(m, 1.0 / (r2 * r2 * r2), 0.0)
    tl.store(SOUT + s * K + k, tl.sum(acc, axis=0))


@triton.jit
def _air_g_kernel(Z, TC, YA, PI, PJ, SEG, C, GOUT, NbZ, K, BLOCK: tl.constexpr):
    # float64 throughout; torque about the ligand centroid TC (S, 3)
    s = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    c = tl.load(C + s * K + k)
    if c != 0.0:
        p0 = tl.load(SEG + k)
        p1 = tl.load(SEG + k + 1)
        zb = Z + s * NbZ * 3
        cx = tl.load(TC + s * 3)
        cy = tl.load(TC + s * 3 + 1)
        cz = tl.load(TC + s * 3 + 2)
        ax = tl.zeros([BLOCK], dtype=tl.float64)
        ay = tl.zeros([BLOCK], dtype=tl.float64)
        az = tl.zeros([BLOCK], dtype=tl.float64)
        tx = tl.zeros([BLOCK], dtype=tl.float64)
        ty = tl.zeros([BLOCK], dtype=tl.float64)
        tz = tl.zeros([BLOCK], dtype=tl.float64)
        for start in range(p0, p1, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < p1
            i = tl.load(PI + offs, mask=m, other=0)
            j = tl.load(PJ + offs, mask=m, other=0)
            zx = tl.load(zb + j * 3, mask=m, other=0.0)
            zy = tl.load(zb + j * 3 + 1, mask=m, other=0.0)
            zz = tl.load(zb + j * 3 + 2, mask=m, other=0.0)
            dx = zx - tl.load(YA + i * 3, mask=m, other=0.0)
            dy = zy - tl.load(YA + i * 3 + 1, mask=m, other=0.0)
            dz = zz - tl.load(YA + i * 3 + 2, mask=m, other=0.0)
            r2 = tl.where(m, dx * dx + dy * dy + dz * dz, 1.0)
            inv6 = 1.0 / (r2 * r2 * r2)
            q = tl.where(m, c * (-3.0) * inv6 / r2 * 2.0, 0.0)
            hx = q * dx
            hy = q * dy
            hz = q * dz
            wx = zx - cx
            wy = zy - cy
            wz = zz - cz
            ax += hx
            ay += hy
            az += hz
            tx += wy * hz - wz * hy
            ty += wz * hx - wx * hz
            tz += wx * hy - wy * hx
        g = GOUT + s * 6
        tl.atomic_add(g, tl.sum(ax, axis=0))
        tl.atomic_add(g + 1, tl.sum(ay, axis=0))
        tl.atomic_add(g + 2, tl.sum(az, axis=0))
        tl.atomic_add(g + 3, tl.sum(tx, axis=0))
        tl.atomic_add(g + 4, tl.sum(ty, axis=0))
        tl.atomic_add(g + 5, tl.sum(tz, axis=0))


def air_sums(z, yA, pi, pj, seg, K, block=256):
    """S_k = sum over the pairs of restraint k of r^-6, per slot (float64)."""
    S = z.shape[0]
    out = torch.empty(S, K, device=z.device, dtype=torch.float64)
    if S:
        _air_s_kernel[(S, K)](z.contiguous(), yA, pi, pj, seg, out, z.shape[1], K, BLOCK=block)
    return out


def air_grads(z, tc, yA, pi, pj, seg, c, block=256):
    """sum_p q_p d_p and sum_p (z_j - tc) x q_p d_p per slot for per-restraint
    coefficients c (S, K) (zero = skip). Returns (S, 6) float64."""
    S, K = c.shape
    out = torch.zeros(S, 6, device=z.device, dtype=torch.float64)
    if S:
        _air_g_kernel[(S, K)](z.contiguous(), tc.contiguous(), yA, pi, pj, seg, c.contiguous(),
                              out, z.shape[1], K, BLOCK=block)
    return out
