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
def _nb_kernel(PS, PL, PR, Z, YA, TB, QB, TA, QA, TAB, W, OUT,
               NbP, T, ron2, roff2, inv_den,
               BL: tl.constexpr, BR: tl.constexpr, GRAD: tl.constexpr):
    p = tl.program_id(0)
    s = tl.load(PS + p).to(tl.int64)
    lb = tl.load(PL + p).to(tl.int64)
    ra = tl.load(PR + p).to(tl.int64)
    jl = lb * BL + tl.arange(0, BL)
    ir = ra * BR + tl.arange(0, BR)
    zb = Z + s * NbP * 3
    zx = tl.load(zb + jl * 3)
    zy = tl.load(zb + jl * 3 + 1)
    zz = tl.load(zb + jl * 3 + 2)
    yx = tl.load(YA + ir * 3)
    yy = tl.load(YA + ir * 3 + 1)
    yz = tl.load(YA + ir * 3 + 2)
    tb = tl.load(TB + jl)
    qb = tl.load(QB + jl)
    ta = tl.load(TA + ir)
    qa = tl.load(QA + ir)
    dx = zx[:, None] - yx[None, :]
    dy = zy[:, None] - yy[None, :]
    dz = zz[:, None] - yz[None, :]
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
    sw = tl.where(mid, x * x * poly * inv_den, tl.where(inr, 1.0, 0.0))
    inv2 = 1.0 / r2m
    inv6 = inv2 * inv2 * inv2
    lj = (Aij * inv6 - Bij) * inv6
    el = (qb[:, None] * qa[None, :]) * inv2
    vdw = tl.sum(tl.sum(lj * sw, axis=1), axis=0)
    elec = tl.sum(tl.sum(el * sw, axis=1), axis=0)
    o = OUT + p * 8
    tl.store(o, vdw)
    tl.store(o + 1, elec)
    if GRAD:
        wv = tl.load(W + s * 2)
        we = tl.load(W + s * 2 + 1)
        dsw = tl.where(mid, (-2.0 * x * poly + 2.0 * x * x) * inv_den, 0.0)
        dlj = (-6.0 * Aij * inv6 + 3.0 * Bij) * inv6 * inv2
        dele = -el * inv2
        dE = wv * (dlj * sw + lj * dsw) + we * (dele * sw + el * dsw)
        dE = tl.where(capped | (r2 >= roff2), 0.0, dE)
        hx = 2.0 * tl.sum(dE * dx, axis=1)
        hy = 2.0 * tl.sum(dE * dy, axis=1)
        hz = 2.0 * tl.sum(dE * dz, axis=1)
        tl.store(o + 2, tl.sum(hx, axis=0))
        tl.store(o + 3, tl.sum(hy, axis=0))
        tl.store(o + 4, tl.sum(hz, axis=0))
        tl.store(o + 5, tl.sum(zy * hz - zz * hy, axis=0))
        tl.store(o + 6, tl.sum(zz * hx - zx * hz, axis=0))
        tl.store(o + 7, tl.sum(zx * hy - zy * hx, axis=0))


def nonbonded_tiles(pairs, z, yA, tB, qB, tA, qA, tab, w, T, ron2, roff2, den, grad=True):
    """pairs (P,3) int (slot, ligand tile, receptor tile); z (S, NbP, 3);
    yA (NaP, 3); tB/qB (NbP,), tA/qA (NaP,); tab (T*T*3,); w (S, 2).
    Returns (P, 8) float32: vdw, elec, H(3), Tq(3) per tile pair."""
    P = pairs.shape[0]
    out = torch.zeros(P, 8, device=z.device, dtype=torch.float32)
    if P == 0:
        return out
    ps = pairs[:, 0].contiguous()
    pl = pairs[:, 1].contiguous()
    pr = pairs[:, 2].contiguous()
    _nb_kernel[(P,)](ps, pl, pr, z.contiguous(), yA.contiguous(), tB, qB, tA, qA, tab,
                     w.contiguous(), out, z.shape[1], T, float(ron2), float(roff2),
                     float(1.0 / den), BL=32, BR=32, GRAD=grad, num_warps=4)
    return out


@triton.jit
def _air_s_kernel(Z, YA, PI, PJ, SEG, SOUT, NbZ, K, BLOCK: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    p0 = tl.load(SEG + k)
    p1 = tl.load(SEG + k + 1)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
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
def _air_g_kernel(Z, YA, PI, PJ, SEG, C, GOUT, NbZ, K, BLOCK: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    c = tl.load(C + s * K + k)
    if c != 0.0:
        p0 = tl.load(SEG + k)
        p1 = tl.load(SEG + k + 1)
        zb = Z + s * NbZ * 3
        ax = tl.zeros([BLOCK], dtype=tl.float32)
        ay = tl.zeros([BLOCK], dtype=tl.float32)
        az = tl.zeros([BLOCK], dtype=tl.float32)
        tx = tl.zeros([BLOCK], dtype=tl.float32)
        ty = tl.zeros([BLOCK], dtype=tl.float32)
        tz = tl.zeros([BLOCK], dtype=tl.float32)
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
            ax += hx
            ay += hy
            az += hz
            tx += zy * hz - zz * hy
            ty += zz * hx - zx * hz
            tz += zx * hy - zy * hx
        g = GOUT + s * 6
        tl.atomic_add(g, tl.sum(ax, axis=0))
        tl.atomic_add(g + 1, tl.sum(ay, axis=0))
        tl.atomic_add(g + 2, tl.sum(az, axis=0))
        tl.atomic_add(g + 3, tl.sum(tx, axis=0))
        tl.atomic_add(g + 4, tl.sum(ty, axis=0))
        tl.atomic_add(g + 5, tl.sum(tz, axis=0))


def air_sums(z, yA, pi, pj, seg, K, block=256):
    """S_k = sum over the pairs of restraint k of r^-6, per slot. z (S, Nb, 3)."""
    S = z.shape[0]
    out = torch.empty(S, K, device=z.device, dtype=torch.float32)
    if S:
        _air_s_kernel[(S, K)](z.contiguous(), yA, pi, pj, seg, out, z.shape[1], K, BLOCK=block)
    return out


def air_grads(z, yA, pi, pj, seg, c, block=256):
    """sum_p q_p d_p and sum_p z_j x q_p d_p per slot for per-restraint
    coefficients c (S, K) (zero = skip). Returns (S, 6) float32."""
    S, K = c.shape
    out = torch.zeros(S, 6, device=z.device, dtype=torch.float32)
    if S:
        _air_g_kernel[(S, K)](z.contiguous(), yA, pi, pj, seg, c.contiguous(), out,
                              z.shape[1], K, BLOCK=block)
    return out
