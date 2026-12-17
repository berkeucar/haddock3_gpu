"""Fused Triton kernel for the flexref pair-list nonbonded term (vdw + elec).

WRITTEN BY AN AI AGENT AND NOT YET REVIEWED BY A HUMAN. Energy term
(AI-POLICY.md): the formulas are exactly those of
``batch_pot.BatchPotential.nonbonded`` (the readable PyTorch version, itself
checked against energy.py / CNS); this kernel only avoids materialising the
~40 per-pair temporaries of that version in global memory. ``batch_pot`` uses
it on CUDA unless ``H3GPU_NO_TRITON=1``; ``t_triton_nb.py`` compares the two
(on a CPU with ``TRITON_INTERPRET=1``, and on the GPU in every try).

Per pair (b, i, j), d = x_i - x_j (float64 difference, then pair dtype):
  s   = max(r^2, rmin^2)                      (CNS INHIbit cap)
  LJ  = (A s^-3 - B) s^-3,  EL = q_i q_j (x e14 if 1-4) / s
  sw  = 1 (s <= ron^2) | (roff^2-s)^2 (roff^2+2s-3ron^2)/(roff^2-ron^2)^3 | 0 (r^2 >= roff^2)
  w   = 1 (same segment) | kinter (different segments), x valid (padding)
  E   = w (LJ + EL) sw
  dE/ds = w (dLJ/ds + dEL/ds) sw + w (LJ + EL) dsw/ds
  F_i = -2 dE/ds d,  F_j = -F_i     (capped pairs keep the capped-s force, as
                                     the PyTorch version and the CNS binary)
"""
import json
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _seg_add(k1, x1, y1, z1, k2, x2, y2, z2):
    # segmented-sum combine: values of the right operand absorb the left
    # operand's only when both belong to the same run (same key); associative
    # because equal keys are contiguous within a block
    same = k1 == k2
    return (k2, tl.where(same, x1 + x2, x2), tl.where(same, y1 + y2, y2),
            tl.where(same, z1 + z2, z2))


@triton.jit
def _pair_nb_kernel(X, PB, PI, PJ, F14, FIN, VAL, TI, QC, TAB, F, E, PRM, P, N, T,
                    BLOCK: tl.constexpr, ENERGY: tl.constexpr, FORCES: tl.constexpr,
                    HAS_VALID: tl.constexpr, PAIR64: tl.constexpr, SEM: tl.constexpr, SCAN: tl.constexpr,
                    JSIDE: tl.constexpr, CDIE: tl.constexpr = False):
    pid = tl.program_id(0)
    # scalars in the pair dtype (a Python float argument would be float32)
    ron2 = tl.load(PRM)
    roff2 = tl.load(PRM + 1)
    den = tl.load(PRM + 2)
    e14 = tl.load(PRM + 3)
    kinter = tl.load(PRM + 4)
    one = tl.load(PRM + 5)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < P
    b = tl.load(PB + offs, mask=m, other=0).to(tl.int64)
    i = tl.load(PI + offs, mask=m, other=0).to(tl.int64)
    j = tl.load(PJ + offs, mask=m, other=1).to(tl.int64)
    is14 = tl.load(F14 + offs, mask=m, other=0) != 0
    intra = tl.load(FIN + offs, mask=m, other=1) != 0
    ii = (b * N + i) * 3
    jj = (b * N + j) * 3
    # float64 coordinate difference, then the pair dtype (as batch_pot)
    dx = tl.load(X + ii, mask=m, other=0.0) - tl.load(X + jj, mask=m, other=1.0)
    dy = tl.load(X + ii + 1, mask=m, other=0.0) - tl.load(X + jj + 1, mask=m, other=0.0)
    dz = tl.load(X + ii + 2, mask=m, other=0.0) - tl.load(X + jj + 2, mask=m, other=0.0)
    if not PAIR64:
        dx = dx.to(tl.float32)
        dy = dy.to(tl.float32)
        dz = dz.to(tl.float32)
    r2 = dx * dx + dy * dy + dz * dz
    ti = tl.load(TI + i, mask=m, other=0).to(tl.int64)
    tj = tl.load(TI + j, mask=m, other=0).to(tl.int64)
    # TAB rows (T*T, 6): A, B, rmin2, A14, B14, rmin2_14
    t6 = (ti * T + tj) * 6 + tl.where(is14, 3, 0)
    A = tl.load(TAB + t6, mask=m, other=0.0)
    Bc = tl.load(TAB + t6 + 1, mask=m, other=0.0)
    rm2 = tl.load(TAB + t6 + 2, mask=m, other=0.0)
    qq = tl.load(QC + i, mask=m, other=0.0) * tl.load(QC + j, mask=m, other=0.0)
    qq = tl.where(is14, qq * e14, qq)
    w = tl.where(intra, one, kinter)
    if HAS_VALID:
        w = w * tl.load(VAL + offs, mask=m, other=0.0)
    w = tl.where(m, w, 0.0)
    inr = r2 < roff2
    s = tl.maximum(r2, rm2)
    inv = 1.0 / s
    inv3 = inv * inv * inv
    lj = (A * inv3 - Bc) * inv3
    x = roff2 - s
    mid = s > ron2
    sw = tl.where(mid, x * x * (roff2 + 2.0 * s - 3.0 * ron2) / den, one)
    sw = tl.where(inr, sw, 0.0)
    if CDIE:
        # emref (batch_pot elec_mode "cdie_shift"): vdw switched + rmin-capped
        # as above; elec = qq / r * (1 - r^2/roff^2)^2 on the TRUE r^2 (no
        # cap, no switch), zero beyond roff
        r2c = tl.maximum(r2, 1e-12)
        invr = 1.0 / tl.sqrt(r2c)
        u = 1.0 - r2 / roff2
        sh = tl.maximum(u, 0.0)
        sh = sh * sh
        e_el = tl.where(inr, w * qq * invr * sh, 0.0)
        etot = w * lj * sw + e_el
    else:
        el = qq * inv
        e = w * (lj + el)
        etot = e * sw
    if ENERGY:
        if JSIDE:
            tl.store(E + offs, etot.to(tl.float64), mask=m)
        else:     # symmetric list: every pair appears twice
            tl.store(E + offs, (0.5 * etot).to(tl.float64), mask=m)
    if FORCES:
        dlj = (-6.0 * A * inv3 + 3.0 * Bc) * inv3 * inv
        dsw = tl.where(mid & inr, -6.0 * x * (s - ron2) / den, 0.0)
        if CDIE:
            # d/d(r^2) of qq r^-1 (1 - r^2/roff^2)^2 (as batch_pot)
            invu = 1.0 / r2c
            dEdu_el = tl.where(inr, w * qq * (-0.5 * invr * invu * sh
                                              + invr * 2.0 * u * (-1.0 / roff2)), 0.0)
            dEds = w * (dlj * sw + lj * dsw) + dEdu_el
        else:
            dl = -el * inv
            dEds = w * (dlj + dl) * sw + e * dsw
        c = -2.0 * dEds
        fx = c * dx
        fy = c * dy
        fz = c * dz
        # lanes that add to F: in-range pairs, and (with a validity mask) only
        # VALID pairs -- the fixed-capacity padding of to_static is (b=0, i=0,
        # j=1) with zero force; letting those lanes add their zeros made every
        # padding lane hit the same address F[0] (single-address atomic
        # contention, 15-67 ms per call in try 9 vs ~1-4 ms unpadded)
        fm = m
        if HAS_VALID:
            fm = m & (tl.load(VAL + offs, mask=m, other=0.0) != 0)
        # i-side: pairs come in runs of one source atom (build_pairs keeps
        # i = source atom, sorted); sum each run within the block with a
        # segmented scan and add it once (at the run's last lane) instead of
        # one contended atomic per pair. Invalid/masked lanes get unique
        # negative keys so they never join a run.
        if SCAN:
            key = tl.where(m, b * N + i, -1 - offs)
            nxt = offs + 1
            mn = nxt < P
            bn = tl.load(PB + nxt, mask=mn, other=0).to(tl.int64)
            inn = tl.load(PI + nxt, mask=mn, other=0).to(tl.int64)
            keyn = tl.where(mn, bn * N + inn, -2 - offs)
            if HAS_VALID:
                key = tl.where(tl.load(VAL + offs, mask=m, other=0.0) != 0, key, -1 - offs)
                keyn = tl.where(tl.load(VAL + nxt, mask=mn, other=0.0) != 0, keyn, -2 - offs)
            _, sx, sy, sz = tl.associative_scan((key, fx, fy, fz), 0, _seg_add)
            last = (key != keyn) | (tl.arange(0, BLOCK) == BLOCK - 1)
            lm = fm & last
            tl.atomic_add(F + ii, sx, mask=lm, sem=SEM)
            tl.atomic_add(F + ii + 1, sy, mask=lm, sem=SEM)
            tl.atomic_add(F + ii + 2, sz, mask=lm, sem=SEM)
        else:
            tl.atomic_add(F + ii, fx, mask=fm, sem=SEM)
            tl.atomic_add(F + ii + 1, fy, mask=fm, sem=SEM)
            tl.atomic_add(F + ii + 2, fz, mask=fm, sem=SEM)
        if JSIDE:
            tl.atomic_add(F + jj, -fx, mask=fm, sem=SEM)
            tl.atomic_add(F + jj + 1, -fy, mask=fm, sem=SEM)
            tl.atomic_add(F + jj + 2, -fz, mask=fm, sem=SEM)


def nb_params(ron2, roff2, den, e14, kinter, pair_dtype, device):
    """The kernel's scalar block (create it OUTSIDE a CUDA-graph capture)."""
    return torch.tensor([ron2, roff2, den, e14, kinter, 1.0], dtype=pair_dtype).to(device)


# launch configuration (block size, warps, memory semantics of the force
# atomics: only the final sums matter, no thread reads them, so "relaxed" is
# sufficient; Triton's default is "acq_rel"). Chosen by t_kernel_bench.py
# (try 6): with symmetric lists (jside=False, batch_pot.build_pairs) 1024/8/
# relaxed is fastest; jside is passed per call from the pair list.
PAIR_NB_CFG = dict(block=1024, num_warps=8, sem="relaxed", scan=True, jside=True)
if os.environ.get("H3GPU_NB_CFG"):          # e.g. the choice of t_kernel_bench.py
    PAIR_NB_CFG.update(json.loads(os.environ["H3GPU_NB_CFG"]))


def pair_nonbonded(X, pb, pi, pj, is14, intra, valid, ti, qc, tab, T, prm, B, N, pair_dtype,
                   energy=True, forces=True, block=None, num_warps=None, sem=None,
                   scan=None, jside=None, cdie=False):
    """X (B, N, 3) float64; pair arrays (P,); tab (T*T*6,) pair dtype; qc (N,)
    pair dtype; prm = nb_params(...). jside=False: (i, j) and (j, i) are both in
    the list (symmetric list, sorted by i); each pair then adds only to its i
    atom and half its energy. Returns (e_pair (P,) float64 or None, F (B*N, 3) pair dtype or
    None). cdie=True: emref's constant-dielectric shifted electrostatics
    (batch_pot elec_mode "cdie_shift") instead of flexref's rdie switch."""
    P = pb.shape[0]
    dev = X.device
    Xf = X.reshape(-1, 3).contiguous()
    F = torch.zeros(B * N, 3, device=dev, dtype=pair_dtype) if forces else None
    E = torch.empty(P, device=dev, dtype=torch.float64) if energy else None
    if P == 0:
        return E, F
    block = block or PAIR_NB_CFG["block"]
    num_warps = num_warps or PAIR_NB_CFG["num_warps"]
    sem = sem or PAIR_NB_CFG["sem"]
    scan = PAIR_NB_CFG["scan"] if scan is None else scan
    jside = PAIR_NB_CFG["jside"] if jside is None else jside
    dummyf = torch.zeros(1, device=dev, dtype=pair_dtype)
    grid = (triton.cdiv(P, block),)
    _pair_nb_kernel[grid](
        Xf, pb, pi, pj, is14.view(torch.uint8), intra.view(torch.uint8),
        valid if valid is not None else dummyf, ti, qc, tab,
        F if forces else dummyf, E if energy else torch.zeros(1, device=dev, dtype=torch.float64),
        prm, P, N, T,
        BLOCK=block, ENERGY=bool(energy), FORCES=bool(forces), HAS_VALID=valid is not None,
        PAIR64=(pair_dtype == torch.float64), SEM=sem, SCAN=bool(scan), JSIDE=bool(jside),
        CDIE=bool(cdie), num_warps=num_warps)
    return E, F


# ---------------------------------------------------------------------------
# AIR (batch_pot.BatchAIR): per model b and restraint k, over the restraint's
# atom pairs p (contiguous block bounds[k]:bounds[k+1]), d = x_i - x_j
# (float64 difference, then the pair dtype):
#   S_bk = sum_p r_p^-6   (pair-dtype terms, float64 accumulation)
#   forces, given coef_bk = dE/dR * 0.5 S^(-7/6) (computed in PyTorch):
#   F_i += -2 coef r^-8 d,  F_j -= the same
# ---------------------------------------------------------------------------
@triton.jit
def _air_s_kernel(X, PI, PJ, BND, SOUT, N, K, BLOCK: tl.constexpr, PAIR64: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    p0 = tl.load(BND + k)
    p1 = tl.load(BND + k + 1)
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    xb = X + b * N * 3
    for start in range(p0, p1, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < p1
        i = tl.load(PI + offs, mask=m, other=0).to(tl.int64) * 3
        j = tl.load(PJ + offs, mask=m, other=0).to(tl.int64) * 3
        dx = tl.load(xb + i, mask=m, other=1.0) - tl.load(xb + j, mask=m, other=0.0)
        dy = tl.load(xb + i + 1, mask=m, other=0.0) - tl.load(xb + j + 1, mask=m, other=0.0)
        dz = tl.load(xb + i + 2, mask=m, other=0.0) - tl.load(xb + j + 2, mask=m, other=0.0)
        if not PAIR64:
            dx = dx.to(tl.float32)
            dy = dy.to(tl.float32)
            dz = dz.to(tl.float32)
        r2 = dx * dx + dy * dy + dz * dz
        inv2 = 1.0 / r2
        inv6 = inv2 * inv2 * inv2
        acc += tl.where(m, inv6.to(tl.float64), 0.0)
    tl.store(SOUT + b * K + k, tl.sum(acc, axis=0))


@triton.jit
def _air_f_kernel(X, PI, PJ, BND, C, F, N, K, BLOCK: tl.constexpr, PAIR64: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    c = tl.load(C + b * K + k)
    if c != 0.0:
        p0 = tl.load(BND + k)
        p1 = tl.load(BND + k + 1)
        xb = X + b * N * 3
        fb = F + b * N * 3
        for start in range(p0, p1, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < p1
            i = tl.load(PI + offs, mask=m, other=0).to(tl.int64) * 3
            j = tl.load(PJ + offs, mask=m, other=0).to(tl.int64) * 3
            dx = tl.load(xb + i, mask=m, other=1.0) - tl.load(xb + j, mask=m, other=0.0)
            dy = tl.load(xb + i + 1, mask=m, other=0.0) - tl.load(xb + j + 1, mask=m, other=0.0)
            dz = tl.load(xb + i + 2, mask=m, other=0.0) - tl.load(xb + j + 2, mask=m, other=0.0)
            if not PAIR64:
                dx = dx.to(tl.float32)
                dy = dy.to(tl.float32)
                dz = dz.to(tl.float32)
            r2 = dx * dx + dy * dy + dz * dz
            inv2 = 1.0 / r2
            inv6 = inv2 * inv2 * inv2
            q = -2.0 * (c * inv6 * inv2)
            fx = q * dx
            fy = q * dy
            fz = q * dz
            tl.atomic_add(fb + i, fx, mask=m)
            tl.atomic_add(fb + i + 1, fy, mask=m)
            tl.atomic_add(fb + i + 2, fz, mask=m)
            tl.atomic_add(fb + j, -fx, mask=m)
            tl.atomic_add(fb + j + 1, -fy, mask=m)
            tl.atomic_add(fb + j + 2, -fz, mask=m)


def air_sums(X, pi, pj, bounds, K, pair_dtype, block=256):
    """S (B, K) float64 = per-model, per-restraint sum of r^-6."""
    B, N = X.shape[0], X.shape[1]
    out = torch.empty(B, K, device=X.device, dtype=torch.float64)
    _air_s_kernel[(B, K)](X.contiguous(), pi, pj, bounds, out, N, K, BLOCK=block,
                          PAIR64=(pair_dtype == torch.float64), num_warps=4)
    return out


def air_forces(X, pi, pj, bounds, coef, K, pair_dtype, block=256):
    """Forces (B*N, 3) in the pair dtype; coef (B, K) pair dtype."""
    B, N = X.shape[0], X.shape[1]
    F = torch.zeros(B * N, 3, device=X.device, dtype=pair_dtype)
    _air_f_kernel[(B, K)](X.contiguous(), pi, pj, bounds, coef.contiguous(), F, N, K,
                          BLOCK=block, PAIR64=(pair_dtype == torch.float64), num_warps=4)
    return F


# ---------------------------------------------------------------------------
# AIR as tiles: restraint k's pairs are the product sel1_k x sel2_k
# (energy.AIR builds them with meshgrid), so a program (model b, restraint k)
# loops over [BI x BJ] tiles of sel1 x sel2: same per-pair arithmetic as
# _air_s_kernel / _air_f_kernel, but the force on each sel1 atom is reduced
# over the tile row and on each sel2 atom over the tile column in registers,
# so atomics are per atom and tile, not per pair (scattered per-pair atomics
# were the cost of the pair-list kernels, try 6).
# ---------------------------------------------------------------------------
@triton.jit
def _air_tile_kernel(X, S1, S2, N1, N2, C, SOUT, F, N, K, M1, M2,
                     BI: tl.constexpr, BJ: tl.constexpr, FORCES: tl.constexpr,
                     PAIR64: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    n1 = tl.load(N1 + k)
    n2 = tl.load(N2 + k)
    xb = X + b * N * 3
    if FORCES:
        c = tl.load(C + b * K + k)
        go = c != 0.0
    else:
        go = n1 > 0
    if go:
        acc = tl.zeros([BI, BJ], dtype=tl.float64)
        for i0 in range(0, n1, BI):
            ri = i0 + tl.arange(0, BI)
            mi = ri < n1
            ii = tl.load(S1 + k * M1 + ri, mask=mi, other=0).to(tl.int64) * 3
            xi = tl.load(xb + ii, mask=mi, other=0.0)
            yi = tl.load(xb + ii + 1, mask=mi, other=0.0)
            zi = tl.load(xb + ii + 2, mask=mi, other=0.0)
            fxi = tl.zeros([BI], dtype=tl.float64)
            fyi = tl.zeros([BI], dtype=tl.float64)
            fzi = tl.zeros([BI], dtype=tl.float64)
            for j0 in range(0, n2, BJ):
                rj = j0 + tl.arange(0, BJ)
                mj = rj < n2
                jj = tl.load(S2 + k * M2 + rj, mask=mj, other=0).to(tl.int64) * 3
                m2 = mi[:, None] & mj[None, :]
                dx = xi[:, None] - tl.load(xb + jj, mask=mj, other=1.0)[None, :]
                dy = yi[:, None] - tl.load(xb + jj + 1, mask=mj, other=0.0)[None, :]
                dz = zi[:, None] - tl.load(xb + jj + 2, mask=mj, other=0.0)[None, :]
                if not PAIR64:
                    dx = dx.to(tl.float32)
                    dy = dy.to(tl.float32)
                    dz = dz.to(tl.float32)
                r2 = tl.where(m2, dx * dx + dy * dy + dz * dz, 1.0)
                inv2 = 1.0 / r2
                inv6 = inv2 * inv2 * inv2
                if FORCES:
                    q = tl.where(m2, -2.0 * (c * inv6 * inv2), 0.0)
                    fx = q * dx
                    fy = q * dy
                    fz = q * dz
                    fxi += tl.sum(fx, axis=1).to(tl.float64)
                    fyi += tl.sum(fy, axis=1).to(tl.float64)
                    fzi += tl.sum(fz, axis=1).to(tl.float64)
                    fb = F + b * N * 3
                    tl.atomic_add(fb + jj, -tl.sum(fx, axis=0), mask=mj, sem="relaxed")
                    tl.atomic_add(fb + jj + 1, -tl.sum(fy, axis=0), mask=mj, sem="relaxed")
                    tl.atomic_add(fb + jj + 2, -tl.sum(fz, axis=0), mask=mj, sem="relaxed")
                else:
                    acc += tl.where(m2, inv6.to(tl.float64), 0.0)
            if FORCES:
                fb = F + b * N * 3
                tl.atomic_add(fb + ii, fxi.to(F.dtype.element_ty), mask=mi, sem="relaxed")
                tl.atomic_add(fb + ii + 1, fyi.to(F.dtype.element_ty), mask=mi, sem="relaxed")
                tl.atomic_add(fb + ii + 2, fzi.to(F.dtype.element_ty), mask=mi, sem="relaxed")
        if not FORCES:
            tl.store(SOUT + b * K + k, tl.sum(tl.sum(acc, axis=1), axis=0))


def air_tiles(X, sel, K, pair_dtype, coef=None, BI=32, BJ=64):
    """sel = (S1 (K, M1), S2 (K, M2), n1 (K,), n2 (K,)) int32 device tensors.
    coef None -> S (B, K) float64 (sum of r^-6); else forces (B*N, 3)."""
    B, N = X.shape[0], X.shape[1]
    S1, S2, n1, n2 = sel
    Xc = X.contiguous()
    p64 = pair_dtype == torch.float64
    if coef is None:
        out = torch.zeros(B, K, device=X.device, dtype=torch.float64)
        _air_tile_kernel[(B, K)](Xc, S1, S2, n1, n2, out, out, out, N, K, S1.shape[1],
                                 S2.shape[1], BI=BI, BJ=BJ, FORCES=False, PAIR64=p64,
                                 num_warps=4)
        return out
    F = torch.zeros(B * N, 3, device=X.device, dtype=pair_dtype)
    _air_tile_kernel[(B, K)](Xc, S1, S2, n1, n2, coef.contiguous(), F, F, N, K, S1.shape[1],
                             S2.shape[1], BI=BI, BJ=BJ, FORCES=True, PAIR64=p64, num_warps=4)
    return F
