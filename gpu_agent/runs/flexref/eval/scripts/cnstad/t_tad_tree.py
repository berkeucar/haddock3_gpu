"""TADBatchTree (prefix-sum tree sums) vs TADBatchFast (dense 0/1 products),
same trees, same states (AI-written test). Usage:
  t_tad_tree.py PAIR WORK NB [device]
Compares, per stage tree (fle/side/back), on NB dev seletop models with random
torsions/velocities/forces: _anc_sum/_sub_sum on random data, mass matrix,
accelerations, and 20 RKN4 steps (positions). Prints TAD TREE PASS/FAIL."""
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import try_dev as TD  # noqa: E402
from haddock.modules.refinement.flexref.gpu import batch_tad as BT  # noqa: E402
from haddock.modules.refinement.flexref.gpu import md as MD  # noqa: E402
from haddock.modules.refinement.flexref.gpu import tad_topology as TT  # noqa: E402
from haddock.modules.refinement.flexref.gpu.tad import TADState, rkn4_step  # noqa: E402

a = types.SimpleNamespace(pair=sys.argv[1], work=sys.argv[2], models=0)
nB = int(sys.argv[3])
dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
TD.refuse_validation(a.pair)
PAR, rbp, work, params, names, seeds, run = TD.setup(a)
gt, models, X0, fle, st = TD.load(a, PAR, work, params, names)
sel = TT.Sel(gt.ff.top)
masses = np.full(X0.shape[1], MD.SAPROTOCOL_MASS)
ok = True


def rel(x, y):
    return float((x - y).abs().max() / y.abs().max().clamp(min=1e-300))


for tree in ("fle", "side", "back"):
    trees = []
    for b in range(nB):
        s5 = TT.store5(sel, X0[b], ["A", "B"], fle, tree)
        trees.append(TT.build_tree(gt.ff, TT.torsiontop_groups(gt.ff.top, s5, ["A", "B"])))
    A = BT.TADBatchFast(trees, masses, device=dev)
    Bt = BT.TADBatchTree(trees, masses, device=dev)
    X = torch.as_tensor(X0[:nB], device=dev)
    g = torch.Generator(device=dev).manual_seed(1)
    # tree sums on random data
    xd = torch.randn(nB, A.ndof_total, 6, device=dev, dtype=torch.float64, generator=g) * A.vmask[..., None]
    wg = torch.randn(nB, A.G, 36, device=dev, dtype=torch.float64, generator=g)
    wg[:, -1] = 0.0
    e_anc = rel(Bt._anc_sum(xd), A._anc_sum(xd))
    e_sub = rel(Bt._sub_sum(wg), A._sub_sum(wg))
    # mass matrix + accelerations at random torsions
    out = []
    for sysb in (A, Bt):
        quat, com, theta = sysb.setup(X)
        th = theta + 0.3 * torch.randn(theta.shape, device=dev, dtype=theta.dtype,
                                       generator=torch.Generator(device=dev).manual_seed(2)) * sysb.jvalid
        R, t, aa, u = sysb.frames(quat, com, th)
        x = sysb.coords(R, t)
        S = sysb.motion_subspace(aa, u)
        Ig = sysb.inertias(x)
        M = sysb.mass_matrix(Ig, S)
        qd = torch.randn(nB, sysb.ndof_total, device=dev, dtype=torch.float64,
                         generator=torch.Generator(device=dev).manual_seed(3)) * sysb.vmask
        F = torch.randn(x.shape, device=dev, dtype=torch.float64,
                        generator=torch.Generator(device=dev).manual_seed(4)) * 10
        acc, KE = sysb.accelerations(x, S, qd, Ig, F, gamma=0.1, T0=300.0)
        # 20 RKN4 steps with a harmonic restoring force (deterministic)
        x0c = x.clone()
        state = TADState(quat.clone(), com.clone(), th.clone(),
                         *sysb.ydot_from_u(quat, com, 0.05 * qd))

        def force_fn(xx):
            return -1.0 * (xx - x0c), None
        t0 = time.time()
        for _ in range(20):
            rkn4_step(sysb, state, 0.002, force_fn, gamma=0.1, T0=300.0)
        Rf, tf, _, _ = sysb.frames(*state.y)
        out.append((M, acc, KE, sysb.coords(Rf, tf), time.time() - t0))
    eM, eA, eK = rel(out[1][0], out[0][0]), rel(out[1][1], out[0][1]), rel(out[1][2], out[0][2])
    eX = float((out[1][3] - out[0][3]).abs().max())
    good = max(e_anc, e_sub, eM, eA, eK) < 1e-9 and eX < 1e-8
    ok &= good
    print(f"{tree}: D={A.ndof_total} G={A.G} anc {e_anc:.1e} sub {e_sub:.1e} M {eM:.1e} "
          f"acc {eA:.1e} KE {eK:.1e} | 20 steps max|dx| {eX:.1e} A | time fast "
          f"{out[0][4]:.2f}s tree {out[1][4]:.2f}s {'ok' if good else 'FAIL'}", flush=True)
print("TAD TREE PASS" if ok else "TAD TREE FAIL")
