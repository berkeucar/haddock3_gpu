"""Diagnostic (AI-written): is a Jacobi-scaled fp32 Cholesky + fp64 iterative
refinement as accurate as the fp64 Cholesky solve for real TAD mass matrices?"""
import sys, types
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import try_dev as TD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT, batch_tad as BT
from haddock.modules.refinement.flexref.gpu import md as MD
a = types.SimpleNamespace(pair=sys.argv[1], work=sys.argv[2], models=0)
TD.refuse_validation(a.pair)
PAR, rbp, work, params, names, seeds, run = TD.setup(a)
gt, models, X0, fle, st = TD.load(a, PAR, work, params, names)
sel = TT.Sel(gt.ff.top)
nB = int(sys.argv[3])
for tree in ("fle", "side", "back"):
    trees = []
    for b in range(nB):
        s5 = TT.store5(sel, X0[b], ["A", "B"], fle, tree)
        trees.append(TT.build_tree(gt.ff, TT.torsiontop_groups(gt.ff.top, s5, ["A", "B"])))
    sysb = BT.TADBatchFast(trees, np.full(X0.shape[1], MD.SAPROTOCOL_MASS))
    X = torch.as_tensor(X0[:nB])
    quat, com, theta = sysb.setup(X)
    torch.manual_seed(0)
    theta = theta + 0.3 * torch.randn_like(theta) * sysb.jvalid
    R, t, aa, u = sysb.frames(quat, com, theta)
    S = sysb.motion_subspace(aa, u)
    Ig = sysb.inertias(sysb.coords(R, t))
    M = sysb.mass_matrix(Ig, S)
    tau = torch.randn(nB, M.shape[1], dtype=M.dtype) * sysb.vmask
    L = torch.linalg.cholesky(M)
    x64 = torch.cholesky_solve(tau[..., None], L)[..., 0]
    d = M.diagonal(dim1=-2, dim2=-1).rsqrt()
    Ms = M * d[:, :, None] * d[:, None, :]
    cond = torch.linalg.cond(M).max().item(); conds = torch.linalg.cond(Ms).max().item()
    L32 = torch.linalg.cholesky(Ms.float())
    def solve32(r):
        return (torch.cholesky_solve((r * d).float()[..., None], L32)[..., 0].double() * d)
    x = solve32(tau)
    errs = []
    for it in range(4):
        e = ((x - x64).norm(dim=-1) / x64.norm(dim=-1)).max().item()
        errs.append(e)
        r = tau - (M @ x[..., None])[..., 0]
        x = x + solve32(r)
    print(f"{tree}: D={M.shape[1]} cond(M) {cond:.2e} cond(scaled) {conds:.2e} "
          f"rel err vs fp64 after 0..3 refinements: " + " ".join(f"{e:.1e}" for e in errs))
