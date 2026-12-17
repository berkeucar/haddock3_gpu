"""Diagnostic (AI-written): smallest eigenvalue / Cholesky of the TAD mass
matrix per model and tree at the seletop start coordinates; for a failing model
print the dofs/groups of the problematic minor."""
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
idx = [int(x) for x in sys.argv[3].split(",")]
trees_k = sys.argv[4].split(",") if len(sys.argv) > 4 else ["fle", "side", "back"]
atoms = gt.ff.top.atoms
for tree in trees_k:
    for b in idx:
        s5 = TT.store5(sel, X0[b], ["A", "B"], fle, tree)
        tr = TT.build_tree(gt.ff, TT.torsiontop_groups(gt.ff.top, s5, ["A", "B"]))
        sysb = BT.TADBatchFast([tr], np.full(X0.shape[1], MD.SAPROTOCOL_MASS))
        X = torch.as_tensor(X0[b:b + 1])
        quat, com, theta = sysb.setup(X)
        R, t, aa, u = sysb.frames(quat, com, theta)
        S = sysb.motion_subspace(aa, u)
        Ig = sysb.inertias(sysb.coords(R, t))
        M = sysb.mass_matrix(Ig, S)[0]
        L, info = torch.linalg.cholesky_ex(M)
        ev = torch.linalg.eigvalsh(M)
        print(f"{tree} model idx {b}: D={M.shape[0]} groups {tr.ngroups} chol info {int(info)} "
              f"eig min {float(ev[0]):.3e} max {float(ev[-1]):.3e}", flush=True)
        if float(ev[0]) < 1e-3:
            w, V = torch.linalg.eigh(M)
            v = V[:, 0]
            top = torch.argsort(v.abs(), descending=True)[:6]
            nb = len(tr.bases)
            joints = [g for g in tr.order if tr.parent[g] >= 0]
            for d_ in top.tolist():
                if d_ < 6 * nb:
                    print(f"   dof {d_} (base) |v| {float(v[d_].abs()):.3f}")
                    continue
                g = joints[d_ - 6 * nb]
                mem = np.nonzero(tr.group == g)[0]
                kids = [h for h in range(tr.ngroups) if tr.parent[h] == g]
                print(f"   dof {d_} joint group {g} |v| {float(v[d_].abs()):.3f} M_dd {float(M[d_, d_]):.3e} "
                      f"axis {tr.j_in[g]}:{str(atoms.name[tr.j_in[g]]).strip()} -> {tr.j_out[g]}:"
                      f"{str(atoms.name[tr.j_out[g]]).strip()} parent {tr.parent[g]} children {kids} "
                      f"members {[(int(i), str(atoms.name[i]).strip()) for i in mem[:10]]} resid "
                      f"{sorted(set(str(atoms.resid[i]).strip() for i in mem)) if hasattr(atoms, 'resid') else ''} "
                      f"seg {sorted(set(str(atoms.segid[i]).strip() for i in mem)) if hasattr(atoms, 'segid') else ''}")
        if int(info) > 0 or float(ev[0]) <= 0:
            # groups with (near) zero inertia about their joint axis
            nb = len(tr.bases)
            joints = [g for g in tr.order if tr.parent[g] >= 0]
            d = M.diagonal()
            for k, g in enumerate(joints):
                dd = float(d[6 * nb + k])
                if dd < 1e-6 * float(d.max()) or 6 * nb + k + 1 == int(info):
                    mem = np.nonzero(tr.group == g)[0]
                    print(f"   joint slot {k} group {g} M_dd {dd:.3e} parent {tr.parent[g]} "
                          f"j_in {tr.j_in[g]} {atoms.name[tr.j_in[g]]} j_out {tr.j_out[g]} "
                          f"{atoms.name[tr.j_out[g]]} members {[(int(i), str(atoms.name[i]).strip(), str(atoms.resname[i]).strip() if hasattr(atoms,'resname') else '') for i in mem[:8]]}")
