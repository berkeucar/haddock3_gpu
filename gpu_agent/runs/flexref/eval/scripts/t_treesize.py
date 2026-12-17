"""Diagnostic (AI-written): torsion-tree sizes per stage tree on a dev pair."""
import sys, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import try_dev as TD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT, batch_tad as BT
from haddock.modules.refinement.flexref.gpu import md as MD
import torch
a = types.SimpleNamespace(pair=sys.argv[1], work=sys.argv[2], models=0)
TD.refuse_validation(a.pair)
PAR, rbp, work, params, names, seeds, run = TD.setup(a)
gt, models, X0, fle, st = TD.load(a, PAR, work, params, names)
sel = TT.Sel(gt.ff.top)
print(a.pair, "atoms", X0.shape[1], "models", len(models), "fle", fle)
nB = int(sys.argv[3]) if len(sys.argv) > 3 else 16
for tree in ("fle", "side", "back"):
    trees = []
    for b in range(nB):
        s5 = TT.store5(sel, X0[b], ["A", "B"], fle, tree)
        lab = TT.torsiontop_groups(gt.ff.top, s5, ["A", "B"])
        trees.append(TT.build_tree(gt.ff, lab))
    tb = BT.TADBatch(trees, np.full(X0.shape[1], MD.SAPROTOCOL_MASS))
    G = [t.ngroups for t in trees]; nb = [len(t.bases) for t in trees]
    nj = [t.njoints for t in trees]; dep = [int(t.depth().max()) for t in trees]
    nnz = float(tb.anc.sum()) / nB
    print(f"{tree}: G {min(G)}-{max(G)} nb {min(nb)}-{max(nb)} nj {min(nj)}-{max(nj)} "
          f"depth {min(dep)}-{max(dep)} padded D={tb.ndof_total} Gpad={tb.G} "
          f"nnz(anc)/model {nnz:.0f} dense D*G {tb.ndof_total*tb.G} levels {len(tb.levels)}")
