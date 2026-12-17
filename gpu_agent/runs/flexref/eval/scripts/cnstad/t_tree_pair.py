"""Compare tad_topology trees with the CNS tree dumps of mk_topo_run.py for
any dev pair (fle segments from the pair's parameters). AI-written,
diagnostic.   t_tree_pair.py PAIR WORKDIR MODEL"""
import sys
from pathlib import Path
import numpy as np
from haddock.modules.refinement.flexref.gpu import forcefield as F, tad_topology as TT
from haddock.modules.refinement.flexref.gpu import parity as P
from haddock.modules.sampling.rigidbody.gpu import cnsio
import cnstree

pair, w, m = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
params, names, seeds = P.setup(pair, w)
d = w / 'inputs'
ff = F.build([d / n for n in names["psf"]], str(P.TOPPAR))
x = cnsio.read_pdb_coords(d / f'in_{m}.pdb', ff.top.atoms)
sel = TT.Sel(ff.top)
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
dumps = cnstree.joints((d / f'topo_{m}.out').read_text())
ok = True
for k, mode in enumerate(('fle', 'side', 'back')):
    st = TT.store5(sel, x, ['A', 'B'], fle, mode)
    tr = TT.build_tree(ff, TT.torsiontop_groups(ff.top, st, ['A', 'B']))
    mine = set(tuple(sorted((int(a) + 1, int(b) + 1))) for a, b in zip(tr.j_in, tr.j_out) if a >= 0)
    c = dumps[k]['joints']
    same = mine == c
    ok &= same
    print(mode, 'groups', tr.ngroups, 'joints', tr.njoints, 'cut', [(a + 1, b + 1) for a, b in tr.cut],
          'cns joints', len(c), 'IDENTICAL' if same else
          f'DIFF only-gpu {sorted(mine - c)[:10]} only-cns {sorted(c - mine)[:10]}')
print("TREES IDENTICAL" if ok else "TREES DIFFER")
