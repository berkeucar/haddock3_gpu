"""Compare tad_topology trees with the CNS tree dumps of mk_topo_run.py.
Written by an AI agent; diagnostic.   t_tree.py WORKDIR MODEL"""
import sys
from pathlib import Path
import numpy as np
from haddock.modules.refinement.flexref.gpu import forcefield as F, tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio
import cnstree

T = '/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/site-packages/haddock/cns/toppar'
w, m = Path(sys.argv[1]) / 'inputs', int(sys.argv[2])
psf = sorted(w.glob('*.psf'), key=lambda p: 0 if 'receptor' in p.name else 1)
ff = F.build(psf, T)
x = cnsio.read_pdb_coords(w / f'in_{m}.pdb', ff.top.atoms)
sel = TT.Sel(ff.top)
fle = [(1, 15, 'B')]
dumps = cnstree.joints((w / f'topo_{m}.out').read_text())
ok = True
for k, mode in enumerate(('fle', 'side', 'back')):
    st = TT.store5(sel, x, ['A', 'B'], fle, mode)
    lab = TT.torsiontop_groups(ff.top, st, ['A', 'B'])
    tr = TT.build_tree(ff, lab)
    mine = set(tuple(sorted((int(a) + 1, int(b) + 1))) for a, b in zip(tr.j_in, tr.j_out) if a >= 0)
    c = dumps[k]['joints']
    print(mode, 'groups', tr.ngroups, 'joints', tr.njoints, 'cut', len(tr.cut), 'cns joints', len(c),
          'mine-cns', sorted(mine - c)[:10], 'cns-mine', sorted(c - mine)[:10])
    ok &= mine == c
print('IDENTICAL' if ok else 'DIFFERENT')
