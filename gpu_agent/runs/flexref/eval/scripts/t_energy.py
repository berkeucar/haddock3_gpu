"""Compare flexref/gpu/energy.py with CNS probe output (probe_energy.inp).
Written by an AI agent; diagnostic, not a gate."""
import sys
import re
import numpy as np
import torch
from haddock.modules.refinement.flexref.gpu import forcefield as F
from haddock.modules.refinement.flexref.gpu import energy as E
from haddock.modules.sampling.rigidbody.gpu import cnsio

T = '/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/site-packages/haddock/cns/toppar'
pdb = sys.argv[1] if len(sys.argv) > 1 else 'flexref_1.pdb'
out = sys.argv[2] if len(sys.argv) > 2 else 'probe_energy.out'
grad = sys.argv[3] if len(sys.argv) > 3 else 'grad_nball.txt'
torch.set_num_threads(4)
ff = F.build(['receptor_rechain_haddock.psf', 'peptide_rechain_haddock.psf'], T)
nb, fix = cnsio.read_oplsx(T + '/protein-allhdg5-4.param')
ut, A, B, A14, B14 = F.lj_tables14(ff.top.atoms.type, nb, fix)
ti = np.array([ut.index(t.upper()) for t in ff.top.atoms.type])
fft = E.ForceFieldTorch(ff, A, B, A14, B14, ti)
x = cnsio.read_pdb_coords(pdb, ff.top.atoms)
assert not np.isnan(x).any()
X = torch.tensor(x[None], requires_grad=True)
cns = {}
for line in open(out):
    f = line.split()
    if f and f[0] in ('BONDED', 'NBALL', 'NBINTRA', 'NBINTER'):
        cns[f[0]] = [float(v) for v in f[1:]]
b = fft.bonded(X)
print('bond  %.6f cns %.6f' % (b['bond'].item(), cns['BONDED'][0]))
print('angle %.6f cns %.6f' % (b['angle'].item(), cns['BONDED'][1]))
print('impr  %.6f cns %.6f' % (b['impr'].item(), cns['BONDED'][2]))
print('dihe  %.6f cns %.6f' % (b['dihe'].item(), cns['BONDED'][3]))
pairs = fft.pair_list(X[0])
seg = fft.seg
i, j, _ = pairs
inter = torch.as_tensor(seg[i.numpy()] != seg[j.numpy()])
one = torch.ones(len(i), dtype=torch.float64)
v, e = fft.nonbonded(X, pairs, one, one)
print('NBALL   vdw %.6f cns %.6f  elec %.6f cns %.6f' % (v.item(), cns['NBALL'][0], e.item(), cns['NBALL'][1]))
g, = torch.autograd.grad(v + e, X)
w = (~inter).double()
v2, e2 = fft.nonbonded(X, pairs, w, w)
print('NBINTRA vdw %.6f cns %.6f  elec %.6f cns %.6f' % (v2.item(), cns['NBINTRA'][0], e2.item(), cns['NBINTRA'][1]))
w = inter.double()
v3, e3 = fft.nonbonded(X, pairs, w, w)
print('NBINTER vdw %.6f cns %.6f  elec %.6f cns %.6f' % (v3.item(), cns['NBINTER'][0], e3.item(), cns['NBINTER'][1]))
G = np.loadtxt(grad)[:, 1:]
d = np.abs(g[0].numpy() - G)
print('grad NBALL: max abs diff %.3e, max |g| %.3e, rms diff %.3e' % (d.max(), np.abs(G).max(), np.sqrt((d ** 2).mean())))
