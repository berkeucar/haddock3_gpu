"""Internal-consistency test of the TAD integrator (tad.py), independent of CNS.
Written by an AI agent; diagnostic, not a gate.

Validates the multibody dynamics (mass matrix, Coriolis bias, RKN4) by energy
conservation, which no CNS run is needed for:
  (A) zero external force, gamma=0: total kinetic energy must be conserved
      (free multibody motion). Isolates M(q), C(q,u), and the RKN4 scheme.
  (B) full GPU force field (bonded+nonbonded), gamma=0: E_pot + E_kin must be
      conserved to O(h^4) per step.

  t_integ.py WORKDIR MODEL MODE [nsteps] [dt_ps] [mode AB]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import forcefield as FF
from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import tad as TAD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

T = '/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/site-packages/haddock/cns/toppar'
torch.set_num_threads(4)

w = Path(sys.argv[1]) / 'inputs'
m = int(sys.argv[2])
treemode = sys.argv[3]
nsteps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
dt = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4   # ps
which = sys.argv[6] if len(sys.argv) > 6 else 'AB'

psf = sorted(w.glob('*.psf'), key=lambda p: 0 if 'receptor' in p.name else 1)
ff = FF.build([str(p) for p in psf], T)
x = cnsio.read_pdb_coords(w / f'in_{m}.pdb', ff.top.atoms)
assert not np.isnan(x).any()

# tree for the requested stage
sel = TT.Sel(ff.top)
fle = [(1, 15, 'B')]
st = TT.store5(sel, x, ['A', 'B'], fle, treemode)
lab = TT.torsiontop_groups(ff.top, st, ['A', 'B'])
tree = TT.build_tree(ff, lab)
masses = np.asarray(ff.top.atoms.mass, float)
sysm = TAD.TADSystem(tree, masses, device='cpu', dtype=torch.float64)
print(f'system: {len(ff.top)} atoms, {tree.ngroups} groups, {tree.njoints} joints, '
      f'ndof {sysm.ndof}, bases {len(tree.bases)}')

X0 = torch.tensor(x[None], dtype=torch.float64)
quat, com, theta = sysm.setup(X0)

# --- force field ---
nbp, fix = cnsio.read_oplsx(T + '/protein-allhdg5-4.param')
ut, A, B, A14, B14 = FF.lj_tables14(ff.top.atoms.type, nbp, fix)
ti = np.array([ut.index(t.upper()) for t in ff.top.atoms.type])
fft = EN.ForceFieldTorch(ff, A, B, A14, B14, ti)
# fixed pair list at the reference coordinates (short test; motion < 0.1 A)
pairs = fft.pair_list(X0[0], cut=fft.nb.roff + 1.5)
one = torch.ones(len(pairs[0]), dtype=torch.float64)


def potential(x):
    b = fft.bonded(x)
    v, e = fft.nonbonded(x, pairs, one, one)
    return b['bond'] + b['angle'] + b['dihe'] + b['impr'] + v + e


def force_fn_ff(x):
    xr = x.detach().clone().requires_grad_(True)
    E = potential(xr)
    g, = torch.autograd.grad(E.sum(), xr)
    return -g.detach(), E.detach()


def force_fn_zero(x):
    return torch.zeros_like(x), torch.zeros(x.shape[0], dtype=x.dtype)


def run(force_fn, label, seed=0):
    g = torch.Generator().manual_seed(seed)
    # small random generalized velocity u (B, D); scale chosen for mild motion
    u = 0.02 * torch.randn(1, sysm.ndof, generator=g, dtype=torch.float64)
    dq, dc, dth = sysm.ydot_from_u(quat, com, u)
    st = TAD.TADState(quat.clone(), com.clone(), theta.clone(), dq, dc, dth)
    e0 = None
    print(f'\n=== {label}: dt={dt} ps, {nsteps} steps ===')
    print(' step        Epot          Ekin          Etot        drift')
    for s in range(nsteps + 1):
        info = TAD.rkn4_step(sysm, st, dt, force_fn, gamma=0.0, T0=None)
        xx, E, KE = info
        Ep, Ek = float(E[0]), float(KE[0])
        Et = Ep + Ek
        if e0 is None:
            e0 = Et
        if s % max(1, nsteps // 10) == 0 or s == nsteps:
            print(f'{s:5d}  {Ep:13.5f} {Ek:13.5f} {Et:13.5f} {Et - e0:+.3e}')
    return Et - e0, e0


if 'A' in which:
    drift, e0 = run(force_fn_zero, 'A free motion (zero force)')
    print(f'A result: KE drift {drift:+.3e} over {nsteps} steps (should be ~0)')
if 'B' in which:
    drift, e0 = run(force_fn_ff, 'B full force field')
    print(f'B result: Etot drift {drift:+.3e}, |Etot0| {abs(e0):.3e}, '
          f'rel {drift / (abs(e0) + 1e-9):+.2e}')
