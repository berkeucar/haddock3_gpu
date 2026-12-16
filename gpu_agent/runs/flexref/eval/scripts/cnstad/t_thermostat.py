"""Physics check of the TAD thermostat + Maxwell velocity init (tad.py).
Written by an AI agent; diagnostic, not a gate. Needs NO CNS run and NO GPU.

CNS holds the bath temperature during `dyna tors` with `tcoupling` (friction
fbeta). The GPU equivalent is the acceleration term -gamma(1-T0/T) u with
gamma=fbeta (tad.py). Initial velocities are Maxwell at the bath T
(tad.maxwell_u). This checks, with the full GPU force field (no CNS):
  (1) equipartition: a Maxwell draw at T0 has instantaneous T ~ T0 (mean over
      draws -> T0; per-draw scatter ~ sqrt(2/ndof)).
  (2) thermostat HOLDS: start at T0, the running-mean T stays near T0.
  (3) thermostat HEATS: start cold (T~0), T rises toward T0.
  (4) thermostat COOLS: start hot (T=k*T0), T falls toward T0.

  t_thermostat.py WORKDIR MODEL [bath_K] [fbeta] [dt_ps] [nsteps]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import forcefield as FF
from haddock.modules.refinement.flexref.gpu import tad as TAD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

T = "/projects/btl_scratch/bucar/.conda/envs_dir/docking/lib/python3.11/site-packages/haddock/cns/toppar"
torch.set_num_threads(4)

w = Path(sys.argv[1]) / "inputs"
m = int(sys.argv[2])
bath = float(sys.argv[3]) if len(sys.argv) > 3 else 1000.0
fbeta = float(sys.argv[4]) if len(sys.argv) > 4 else 100.0
dt = float(sys.argv[5]) if len(sys.argv) > 5 else 0.002       # ps (tadfactor 1)
nsteps = int(sys.argv[6]) if len(sys.argv) > 6 else 200

psf = sorted(w.glob("*.psf"), key=lambda p: 0 if "receptor" in p.name else 1)
ff = FF.build([str(p) for p in psf], T)
x = cnsio.read_pdb_coords(w / f"in_{m}.pdb", ff.top.atoms)
sel = TT.Sel(ff.top)
st = TT.store5(sel, x, ["A", "B"], [(1, 15, "B")], "back")
lab = TT.torsiontop_groups(ff.top, st, ["A", "B"])
tree = TT.build_tree(ff, lab)
masses = np.asarray(ff.top.atoms.mass, float)
sysm = TAD.TADSystem(tree, masses, device="cpu", dtype=torch.float64)
X0 = torch.tensor(x[None], dtype=torch.float64)
quat, com, theta = sysm.setup(X0)
print(f"system: {len(ff.top)} atoms, ndof {sysm.ndof}, bath {bath} K, "
      f"fbeta {fbeta} ps^-1, dt {dt} ps")

# full force field (fixed pair list; short runs, mild motion)
nbp, fix = cnsio.read_oplsx(T + "/protein-allhdg5-4.param")
ut, A, B, A14, B14 = FF.lj_tables14(ff.top.atoms.type, nbp, fix)
ti = np.array([ut.index(t.upper()) for t in ff.top.atoms.type])
fft = EN.ForceFieldTorch(ff, A, B, A14, B14, ti)
pairs = fft.pair_list(X0[0], cut=fft.nb.roff + 1.5)
one = torch.ones(len(pairs[0]), dtype=torch.float64)


def force_fn(xx):
    xr = xx.detach().clone().requires_grad_(True)
    b = fft.bonded(xr)
    v, e = fft.nonbonded(xr, pairs, one, one)
    E = b["bond"] + b["angle"] + b["dihe"] + b["impr"] + v + e
    (g,) = torch.autograd.grad(E.sum(), xr)
    return -g.detach(), E.detach()


def T_of_KE(KE):
    return 2.0 * KE / (sysm.ndof * TAD.KBOLTZ)


# --- (1) equipartition of the Maxwell draw ---
R, t, a, u = sysm.frames(quat, com, theta)
xx = sysm.coords(R, t)
S = sysm.motion_subspace(a, u)
Ig = sysm.inertias(xx)
g = torch.Generator().manual_seed(0)
Ts = []
for _ in range(64):
    uu = TAD.maxwell_u(sysm, Ig, S, bath, generator=g)
    M = sysm.mass_matrix(Ig, S)
    KE = 0.5 * (uu[:, None, :] @ M @ uu[..., None])[:, 0, 0] / TAD.KCAL
    Ts.append(float(T_of_KE(KE)[0]))
Ts = np.array(Ts)
print(f"\n(1) Maxwell draw at {bath} K: mean T {Ts.mean():.1f} K, "
      f"sd {Ts.std():.1f} (expect ~{bath*np.sqrt(2/sysm.ndof):.0f}), "
      f"{'PASS' if abs(Ts.mean()-bath) < 3*Ts.std()/np.sqrt(len(Ts)) else 'CHECK'}")


def run(T_init, label):
    gg = torch.Generator().manual_seed(1)
    R, t, a, u = sysm.frames(quat, com, theta)
    xx = sysm.coords(R, t)
    S = sysm.motion_subspace(a, u)
    Ig = sysm.inertias(xx)
    if T_init <= 0:
        uu = torch.zeros(1, sysm.ndof, dtype=torch.float64)
    else:
        uu = TAD.maxwell_u(sysm, Ig, S, T_init, generator=gg)
    dq, dc, dth = sysm.ydot_from_u(quat, com, uu)
    stt = TAD.TADState(quat.clone(), com.clone(), theta.clone(), dq, dc, dth)
    temps = []
    for s in range(nsteps):
        info = TAD.rkn4_step(sysm, stt, dt, force_fn, gamma=fbeta, T0=bath)
        _, _, KE = info
        temps.append(float(T_of_KE(KE)[0]))
    temps = np.array(temps)
    tail = temps[nsteps // 2:]
    print(f"    {label}: T0_init {T_init:7.1f} -> step0 {temps[0]:7.1f}, "
          f"min {temps.min():7.1f}, max {temps.max():7.1f}, "
          f"2nd-half mean {tail.mean():7.1f} +- {tail.std():.1f} K")
    return tail.mean()


print(f"\n(2-4) thermostat with full force field, {nsteps} steps:")
h = run(bath, "(2) hold ")
he = run(1.0, "(3) heat ")
co = run(5.0 * bath, "(4) cool ")
tol = 0.25 * bath
print(f"\nbath {bath} K, tolerance +-{tol:.0f} K on the 2nd-half mean:")
for lab, v in (("hold", h), ("heat", he), ("cool", co)):
    print(f"    {lab}: {v:.1f} K  {'PASS' if abs(v - bath) < tol else '** CHECK **'}")
