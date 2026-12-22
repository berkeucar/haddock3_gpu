"""Timing probe of the single-model flexref TAD path (CPU torch, fp64).
Written by an AI agent; diagnostic only. Measures per-TAD-step cost by stage
tree so a full-length CPU run (and the GPU batching need) can be estimated.

  t_time.py WORKDIR [MODEL] [PAIR] [nsteps] [threads]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import schedule as SCH
from haddock.modules.refinement.flexref.gpu import tad as TAD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

work = Path(sys.argv[1])
model = int(sys.argv[2]) if len(sys.argv) > 2 else 1
pair = sys.argv[3] if len(sys.argv) > 3 else "PeNi4_vs_ompC_ATCC_25922"
nsteps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 4)

params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
x = cnsio.read_pdb_coords(d / f"in_{model}.pdb", ff.top.atoms)
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
sel = TT.Sel(ff.top)
cdih = EN.CDIH([], [], [], [], device="cpu", dtype=torch.float64)
pot = EM.MDPotential(gt.fft, gt.air, cdih, device="cpu", dtype=torch.float64)
active = gt.active(seeds[model])
sched = SCH.build_schedule(params, nfle=nfle)
masses = np.full(len(ff.top.atoms.mass), MD.SAPROTOCOL_MASS)
X = torch.as_tensor(x, dtype=torch.float64)[None]

tot_steps = {}
for st in sched:
    tot_steps[st.tree] = tot_steps.get(st.tree, 0) + sum(c.nstep for c in st.cycles)
print("schedule steps per tree:", tot_steps)

for st in sched[:1] + sched[2:]:
    tree, _ = MD.build_tree(ff, sel, x, ["A", "B"], fle, st.tree)
    sysm = TAD.TADSystem(tree, masses, device="cpu", dtype=torch.float64)
    cyc = [c.__class__(**{**c.__dict__, "nstep": nsteps}) for c in st.cycles[:1]]
    t0 = time.time()
    stream = MD.VelocityStream.for_model(seeds[model], params, len(active))
    MD.run_stage(sysm, pot, active, X, st.t_init, cyc, MD.SAPROTOCOL_FBETA,
                 stream=stream, bonds=ff.top.bonds)
    dt = (time.time() - t0) / nsteps
    print(f"{st.name:9s} tree {st.tree:4s} ngroups {tree.ngroups:4d} ndof {sysm.ndof}: "
          f"{dt:.3f} s/step -> {dt*tot_steps[st.tree]/len([s for s in sched if s.tree==st.tree]):.0f} s/stage")

pairs, intra = pot.pairs_for(X[0])
sc = MD._scales(sched[-1].cycles[-1])
t0 = time.time()
for _ in range(10):
    xr = X.clone().requires_grad_(True)
    e = pot.energy(xr, pairs, intra, active, sc)
    torch.autograd.grad(e.sum(), xr)
print(f"force eval: {(time.time()-t0)/10:.3f} s")
