"""Fused Triton pair kernel (kernels_triton.pair_nonbonded) vs the PyTorch
BatchPotential.nonbonded path: energies and forces, EM-mode pairs and TAD-mode
static (padded) pairs, fp32 and fp64 pair arithmetic. Written by an AI agent;
diagnostic. On a CPU run with TRITON_INTERPRET=1.
  t_triton_nb.py WORK [device]
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_pot as BP
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import schedule as SCH
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)
work = Path(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
pair = "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params, device="cpu", fp64=True)
ff = gt.ff
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
files = [("start_1.pdb", 1), ("start_2.pdb", 2), ("full_1_s0.pdb", 1)]
xs = np.stack([cnsio.read_pdb_coords(d / f, ff.top.atoms) for f, _ in files])
act = np.stack([gt.active(seeds[m]) for _, m in files])
cd = [([], [], [], [])] * len(files)
X = torch.as_tensor(xs, device=dev, dtype=torch.float64)
sel = TT.Sel(ff.top)
ok = True
for pdt, tolE, tolF in ((torch.float64, 1e-9, 1e-9), (torch.float32, 2e-3, 2e-5)):
    bp = BP.BatchPotential(gt.fft, gt.air, cd, act, device=dev, pair_dtype=pdt, cutnb=10.5)
    free = torch.as_tensor(np.stack([EM.free_atom_mask(ff.top.atoms, TT.store5(
        sel, xs[b], ["A", "B"], fle, "back")) for b in range(len(files))]), device=dev)
    pr = bp.build_pairs(X, "em", free=free)
    s5 = [TT.store5(sel, xs[b], ["A", "B"], fle, "back") for b in range(len(files))]
    grp = torch.as_tensor(np.stack([TT.build_tree(ff, TT.torsiontop_groups(ff.top, s, ["A", "B"])).group
                                    for s in s5]), device=dev)
    pt = bp.build_pairs(X, "tad", group=grp)
    st, _ = bp.to_static(pt)
    for name, pairs, kin in (("em", pr, 1.0), ("tad-static", st, 0.37)):
        bp.use_triton = False
        E0, F0 = bp.nonbonded(X, pairs, kin)
        bp.use_triton = True
        E1, F1 = bp.nonbonded(X, pairs, kin)
        _, F2 = bp.nonbonded(X, pairs, kin, energy=False)
        dE = float((E0 - E1).abs().max() / E0.abs().max())
        dF = float((F0 - F1).abs().max() / F0.abs().max())
        dF2 = float((F1 - F2).abs().max())
        good = dE < tolE and dF < tolF and dF2 < 1e-6 * float(F0.abs().max())
        ok &= good
        print(f"{str(pdt):14s} {name:10s} P {pairs['b'].shape[0]:8d}  E {E0.tolist()}  "
              f"rel dE {dE:.2e}  rel dF {dF:.2e}  F(noE) {dF2:.1e}  {'ok' if good else 'FAIL'}")
    # AIR (BatchAIR): cool3-end scales and initial-EM scales
    from haddock.modules.refinement.flexref.gpu import batch_md as BM
    from haddock.modules.refinement.flexref.gpu import md as MD
    sched = SCH.build_schedule(params, nfle)
    for scn, sc in (("air cool3", MD._scales(sched[-1].cycles[-1])),
                    ("air EM0", BM.initial_em_scales(params))):
        bp.use_triton = False
        E0, F0 = bp.bair.energy_forces(X, sc)
        bp.use_triton = True
        E1, F1 = bp.bair.energy_forces(X, sc)
        dE = float((E0 - E1).abs().max() / E0.abs().max())
        dF = float((F0 - F1).abs().max() / F0.abs().max())
        good = dE < tolE and dF < tolF
        ok &= good
        print(f"{str(pdt):14s} {scn:10s} K {bp.bair.K}  E {E0.tolist()}  rel dE {dE:.2e}  "
              f"rel dF {dF:.2e}  {'ok' if good else 'FAIL'}")
print("TRITON NB+AIR PASS" if ok else "TRITON NB+AIR ** FAIL **")
