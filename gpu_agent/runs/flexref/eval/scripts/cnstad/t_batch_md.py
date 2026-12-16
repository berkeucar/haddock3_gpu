"""Smoke/timing test of the batched flexref driver (batch_md.BatchFlexref).
Written by an AI agent; diagnostic (dev pairs only).

  t_batch_md.py WORK [device] [nstep_per_cycle] [nem] [models...]
Runs the protocol (reduced step counts unless nstep_per_cycle=0 -> full) on the
given dev models' seletop starts, reports per-stage T, EM energies, timings.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_md as BM
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.sampling.rigidbody.gpu import cnsio

work = Path(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
nsc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
nem = int(sys.argv[4]) if len(sys.argv) > 4 else 5
models = [int(v) for v in sys.argv[5:]] or [1, 2]
torch.set_num_threads(4)
pair = "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
X0 = np.stack([cnsio.read_pdb_coords(d / f"start_{m}.pdb", ff.top.atoms) for m in models])
t0 = time.time()
bf = BM.BatchFlexref(ff, gt, params, X0, [seeds[m] for m in models], fle, device=dev)
X, out = bf.run(nstep_override=(nsc or None), nem=nem)
el = time.time() - t0
X = X.cpu().numpy()
print(f"B={len(models)} device {dev}: {el:.1f} s; stats {out['stats']}")
print("finite:", np.isfinite(X).all(), " max|x|", float(np.abs(X).max()))
for b, m in enumerate(models):
    g = gt.terms(X[b], seeds[m])
    print(f"model {m}: score {g['score']:.2f} air {g['air']:.2f} vdw {g['vdw']:.2f} "
          f"elec {g['elec']:.2f} bonds {g['bonds']:.2f}")
