"""Triton pair kernel with the segmented-scan i-side reduction vs the PyTorch
path on SLICES of real pair lists (fast enough for TRITON_INTERPRET=1):
runs of one source atom that cross block boundaries, the first/last block,
padded static buffers (valid = 0 tail), fp32 and fp64. Written by an AI
agent; diagnostic.   t_triton_scan.py WORK [device]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_pot as BP
from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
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
files = ["start_1.pdb", "start_2.pdb"]
xs = np.stack([cnsio.read_pdb_coords(d / f, ff.top.atoms) for f in files])
act = np.stack([gt.active(seeds[m]) for m in (1, 2)])
X = torch.as_tensor(xs, device=dev, dtype=torch.float64)
sel = TT.Sel(ff.top)
ok = True


def sl(pr, a, b):
    return {k: pr[k][a:b] for k in ("b", "i", "j", "is14", "intra")}


# energy tolerance per dtype: fp32 pair energies differ in the last bits
# between the fused kernel (FMA contraction) and PyTorch's elementwise ops
for pdt, tol, tolE in ((torch.float64, 1e-12, 1e-12), (torch.float32, 3e-5, 1e-6)):
    bp = BP.BatchPotential(gt.fft, gt.air, [([], [], [], [])] * 2, act, device=dev,
                           pair_dtype=pdt, cutnb=10.5)
    free = torch.as_tensor(np.stack([EM.free_atom_mask(ff.top.atoms, TT.store5(
        sel, xs[b], ["A", "B"], fle, "back")) for b in range(2)]), device=dev)
    pr = bp.build_pairs(X, "em", free=free)
    P = len(pr["b"])
    nb0 = int(pr["bounds"][1])
    # runs: check the i column really repeats in contiguous runs
    ii = (pr["b"] * bp.N + pr["i"]).cpu().numpy()
    chg = np.flatnonzero(np.diff(ii)) + 1
    runs = np.diff(np.concatenate([[0], chg, [P]]))
    uniq = len(np.unique(ii)) == len(runs)
    print(f"{pdt}: P {P}, runs {len(runs)} (mean length {runs.mean():.1f}), contiguous {uniq}")
    ok &= uniq
    cases = [("start", 0, 40000), ("model boundary", nb0 - 20000, nb0 + 20000),
             ("end", P - 40000, P)]
    for name, a, b in cases:
        p = sl(pr, a, b)
        for static in (False, True):
            q = p
            if static:
                q, _ = bp.to_static(dict(p, X0=X, bounds=None), None, headroom=1.5)
                q = {k: q[k] for k in ("b", "i", "j", "is14", "intra", "valid")}
            bp.use_triton = False
            E0, F0 = bp.nonbonded(X, q, 0.37)
            bp.use_triton = True
            E1, F1 = bp.nonbonded(X, q, 0.37)
            dF = float((F0 - F1).abs().max() / F0.abs().max())
            dE = float((E0 - E1).abs().max() / E0.abs().max())
            good = dF < tol and dE < tolE
            ok &= good
            print(f"  {name:15s} static={int(static)} rel dF {dF:.2e} rel dE {dE:.2e} "
                  f"{'ok' if good else 'FAIL'}", flush=True)
print("TRITON SCAN PASS" if ok else "TRITON SCAN ** FAIL **")
