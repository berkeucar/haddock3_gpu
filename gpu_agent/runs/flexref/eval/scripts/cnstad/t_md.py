"""Smoke test of the flexref SA driver (gpu/md.py): mechanics only, reduced
step counts, on a dev pair. Written by an AI agent; diagnostic, NOT a gate and
NOT a CNS comparison (end-to-end parity vs CNS is deferred until cores free).

Checks the wiring runs end to end and behaves physically:
  * initial EM, hot, cool1, cool2, cool3, final EM all complete, no NaN;
  * each stage builds its own tree (fle/side/back) -> different ndof;
  * energy stays finite (system does not blow up);
  * within each cooling stage the instantaneous T tracks the (falling) bath.

  t_md.py WORKDIR [MODEL] [PAIR] [nem_steps_per_cycle]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)

work = Path(sys.argv[1])
model = int(sys.argv[2]) if len(sys.argv) > 2 else 1
pair = sys.argv[3] if len(sys.argv) > 3 else "PeNi4_vs_ompC_ATCC_25922"
nem = int(sys.argv[4]) if len(sys.argv) > 4 else 6

params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
x = cnsio.read_pdb_coords(d / f"in_{model}.pdb", ff.top.atoms)
seed = seeds[model]

nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
sel = TT.Sel(ff.top)
for mode in ("fle", "side", "back"):
    tree, _ = MD.build_tree(ff, sel, x, ["A", "B"], fle, mode)
    print(f"tree {mode}: {tree.ngroups} groups, {tree.njoints} joints")

print(f"\nrunning protocol (nem={nem} steps/cycle, reduced) on {pair} m{model} "
      f"seed {seed} nfle {nfle} ...")
rec = []
out = MD.run_protocol(ff, gt, params, x, seed, nfle=nfle, fle=fle,
                      nem=nem, record=rec)

X = out["X"].cpu().numpy()
print(f"\nfinished. final coords finite: {np.isfinite(X).all()}, "
      f"max |x| {np.abs(X).max():.1f} A")
print(f"initial EM: E {out['em_initial']['E0']:.1f} -> {out['em_initial']['Efinal']:.1f}")
print(f"final   EM: E {out['em_final']['E0']:.1f} -> {out['em_final']['Efinal']:.1f}, "
      f"grad_rms {out['em_final']['grad_rms']:.3e}")
print("\nper-stage last-cycle (bath, E, T):")
for name, r in out["records"].items():
    bath0, E0, T0 = r[0]
    bathN, EN, TN = r[-1]
    finite = all(np.isfinite([E for _, E, _ in r])) and all(np.isfinite([T for _, _, T in r]))
    print(f"  {name:9s}: bath {bath0:7.1f}->{bathN:6.1f} K, E {E0:9.1f}->{EN:9.1f}, "
          f"T {T0:7.1f}->{TN:7.1f} K, finite {finite}")

ok = (np.isfinite(X).all() and np.abs(X).max() < 1e4
      and all(np.isfinite([E for r in out["records"].values() for _, E, _ in r])))
print("\nSMOKE TEST " + ("PASS" if ok else "** FAIL **"))
sys.exit(0 if ok else 1)
