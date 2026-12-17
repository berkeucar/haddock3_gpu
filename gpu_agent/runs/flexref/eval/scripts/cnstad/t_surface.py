"""surface.bsa_desolv (exact shortcut) vs RigidScorer.bsa_desolv on CNS
flexref models of a dev pair. Written by an AI agent; diagnostic.
  t_surface.py PARITY_WORK PAIR [n] [device]"""
import sys
import time
from pathlib import Path

import torch

from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import surface as SU
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)
work, pair = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / x for x in names["psf"]], d / names["tbl"], params, device=dev, fp64=True)
models = [int(v) for v in (work / "models.txt").read_text().split()][:n]
worst = 0.0
t_ref = t_new = 0.0
for m in models:
    X = torch.as_tensor(cnsio.read_pdb_coords(d / f"flexref_{m}.pdb", gt.ff.top.atoms),
                        device=dev, dtype=torch.float64)
    t0 = time.time(); b0, e0 = gt.surf.bsa_desolv(X, gt.chains); t1 = time.time()
    b1, e1 = SU.bsa_desolv(gt.surf, X, gt.chains); t2 = time.time()
    t_ref += t1 - t0; t_new += t2 - t1
    db, de = abs(float(b0 - b1)), abs(float(e0 - e1))
    worst = max(worst, db, de)
    print(f"model {m}: bsa {float(b0):.6f} / {float(b1):.6f}  desolv {float(e0):.6f} / {float(e1):.6f}"
          f"  |d| {db:.1e} {de:.1e}")
print(f"time ref {t_ref / len(models):.3f} s/model, shortcut {t_new / len(models):.3f} s/model")
print("SURFACE PASS" if worst < 1e-8 else "SURFACE ** FAIL **")
