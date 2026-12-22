"""Full-length single-model run of the GPU flexref driver (md.run_protocol) on
CPU, from a dev model's seletop start, then the Gate-1 terms of the result next
to CNS's own flexref output for the same start (original seed) and the
start->result L-RMSD of both. Written by an AI agent; diagnostic (not a gate):
one trajectory each, so only gross disagreements are meaningful.

  t_full.py WORK MODEL [PAIR] [threads]
writes WORK/gpu_full_<model>_cns<seed>.npz and prints a table.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.sampling.rigidbody.gpu import cnsio

GA = Path("/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent")
sys.path.insert(0, str(GA / "analysis"))
import collect_metrics as CM  # noqa: E402  (frozen; read-only use of lrmsd)

work, model = Path(sys.argv[1]), int(sys.argv[2])
pair = sys.argv[3] if len(sys.argv) > 3 else "PeNi4_vs_ompC_ATCC_25922"
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 2)
if len(sys.argv) > 5:
    raise SystemExit("Velocity draws now follow the model's CNS seed")
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
x0 = cnsio.read_pdb_coords(d / f"start_{model}.pdb", ff.top.atoms)
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
t0 = time.time()
rec = []
out = MD.run_protocol(ff, gt, params, x0, seeds[model], nfle=nfle, fle=fle,
                      record=rec)
el = time.time() - t0
X = out["X"].cpu().numpy()
g = gt.terms(X, seeds[model])
cns_pdb = d / f"full_{model}_s0_full.pdb"
c = PAR.read_remarks(cns_pdb)
xc = cnsio.read_pdb_coords(cns_pdb, ff.top.atoms)
ca = [i for i, n in enumerate(ff.top.atoms.name) if n.strip() == "CA"]


def lr(a, b):
    """collect_metrics' L-RMSD (receptor CA superposition, peptide CA RMSD)."""
    def cad(x):
        out = {"A": {}, "B": {}}
        for i in ca:
            out[ff.top.atoms.segid[i].strip()][int(ff.top.atoms.resid[i])] = tuple(x[i])
        return out
    return CM.lrmsd(cad(a), cad(b))


rows = {t: (c.get(t, np.nan), g[t]) for t in PAR.TERMS}
print(f"{pair} model {model}: GPU-path full protocol on CPU in {el/60:.1f} min "
      f"(CNS seed {seeds[model]})")
print(f"initial EM {out['em_initial']['E0']:.1f} -> {out['em_initial']['Efinal']:.1f}; "
      f"final EM {out['em_final']['E0']:.1f} -> {out['em_final']['Efinal']:.1f}")
for name, r in out["records"].items():
    print(f"  {name:9s} last cycle bath {r[-1][0]:6.1f} K  T {r[-1][2]:7.1f} K  E {r[-1][1]:9.1f}")
print("term        CNS(orig seed)      GPU-path")
for t, (a, b) in rows.items():
    print(f"  {t:9s} {a:12.3f} {b:12.3f}")
print(f"L-RMSD start->CNS {lr(x0, xc):.2f} A, start->GPU {lr(x0, X):.2f} A, "
      f"CNS<->GPU {lr(xc, X):.2f} A")
np.savez(work / f"gpu_full_{model}_cns{seeds[model]}.npz", X=X, x0=x0,
         terms=json.dumps(g), records=json.dumps(out["records"]), elapsed=el)
