"""GPU REMARK quantities (engine.py) vs CNS's own REMARKs on the same
coordinates: the CNS-rescored dev models of parity.py `ref` (input in_<m>.pdb,
CNS output flexref_<m>.pdb, REMARKs computed before `coor orient`).
Checks: rms-dev bonds/angles/impropers/dihe, AIR rms/violations, CV test
violations/rms, Internal energy complex (exact), Internal energy free
molecules (after a 100-step minimisation: close, not identical), and the
orientation of the written coordinates. Written by an AI agent; diagnostic.
  t_remarks.py PARITY_WORK PAIR [n_models] [device]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_md as BM
from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import engine as ENG
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)
work, pair = Path(sys.argv[1]), sys.argv[2]
nm = int(sys.argv[3]) if len(sys.argv) > 3 else 4
dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params, device=dev, fp64=True)
models = [int(v) for v in (work / "models.txt").read_text().split()][:nm]
atoms = gt.ff.top.atoms


def remarks(f):
    out = {}
    for line in open(f):
        if line.startswith("REMARK rms-dev.:"):
            out["rms"] = [float(v) for v in line.split(":")[1].split(",")[:5]]
        elif line.startswith("REMARK violations.:"):
            out["nv"] = int(line.split(":")[1].split(",")[0])
        elif line.startswith("REMARK AIRs cross-validation:"):
            v = line.split(":")[1].split(",")
            out["cv"] = (int(v[1]), float(v[2]))
        elif "Internal energy free molecules" in line:
            out["efree"] = float(line.split(":")[1])
        elif "Internal energy complex" in line:
            out["ecplx"] = float(line.split(":")[1])
    return out


X = np.stack([cnsio.read_pdb_coords(d / f"in_{m}.pdb", atoms) for m in models])
sd = [seeds[m] for m in models]
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
bf = BM.BatchFlexref(gt.ff, gt, params, X, sd, fle, device=dev, pair_dtype=torch.float64)
Xt = torch.as_tensor(X, device=dev, dtype=torch.float64)
rms4 = ENG.bonded_rmsdev(gt.fft, Xt)
air = ENG.air_report(gt.air, Xt, np.stack([gt.active(s) for s in sd]))
ecplx = ENG.intra_energy(bf.pot, Xt)
bf.X = Xt.clone()
bf.em(EM.EMScales(kinter=0.0, air_scale=0.0, cdih_scale=0.0), 100)
efree = ENG.intra_energy(bf.pot, bf.X)
heavy = np.array([not str(n).strip().upper().startswith("H") for n in atoms.name])
worst = {}
for k, m in enumerate(models):
    r = remarks(d / f"flexref_{m}.pdb")
    Xc = cnsio.read_pdb_coords(d / f"flexref_{m}.pdb", atoms)       # CNS-oriented output
    Xo = ENG.orient_heavy(X[k], heavy)
    dor = float(np.abs(Xo - Xc).max())
    row = dict(rms_b=abs(rms4[k][0] - r["rms"][0]) / r["rms"][0],
               rms_a=abs(rms4[k][1] - r["rms"][1]) / r["rms"][1],
               rms_i=abs(rms4[k][2] - r["rms"][2]) / r["rms"][2],
               rms_d=abs(rms4[k][3] - r["rms"][3]) / r["rms"][3],
               air_rms=abs(air[k][0] - r["rms"][4]), air_nv=abs(air[k][1] - r["nv"]),
               cv_nv=abs(air[k][3] - r["cv"][0]), cv_rms=abs(air[k][2] - r["cv"][1]),
               ecplx=abs(ecplx[k] - r["ecplx"]), efree=efree[k] - r["efree"], orient=dor)
    for kk, v in row.items():
        worst[kk] = max(worst.get(kk, 0.0), abs(v))
    print(m, " ".join(f"{kk} {v:.3g}" for kk, v in row.items()), flush=True)
print("WORST", " ".join(f"{kk} {v:.3g}" for kk, v in worst.items()))
