"""Does CNS `minimize powell` == ZXCGR (rigidbody's zxcgr_ref) on the Cartesian
flexref EM problem? Written by an AI agent; diagnostic (dev pairs only).

Runs zxcgr_ref.zxcgr over the free-atom Cartesian coordinates (maxfn=200,
dfpred=drop=10) from the same start as CNS's initial EM (cnsfull.py --tag
_em0) and prints the energy at the call counts CNS prints (nprint=25).

  t_zx_em.py WORK MODEL [PAIR]
"""
import re
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import ssdihed as SSD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio
from haddock.modules.sampling.rigidbody.gpu.zxcgr_ref import zxcgr

torch.set_num_threads(4)
work, model = Path(sys.argv[1]), int(sys.argv[2])
pair = sys.argv[3] if len(sys.argv) > 3 else "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
x0 = cnsio.read_pdb_coords(d / f"start_{model}.pdb", ff.top.atoms)
xc = cnsio.read_pdb_coords(d / f"em0_{model}.pdb", ff.top.atoms)
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
q, k, p0, er = SSD.build(ff.top.atoms, x0, ["A", "B"], float(params.get("error_dih", 10)))
cdih = EN.CDIH(q, k, p0, er, device="cpu", dtype=torch.float64)
pot = EM.MDPotential(gt.fft, gt.air, cdih, device="cpu", dtype=torch.float64)
active = torch.as_tensor(np.asarray(gt.active(seeds[model]))[None])
_, store5 = MD.build_tree(ff, TT.Sel(ff.top), x0, ["A", "B"], fle, "back")
free = EM.free_atom_mask(ff.top.atoms, store5)
sc = EM.EMScales(kinter=1.0, air_scale=float(params["ambig_hot"]), air_rsw=1.0, air_asym=2.0,
                 air_mrsw=1.0, air_masym=-0.1, air_ceiling=1000.0, cdih_scale=SSD.SS_SCALE)
fi = np.nonzero(free)[0]
X = torch.tensor(x0, dtype=torch.float64)


def funct(v):
    Xt = X.clone()
    Xt[fi] = torch.as_tensor(v.reshape(-1, 3))
    pairs, intra = pot.pairs_for(Xt)          # exact list at every call
    F, e = pot.force_fn(Xt, pairs, intra, active, sc)
    return e, (-F[fi]).reshape(-1).numpy()


trace = []
v, f, g, ier, nc = zxcgr(funct, x0[fi].reshape(-1), acc=0.0, maxfn=200, dfpred=10.0,
                         trace=trace)
cns = [float(m) for m in re.findall(r"cycle=\s+\d+.*\n \| Etotal =\s*([-\d.]+)",
                                    (d / f"full_{model}_s0_em0.out").read_text())][:9]
print(f"ZXCGR: ier {ier}, calls {nc}, f {f:.3f}")
print("call   ZXCGR        CNS")
for i, c in zip([1, 25, 50, 75, 100, 125, 150, 175, 200], cns):
    print(f"{i:4d}  {trace[i-1]:10.3f}  {c:10.3f}")
p1 = d / f"full_{model}_s0_em0p1.out"
if p1.exists():
    c1 = [float(m) for m in re.findall(r"cycle=\s+\d+.*\n \| Etotal =\s*([-\d.]+)", p1.read_text())]
    c1 = c1[1:201] if len(c1) > 200 else c1        # first record repeats call 1
    print("per call (nprint=1):")
    for i in range(min(40, len(c1))):
        print(f"  {i+1:4d}  {trace[i]:10.3f}  {c1[i]:10.3f}  {trace[i]-c1[i]:+.3f}")
    np.save(work / f"zx_trace_{model}.npy", np.array(trace))
xz = x0.copy()
xz[fi] = v.reshape(-1, 3)
diff = np.sqrt(((xz - xc) ** 2).sum(1))
print(f"ZXCGR vs CNS final: rmsd(free) {np.sqrt((diff[fi]**2).mean()):.4f} A, max {diff.max():.4f} A")
