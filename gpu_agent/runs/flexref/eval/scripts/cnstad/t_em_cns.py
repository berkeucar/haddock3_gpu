"""Cross-check of the GPU flexref EM (em.powell_minimize) against CNS's own
initial `minimize powell nstep=200 drop=10` from the same start, same scales,
same fix selection. Written by an AI agent; diagnostic (dev pairs only).

CNS side: cnsfull.py --tag _em0 (MD steps 0; writes em0_<model>.pdb right
after the initial EM and prints EMPROBE energies). GPU side here.

  t_em_cns.py WORK MODEL [PAIR]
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
active = gt.active(seeds[model])
sel = TT.Sel(ff.top)
_, store5 = MD.build_tree(ff, sel, x0, ["A", "B"], fle, "back")
free = EM.free_atom_mask(ff.top.atoms, store5)
sc = EM.EMScales(kinter=1.0, air_scale=float(params["ambig_hot"]), air_rsw=1.0, air_asym=2.0,
                 air_mrsw=1.0, air_masym=-0.1, air_ceiling=1000.0, cdih_scale=SSD.SS_SCALE)


def E(x):
    X = torch.tensor(x, dtype=torch.float64)
    pairs, intra = pot.pairs_for(X)
    return float(pot.energy(X[None], pairs, intra, active[None], sc)[0])


cns_txt = (d / f"full_{model}_s0_em0.out").read_text()
m = re.search(r"EMPROBE\s+(\S+)", cns_txt)
ndof = int(re.search(r"POWELL: number of degrees of freedom=\s*(\d+)", cns_txt).group(1))
print(f"free atoms {int(free.sum())} (CNS POWELL dof/3 = {ndof // 3})")
print(f"E_gpu(start) = {E(x0):.3f}   [CNS cycle-1 Etotal 7618.323]")
print(f"E_gpu(CNS em0) = {E(xc):.3f}   [CNS EMPROBE {m.group(1) if m else '?'}]")
moved_cns = np.abs(xc - x0).max(1) > 1e-3
print(f"atoms CNS moved: {int(moved_cns.sum())}; moved but GPU-fixed: "
      f"{int((moved_cns & ~free).sum())}")
X, info = EM.powell_minimize(pot, torch.tensor(x0, dtype=torch.float64), free, sc, active,
                             nstep=200, drop=10.0)
xg = X.numpy()
print(f"GPU EM: E {info['E0']:.3f} -> {info['Efinal']:.3f}, grad_rms {info['grad_rms']:.3e}")
diff = np.sqrt(((xg - xc) ** 2).sum(1))
print(f"GPU vs CNS final coords: rmsd(free) {np.sqrt((diff[free]**2).mean()):.3f} A, "
      f"max {diff.max():.3f} A; E_gpu - E_cns_struct = {info['Efinal'] - E(xc):+.3f}")
