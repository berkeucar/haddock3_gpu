"""Check gpu/ssdihed.py against CNS's own ssdihed restraint list.
Written by an AI agent; diagnostic (dev pairs only).

The CNS list comes from a cnsfull.py run with
  --insert '@MODULE:restrain-ions.cns|||set message=all end\\nrestraints dihedral ? end...'
(prints every restraint: 4 atoms, Equil, Range, Exponent).

  t_ssdihed.py WORK MODEL CNS_OUT
"""
import re
import sys
from pathlib import Path

import numpy as np

from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import ssdihed as SS
from haddock.modules.sampling.rigidbody.gpu import cnsio

work, model, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
pair = sys.argv[4] if len(sys.argv) > 4 else "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
atoms = gt.ff.top.atoms
x = cnsio.read_pdb_coords(d / f"start_{model}.pdb", atoms)
idx = {(atoms.segid[i].strip(), atoms.resid[i].strip(), atoms.name[i].strip().upper()): i
       for i in range(len(atoms.segid))}

# parse CNS list (first full listing after "overall scale")
txt = out.read_text().splitlines()
i0 = next(i for i, l in enumerate(txt) if "overall scale" in l
          and not txt[i - 1].rstrip().endswith("=     0"))
cns = {}
i = i0
atom_re = re.compile(r"^\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
while i < len(txt) and "Number of dihedral angle restraints" not in txt[i]:
    if txt[i].strip().startswith("====="):
        q = []
        for j in range(1, 5):
            m = atom_re.match(txt[i + j])
            seg, res, _, nm = m.groups()
            q.append(idx[(seg, res, nm.upper())])
        m = re.search(r"Equil=\s*([-\d.]+)", txt[i + 5])
        r = re.search(r"Range=\s*([-\d.]+)\s+Exponent=\s*(\d+)", txt[i + 6])
        cns[tuple(q)] = (float(m.group(1)), float(r.group(1)), int(r.group(2)))
        i += 7
        continue
    i += 1

quads, k, phi0, err = SS.build(atoms, x, ["A", "B"], float(params.get("error_dih", 10)))
gpu = {tuple(q): (p, e) for q, p, e in zip(quads.tolist(), phi0, err)}
only_cns = set(cns) - set(gpu)
only_gpu = set(gpu) - set(cns)
both = set(cns) & set(gpu)
dmax = max(abs(((cns[q][0] - gpu[q][0]) + 180) % 360 - 180) for q in both) if both else np.nan
rng_ok = all(cns[q][1] == gpu[q][1] and cns[q][2] == 2 for q in both)
print(f"CNS {len(cns)} restraints, GPU {len(gpu)}; common {len(both)}, only CNS "
      f"{len(only_cns)}, only GPU {len(only_gpu)}; max |Equil diff| {dmax:.4f} deg; "
      f"range/exponent equal {rng_ok}")
for q in list(only_cns)[:5] + list(only_gpu)[:5]:
    print("  diff:", [f"{atoms.segid[a]}{atoms.resid[a]}:{atoms.name[a]}" for a in q])
ok = not only_cns and not only_gpu and dmax < 0.01 and rng_ok
print("SSDIHED " + ("PASS" if ok else "** FAIL **"))
sys.exit(0 if ok else 1)
