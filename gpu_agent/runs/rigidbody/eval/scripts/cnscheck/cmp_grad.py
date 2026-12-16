# AI-written diagnostic: CNS per-atom gradient on ligand B at a clashing pose
# vs energy_ref.nonbonded_grad under hypotheses for INHIbit-capped pairs.
#   H0: capped pairs contribute zero force (current GPU engine / energy_ref)
#   H1: capped pairs use dE/dr2 evaluated at the capped r2, times the actual
#       displacement vector (force inconsistent with the constant energy)
import re, sys
from pathlib import Path
import numpy as np
from haddock.modules.sampling.rigidbody.gpu import cnsio, energy_ref as er
from haddock.modules.sampling.rigidbody.gpu.parity import TOPPAR

d = Path(sys.argv[1]); pdb = d / sys.argv[2]; out = d / sys.argv[3]
psfs = ["receptor_rechain_haddock.psf", "peptide_rechain_haddock.psf"]
top = cnsio.read_mtf(d / psfs[0]); top.extend(cnsio.read_mtf(d / psfs[1]))
nb, fix = cnsio.read_oplsx(TOPPAR / "protein-allhdg5-4.param")
ut, A, B = cnsio.lj_tables(top.type, nb, fix)
ti = np.array([ut.index(t.upper()) for t in top.type])
seg = np.array(top.segid); ia, ib = np.nonzero(seg == "A")[0], np.nonzero(seg == "B")[0]
x = cnsio.read_pdb_coords(pdb, top)
q = np.array(top.charge)
txt = out.read_text()
g = {}
for comp in "xyz":
    blk = txt.split(f"show element (d{comp}) (segid B)")[1]
    vals = re.findall(r"\( B\s+\S+\s+\d+\s+\S+\s+\)\s+(\S+)", blk)[: len(ib)]
    g[comp] = np.array([float(v) for v in vals])
gc = np.stack([g["x"], g["y"], g["z"]], 1)
kw = dict(ron=12.0, roff=14.0, eps=1.0)   # rigidbody.cns: ctonnb 12 ctofnb 14 eps $Data.epsilon_cg
for k, v in [a.split("=") for a in sys.argv[4:]]:
    kw[k] = float(v)
vdw, elec, ga, gb = er.nonbonded_grad(x[ia], x[ib], ti[ia], ti[ib], q[ia], q[ib], A, B, **kw)
print(f"energy_ref vdw {vdw:.6f} elec {elec:.6f}")
# H1: recompute with capped force restored
dd = x[ia][:, None, :] - x[ib][None, :, :]
r2 = (dd * dd).sum(-1)
rmin2 = er.inhibit_r2(A, B)[ti[ia][:, None], ti[ib][None, :]]
cap = (r2 < rmin2)
ii, jj = np.nonzero(cap)
print("capped pairs:", len(ii), "r:", np.round(np.sqrt(r2[ii, jj]), 3), "rcap:", np.round(np.sqrt(rmin2[ii, jj]), 3))
r2m = rmin2[ii, jj]
inv2 = 1 / r2m; inv6 = inv2 ** 3
Aij, Bij = A[ti[ia][ii], ti[ib][jj]], B[ti[ia][ii], ti[ib][jj]]
dlj = (-6.0 * Aij * inv6 + 3.0 * Bij) * inv6 * inv2
el = er.CNS_ELEC_CONST * q[ia][ii] * q[ib][jj] / kw["eps"] * inv2
dEdr2 = dlj + (-el * inv2)
gb_h1 = gb.copy()
np.add.at(gb_h1, jj, -(2 * dEdr2[:, None] * dd[ii, jj]))
# H2: capped force with unit direction scaled to the capped distance
scale = np.sqrt(r2m / r2[ii, jj])
gb_h2 = gb.copy()
np.add.at(gb_h2, jj, -(2 * dEdr2[:, None] * dd[ii, jj] * scale[:, None]))
for name, gg in [("H0 zero force", gb), ("H1 dE/dr2(cap)*d", gb_h1), ("H2 dE/dr2(cap)*d*rcap/r", gb_h2)]:
    rel = np.abs(gg - gc).max() / np.abs(gc).max()
    print(f"{name:26s} sum(gB) {gg.sum(0).round(1)}  max|diff|/max|cns| {rel:.2e}")
print(f"{'CNS':26s} sum(gB) {gc.sum(0).round(1)}")
