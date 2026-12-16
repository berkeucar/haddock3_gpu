"""BatchPotential vs em.MDPotential (the per-model reference), on CPU fp64.
Written by an AI agent; diagnostic.

Batch of 3 models (start_1, start_2, CNS flexref output of model 1) with their
own AIR partitions and ssdihed sets. Checks:
  (A) mode "all": total energy == MDPotential energy, forces == autograd forces;
  (B) mode "em" (free atoms of flex_segment_back): forces on free atoms ==
      reference; E + e_const == reference;
  (C) mode "tad" (fle/back trees): per-group wrench (net force + torque about
      the origin) == the reference's (intra-group pairs carry no wrench).

  t_batch_pot.py WORK [device] [pair_dtype: 64|32]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_pot as BP
from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import schedule as SCH
from haddock.modules.refinement.flexref.gpu import ssdihed as SSD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)
work = Path(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
pdt = torch.float32 if (len(sys.argv) > 3 and sys.argv[3] == "32") else torch.float64
pair = "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
files = [("start_1.pdb", 1), ("start_2.pdb", 2), ("full_1_s0.pdb", 1)]
xs = [cnsio.read_pdb_coords(d / f, ff.top.atoms) for f, _ in files]
seeds_m = [seeds[m] for _, m in files]
cd = [SSD.build(ff.top.atoms, xs[0 if m == 1 else 1], ["A", "B"], 10.0) for _, m in files]
act = np.stack([gt.active(s) for s in seeds_m])
sc = SCH.build_schedule(params, nfle)[2].cycles[3]
sc = MD._scales(sc)
bp = BP.BatchPotential(gt.fft, gt.air, cd, act, device=dev, dtype=torch.float64, pair_dtype=pdt)
X = torch.tensor(np.stack(xs), device=dev)
tolE = 1e-8 if pdt == torch.float64 else 5e-2
tolF = 1e-8 if pdt == torch.float64 else 5e-3
ok = True


def ref(b):
    cdih = EN.CDIH(*cd[b], device="cpu", dtype=torch.float64)
    pot = EM.MDPotential(gt.fft, gt.air, cdih, device="cpu", dtype=torch.float64)
    x = torch.tensor(xs[b])
    pairs, intra = pot.pairs_for(x)
    F, e = pot.force_fn(x, pairs, intra, torch.as_tensor(act[b][None]), sc)
    return e, F.numpy()


refs = [ref(b) for b in range(3)]
sel = TT.Sel(ff.top)

# (A)
pr = bp.build_pairs(X, "em", free=torch.ones(3, ff.top.N if hasattr(ff.top, "N") else len(xs[0]),
                                             dtype=torch.bool, device=dev))
E, F = bp.energy_forces(X, pr, sc)
for b in range(3):
    dE = abs(float(E[b]) - refs[b][0])
    dF = float(np.abs(F[b].cpu().numpy() - refs[b][1]).max())
    print(f"(A) model {b}: E {float(E[b]):.4f} ref {refs[b][0]:.4f} |dE| {dE:.2e}  max|dF| {dF:.2e}")
    ok &= dE < tolE * max(1, abs(refs[b][0])) and dF < tolF * max(1, np.abs(refs[b][1]).max())

# (B)
frees = []
for b in range(3):
    _, s5 = MD.build_tree(ff, sel, xs[b], ["A", "B"], fle, "back")
    frees.append(EM.free_atom_mask(ff.top.atoms, s5))
free = torch.as_tensor(np.stack(frees), device=dev)
pr = bp.build_pairs(X, "em", free=free)
E_em, F_em = bp.energy_forces(X, pr, sc)
pr_all = bp.build_pairs(X, "em", free=torch.ones_like(free))
e_const = bp.energy_forces(X, pr_all, sc)[0] - E_em
for b in range(3):
    fm = frees[b]
    dF = float(np.abs(F_em[b].cpu().numpy()[fm] - refs[b][1][fm]).max())
    dE = abs(float(E_em[b] + e_const[b]) - refs[b][0])
    print(f"(B) model {b}: free {fm.sum()}  pairs {int((pr['b'] == b).sum())}  "
          f"max|dF free| {dF:.2e}  |E+const - ref| {dE:.2e}")
    ok &= dF < tolF * max(1, np.abs(refs[b][1]).max())

# (C)
for mode in ("fle", "back"):
    trees = [MD.build_tree(ff, sel, xs[b], ["A", "B"], fle, mode)[0] for b in range(3)]
    group = torch.as_tensor(np.stack([t.group for t in trees]), device=dev)
    pr = bp.build_pairs(X, "tad", group=group)
    bp.set_tad_subset(group)
    _, F_t = bp.energy_forces(X, pr, sc, energy=False, bonded_subset=True)
    print(f"    {mode}: TAD bonded subset dihe {len(bp._sub['dihe'])}/{len(bp.diheds)} "
          f"impr {len(bp._sub['impr'])}/{len(bp.imprs)}")
    _, F_t2 = bp.energy_forces(X, pr, sc, bonded_terms=("dihe", "impr"), energy=False,
                               bonded_subset=True)
    # (D) bonds/angles exert no generalized force in TAD: accelerations with
    # and without them must agree
    from haddock.modules.refinement.flexref.gpu import batch_tad as BT
    sysb = BT.TADBatch(trees, np.full(len(xs[0]), 100.0), device=dev)
    qb, cb, thb = sysb.setup(X)
    R, t, a, u = sysb.frames(qb, cb, thb)
    xx = sysb.coords(R, t)
    S = sysb.motion_subspace(a, u)
    Ig = sysb.inertias(xx)
    qd = torch.zeros(3, sysb.ndof_total, dtype=torch.float64, device=dev)
    a1, _ = sysb.accelerations(xx, S, qd, Ig, F_t)
    a2, _ = sysb.accelerations(xx, S, qd, Ig, F_t2)
    rel = float((a1 - a2).abs().max() / a1.abs().max())
    print(f"(D) {mode}: rel acc diff without bonds/angles {rel:.2e}")
    ok &= rel < (1e-8 if pdt == torch.float64 else 1e-3)
    for b in range(3):
        g = trees[b].group
        x = xs[b]

        def wrench(Fa):
            w = np.zeros((trees[b].ngroups, 6))
            np.add.at(w, g, np.concatenate([np.cross(x, Fa), Fa], 1))
            return w
        wr, wt = wrench(refs[b][1]), wrench(F_t[b].cpu().numpy())
        rel = float(np.abs(wr - wt).max() / np.abs(wr).max())
        npairs = int((pr["b"] == b).sum())
        print(f"(C) {mode} model {b}: groups {trees[b].ngroups} pairs {npairs}  "
              f"max rel wrench diff {rel:.2e}")
        ok &= rel < (1e-9 if pdt == torch.float64 else 1e-3)
print("BATCH POT " + ("PASS" if ok else "** FAIL **"))
sys.exit(0 if ok else 1)
