"""TADBatch (one tree per model) vs TADSystem (single tree), model by model.
Written by an AI agent; diagnostic (no CNS, no GPU needed).

Batch = [model1-fle, model2-fle, model1-back, model2-side] (different trees,
different sizes). For random generalized positions/velocities and the real
force field, the batched accelerations, KE and coordinates must equal those of
each model's own TADSystem; then 20 RKN4 steps with tcoupling must give the
same trajectories.

  t_batch_tad.py WORK
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import batch_tad as BT
from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import md as MD
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import tad as TAD
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)
work = Path(sys.argv[1])
pair = "PeNi4_vs_ompC_ATCC_25922"
params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
nfle = int(params.get("nfle", 0))
fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
       for k in range(1, nfle + 1)]
sel = TT.Sel(ff.top)
xs = {m: cnsio.read_pdb_coords(d / f"start_{m}.pdb", ff.top.atoms) for m in (1, 2)}
spec = [(1, "fle"), (2, "fle"), (1, "back"), (2, "side")]
trees = [MD.build_tree(ff, sel, xs[m], ["A", "B"], fle, mode)[0] for m, mode in spec]
masses = np.full(len(ff.top.atoms.mass), MD.SAPROTOCOL_MASS)
X0 = torch.tensor(np.stack([xs[m] for m, _ in spec]))
singles = [TAD.TADSystem(t, masses) for t in trees]
batch = BT.TADBatch(trees, masses)
print("trees (groups, ndof):", [(t.ngroups, s.ndof) for t, s in zip(trees, singles)],
      " batch D", batch.ndof_total)

cdih = EN.CDIH([], [], [], [], device="cpu", dtype=torch.float64)
pot = EM.MDPotential(gt.fft, gt.air, cdih, device="cpu", dtype=torch.float64)
active = torch.as_tensor(np.asarray(gt.active(seeds[1]))[None])
sc = MD._scales(__import__("haddock.modules.refinement.flexref.gpu.schedule",
                           fromlist=["x"]).build_schedule(params, nfle)[0].cycles[0])


def force_single(x):
    pairs, intra = pot.pairs_for(x[0])
    F, e = pot.force_fn(x[0], pairs, intra, active, sc)
    return F[None], torch.tensor([e])


def force_batch(x):
    Fs, Es = [], []
    for b in range(x.shape[0]):
        F, e = force_single(x[b:b + 1])
        Fs.append(F)
        Es.append(e)
    return torch.cat(Fs), torch.cat(Es)


g = torch.Generator().manual_seed(1)
qb, cb, thb = batch.setup(X0)
ok = True
states_s, states_b = [], []
th_b = torch.zeros_like(thb)
qd_b = torch.zeros(batch.B, batch.ndof_total, dtype=torch.float64)
for b, s in enumerate(singles):
    q, c, th = s.setup(X0[b:b + 1])
    th = 0.02 * torch.randn(th.shape, generator=g, dtype=torch.float64)
    R1, t1, a1, u1 = s.frames(q, c, th)
    x1 = s.coords(R1, t1)
    u = TAD.maxwell_u(s, s.inertias(x1), s.motion_subspace(a1, u1), 1000.0, generator=g)
    states_s.append((q, c, th, u))
    th_b[b, :s.nj] = th[0]
    nb6s = 6 * s.nb
    qd_b[b, :nb6s] = u[0, :nb6s]
    qd_b[b, 6 * batch.nb:6 * batch.nb + s.nj] = u[0, nb6s:]
R, t, a, u = batch.frames(qb, cb, th_b)
xb = batch.coords(R, t)
Sb = batch.motion_subspace(a, u)
Igb = batch.inertias(xb)
Fb, _ = force_batch(xb)
accb, KEb = batch.accelerations(xb, Sb, qd_b, Igb, Fb, gamma=100.0, T0=1000.0)
for b, s in enumerate(singles):
    q, c, th, uu = states_s[b]
    R1, t1, a1, u1 = s.frames(q, c, th)
    x1 = s.coords(R1, t1)
    S1 = s.motion_subspace(a1, u1)
    Ig1 = s.inertias(x1)
    F1, _ = force_single(x1)
    acc1, KE1 = s.accelerations(x1, S1, uu, Ig1, F1, gamma=100.0, T0=1000.0)
    nb6s = 6 * s.nb
    accb_b = torch.cat([accb[b, :nb6s], accb[b, 6 * batch.nb:6 * batch.nb + s.nj]])
    dx = float((xb[b] - x1[0]).abs().max())
    dI = float((Igb[b, :s.G] - Ig1[0]).abs().max() / Ig1.abs().max())
    da = float((accb_b - acc1[0]).abs().max() / acc1.abs().max())
    dK = abs(float(KEb[b] - KE1[0])) / abs(float(KE1[0]))
    pad = float(accb[b, 6 * batch.nb + s.nj:].abs().max()) if s.nj < batch.nj else 0.0
    print(f"model {b}: max|dx| {dx:.2e}  rel dIg {dI:.2e}  rel dacc {da:.2e}  "
          f"rel dKE {dK:.2e}  |acc pad| {pad:.1e}")
    ok &= dx < 1e-9 and dI < 1e-12 and da < 1e-8 and dK < 1e-10 and pad == 0.0

# 20-step trajectories (RKN4 + tcoupling)
from haddock.modules.refinement.flexref.gpu.tad import TADState, rkn4_step  # noqa: E402

dqb, dcb, dthb = batch.ydot_from_u(qb, cb, qd_b)
stb = TADState(qb.clone(), cb.clone(), th_b.clone(), dqb, dcb, dthb * batch.jvalid)
sts = []
for b, s in enumerate(singles):
    q, c, th, uu = states_s[b]
    dq, dc, dth = s.ydot_from_u(q, c, uu)
    sts.append(TADState(q.clone(), c.clone(), th.clone(), dq, dc, dth))
for step in range(20):
    rkn4_step(batch, stb, 0.002, force_batch, gamma=100.0, T0=1000.0)
    for b, s in enumerate(singles):
        rkn4_step(s, sts[b], 0.002, force_single, gamma=100.0, T0=1000.0)
R, t, _, _ = batch.frames(*stb.y)
xb = batch.coords(R, t)
for b, s in enumerate(singles):
    R1, t1, _, _ = s.frames(*sts[b].y)
    x1 = s.coords(R1, t1)
    dx = float((xb[b] - x1[0]).abs().max())
    print(f"model {b}: after 20 RKN4 steps max|dx| {dx:.2e} A")
    ok &= dx < 1e-6
print("BATCH TAD " + ("PASS" if ok else "** FAIL **"))
sys.exit(0 if ok else 1)
