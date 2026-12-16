"""Physics check of the flexref Cartesian EM minimiser (gpu/em.py).
Written by an AI agent; diagnostic, not a gate. Needs NO CNS run and NO GPU.

Three checks on a dev-pair flexref model (default: PeNi4, parity_PeNi4 work):
  (A) gradient self-consistency: central finite difference of the total EM
      energy vs the autograd force, on a sample of free atoms (must agree to
      ~1e-5 relative). Validates force = -dE/dx, the quantity EM descends.
  (B) minimise from the CNS output structure (already near a powell minimum):
      energy must not increase and the gradient RMS must be small/decrease.
  (C) perturb the free atoms (Gaussian) then minimise: energy must decrease
      monotonically back down and the gradient RMS must fall by orders of
      magnitude -> the minimiser descends the potential and converges.

  t_em.py WORKDIR [MODEL] [PAIR] [sigma] [nstep]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from haddock.modules.refinement.flexref.gpu import em as EM
from haddock.modules.refinement.flexref.gpu import energy as EN
from haddock.modules.refinement.flexref.gpu import parity as PAR
from haddock.modules.refinement.flexref.gpu import tad_topology as TT
from haddock.modules.sampling.rigidbody.gpu import cnsio

torch.set_num_threads(4)

work = Path(sys.argv[1])
model = int(sys.argv[2]) if len(sys.argv) > 2 else 1
pair = sys.argv[3] if len(sys.argv) > 3 else "PeNi4_vs_ompC_ATCC_25922"
sigma = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
nstep = int(sys.argv[5]) if len(sys.argv) > 5 else 200

params, names, seeds = PAR.setup(pair, work)
d = work / "inputs"
seed = seeds[model]

gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                  device="cpu", fp64=True)
ff = gt.ff
x = cnsio.read_pdb_coords(d / f"in_{model}.pdb", ff.top.atoms)
assert not np.isnan(x).any()

# flexible-segment mask (flex_segment_back): automatic + fully flexible fle
nfle = int(params.get("nfle", 0))
fle = []
for k in range(1, nfle + 1):
    fle.append((int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]),
                params[f"fle_seg_{k}"]))
sel = TT.Sel(ff.top)
store5 = TT.store5(sel, x, ["A", "B"], fle, "back")
free = EM.free_atom_mask(ff.top.atoms, store5)
print(f"system {pair} model {model}: {len(ff.top)} atoms, "
      f"{int((store5 != 0).sum())} store5!=0, {int(free.sum())} free "
      f"({100*free.mean():.1f}%), seed {seed}")

# empty CDIH (ssdihed restraints not reconstructed here; descent check is
# unaffected -- CDIH is an extra quadratic term, not a precondition)
cdih = EN.CDIH([], [], [], [], device="cpu", dtype=torch.float64)
pot = EM.MDPotential(gt.fft, gt.air, cdih, device="cpu", dtype=torch.float64)

sc = EM.EMScales(
    kinter=1.0,
    air_scale=float(params["ambig_hot"]),
    air_rsw=float(params["rswi_hot"]), air_asym=float(params["asy_hot"]),
    air_mrsw=float(params["mrswi_hot"]), air_masym=float(params["masy_hot"]),
    air_ceiling=1000.0, cdih_scale=1.0)
active = gt.active(seed)

X0 = torch.tensor(x, dtype=torch.float64)
pairs, intra = pot.pairs_for(X0)
F0, e0 = pot.force_fn(X0, pairs, intra, active[None], sc)
print(f"E(input) = {e0:.4f} kcal/mol   |F| rms = "
      f"{float((F0*F0).sum().div(F0.numel()).sqrt()):.4f}")

# ---- (A) finite-difference gradient check on sampled free atoms -----------
print("\n(A) gradient self-consistency (central FD vs autograd force):")
rng = np.random.default_rng(0)
free_idx = np.nonzero(free)[0]
samp = rng.choice(free_idx, size=min(8, len(free_idx)), replace=False)
h = 1e-5
maxrel = 0.0


def energy_at(xx):
    p, i = pot.pairs_for(xx)
    e = pot.energy(xx[None], p, i, torch.as_tensor(active[None]), sc)
    return float(e.reshape(-1)[0])


for a in samp:
    for c in range(3):
        xp = X0.clone(); xp[a, c] += h
        xm = X0.clone(); xm[a, c] -= h
        gfd = (energy_at(xp) - energy_at(xm)) / (2 * h)   # dE/dx
        ga = -float(F0[a, c])                             # autograd dE/dx
        rel = abs(gfd - ga) / (abs(ga) + 1.0)
        maxrel = max(maxrel, rel)
print(f"    sampled {len(samp)} atoms, max relative error {maxrel:.2e} "
      f"(PASS < 1e-4)" if maxrel < 1e-4 else
      f"    sampled {len(samp)} atoms, max relative error {maxrel:.2e} "
      f"** FAIL **")

# ---- (B) minimise from the CNS structure ----------------------------------
print("\n(B) minimise from input (near a CNS minimum):")
xb, ib = EM.powell_minimize(pot, X0, free, sc, active, nstep=nstep,
                            drop=10.0, record=True)
h = ib["E"]
mono = all(h[i + 1] <= h[i] + 1e-6 for i in range(len(h) - 1))
print(f"    E {ib['E0']:.4f} -> {ib['Efinal']:.4f}  (dE {ib['Efinal']-ib['E0']:+.4f}), "
      f"grad_rms {ib['grad_rms0']:.3e} -> {ib['grad_rms']:.3e}, "
      f"steps {ib['nstep']}, resets {ib['nreset']}, monotone {mono}")

# ---- (C) perturb then minimise --------------------------------------------
print(f"\n(C) perturb free atoms by N(0,{sigma} A) then minimise:")
g = torch.Generator().manual_seed(1)
Xp = X0.clone()
noise = sigma * torch.randn(X0.shape, generator=g, dtype=torch.float64)
fmask = torch.as_tensor(free).bool()[:, None]
Xp = Xp + noise * fmask
pp, ip = pot.pairs_for(Xp)
_, ep = pot.force_fn(Xp, pp, ip, active[None], sc)
xc, ic = EM.powell_minimize(pot, Xp, free, sc, active, nstep=nstep,
                            drop=10.0, record=True)
hc = ic["E"]
mono = all(hc[i + 1] <= hc[i] + 1e-6 for i in range(len(hc) - 1))
print(f"    E(perturbed) {ic['E0']:.4f} -> {ic['Efinal']:.4f} "
      f"(dE {ic['Efinal']-ic['E0']:+.4f}), E(input) {e0:.4f}")
print(f"    grad_rms {ic['grad_rms0']:.3e} -> {ic['grad_rms']:.3e}  (drop "
      f"{ic['grad_rms0']/max(ic['grad_rms'],1e-30):.1f}x), "
      f"steps {ic['nstep']}, monotone {mono}")
print(f"    recovered within {ic['Efinal']-e0:+.3f} of input energy "
      f"(perturbation added {ep-e0:+.1f})")
