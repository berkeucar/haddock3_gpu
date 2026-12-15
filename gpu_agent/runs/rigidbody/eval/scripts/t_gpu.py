"""GPU (float32) checks + throughput probe of the batched rigidbody engine on a DEV pair.
Written by an AI agent (rigidbody stage); not yet reviewed by a human.
    python t_gpu.py PAIR NMODELS_BENCH
Compares protocol_gpu.DockSystem on cuda/float32 with the same code on cpu/float64
(which equals the NumPy references, checked in t_cpu.py), then times Docker on
NMODELS_BENCH models (seeds 5918...)."""
import sys, time, json
import numpy as np, torch
from pathlib import Path
from haddock.modules.sampling.rigidbody.gpu import cnsio, solvation_ref as sr, parity
from haddock.modules.sampling.rigidbody.gpu import protocol_gpu as pg

pair, nbench = sys.argv[1], int(sys.argv[2])
work = Path(f"/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/dev/parity_{pair}")
params, names = parity.setup(pair, work)
d = work / "inputs"
top = cnsio.read_mtf(d / names["psf"][0]); [top.extend(cnsio.read_mtf(d / p)) for p in names["psf"][1:]]
nb, fix = cnsio.read_oplsx(parity.TOPPAR / "protein-allhdg5-4.param")
ut, A, B = cnsio.lj_tables(top.type, nb, fix)
ti = np.array([ut.index(t.upper()) for t in top.type]); q = np.array(top.charge)
seg = np.array(top.segid); ia, ib = np.nonzero(seg == "A")[0], np.nonzero(seg == "B")[0]
rest = cnsio.read_tbl(d / names["tbl"], top)
xin = cnsio.read_pdb_coords(d / names["pdb"][0], top); xp = cnsio.read_pdb_coords(d / names["pdb"][1], top); xin[ib] = xp[ib]
rad = sr.surface_radii(ti, A, B); asp = sr.asp_cns(top)
G = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cuda", dtype=torch.float32)
C = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cpu", dtype=torch.float64)
print(f"{pair}: Na {G.Na} Nb {G.Nb} K {G.K} AIR pairs {G.npair_air} tiles {G.TA}x{G.TB}", flush=True)
# random poses at several separations (clash .. contact .. apart)
Ms, ts, acts = [], [], []
for k in range(64):
    act, RA, pA, RB, pB = G.initial(5918 + k)
    dist = 10.0 + 0.5 * k
    pB = pA + (pB - pA) / np.linalg.norm(pB - pA) * dist
    Ms.append(RA.T @ RB); ts.append(RA.T @ (pB - pA)); acts.append(act)
Ms, ts, acts = np.array(Ms), np.array(ts), np.array(acts)
one = np.ones(64)
def ev(S, dt):
    T = lambda a: torch.as_tensor(a, device=S.dev, dtype=dt)
    T64 = lambda a: torch.as_tensor(a, device=S.dev, dtype=torch.float64)
    return S.evaluate(T64(Ms), T64(ts), T(one), T(one), T(32 * one), torch.as_tensor(acts, device=S.dev)).cpu().numpy()
rg, rc = ev(G, torch.float32), ev(C, torch.float64)
for j, name in enumerate(["vdw", "elec", "air", "Hx", "Hy", "Hz", "Tx", "Ty", "Tz"]):
    err = np.abs(rg[:, j] - rc[:, j]); rel = err / np.maximum(1.0, np.abs(rc[:, j]))
    print(f"  {name:5s} max rel err fp32 vs fp64 {rel.max():.2e}  (median |ref| {np.median(np.abs(rc[:, j])):.3g})")
# Triton kernels vs the PyTorch path (same device, fp32), and timing split
import os
os.environ["H3GPU_NO_TRITON"] = "1"
Gp = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cuda", dtype=torch.float32)
os.environ["H3GPU_NO_TRITON"] = "0"
os.environ["H3GPU_NB_FP32"] = "1"
G32 = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cuda", dtype=torch.float32)
os.environ["H3GPU_NB_FP32"] = "0"
print("  triton:", G.triton, "torch path:", not Gp.triton, "nb fp64:", G.nb_fp64, "G32 nb fp64:", G32.nb_fp64)
r32 = ev(G32, torch.float32)
for j, name in enumerate(["vdw", "elec", "air", "Hx", "Hy", "Hz", "Tx", "Ty", "Tz"]):
    print(f"  {name:5s} nb-fp32 variant vs fp64 max rel {np.abs(r32[:, j] - rc[:, j]).max() / max(1.0, np.abs(rc[:, j]).max()):.2e}")
rp = ev(Gp, torch.float32)
for j, name in enumerate(["vdw", "elec", "air", "Hx", "Hy", "Hz", "Tx", "Ty", "Tz"]):
    print(f"  {name:5s} triton vs torch max rel {np.abs(rg[:, j] - rp[:, j]).max() / max(1.0, np.abs(rp[:, j]).max()):.2e}")
rep = 32
TT = lambda a: torch.as_tensor(np.concatenate([a] * rep), device="cuda", dtype=torch.float64)
Mb, tb_ = TT(Ms), TT(ts)
ab = torch.as_tensor(np.concatenate([acts] * rep), device="cuda")
onb = torch.ones(64 * rep, device="cuda"); zb = torch.zeros(64 * rep, device="cuda")
for lab, S_ in (("triton", G), ("tri-f32", G32), ("torch", Gp)):
    for term, (wv_, sa_) in (("nonbonded", (onb, zb)), ("air", (zb, 32 * onb))):
        S_.evaluate(Mb, tb_, wv_, wv_, sa_, ab); torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            S_.evaluate(Mb, tb_, wv_, wv_, sa_, ab)
        torch.cuda.synchronize()
        print(f"  timing {lab:6s} {term:9s}: {(time.time() - t0) / 3 * 1000:.1f} ms per {64 * rep} models")
del Gp, G32
# surfaces
X = np.stack([G.coords(*G.initial(5918 + k)[1:]) for k in range(4)])
for k in range(4):   # bring into contact
    pass
Xc0 = []
for k in range(8):   # contact poses for the surface check
    act, RA, pA, RB, pB = G.initial(6918 + k)
    pB = pA + (pB - pA) / np.linalg.norm(pB - pA) * (14.0 + k)
    Xc0.append(G.coords(RA, pA, RB, pB))
X = np.array(Xc0)
bg, dg = G.surf.bsa_desolv(torch.as_tensor(X, device="cuda", dtype=torch.float32))
bc, dc = C.surf.bsa_desolv(torch.as_tensor(X, dtype=torch.float64), shortcut=False)
print("  surface (contact poses; gpu fp32 shortcut vs cpu fp64 full) bsa gpu", np.round(bg, 3), "cpu", np.round(bc, 3), "desolv", np.round(dg, 4), np.round(dc, 4))
# throughput probe
D = pg.DockPool(G, nslots=min(2048, nbench))
t0 = time.time(); res = []
for r in D.run(list(range(5001, 5001 + nbench)), [917 + m for m in range(5001, 5001 + nbench)]):
    res.append(r)
torch.cuda.synchronize(); el = time.time() - t0
print(f"bench: {nbench} models docked in {el:.1f}s -> {el / nbench * 10000:.0f}s per 10000 (no surfaces/IO)", D.stats, flush=True)
# surfaces for the bench candidates
t0 = time.time()
cand = [c for r in res for c in r["best"]]
Xc = torch.as_tensor(np.stack([G.coords(c["R"][0], c["p"][0], c["R"][1], c["p"][1]) for c in cand]), device="cuda", dtype=torch.float32)
for a in range(0, len(cand), 32):
    G.surf.bsa_desolv(Xc[a:a + 32])
torch.cuda.synchronize(); el2 = time.time() - t0
print(f"bench: surfaces for {len(cand)} candidates {el2:.1f}s -> {el2 / nbench * 10000:.0f}s per 10000", flush=True)
print(f"peak mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
proj = (el + el2) / nbench * 10000
Path(sys.argv[3] if len(sys.argv) > 3 else "proj.json").write_text(json.dumps(dict(projected_s=proj)))
