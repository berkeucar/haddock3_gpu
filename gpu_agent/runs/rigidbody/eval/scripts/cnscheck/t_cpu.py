# CPU (float64) checks of protocol_gpu against the NumPy references. AI-written test.
import sys, time, numpy as np, torch
sys.path.insert(0, "/projects/btl_scratch/bucar/haddock3_gpu/src")
from pathlib import Path
from haddock.modules.sampling.rigidbody.gpu import cnsio, energy_ref as er, solvation_ref as sr, parity
from haddock.modules.sampling.rigidbody.gpu import protocol_gpu as pg, protocol_ref as pr
pair = sys.argv[1] if len(sys.argv) > 1 else "PeNi4_vs_ompC_ATCC_25922"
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
t0 = time.time()
S = pg.DockSystem(xin, ia, ib, ti, q, A, B, rest, rad, asp, params, device="cpu", dtype=torch.float64)
print(f"setup {time.time()-t0:.1f}s  Na {S.Na} Nb {S.Nb} K {S.K} air pairs {S.npair_air} tiles {S.TA}x{S.TB}")
rng = np.random.default_rng(1)
# ---- energy/gradient check on random near-contact poses
for trial in range(4):
    act, RA, pA, RB, pB = S.initial(917 + 5001 + trial)
    pB = pA + (pB - pA) / np.linalg.norm(pB - pA) * (18.0 + 3 * trial)   # bring into contact
    x = S.coords(RA, pA, RB, pB)
    v, el, ga, gb = er.nonbonded_grad(x[ia], x[ib], ti[ia], ti[ib], q[ia], q[ib], A, B)
    ea, gaa = er.air_grad(x, rest, 32.0, act)
    g = np.zeros_like(x); g[ia] += ga; g[ib] += gb; g += gaa
    Mr = (RA.T @ RB)[None]; tr = (RA.T @ (pB - pA))[None]
    T = lambda a: torch.as_tensor(a, dtype=torch.float64)
    r = S.evaluate(torch.as_tensor(Mr), torch.as_tensor(tr), T([1.0]), T([1.0]), T([32.0]), torch.as_tensor(act[None])).numpy()[0]
    FB = RA @ r[3:6]; tauB = RA @ r[6:9]; tauA = -RA @ (r[6:9] + np.cross(tr[0], r[3:6]))
    FBref = g[ib].sum(0); tauBref = np.cross(x[ib] - pB, g[ib]).sum(0); tauAref = np.cross(x[ia] - pA, g[ia]).sum(0)
    print(f"pose {trial}: vdw {r[0]:.6f}/{v:.6f} elec {r[1]:.6f}/{el:.6f} air {r[2]:.6f}/{ea:.6f} | "
          f"dF {np.abs(FB-FBref).max():.2e} dtauB {np.abs(tauB-tauBref).max():.2e} dtauA {np.abs(tauA-tauAref).max():.2e} (|F| {np.abs(FBref).max():.2e})")
    # surface vs reference
    if trial < 2:
        b_ref, d_ref, *_ = sr.bsa_desolv(x, [ia, ib], rad, asp)
        b, dd = S.surf.bsa_desolv(T(x[None]), chunk_entries=2048)
        print(f"   bsa {b[0]:.4f}/{b_ref:.4f}  desolv {dd[0]:.5f}/{d_ref:.5f}")
# ---- protocol vs protocol_ref traces (models 1-3)
if "--proto" in sys.argv:
    D = pg.Docker(S, nslots=3)
    t0 = time.time()
    for res in D.run([1, 2, 3], [918, 919, 920]):
        print(res["model"], res["trace"], [(round(b["vdw"], 4), round(b["elec"], 5), round(b["air"], 3)) for b in res["best"]])
    print(f"protocol {time.time()-t0:.0f}s", D.stats)
