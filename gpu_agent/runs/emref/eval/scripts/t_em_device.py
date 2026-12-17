"""emref perf revision equality tests (CPU, or GPU with --device cuda).
Written by an AI agent; not yet reviewed by a human.

  1. build_pairs_compact == build_pairs (same pairs, same order; one-sided and
     symmetric lists)
  2. Triton cdie_shift kernel == PyTorch cdie_shift path (energies, forces)
     (on a CPU: TRITON_INTERPRET=1)
  3. device-resident ZXCGR emref == host-numpy ZXCGR emref (3 EM stages,
     final coordinates and per-model energies)

usage: t_em_device.py [--device cpu|cuda] [--models 2] [--nem 20] [--skip-triton]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/projects/btl_scratch/bucar/haddock3_gpu/src")
from haddock.gear.config import load as load_cfg  # noqa: E402
from haddock.modules.refinement.emref.gpu import protocol as PR  # noqa: E402
from haddock.modules.refinement.flexref.gpu import parity as PAR  # noqa: E402
from haddock.modules.sampling.rigidbody.gpu import cnsio  # noqa: E402
from haddock.modules.sampling.rigidbody.gpu import parity as rbp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--pair", default="PeNi4_vs_ompC_ATCC_25922")
ap.add_argument("--models", type=int, default=2)
ap.add_argument("--nem", type=int, default=20)
ap.add_argument("--skip-triton", action="store_true")
ap.add_argument("--work", default=None)
a = ap.parse_args()
dev = torch.device(a.device)
GA = Path("/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent")
pair = a.pair
R = Path(rbp.pair_row(pair)["haddock_run"])
work = Path(a.work) if a.work else GA / f"runs/emref/dev/{pair}_in"
work.mkdir(parents=True, exist_ok=True)
cfg = load_cfg(R / "05_emref" / "params.cfg")["final_cfg"]
params = dict(cfg[[k for k in cfg if k.startswith("emref")][0]])
io = (R / "00_topoaa" / "io.json").read_text()
for f in sorted((R / "00_topoaa").iterdir()):
    if f.name.endswith((".psf.gz", ".psf")):
        dst = work / f.name.replace(".gz", "")
        if not dst.exists():
            rbp.gunzip_to(f, dst) if f.name.endswith(".gz") else shutil.copy(f, dst)
psf = sorted(p.name for p in work.glob("*.psf"))
psf.sort(key=lambda n: io.find(n.replace(".psf", "")))
tbl = Path(params["ambig_fname"]).name
if not (work / tbl).exists():
    shutil.copy(R / params["ambig_fname"], work / tbl)
gt = PAR.GPUTerms([work / n for n in psf], work / tbl, params, device=str(dev), fp64=True)
emio = json.load(open(R / "05_emref" / "io.json"))
inmods = emio["input"][:a.models]
X0, seeds = [], []
for m in inmods:
    src = R / "03_flexref" / (m["file_name"] + ".gz")
    dst = work / ("emin_" + m["file_name"])
    if not dst.exists():
        rbp.gunzip_to(src, dst)
    X0.append(cnsio.read_pdb_coords(dst, gt.fft.ff.top.atoms))
    seeds.append(int(m["seed"]))
X0 = np.stack(X0)
print(f"{pair}: {len(X0)} models, {X0.shape[1]} atoms, device {dev}")
ok_all = True

# ---------------------------------------------------------------- 1. lists
bf = PR.BatchEmref(gt, params, X0, seeds, [], device=str(dev), dtype=torch.float64,
                   pair_dtype=torch.float32)
pot = bf.pot
Xt = bf.X0ref
free = torch.ones(bf.B, bf.N, dtype=torch.bool, device=dev)
for sym in (False, True):
    saved = pot._use_triton
    pot._use_triton = sym            # sym lists are built for the Triton path
    pot.compact_pairs = False
    p_old = pot.build_pairs(Xt, "em", free=free)
    pot.compact_pairs = True
    p_new = pot.build_pairs(Xt, "em", free=free)
    pot._use_triton = saved
    same = all(torch.equal(p_old[k].long(), p_new[k].long()) for k in ("b", "i", "j", "bounds")) \
        and all(torch.equal(p_old[k], p_new[k]) for k in ("is14", "intra"))
    print(f"[1] build_pairs_compact sym={sym}: {p_new['n']} pairs, idx dtype "
          f"{p_new['b'].dtype}, identical={same}")
    ok_all &= same

# ------------------------------------------------------------- 2. Triton
if not a.skip_triton:
    from haddock.modules.refinement.flexref.gpu.kernels_triton import pair_nonbonded
    pot._use_triton = True
    pot.compact_pairs = True
    X1 = Xt[:1].contiguous()
    pr = pot.build_pairs(X1, "em", free=free[:1])
    t0 = time.time()
    prm = pot.nb_prm(1.0)
    e_t, F_t = pair_nonbonded(X1, pr["b"], pr["i"], pr["j"], pr["is14"], pr["intra"], None,
                              pot.ti32, pot.qc, pot.tab6, pot.T, prm, 1, pot.N, pot.pdt,
                              jside=False, cdie=True)
    Et = float(e_t.sum())
    t1 = time.time()
    pot._use_triton = False
    E_p, F_p = pot.nonbonded(X1, pr, 1.0)
    Ep = float(E_p.sum())
    dF = float((F_t.reshape(1, -1, 3).to(torch.float64) - F_p).abs().max())
    Fs = float(F_p.abs().max())
    okt = abs(Et - Ep) <= 1e-4 * max(1.0, abs(Ep)) and dF <= 1e-4 * max(1.0, Fs)
    print(f"[2] Triton cdie vs PyTorch: E {Et:.6f} vs {Ep:.6f} (d {Et - Ep:.2e}), "
          f"max|dF| {dF:.2e} (max|F| {Fs:.1f}), {t1 - t0:.1f}s -> {'PASS' if okt else 'FAIL'}")
    ok_all &= okt
    pot._use_triton = dev.type == "cuda"

# ------------------------------------- 4. full EM energy, Triton vs PyTorch
if not a.skip_triton:
    Xb = bf.X0ref
    res4 = {}
    for tri in (True, False):
        pot.use_triton = tri
        pot.compact_pairs = True
        pr = pot.build_pairs(Xb, "em", free=free)
        E, F = pot.energy_forces(Xb, pr, bf.sc)
        res4[tri] = (E.detach().cpu().numpy(), F.detach().cpu().numpy())
        del pr
    pot.use_triton = dev.type == "cuda"
    dE = float(np.abs(res4[True][0] - res4[False][0]).max())
    dF = float(np.abs(res4[True][1] - res4[False][1]).max())
    Fs = float(np.abs(res4[False][1]).max())
    ok4 = dE <= 1e-3 and dF <= 1e-4 * max(1.0, Fs)
    print(f"[4] EM energy_forces (nb+AIR+bonded, emref scales) Triton vs PyTorch: "
          f"max|dE| {dE:.2e} (E {np.round(res4[False][0], 3)}), max|dF| {dF:.2e} "
          f"(max|F| {Fs:.1f}) -> {'PASS' if ok4 else 'FAIL'}")
    ok_all &= ok4

# ----------------------------------------------------------- 3. minimiser
p2 = dict(params)
p2["nemsteps"] = a.nem
res = {}
for host in (True, False):
    os.environ["H3GPU_HOST_ZXCGR"] = "1" if host else "0"
    b2 = PR.BatchEmref(gt, p2, X0, seeds, [], device=str(dev), dtype=torch.float64,
                       pair_dtype=torch.float32, log=print)
    t0 = time.time()
    Xf = b2.run()
    pr = b2.pot.build_pairs(Xf, "em", free=free)
    E, _ = b2.pot.energy_forces(Xf, pr, b2.sc)
    res[host] = (Xf.detach().cpu().numpy(), E.detach().cpu().numpy(), time.time() - t0)
dX = float(np.abs(res[True][0] - res[False][0]).max())
dE = float(np.abs(res[True][1] - res[False][1]).max())
okm = dX < 1e-3 and dE < 1e-3
print(f"[3] device vs host ZXCGR ({a.nem} steps x 3): max|dX| {dX:.2e} A, max|dE| {dE:.2e}; "
      f"E host {np.round(res[True][1], 4)} device {np.round(res[False][1], 4)}; "
      f"time host {res[True][2]:.1f}s device {res[False][2]:.1f}s -> {'PASS' if okm else 'FAIL'}")
ok_all &= okm
print("ALL PASS" if ok_all else "SOME FAIL")
