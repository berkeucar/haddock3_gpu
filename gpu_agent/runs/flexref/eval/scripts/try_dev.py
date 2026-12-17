"""flexref GPU try on a DEV pair: batched protocol on the pair's seletop models.
Written by an AI agent; not a gate by itself (Gate 1 parity / Gate 3 stats are
separate). Refuses validation pairs.

  try_dev.py prep  --pair P --work W            (CPU: copy starts, read seeds)
  try_dev.py run   --pair P --work W --out O [--budget-min 22] [--models N]
                   [--pair-dtype 32|64] [--device cuda]
  try_dev.py write --pair P --work W --out O    (CPU: GPUTerms + PDB/REMARKs)

`run` first times a short pass (all models, 3 TAD steps per cycle, 4 EM calls),
projects the full-length time, and runs the FULL protocol on as many models as
fit the budget (all if possible). Writes O/X.npz (final coordinates, model
numbers), O/timing.json, O/run.log.
`write` scores every final model with the Gate-1 terms (parity.GPUTerms, which
match CNS REMARKs) and writes O/flexref/flexref_<k>.pdb with the REMARK lines
collect_metrics.py parses (score, energies, desolvation, BSA, initial
structure) so the frozen metric code can read the GPU arm.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

GA = Path("/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent")


def refuse_validation(pair):
    val = {l.strip() for l in open(GA / "panels/validation_pairs.txt") if l.strip()}
    if pair in val:
        sys.exit("refused: validation pair")


def starts(run, n=400):
    out = {}
    for k in range(1, n + 1):
        f = run / "03_flexref" / f"flexref_{k}.pdb.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if "initial structure" in line:
                    out[k] = Path(line.split("-", 1)[1].strip()).name
                    break
    return out


def setup(a):
    from haddock.modules.refinement.flexref.gpu import parity as PAR
    from haddock.modules.sampling.rigidbody.gpu import parity as rbp
    work = Path(a.work)
    params, names, seeds = PAR.setup(a.pair, work)
    run = Path(rbp.pair_row(a.pair)["haddock_run"])
    return PAR, rbp, work, params, names, seeds, run


def cmd_prep(a):
    PAR, rbp, work, params, names, seeds, run = setup(a)
    st = starts(run)
    d = work / "inputs"
    for k, s in st.items():
        dst = d / f"start_{k}.pdb"
        if not dst.exists():
            src = run / "01_rigidbody" / (s + ".gz")
            rbp.gunzip_to(src, dst) if src.exists() else dst.write_text(
                (run / "01_rigidbody" / s).read_text())
    (work / "starts.json").write_text(json.dumps({str(k): v for k, v in st.items()}))
    print(f"prep {a.pair}: {len(st)} starts in {d}")


def load(a, PAR, work, params, names):
    import torch  # noqa: F401
    from haddock.modules.sampling.rigidbody.gpu import cnsio
    d = work / "inputs"
    gt = PAR.GPUTerms([d / n for n in names["psf"]], d / names["tbl"], params,
                      device="cpu", fp64=True)
    st = json.loads((work / "starts.json").read_text())
    models = sorted(int(k) for k in st)
    X0 = np.stack([cnsio.read_pdb_coords(d / f"start_{k}.pdb", gt.ff.top.atoms) for k in models])
    nfle = int(params.get("nfle", 0))
    fle = [(int(params[f"fle_sta_{k}"]), int(params[f"fle_end_{k}"]), params[f"fle_seg_{k}"])
           for k in range(1, nfle + 1)]
    return gt, models, X0, fle, st


def cmd_run(a):
    import torch
    from haddock.modules.refinement.flexref.gpu import batch_md as BM
    PAR, rbp, work, params, names, seeds, run = setup(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(*s):
        msg = " ".join(str(x) for x in s)
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    torch.set_num_threads(a.threads)
    if a.device == "cuda" and a.mem_gib:
        # the module's allocator cap (engine.run_flexref_gpu, gpu_mem_gib)
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / tot), 0)
    gt, models, X0, fle, st = load(a, PAR, work, params, names)
    if a.models:
        models, X0 = models[:a.models], X0[:a.models]
    sd = [seeds[k] for k in models]
    pdt = torch.float32 if a.pair_dtype == "32" else torch.float64
    log(f"{a.pair}: {len(models)} models, device {a.device} "
        f"({torch.cuda.get_device_name(0) if a.device == 'cuda' else 'cpu'}), pair dtype {pdt}")
    # fp32 vs fp64 pair arithmetic on the first 4 models (energy/force check)
    if a.device == "cuda":
        from haddock.modules.refinement.flexref.gpu import batch_pot as BP
        from haddock.modules.refinement.flexref.gpu import em as EM
        from haddock.modules.refinement.flexref.gpu import ssdihed as SSD
        cd = [SSD.build(gt.ff.top.atoms, X0[b], ["A", "B"], 10.0) for b in range(4)]
        act = np.stack([gt.active(s) for s in sd[:4]])
        Xc = torch.as_tensor(X0[:4], device="cuda", dtype=torch.float64)
        sc = BM.initial_em_scales(params)
        res = {}
        for name, dt in (("64", torch.float64), ("32", torch.float32)):
            bp = BP.BatchPotential(gt.fft, gt.air, cd, act, device="cuda", pair_dtype=dt)
            pr = bp.build_pairs(Xc, "em", free=torch.ones(4, Xc.shape[1], dtype=torch.bool,
                                                          device="cuda"))
            res[name] = bp.energy_forces(Xc, pr, sc)
        dE = float((res["64"][0] - res["32"][0]).abs().max())
        dF = float(((res["64"][1] - res["32"][1]).abs().max() / res["64"][1].abs().max()))
        log(f"pair fp32 vs fp64 on 4 starts: max|dE| {dE:.3e} kcal (E ~ "
            f"{float(res['64'][0][0]):.1f}), max rel dF {dF:.3e}")
    # timing passes at two batch sizes (a few TAD steps per cycle, a few EM
    # calls); the driver times stage setup and steps separately. Fit
    # t(B) = a + b B per stage to choose the largest B whose FULL run fits.
    nshort, nemshort = a.short_nstep, 6
    nem_full = int(params.get("nemsteps", 200))
    big = min(len(models), a.big_b) if a.big_b else len(models)
    sizes = sorted({big, min(len(models), a.small_b)}, reverse=True)
    fits = {}
    timing = dict(passes={})
    for Bt in sizes:
        t0 = time.time()
        bf = BM.BatchFlexref(gt.ff, gt, params, X0[:Bt], sd[:Bt], fle, device=a.device,
                             pair_dtype=pdt, seed_rng=12345, log=log)
        t1 = time.time()
        _, sh = bf.run(nstep_override=nshort, nem=nemshort)
        tm = sh["timing"]
        per = {}
        for st in bf.sched:
            # graph captures (one per cycle in both passes) count as setup
            cap = tm[st.name].get("capture_s", 0.0)
            per[st.name] = (tm[st.name]["setup_s"] + cap,
                            (tm[st.name]["steps_s"] - cap) / max(1, tm[st.name]["steps"]),
                            sum(c.nstep for c in st.cycles))
        for k in ("em_initial", "em_final"):
            per[k] = (0.0, tm[k]["s"] / nemshort, nem_full)
        proj = (t1 - t0) + sum(su + ps * n for su, ps, n in per.values())
        log(f"timing pass B={Bt}: init {t1 - t0:.1f} s; " + "; ".join(
            f"{k} {ps * 1e3:.0f} ms/step(+{su:.0f}s)" for k, (su, ps, n) in per.items())
            + f"; projected FULL {proj / 60:.1f} min; stats {sh['stats']}")
        log(f"  pass B={Bt} detail: " + BM.timing_summary(tm))
        fits[Bt] = (t1 - t0, per)
        timing["passes"][Bt] = dict(init_s=t1 - t0, timing=tm, stats=sh["stats"],
                                    projected_full_s=proj)
    if a.profile and a.device == "cuda":
        from torch.profiler import ProfilerActivity, profile
        Bt = sizes[0]
        bf = BM.BatchFlexref(gt.ff, gt, params, X0[:Bt], sd[:Bt], fle, device=a.device,
                             pair_dtype=pdt, seed_rng=1, log=lambda *x: None)
        st = bf.sched[-1]
        bf.stage(st, nstep_override=2)               # warm-up (also moves X)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            bf.stage(st, nstep_override=3)
        log("PROFILE cool3 stage, B=%d, 3 steps/cycle:" % Bt)
        log(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
        log(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25))
    (out / "timing.json").write_text(json.dumps(timing, indent=1, default=float))

    def proj_at(B):
        if len(fits) == 1:
            (Bt, (init, per)), = fits.items()
            return init + sum(su + ps * n for su, ps, n in per.values())
        (B1, (i1, p1)), (B2, (i2, p2)) = sorted(fits.items())
        tot = i2
        for k in p1:
            su = p1[k][0] + (p2[k][0] - p1[k][0]) * (B - B1) / (B2 - B1)
            ps = p1[k][1] + (p2[k][1] - p1[k][1]) * (B - B1) / (B2 - B1)
            tot += max(su, 0) + max(ps, p1[k][1] * 0.5) * p1[k][2]
        return tot

    remain = a.budget_min * 60 - (time.time() - t_start)
    B = 0
    for cand in [big] + [b for b in (300, 200, 150, 100, 64, 32, 16) if b < big]:
        if proj_at(cand) < 0.9 * remain:
            B = cand
            break
    log(f"budget: {remain / 60:.1f} min left; chosen full-run B={B} "
        f"(projected {proj_at(B) / 60 if B else float('nan'):.1f} min)")
    timing["chosen_B"] = B
    (out / "timing.json").write_text(json.dumps(timing, indent=1, default=float))
    if B == 0:
        log("NO full run this try (timing only)")
        return
    if torch.cuda.is_available() and a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t3 = time.time()
    bf = BM.BatchFlexref(gt.ff, gt, params, X0[:B], sd[:B], fle, device=a.device,
                         pair_dtype=pdt, seed_rng=2026, log=log)
    X, info = bf.run(nstep_override=a.test_nstep or None, nem=a.test_nem or None)
    if a.device == "cuda":
        torch.cuda.synchronize()
    t4 = time.time()
    timing.update(full_B=B, full_s=t4 - t3, stats=info["stats"],
                  peak_mem_gib=(torch.cuda.max_memory_allocated() / 2 ** 30
                                if a.device == "cuda" else None),
                  records=info["records"],
                  em_initial={k: np.asarray(v).tolist() for k, v in info["em_initial"].items()},
                  em_final={k: np.asarray(v).tolist() for k, v in info["em_final"].items()})
    log("FULL run timing: " + BM.timing_summary(info["timing"]))
    log(f"FULL run: B={B} in {(t4 - t3) / 60:.1f} min ({(t4 - t3) / B:.2f} s/model); "
        f"stats {info['stats']}; peak mem {timing['peak_mem_gib']}")
    np.savez(out / "X.npz", X=X.cpu().numpy(), models=np.array(models[:B]),
             seeds=np.array(sd[:B]))
    (out / "timing.json").write_text(json.dumps(timing, indent=1, default=float))
    log("done")


def cmd_write(a):
    import torch
    from haddock.modules.sampling.rigidbody.gpu import cnsio  # noqa: F401
    PAR, rbp, work, params, names, seeds, run = setup(a)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    z = np.load(out / "X.npz")
    gt, models, X0, fle, st = load(a, PAR, work, params, names)
    atoms = gt.ff.top.atoms
    od = out / "flexref"
    od.mkdir(exist_ok=True)
    for X, k, s in zip(z["X"], z["models"], z["seeds"]):
        g = gt.terms(X, int(s))
        total = g["vdw"] + g["elec"] + g["air"]        # REMARK 'total' (cdih omitted here)
        lines = [f'REMARK FILENAME="flexref_{k}.pdb"',
                 f"REMARK HADDOCK score: {g['score']:.6f}",
                 f"REMARK initial structure {k} - ../01_rigidbody/{st[str(k)]}",
                 "REMARK            total,bonds,angles,improper,dihe,vdw,elec,air,cdih,coup,"
                 "rdcs,vean,dani,xpcs,rg",
                 "REMARK energies: " + ", ".join(f"{v:.6g}" for v in (
                     total, g["bonds"], g["angles"], g["improper"], g["dihe"], g["vdw"],
                     g["elec"], g["air"], 0, 0, 0, 0, 0, 0, 0)),
                 f"REMARK Desolvation energy: {g['desolv']:.6g}",
                 f"REMARK buried surface area: {g['bsa']:.6g}"]
        for i in range(len(atoms.name)):
            nm = atoms.name[i]
            nm = f" {nm:<3s}" if len(nm) < 4 else nm
            lines.append(f"ATOM  {i + 1:5d} {nm} {atoms.resname[i]:<4s}{atoms.segid[i]:1s}"
                         f"{int(atoms.resid[i]):4d}    {X[i, 0]:8.3f}{X[i, 1]:8.3f}{X[i, 2]:8.3f}"
                         f"  1.00 15.00      {atoms.segid[i]:<4s}")
        lines.append("END")
        (od / f"flexref_{k}.pdb").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(z['models'])} models to {od}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "run", "write"])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out")
    ap.add_argument("--budget-min", type=float, default=22.0)
    ap.add_argument("--models", type=int, default=0)
    ap.add_argument("--pair-dtype", default="32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--short-nstep", type=int, default=10)
    ap.add_argument("--small-b", type=int, default=64)
    ap.add_argument("--big-b", type=int, default=0, help="largest batch tried (0 = all models)")
    ap.add_argument("--mem-gib", type=float, default=20.5, help="allocator cap as in the module")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--test-nstep", type=int, default=0, help="testing only: cap steps/cycle")
    ap.add_argument("--test-nem", type=int, default=0, help="testing only: cap EM calls")
    a = ap.parse_args()
    refuse_validation(a.pair)
    {"prep": cmd_prep, "run": cmd_run, "write": cmd_write}[a.mode](a)


if __name__ == "__main__":
    main()
