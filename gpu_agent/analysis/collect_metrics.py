#!/usr/bin/env python3
"""Extract the metrics defined in STATS_PLAN.md from HADDOCK3 run directories.

Frozen (human-owned): metric definitions live here so that every arm
(cpu_orig, cpu_reseed, gpu) is measured by the same code.

    # per-model table for one stage of one arm of one pair
    collect_metrics.py models --stage flexref --pair P --arm gpu \
        --stage-dir RUN/03_flexref --ref REF.pdb [--orig-stage-dir ORIG/03_flexref] \
        --out METRICS/flexref/P/gpu.csv

    # pair-level metrics for a stage, computed on starts common to all arms
    collect_metrics.py pairs --stage flexref --metrics-dir METRICS/flexref --out pairs.csv

    # end-to-end metrics from a finished run
    collect_metrics.py final --pair P --arm gpu --run-dir RUN --orig-best REF.pdb --out final.csv

    # GPU performance for a module inside a run
    collect_metrics.py perf --pair P --run-dir RUN --job-dir JOBDIR --module rigidbody \
        --out perf.csv

Conventions: receptor = chain/segid A, peptide = chain/segid B. REF.pdb is the
cpu_orig run's published cluster_1_model_1 for the pair. L-RMSD = peptide CA
RMSD after superposing receptor CA atoms (matched by residue number).
"""
import argparse
import glob
import csv
import gzip
import io
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

GA = Path(__file__).resolve().parent.parent
TOP_N = 400            # models passed on by seletop in the production config
RB_TOP_FRAC = 0.04     # rigidbody "top" set = best 4% (400 of 10,000; 200 of 5,000)
RB_SPLIT = 5000        # seed set A = models 1..5000, seed set B = 5001..10000
RB_PARSE_N = 2000      # rigidbody models parsed for coordinates/energies: covers
                       # the top 4% of each seed set
LRMSD_CUT = 5.0        # Angstrom
TERMS = ["total", "bonds", "angles", "improper", "dihe", "vdw", "elec", "air",
         "cdih", "coup", "rdcs", "vean", "dani", "xpcs", "rg"]


def opener(f):
    return gzip.open(f, "rt") if str(f).endswith(".gz") else open(f)


def read_model(f):
    """REMARK values and CA coordinates {chain: {resid: xyz}}."""
    rec = {"model": os.path.basename(str(f)).replace(".gz", "")}
    ca = {"A": {}, "B": {}}
    for line in opener(f):
        if line.startswith("REMARK"):
            if "HADDOCK score:" in line:
                rec["score"] = float(line.split(":")[1])
            elif line.startswith("REMARK energies:"):
                vals = [float(x) for x in line.split(":")[1].split(",")]
                rec.update(dict(zip(TERMS, vals)))
            elif "Desolvation energy:" in line:
                rec["desolv"] = float(line.split(":")[1])
            elif "buried surface area:" in line:
                rec["bsa"] = float(line.split(":")[1])
            elif "initial structure" in line:
                rec["start"] = os.path.basename(line.split("-", 1)[1].strip())
        elif line.startswith("ATOM") and line[12:16].strip() == "CA":
            ch = line[21].strip() or line[72:76].strip()[:1]
            if ch in ca:
                ca[ch][int(line[22:26])] = (float(line[30:38]), float(line[38:46]),
                                            float(line[46:54]))
    return rec, ca


def kabsch(P, Q):
    """Rotation R and translations so that (P - pc) @ R + qc ~ Q."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    return U @ D @ Vt, pc, qc


def lrmsd(ca, ref):
    ra = sorted(set(ca["A"]) & set(ref["A"]))
    rb = sorted(set(ca["B"]) & set(ref["B"]))
    if len(ra) < 3 or len(rb) < 1:
        return np.nan
    P = np.array([ca["A"][i] for i in ra])
    Q = np.array([ref["A"][i] for i in ra])
    R, pc, qc = kabsch(P, Q)
    L = (np.array([ca["B"][i] for i in rb]) - pc) @ R + qc
    return float(np.sqrt(((L - np.array([ref["B"][i] for i in rb])) ** 2).sum(1).mean()))


def model_files(stage_dir):
    fs = glob.glob(f"{stage_dir}/*.pdb") + glob.glob(f"{stage_dir}/*.pdb.gz")
    return sorted(fs, key=lambda f: int(re.search(r"_(\d+)\.pdb", f).group(1)))


def io_scores(stage_dir):
    """model -> score from io.json (fast path for 10,000 rigidbody models)."""
    d = json.load(open(Path(stage_dir) / "io.json"))
    out = {Path(o["file_name"]).name: o["score"] for o in d["output"]
           if isinstance(o, dict) and "file_name" in o}
    if len(out) != len(d["output"]):
        # seletop-style io.json stores jsonpickle back-references (py/id); decode
        # with jsonpickle instead of silently scoring a subset of the models
        sys.exit(f"{stage_dir}/io.json: {len(d['output']) - len(out)} outputs are "
                 "back-references; decode with jsonpickle")
    return out


def _one(args):
    f, ref, orig_by_start = args
    rec, ca = read_model(f)
    rec["lrmsd_ref"] = lrmsd(ca, ref) if ref else np.nan
    if orig_by_start is not None and rec.get("start") in orig_by_start:
        _, oca = read_model(orig_by_start[rec["start"]])
        rec["lrmsd_orig_same_start"] = lrmsd(ca, oca)
    return rec


def cmd_models(a):
    ref = read_model(a.ref)[1] if a.ref else None
    files = model_files(a.stage_dir)
    if a.stage == "rigidbody":
        # all 10,000 scores from io.json; parse the best RB_PARSE_N models
        sc = pd.Series(io_scores(a.stage_dir)).rename("score")
        top = set(sc.sort_values().index[:TOP_N])
        parse = set(sc.sort_values().index[:RB_PARSE_N])
        files = [f for f in files if os.path.basename(f).replace(".gz", "") in parse]
    orig = None
    if a.orig_stage_dir:
        orig = {}
        for f in model_files(a.orig_stage_dir):
            st = read_model(f)[0].get("start")
            if st:
                if st in orig:
                    sys.exit(f"duplicate original start: {st}")
                orig[st] = f
    with ProcessPoolExecutor(a.jobs) as ex:
        recs = list(ex.map(_one, [(f, ref, orig) for f in files], chunksize=16))
    df = pd.DataFrame(recs)
    if a.stage == "rigidbody":
        df = sc.rename_axis("model").reset_index().merge(
            df.drop(columns="score"), on="model", how="left")
        df["top400"] = df.model.isin(top)
    df.insert(0, "arm", a.arm)
    df.insert(0, "pair", a.pair)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, mode="x")
    print(f"{a.out}: {len(df)} models")


def rb_metrics(d):
    """rigidbody pair metrics from a per-model table (score for every model,
    coordinates/AIR for the best RB_PARSE_N). The top set is the best 4% by
    score, so the metric means the same thing for 5,000 or 10,000 models."""
    finite_values(d, ["score"])
    t = d.sort_values("score", kind="mergesort").head(round(RB_TOP_FRAC * len(d)))
    finite_values(t, ["lrmsd_ref", "air"])
    return {"rb_score_q01": d.score.quantile(0.01),
            "rb_score_q05": d.score.quantile(0.05),
            "rb_score_median": d.score.median(),
            "rb_top4pct_score_median": t.score.median(),
            "rb_top4pct_air_median": t.air.median(),
            "rb_top4pct_lrmsd_median": t.lrmsd_ref.median(),
            "rb_top4pct_lrmsd_q05": t.lrmsd_ref.quantile(0.05),
            "rb_top4pct_frac_lrmsd5": (t.lrmsd_ref <= LRMSD_CUT).mean()}


def seed_set(d, which):
    """Rows of seed set A (models 1..RB_SPLIT) or B (the rest). Every rigidbody
    model is its own job with seed iniseed + model number, so A and B are two
    independent runs of the same process, already computed."""
    num = d.model.str.extract(r"_(\d+)\.pdb")[0].astype(int)
    if len(d) != 2 * RB_SPLIT or sorted(num) != list(range(1, 2 * RB_SPLIT + 1)):
        sys.exit(f"rigidbody table must hold models 1..{2 * RB_SPLIT} exactly "
                 f"(got {len(d)}); the GPU module must keep CNS numbering and seeds")
    return d[num <= RB_SPLIT] if which == "A" else d[num > RB_SPLIT]


def finite_values(frame, columns):
    for col in columns:
        if col not in frame or not np.isfinite(pd.to_numeric(frame[col], errors="coerce")).all():
            sys.exit(f"missing or non-finite {col}")


def pair_metrics(stage, d, orig):
    """Pair-level metrics for one arm. d, orig: per-model tables (same starts)."""
    p = {"rigidbody": "rb", "flexref": "fr", "emref": "em"}[stage]
    m = {}
    if stage == "rigidbody":
        return rb_metrics(d)
    finite_values(d, ["score", "air", "lrmsd_ref"])
    finite_values(orig, ["score"])
    if d.empty or d.start.isna().any() or d.start.duplicated().any():
        sys.exit("empty or ambiguous common starts")
    m[f"{p}_score_median"] = d.score.median()
    m[f"{p}_score_q05"] = d.score.quantile(0.05)
    m[f"{p}_air_median"] = d.air.median()
    m[f"{p}_lrmsd_median"] = d.lrmsd_ref.median()
    m[f"{p}_lrmsd_q05"] = d.lrmsd_ref.quantile(0.05)
    m[f"{p}_frac_lrmsd5"] = (d.lrmsd_ref <= LRMSD_CUT).mean()
    j = d.merge(orig[["start", "score"]], on="start", suffixes=("", "_orig"),
                validate="one_to_one")
    if len(j) != len(d):
        sys.exit("unmatched paired scores")
    m[f"{p}_paired_dscore_median"] = (j.score - j.score_orig).median()
    # Only the reference arm is compared with itself by definition.
    if d is orig:
        m[f"{p}_paired_lrmsd_median"] = 0.0
    else:
        finite_values(d, ["lrmsd_orig_same_start"])
        m[f"{p}_paired_lrmsd_median"] = d.lrmsd_orig_same_start.median()
    if not all(np.isfinite(value) for value in m.values()):
        sys.exit("non-finite pair metric")
    return m


def cmd_pairs(a):
    rows = []
    root = Path(a.metrics_dir)
    # Stage 0 intentionally has no GPU arm. A missing validation arm must
    # never implicitly turn validation into a CPU-only baseline collection.
    baseline = root.resolve() == GA / "runs/stage0_baseline/eval/metrics" / a.stage
    expected = {"cpu_orig", "cpu_reseed"}
    if not baseline:
        expected.add("gpu")
    if a.stage == "rigidbody":
        expected.remove("cpu_reseed")
    directories = sorted(p for p in root.iterdir() if p.is_dir())
    if not directories:
        sys.exit("no pair directories")
    for pdir in directories:
        arms = {f.stem: pd.read_csv(f) for f in pdir.glob("*.csv")}
        if set(arms) != expected:
            sys.exit(f"{pdir}: expected arms {sorted(expected)}, found {sorted(arms)}")
        for arm, table in arms.items():
            required = {"pair", "arm", "model", "score"}
            if a.stage != "rigidbody":
                required.add("start")
            if not required <= set(table):
                sys.exit(f"{pdir}: missing {arm} columns {sorted(required - set(table))}")
            if (table.empty or not table.arm.eq(arm).all()
                    or not table.pair.eq(pdir.name).all()
                    or table.model.isna().any() or table.model.duplicated().any()):
                sys.exit(f"{pdir}: invalid or duplicate model records for {arm}")
        if a.stage != "rigidbody":  # restrict every arm to the common starts
            for arm, table in arms.items():
                if a.stage == "emref" and not baseline and len(table) != TOP_N:
                    sys.exit(f"{pdir}: expected {TOP_N} models before intersection in {arm}")
                if table.start.isna().any() or table.start.duplicated().any():
                    sys.exit(f"{pdir}: invalid starts in {arm}")
                finite_values(table, ["score", "air", "lrmsd_ref"])
            common = set.intersection(*(set(t.start) for t in arms.values()))
            if not common:
                sys.exit(f"{pdir}: no common starts")
            arms = {k: t[t.start.isin(common)] for k, t in arms.items()}
            for arm, t in arms.items():
                for k, v in pair_metrics(a.stage, t, arms["cpu_orig"]).items():
                    rows.append(dict(pair=pdir.name, arm=arm, metric=k, value=v,
                                     n_models=len(t), source="models"))
        else:
            # No CPU re-run (STATS_PLAN.md section 3): cpu_orig = original seed
            # set A, cpu_reseed = original seed set B, gpu = GPU seed set B.
            split = {"cpu_orig": seed_set(arms["cpu_orig"], "A"),
                     "cpu_reseed": seed_set(arms["cpu_orig"], "B")}
            for arm, t in arms.items():
                if arm != "cpu_orig":
                    split[arm] = seed_set(t, "B")
                    split[f"{arm}_seedsetA"] = seed_set(t, "A")   # report only
            for arm, t in split.items():
                src = "A" if arm == "cpu_orig" or arm.endswith("seedsetA") else "B"
                for k, v in rb_metrics(t).items():
                    rows.append(dict(pair=pdir.name, arm=arm, metric=k, value=v,
                                     n_models=len(t), source=f"seed set {src}"))
    pd.DataFrame(rows).to_csv(a.out, index=False, mode="x")
    print(f"{a.out}: {len(rows)} rows")


def read_tsv(f):
    return pd.read_csv(io.StringIO("".join(l for l in open(f) if not l.startswith("#"))),
                       sep="\t")


def cmd_final(a):
    cap = sorted(glob.glob(f"{a.run_dir}/*_caprieval"),
                 key=lambda s: int(Path(s).name.split("_")[0]))[0]
    clt = read_tsv(f"{cap}/capri_clt.tsv").sort_values("caprieval_rank")
    ss = read_tsv(f"{cap}/capri_ss.tsv").sort_values("caprieval_rank")
    best = sorted(glob.glob(f"{a.run_dir}/*_seletopclusts/cluster_1_model_1.pdb*"))
    ref = read_model(a.orig_best)[1]
    m = dict(top_cluster_score=clt.iloc[0]["score"], top_cluster_size=clt.iloc[0]["n"],
             n_clusters=len(clt), best_model_score=ss.iloc[0]["score"],
             best_lrmsd_to_orig=lrmsd(read_model(best[0])[1], ref) if best else np.nan)
    rows = [dict(pair=a.pair, arm=a.arm, metric=k, value=v) for k, v in m.items()]
    out = Path(a.out)
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(m)


def window_samples(job_dir, start, end):
    """Validate raw 1 Hz samples before summarising each assigned GPU (§6)."""
    wanted = (job_dir / "devices").read_text().strip().split(",")
    if len(set(wanted)) != len(wanted) or any(d in ("", "none") for d in wanted):
        sys.exit("invalid GPU device filter")
    samples = {d: [] for d in wanted}
    identity = {}
    with (job_dir / "gpu_util.csv").open() as stream:
        for row in csv.reader(stream):
            if len(row) != 9:
                sys.exit("incomplete GPU sample")
            stamp, idx, uuid, name, util, _, mem, total, _ = [s.strip() for s in row]
            when = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
            if not start <= when <= end:
                continue
            device = idx if idx in samples else uuid
            if device not in samples:
                continue
            util, mem, total = float(util), float(mem), float(total)
            if (not idx or not uuid or not name or not np.isfinite([util, mem, total]).all()
                    or not 0 <= util <= 100 or not 0 <= mem <= total or total <= 0):
                sys.exit("invalid GPU measurement")
            key = (idx, uuid, name, total)
            if identity.setdefault(device, key) != key:
                sys.exit("conflicting GPU identity")
            samples[device].append((when, util, mem))
    gpus = []
    for device, rows in samples.items():
        if not rows:
            sys.exit(f"no GPU samples for {device} in module window")
        times, util, mem = zip(*rows)
        # Reject repeated or out-of-order samples and a full missed polling
        # interval, including uncovered ends of the module window.
        if (any(b <= a for a, b in zip(times, times[1:])) or
                any((b - a).total_seconds() >= 2 for a, b in zip((start, *times), (*times, end)))):
            sys.exit(f"duplicate or incomplete GPU sampling for {device}")
        gpus.append(dict(name=identity[device][2], util_median=np.median(util), mem_peak_mib=max(mem)))
    return gpus


def cmd_perf(a):
    sys.path.insert(0, str(GA / "analysis"))
    from stage_timing import RE_END, RE_START, ts
    start = end = None
    for line in (Path(a.run_dir) / "log").read_text().splitlines():
        if (mm := RE_START.search(line)) and mm[2] == a.module:
            if start is not None:
                sys.exit(f"duplicate start for {a.module}")
            start = ts(mm[1])
        elif (mm := RE_END.search(line)) and mm[2] == a.module:
            if not start or end is not None:
                sys.exit(f"unexpected end for {a.module}")
            end = ts(mm[1])
    if not (start and end and end > start):
        sys.exit(f"module {a.module} start/end not found in {a.run_dir}/log")
    g = window_samples(Path(a.job_dir), start, end)
    row = dict(pair=a.pair, module=a.module, gpu_seconds=(end - start).total_seconds(),
               n_gpus=len(g), gpu_name=g[0]["name"],
               util_median=float(np.median([x["util_median"] for x in g])),
               mem_peak_mib=max(x["mem_peak_mib"] for x in g))
    out = Path(a.out)
    if out.exists() and a.pair in set(pd.read_csv(out).pair):
        sys.exit(f"duplicate performance record for {a.pair}")
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(row)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("models")
    s.add_argument("--stage", required=True, choices=["rigidbody", "flexref", "emref"])
    for k in ("--pair", "--arm", "--stage-dir", "--out"):
        s.add_argument(k, required=True)
    s.add_argument("--ref")
    s.add_argument("--orig-stage-dir")
    s.add_argument("--jobs", type=int, default=4)
    s = sp.add_parser("pairs")
    s.add_argument("--stage", required=True, choices=["rigidbody", "flexref", "emref"])
    s.add_argument("--metrics-dir", required=True)
    s.add_argument("--out", required=True)
    s = sp.add_parser("final")
    for k in ("--pair", "--arm", "--run-dir", "--orig-best", "--out"):
        s.add_argument(k, required=True)
    s = sp.add_parser("perf")
    for k in ("--pair", "--run-dir", "--job-dir", "--module", "--out"):
        s.add_argument(k, required=True)
    a = ap.parse_args()
    {"models": cmd_models, "pairs": cmd_pairs, "final": cmd_final, "perf": cmd_perf}[a.cmd](a)


if __name__ == "__main__":
    main()
