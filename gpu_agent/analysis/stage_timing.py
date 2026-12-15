#!/usr/bin/env python3
"""Per-stage wall-clock timing of HADDOCK3 runs, parsed from haddock_run/log.

Read-only. Walks <work>/*/*/haddock_run/log for each work directory given and
writes a per-run CSV plus a per-stage summary (wall seconds and core-seconds
per model, which is what a GPU port has to beat).

    python stage_timing.py --work results=/path/work \
        --work all_passive=/path/work_all_passive --out gpu_agent/analysis/out
"""
import argparse
import glob
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

TS = r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) "
RE_START = re.compile(TS + r".*Running \[(\w+)\] module")
RE_END = re.compile(TS + r".*Module \[(\w+)\] finished")
RE_NJOBS = re.compile(TS + r".*\[(\w+)\] Running CNS Jobs n=(\d+)")
RE_NCORES = re.compile(r"^ncores\s*=\s*(\d+)", re.M)
RE_AMBIG = re.compile(r'ambig_fname\s*=\s*"(.+?)_ambig\.tbl"')


def ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f")


def parse_log(log):
    """Return list of (step_index, module, seconds, n_cns_jobs) for one run."""
    steps, start, njobs = [], None, {}
    for line in Path(log).read_text(errors="replace").splitlines():
        if m := RE_START.search(line):
            start = (ts(m[1]), m[2])
        elif m := RE_NJOBS.search(line):
            njobs[m[2]] = int(m[3])
        elif (m := RE_END.search(line)) and start and start[1] == m[2]:
            steps.append((m[2], (ts(m[1]) - start[0]).total_seconds(),
                          njobs.pop(m[2], None)))
            start = None
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", action="append", required=True,
                    help="label=path to a Nextflow work dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in a.work:
        label, work = spec.split("=", 1)
        for log in sorted(glob.glob(f"{work}/*/*/haddock_run/log")):
            task = Path(log).parent.parent
            cfg = (task / "docking.cfg").read_text()
            run = RE_AMBIG.search(cfg)[1]
            ncores = int(RE_NCORES.search(cfg)[1])
            seen = {}
            for mod, sec, n in parse_log(log):
                seen[mod] = seen.get(mod, 0) + 1
                rows.append(dict(set=label, run=run, ncores=ncores,
                                 module=mod, occurrence=seen[mod],
                                 seconds=sec, n_jobs=n))
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_run_stage_seconds.csv", index=False)

    tot = df.groupby(["set", "run"]).seconds.sum().rename("run_total")
    df = df.join(tot, on=["set", "run"])
    df["core_s_per_job"] = df.seconds * df.ncores / df.n_jobs
    summ = (df.groupby(["set", "module", "occurrence"])
              .agg(n_runs=("run", "nunique"),
                   median_s=("seconds", "median"),
                   mean_s=("seconds", "mean"),
                   p95_s=("seconds", lambda s: s.quantile(.95)),
                   total_h=("seconds", lambda s: s.sum() / 3600),
                   n_jobs=("n_jobs", "median"),
                   core_s_per_job=("core_s_per_job", "median"))
              .reset_index())
    grand = df.groupby("set").seconds.sum()
    summ["share_pct"] = 100 * summ.total_h * 3600 / summ.set.map(grand)
    summ = summ.sort_values(["set", "share_pct"], ascending=[True, False])
    summ.to_csv(out / "stage_summary.csv", index=False, float_format="%.3f")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nRun wall-clock (h):")
    print((tot / 3600).groupby("set").describe().to_string())


if __name__ == "__main__":
    main()
