#!/usr/bin/env python3
"""Summarise <run_dir>/gpu_util.csv (nvidia-smi samples, 1 Hz) as JSON.

    gpu_util.py <run_dir> [--start EPOCH] [--end EPOCH] [--devices LIST]

--start/--end restrict to a window (e.g. a module's compute phase, taken from
the HADDOCK log), so setup and I/O do not dilute the utilisation figure.

--devices restricts to the GPUs this job was actually given, as indices or
UUIDs. THIS MATTERS: nvidia-smi on these nodes reports every GPU on the host,
including other users' jobs, so an unfiltered median is meaningless. Default
is the `devices` file written by submit_job.sh, else CUDA_VISIBLE_DEVICES,
else every GPU in the file (with a warning in the output).

Stdlib only, so it runs on any node.
"""
import csv
import json
import os
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

run = Path(sys.argv[1])
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
t0 = float(args.get("--start", "-inf"))
t1 = float(args.get("--end", "inf"))

dev_file = run / "devices"
raw = (args.get("--devices")
       or (dev_file.read_text().strip() if dev_file.exists() else "")
       or os.environ.get("CUDA_VISIBLE_DEVICES", ""))
wanted = {d.strip() for d in raw.split(",") if d.strip() and d.strip() != "none"}

per = {}
for row in csv.reader(open(run / "gpu_util.csv")):
    if len(row) < 9:
        continue
    try:
        ts = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        idx, uuid, name = row[1].strip(), row[2].strip(), row[3].strip()
        util, mem, total = float(row[4]), float(row[6]), float(row[7])
    except ValueError:
        continue
    if wanted and idx not in wanted and uuid not in wanted:
        continue
    if t0 <= ts <= t1:
        g = per.setdefault(idx, dict(name=name, uuid=uuid, util=[], mem=[], total=total))
        g["util"].append(util)
        g["mem"].append(mem)

out = {"window": [t0, t1], "devices_filter": sorted(wanted) or None, "gpus": {}}
if not wanted:
    out["warning"] = ("no device filter: these nodes expose every GPU on the host, "
                      "so this may include other users' jobs")
for idx, g in per.items():
    u = g["util"]
    out["gpus"][idx] = dict(
        name=g["name"], uuid=g["uuid"], samples=len(u),
        util_median=st.median(u), util_mean=st.fmean(u),
        frac_samples_ge70=sum(x >= 70 for x in u) / len(u),
        mem_peak_mib=max(g["mem"]), mem_total_mib=g["total"])
if out["gpus"]:
    med = [v["util_median"] for v in out["gpus"].values()]
    out["util_median_over_job_gpus"] = st.median(med)
    out["mem_peak_mib_max"] = max(v["mem_peak_mib"] for v in out["gpus"].values())
print(json.dumps(out, indent=1))
