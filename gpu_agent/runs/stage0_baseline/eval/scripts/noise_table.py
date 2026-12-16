#!/usr/bin/env python3
"""stage0 step 5: CPU noise table, D = cpu_reseed - cpu_orig per pair, for
emref / flexref / integration, mirroring how analysis/evaluate.py turns it
into margins (level: margin = 1.5*SD(D), alarm if > NOISE_ALARM[family];
distance: alarm if median(cpu_reseed) > NOISE_ALARM[family]).
Written by an AI agent; not yet reviewed by a human. Reads the frozen
evaluate.py constants (imports, never edits).

  noise_table.py -> runs/stage0_baseline/eval/noise.md + noise.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

GA = Path(__file__).resolve().parents[4]
E = GA / "runs/stage0_baseline/eval"
spec = importlib.util.spec_from_file_location("ev", GA / "analysis/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

val = set(ev.panel("validation_pairs.txt"))
rows = []
for stage, f in (("emref", "pairs_emref.csv"), ("flexref", "pairs_flexref.csv"),
                 ("integration", "final_integration.csv")):
    df = pd.read_csv(E / f)
    df = df[df.pair.isin(val)]
    w = df.pivot_table(index=["metric", "pair"], columns="arm", values="value")
    for metric, g in w.groupby(level=0):
        g = g.droplevel(0).dropna(subset=["cpu_orig", "cpu_reseed"])
        t = ev.mtype(stage, metric)
        fam = ev.family(metric)
        alarm = ev.NOISE_ALARM[fam]
        o, r = g.cpu_orig.values, g.cpu_reseed.values
        d = r - o
        row = dict(stage=stage, metric=metric, type=t,
                   primary=metric in ev.PRIMARY[stage], n=len(g),
                   mean_orig=o.mean(), mean_d=d.mean())
        if t == "level":
            sd = d.std(ddof=1)
            det = bool(np.all(np.abs(d) < 1e-9))
            row.update(sd_d=sd, margin=ev.DETERMINISTIC_TOL[fam] if det else ev.MARGIN_K * sd,
                       deterministic=det, alarm_at=alarm,
                       noise_alarm=bool(not det and ev.MARGIN_K * sd > alarm))
        else:
            det = bool(np.all(r < 1e-9))
            row.update(median_reseed=float(np.median(r)), deterministic=det,
                       alarm_at=alarm, noise_alarm=bool(not det and np.median(r) > alarm),
                       n_zero=int((r < 1e-9).sum()))
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(E / "noise.csv", index=False)
md = ["# stage0 CPU noise: D = cpu_reseed - cpu_orig (16 validation pairs)", "",
      "Level metrics: margin = 1.5*SD(D). Distance metrics: the GPU may be no",
      "farther from cpu_orig than cpu_reseed is (median shown). Produced by",
      "eval/scripts/noise_table.py with evaluate.py's own constants.", ""]
for stage, g in out.groupby("stage", sort=False):
    md += [f"## {stage}", "",
           "| metric | type | primary | n | mean orig | mean D | SD(D) | 1.5 SD / median reseed | alarm at | ALARM | deterministic |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        if r.type == "level":
            v = f"{r.sd_d:.4g} | {r.margin:.4g}"
        else:
            v = f"- | {r.median_reseed:.4g} (zero on {int(r.n_zero)}/{r.n})"
        md.append(f"| {r.metric} | {r.type} | {'yes' if r.primary else ''} | {r.n} | "
                  f"{r.mean_orig:.4g} | {r.mean_d:+.4g} | {v} | {r.alarm_at:g} | "
                  f"{'**YES**' if r.noise_alarm else 'no'} | {'yes' if r.deterministic else 'no'} |")
    md.append("")
(E / "noise.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
