#!/usr/bin/env python3
"""Does resampling the stored rigidbody models reproduce real seed-to-seed noise?

Kept as the evidence for a design decision. Resampling the stored 10,000 models
was considered as the rigidbody cpu_reseed arm. This checks it on real data,
using the fact that each model has its own seed: within one run, models 1-5000
and 5001-10000 are two independent seed sets of the same process. Result: fine
for the score metrics, ~1.75x too wide for the L-RMSD metric, so the plan uses
the two seed sets themselves instead (STATS_PLAN.md section 3).

Per pair, at half size (5,000 models, top 200 = the same 4% tail as 400/10,000):
    D_real  = m(second half) - m(first half)          (a true reseed difference)
    sd_boot = SD over B resample pairs of m(a) - m(b), a, b drawn from the first half
    z       = D_real / sd_boot
If resampling captures seed noise, z ~ N(0, 1) across pairs: RMS(z) near 1.
RMS(z) well above 1 means resampling understates real noise (margins too tight,
correct ports would fail); well below 1 means it overstates it (too lenient).

    validate_rb_bootstrap.py [--boot 200] [--jobs 16]
Writes analysis/out/rb_bootstrap_check.{csv,txt}.
"""
import argparse
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GA / "analysis"))
import collect_metrics as cm  # noqa: E402

HALF, PARSE, BOOT_SEED = 5000, 1000, 20261214
METRICS = ["rb_score_q05", "rb_top4pct_score_median", "rb_top4pct_lrmsd_median"]


def load_pair(row, jobs):
    sc = pd.Series(cm.io_scores(f"{row.haddock_run}/01_rigidbody")).rename("score")
    num = sc.index.str.extract(r"_(\d+)\.pdb")[0].astype(int).values
    halves = {"A": sc[num <= HALF], "B": sc[num > HALF]}
    assert all(len(h) == HALF for h in halves.values()), row.pair
    want = set()
    for h in halves.values():
        want |= set(h.sort_values().index[:PARSE])
    ref = cm.read_model(row.ref_model)[1]
    files = [f for f in cm.model_files(f"{row.haddock_run}/01_rigidbody")
             if Path(f).name.replace(".gz", "") in want]
    with ProcessPoolExecutor(jobs) as ex:
        recs = list(ex.map(cm._one, [(f, ref, None) for f in files], chunksize=16))
    co = pd.DataFrame(recs).set_index("model")[["lrmsd_ref", "air"]]
    out = {}
    for k, h in halves.items():
        d = h.rename_axis("model").reset_index().join(co, on="model")
        out[k] = d
    return out


def metrics(d):
    m = cm.rb_metrics(d)   # top 4% of 5,000 = 200
    return {k: m[k] for k in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    idx = pd.read_csv(GA / "panels/pair_index.csv")
    rows = []
    for _, r in idx.iterrows():
        h = load_pair(r, a.jobs)
        mA, mB = metrics(h["A"]), metrics(h["B"])
        rng = np.random.default_rng([BOOT_SEED, zlib.crc32(r.pair.encode())])
        n = len(h["A"])
        diffs = {k: [] for k in METRICS}
        for _ in range(a.boot):
            ma = metrics(h["A"].iloc[rng.integers(0, n, n)])
            mb = metrics(h["A"].iloc[rng.integers(0, n, n)])
            for k in METRICS:
                diffs[k].append(ma[k] - mb[k])
        for k in METRICS:
            sd = float(np.std(diffs[k], ddof=1))
            d = mB[k] - mA[k]
            rows.append(dict(pair=r.pair, panel=r.panel, metric=k, d_real=d, sd_boot=sd,
                             z=d / sd if sd > 0 else np.nan))
        print(f"{r.pair:32s} " + "  ".join(
            f"{k.replace('rb_', '').replace('top4pct_', 'top_')}: z={rows[-3 + i]['z']:+.2f}"
            for i, k in enumerate(METRICS)), flush=True)
    df = pd.DataFrame(rows)
    out = GA / "analysis/out"
    df.to_csv(out / "rb_bootstrap_check.csv", index=False)
    n = df.pair.nunique()
    lo, hi = (np.sqrt(stats.chi2.ppf(q, n) / n) for q in (0.025, 0.975))
    lines = [f"Resampling vs real seed-to-seed noise, rigidbody, {n} pairs, "
             f"B={a.boot}, half-size runs (5,000 models, top 200).",
             f"If resampling matches real noise, RMS(z) lies in [{lo:.2f}, {hi:.2f}] "
             "with 95% probability.", ""]
    for k, g in df.groupby("metric"):
        rms = float(np.sqrt(np.mean(g.z ** 2)))
        verdict = "consistent" if lo <= rms <= hi else (
            "resampling UNDERSTATES real noise" if rms > hi else
            "resampling OVERSTATES real noise")
        lines.append(f"{k:26s} RMS(z)={rms:.2f}  mean(z)={g.z.mean():+.2f}  "
                     f"max|z|={g.z.abs().max():.2f}  -> {verdict}")
    txt = "\n".join(lines)
    (out / "rb_bootstrap_check.txt").write_text(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
