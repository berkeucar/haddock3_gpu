#!/usr/bin/env python3
"""Frozen acceptance tests for a GPU stage (see STATS_PLAN.md).

Human-owned: the agent may run this, never edit it. All thresholds are the
constants below and must match STATS_PLAN.md.

    evaluate.py parity --stage S --parity parity.csv --out DIR
    evaluate.py perf   --stage S --perf perf.csv --out DIR
    evaluate.py stats  --stage S --pairs pairs.csv --out DIR

Exit 0 = PASS, 1 = FAIL, 2 = REVIEW (would pass, but a primary margin came from a
CPU noise level above NOISE_ALARM: the user decides). DIR receives <mode>.json
and <mode>.md.

pairs.csv : pair, arm, metric, value   (arms: cpu_orig, cpu_reseed, gpu)
parity.csv: pair, model, term, cns, gpu
perf.csv  : pair, module, gpu_seconds, util_median, mem_peak_mib (one row per pair)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GA = Path(__file__).resolve().parent.parent

# ---- thresholds (must match STATS_PLAN.md) ---------------------------------
ALPHA = 0.05            # all tests
MARGIN_K = 1.5          # equivalence margin = K * SD(cpu_reseed - cpu_orig), as measured
# Used ONLY when the CPU re-run reproduces cpu_orig exactly on every pair: then
# there is no noise to measure and the margin is this numerical tolerance.
DETERMINISTIC_TOL = {"score": 1.0, "lrmsd": 0.25, "frac": 0.02, "air": 2.0, "count": 0.5}
# Never changes a margin. If K * SD exceeds this, the baseline is suspect (or the
# CPU really is that noisy): the stage verdict becomes REVIEW for the user.
NOISE_ALARM = {"score": 10.0, "lrmsd": 5.0, "frac": 0.20, "air": 150.0, "count": 3.0}
DISPERSION_RATIO = None  # report-only (a cap here fails correct ports ~45% at n=16)
HOLM = True             # Holm-adjust the "no difference" tests across primary metrics
PARITY_REL, PARITY_FRAC, PARITY_R = 0.01, 0.95, 0.999
PARITY_ABS = {"bsa": 5.0, "score": 0.5}   # default 0.5 kcal/mol for energy terms
PARITY_MIN_MODELS = 200
PARITY_TERMS = {
    "rigidbody": ["vdw", "elec", "air", "desolv", "bsa", "score"],
    "flexref": ["bonds", "angles", "improper", "dihe", "vdw", "elec", "air", "desolv",
                "bsa", "score"],
    "emref": ["bonds", "angles", "improper", "dihe", "vdw", "elec", "air", "desolv",
              "bsa", "score"]}
PERF_MIN_UTIL = 70.0    # median GPU utilisation (%) during the module
PERF_MIN_SPEEDUP = 5.0  # vs the original 10-core CPU stage time, same pair
PERF_MAX_MEM_MIB = 23000  # must fit a 24 GB RTX 3090
PRIMARY = {
    "rigidbody": {"rb_score_q05": "level", "rb_top4pct_score_median": "level",
                  "rb_top4pct_lrmsd_median": "level"},
    "flexref": {"fr_score_median": "level", "fr_paired_dscore_median": "level",
                "fr_lrmsd_median": "level", "fr_paired_lrmsd_median": "distance"},
    "emref": {"em_score_median": "level", "em_paired_dscore_median": "level",
              "em_paired_lrmsd_median": "distance"},
    "final": {"top_cluster_score": "level", "best_model_score": "level",
              "best_lrmsd_to_orig": "distance"}}
PRIMARY["integration"] = PRIMARY["final"]
ORIG_MODULE = {"rigidbody": "rigidbody", "flexref": "flexref", "emref": "emref"}
# -----------------------------------------------------------------------------


def panel(name):
    return [l.strip() for l in open(GA / "panels" / name) if l.strip()]


def family(metric):
    for key in ("frac", "lrmsd", "air", "score"):   # frac first: frac_lrmsd5 is a fraction
        if key in metric:
            return key
    return "count"


def mtype(stage, metric):
    if metric in PRIMARY.get(stage, {}):
        return PRIMARY[stage][metric]
    return "distance" if ("paired_lrmsd" in metric or "to_orig" in metric) else "level"


def wilcoxon_p(x, alternative="two-sided"):
    x = np.asarray(x, float)
    if np.allclose(x, 0):
        return 1.0
    return float(stats.wilcoxon(x, zero_method="pratt", alternative=alternative).pvalue)


def tost_p(d, delta):
    d = np.asarray(d, float)
    n, m, s = len(d), d.mean(), d.std(ddof=1)
    if s == 0:
        return 0.0 if abs(m) < delta else 1.0
    se = s / np.sqrt(n)
    p_lo = 1 - stats.t.cdf((m + delta) / se, n - 1)
    p_hi = stats.t.cdf((m - delta) / se, n - 1)
    return float(max(p_lo, p_hi))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def write(out, mode, verdict, rows, extra):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(mode=mode, verdict=verdict, **extra, rows=rows)
    (out / f"{mode}.json").write_text(json.dumps(res, indent=1, default=float))
    df = pd.DataFrame(rows)
    md = [f"# {mode}: {verdict}", ""] + [f"- {k}: {v}" for k, v in extra.items()]
    if len(df):
        fmt = df.map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
        md += ["", "| " + " | ".join(fmt.columns) + " |",
               "|" + "|".join(["---"] * len(fmt.columns)) + "|"]
        md += ["| " + " | ".join(r) + " |" for r in fmt.astype(str).values]
    else:
        md += ["", "(no rows)"]
    (out / f"{mode}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    sys.exit({"PASS": 0, "FAIL": 1, "REVIEW": 2}[verdict])


def cmd_stats(a):
    df = pd.read_csv(a.pairs)
    val = set(panel("validation_pairs.txt"))
    df = df[df.pair.isin(val)]
    w = df.pivot_table(index=["metric", "pair"], columns="arm", values="value")
    need = {"cpu_orig", "cpu_reseed", "gpu"}
    if not need <= set(w.columns):
        write(a.out, "stats", "FAIL", [], dict(reason=f"arms missing: {need - set(w.columns)}"))
    rows = []
    for metric, g in w.groupby(level=0):
        g = g.droplevel(0).reindex(sorted(val))
        complete = not g[list(need)].isna().any().any()
        g = g.dropna(subset=list(need))
        t = mtype(a.stage, metric)
        r = dict(metric=metric, type=t, primary=metric in PRIMARY[a.stage],
                 n_pairs=len(g), complete=complete)
        if len(g) < 6:
            rows.append(dict(r, pass_=False, note="too few pairs"))
            continue
        if t == "level":
            dg = (g.gpu - g.cpu_orig).values
            dc = (g.cpu_reseed - g.cpu_orig).values
            tol, alarm = DETERMINISTIC_TOL[family(metric)], NOISE_ALARM[family(metric)]
            # Deterministic CPU stage (re-run reproduces cpu_orig exactly): "no
            # significant difference" would mean "bit-identical", which no
            # reimplementation can meet. Gate on equivalence within the numerical
            # tolerance only; the difference tests are reported, not gated.
            det = bool(np.all(np.abs(dc) < 1e-9))
            k_sd = MARGIN_K * np.std(dc, ddof=1)
            delta = float(tol if det else k_sd)
            lo = tol  # guard for ratios only
            p_bias, p_disp = wilcoxon_p(dg), wilcoxon_p(np.abs(dg) - np.abs(dc), "greater")
            r.update(deterministic=det, mean_d_gpu=dg.mean(), sd_d_gpu=dg.std(ddof=1),
                     sd_d_cpu=dc.std(ddof=1), margin=delta,
                     noise_alarm=bool(not det and k_sd > alarm), alarm_at=alarm,
                     p_bias=np.nan if det else p_bias, p_tost=tost_p(dg, delta),
                     p_disp=np.nan if det else p_disp,
                     p_bias_report_only=p_bias if det else np.nan,
                     disp_ratio=np.median(np.abs(dg)) / max(np.median(np.abs(dc)), lo))
        else:
            # Distance from cpu_orig (0 by definition for cpu_orig itself). The
            # GPU may be no farther than a CPU re-run is, with the family floor
            # as the tolerance when the CPU re-run is (near) identical.
            xg, xc = g.gpu.values, g.cpu_reseed.values
            lo, alarm = DETERMINISTIC_TOL[family(metric)], NOISE_ALARM[family(metric)]
            det = bool(np.all(xc < 1e-9))
            ref = np.full_like(xc, lo) if det else xc
            r.update(deterministic=det, median_gpu=np.median(xg), median_cpu=np.median(xc),
                     noise_alarm=bool(not det and np.median(xc) > alarm), alarm_at=alarm,
                     tolerance=lo if det else np.nan, p_bias=np.nan, p_tost=np.nan,
                     p_disp=wilcoxon_p(xg - ref, "greater"),
                     disp_ratio=np.median(xg) / max(np.median(xc), lo))
        rows.append(r)
    prim = [r for r in rows if r["primary"] and "p_disp" in r]
    for key in ("p_bias", "p_disp"):
        ps = [r[key] for r in prim if not np.isnan(r[key])]
        adj = iter(holm(ps) if HOLM and ps else ps)
        for r in prim:
            if not np.isnan(r[key]):
                r[key + "_adj"] = float(next(adj))
    for r in rows:
        if "pass_" in r:
            continue
        p_disp = r.get("p_disp_adj", r["p_disp"])
        ok = r["complete"] and (np.isnan(p_disp) or p_disp >= ALPHA) and \
            (DISPERSION_RATIO is None or r["disp_ratio"] <= DISPERSION_RATIO)
        if r["type"] == "level":
            p_bias = r.get("p_bias_adj", r["p_bias"])
            ok = ok and (np.isnan(p_bias) or p_bias >= ALPHA) and r["p_tost"] < ALPHA
        r["pass_"] = bool(ok)
    missing = set(PRIMARY[a.stage]) - {r["metric"] for r in rows}
    alarms = sorted(r["metric"] for r in rows if r["primary"] and r.get("noise_alarm"))
    if missing or not all(r["pass_"] for r in rows if r["primary"]):
        verdict = "FAIL"
    elif alarms:   # would pass, but only against a suspiciously wide margin
        verdict = "REVIEW"
    else:
        verdict = "PASS"
    write(a.out, "stats", verdict, rows,
          dict(stage=a.stage, n_validation_pairs=len(val), missing_primary=sorted(missing),
               noise_alarms=alarms, alpha=ALPHA, margin_k=MARGIN_K, holm=HOLM))


def cmd_parity(a):
    df = pd.read_csv(a.parity)
    held = set(panel("validation_pairs.txt")) & set(df.pair)
    if held:
        write(a.out, "parity", "FAIL", [], dict(reason=f"uses held-out pairs {sorted(held)}"))
    rows = []
    for term in PARITY_TERMS[a.stage]:
        g = df[df.term == term].dropna(subset=["cns", "gpu"])
        if g.empty:
            rows.append(dict(term=term, n=0, pass_=False))
            continue
        tol = np.maximum(PARITY_ABS.get(term, 0.5), PARITY_REL * g.cns.abs())
        frac = float((np.abs(g.gpu - g.cns) <= tol).mean())
        r = float(np.corrcoef(g.cns, g.gpu)[0, 1]) if g.cns.std() > 0 else 1.0
        ok = frac >= PARITY_FRAC and r >= PARITY_R and len(g) >= PARITY_MIN_MODELS
        rows.append(dict(term=term, n=len(g), frac_within_tol=frac, pearson_r=r,
                         median_abs_err=float(np.median(np.abs(g.gpu - g.cns))), pass_=ok))
    verdict = "PASS" if all(r["pass_"] for r in rows) and df.pair.nunique() >= 2 else "FAIL"
    write(a.out, "parity", verdict, rows, dict(stage=a.stage, n_pairs=df.pair.nunique()))


def cmd_perf(a):
    perf = pd.read_csv(a.perf)
    cpu = pd.read_csv(GA / "analysis/out/per_run_stage_seconds.csv")
    cpu = cpu[cpu.set == "results"]
    if a.stage in ("integration", "final"):   # whole-run wall clock
        cpu = cpu.groupby("run").seconds.sum()
    else:
        cpu = cpu[(cpu.module == ORIG_MODULE[a.stage])
                  & (cpu.occurrence == 1)].set_index("run").seconds
    val = panel("validation_pairs.txt")
    perf = perf[perf.pair.isin(val)].drop_duplicates("pair", keep="last").copy()
    perf["cpu_seconds"] = perf.pair.map(cpu)
    perf["speedup"] = perf.cpu_seconds / perf.gpu_seconds
    ok = dict(complete=len(perf) == len(val),
              util=perf.util_median.median() >= PERF_MIN_UTIL,
              speedup=perf.speedup.median() >= PERF_MIN_SPEEDUP,
              memory=perf.mem_peak_mib.max() <= PERF_MAX_MEM_MIB)
    verdict = "PASS" if all(ok.values()) else "FAIL"
    write(a.out, "perf", verdict, perf.to_dict("records"),
          dict(stage=a.stage, checks=ok, median_util=perf.util_median.median(),
               median_speedup=perf.speedup.median(), max_mem_mib=perf.mem_peak_mib.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stats", "parity", "perf"])
    ap.add_argument("--stage", required=True, choices=list(PRIMARY))
    ap.add_argument("--pairs")
    ap.add_argument("--parity")
    ap.add_argument("--perf")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"stats": cmd_stats, "parity": cmd_parity, "perf": cmd_perf}[a.mode](a)


if __name__ == "__main__":
    main()
