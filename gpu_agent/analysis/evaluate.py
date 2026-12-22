#!/usr/bin/env python3
"""Frozen acceptance tests for a GPU stage (see STATS_PLAN.md).

Human-owned: the agent may run this, never edit it. All thresholds are the
constants below and must match STATS_PLAN.md.

    evaluate.py parity --stage S --parity parity.csv --out DIR
    evaluate.py perf   --stage S --perf perf.csv --out DIR
    evaluate.py stats  --stage S --pairs pairs.csv --out DIR
    evaluate.py check-inputs --stage S --pairs pairs.csv --perf perf.csv

For emref and revised flexref, perf and stats require a verified current attempt.
The check-inputs mode validates tables without computing a verdict.

Exit 0 = PASS, 1 = FAIL, 2 = REVIEW (otherwise passing with a primary noise
alarm). The alarm uses the level margin or the median CPU distance (§4).
DIR receives <mode>.json and <mode>.md.

pairs.csv : pair, arm, metric, value   (arms: cpu_orig, cpu_reseed, gpu)
parity.csv: pair, model, term, cns, gpu
perf.csv  : pair, module, gpu_seconds, util_median, mem_peak_mib (one row per pair)
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GA = Path(os.path.abspath(__file__)).parent.parent

# ---- thresholds (must match STATS_PLAN.md) ---------------------------------
ALPHA = 0.05            # all tests
MARGIN_K = 1.5          # equivalence margin = K * SD(cpu_reseed - cpu_orig), as measured
# Used ONLY when the CPU re-run reproduces cpu_orig exactly on every pair: then
# there is no noise to measure and the margin is this numerical tolerance.
DETERMINISTIC_TOL = {"score": 1.0, "lrmsd": 0.25, "frac": 0.02, "air": 2.0, "count": 0.5}
# Compare level K × SD or median CPU distance to the family threshold (§4).
# For distances, K × SD is reported only. Alarms never change a margin.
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
FLEXREF_V2_MAX_MEM_MIB = 48_000_000_000 / 2**20  # decimal GB, samples in MiB
PRIMARY = {
    "rigidbody": {"rb_score_q05": "level", "rb_top4pct_score_median": "level",
                  "rb_top4pct_lrmsd_median": "level"},
    "flexref": {"fr_score_median": "level", "fr_paired_dscore_median": "level",
                "fr_lrmsd_median": "level", "fr_paired_lrmsd_median": "distance"},
    "emref": {"em_score_median": "level", "em_paired_dscore_median": "level",
              "em_lrmsd_median": "level", "em_paired_lrmsd_median": "distance"},
    "final": {"top_cluster_score": "level", "best_model_score": "level",
              "best_lrmsd_to_orig": "distance"}}
PRIMARY["integration"] = PRIMARY["final"]
ORIG_MODULE = {"rigidbody": "rigidbody", "flexref": "flexref", "emref": "emref"}
# -----------------------------------------------------------------------------


def panel(name):
    return (GA / "panels" / name).read_text().split()


def validation_panel():
    pairs = panel("validation_pairs.txt")
    if len(pairs) != 16 or len(set(pairs)) != len(pairs):
        raise ValueError("expected 16 distinct validation pairs")
    return set(pairs)


def check_rows(frame, keys, values):
    """Reject ambiguous inputs before pivoting or computing any summary."""
    missing = set(keys + values) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame.empty or frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"missing or duplicate records for {keys}")
    for col in values:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(frame[col]).all():
            raise ValueError(f"non-finite {col}")


def stats_input(path, stage):
    val = validation_panel()
    df = pd.read_csv(path)
    check_rows(df, ["pair", "metric", "arm"], ["value"])
    # Integer-only CSVs must retain fractional tolerances and signed differences.
    df["value"] = df.value.astype(float)
    need = {"cpu_orig", "cpu_reseed", "gpu"}
    allowed = need | ({"gpu_seedsetA"} if stage == "rigidbody" else set())
    if set(df.pair) != val or not set(df.arm) <= allowed:
        raise ValueError("unexpected arms or incomplete validation panel")
    missing = set(PRIMARY[stage]) - set(df.metric)
    if missing:
        raise ValueError(f"missing primary metrics: {sorted(missing)}")
    w = df.pivot(index=["metric", "pair"], columns="arm", values="value")
    required = pd.MultiIndex.from_product([PRIMARY[stage], sorted(val)])
    if w.reindex(index=required, columns=sorted(need)).isna().any().any():
        raise ValueError("incomplete primary metric, pair or arm")
    return val, w


def family(metric):
    # Match names, not substrings: "paired" contains "air", but dscore is
    # a score difference. A fraction of L-RMSDs remains a fraction (§4).
    fields = metric.split("_")
    for key in ("frac", "lrmsd", "air", "score"):
        if key in fields or (key == "score" and "dscore" in fields):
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


def check_repeat(job, mode):
    # Removing the report files must not reopen a gate.
    if mode in job.get("gate_reports", {}):
        sys.exit(f"refusing to repeat {mode} for this attempt")


def record_gate(mode, extra, payload):
    """Pin the exact report bytes once, including failures and review outcomes.

    Only the authorized refinement CLIs supply a verified job. No new
    ledger command accepts an externally supplied report or verdict.
    """
    key = "development_input" if mode == "parity" else "validation_inputs"
    evidence = extra.get(key, {})
    if "job" not in evidence:
        return
    sys.path[:0] = [str(GA / "hooks"), str(GA / "bin")]
    import guard
    if guard.blockers():
        sys.exit("campaign paused or approval pending, report unverified")
    from ledger import edit_ledger
    with edit_ledger() as data:
        job = data["jobs"][evidence["job"]]
        check_repeat(job, mode)
        if (job.get("result") != "success" or job.get(key) != evidence
                or data["stages"][job["stage"]]["status"] != "active"):
            sys.exit("changed gate inputs, report unverified")
        job.setdefault("gate_reports", {})[mode] = hashlib.sha256(payload).hexdigest()


def write(out, mode, verdict, rows, extra):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"{mode}.{ext}").exists() for ext in ("json", "md")):
        sys.exit(f"refusing to replace prior {mode} evidence in {out}")
    res = dict(mode=mode, verdict=verdict, **extra, rows=rows)
    df = pd.DataFrame(rows)
    md = [f"# {mode}: {verdict}", ""] + [f"- {k}: {v}" for k, v in extra.items()]
    if len(df):
        fmt = df.map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
        md += ["", "| " + " | ".join(fmt.columns) + " |",
               "|" + "|".join(["---"] * len(fmt.columns)) + "|"]
        md += ["| " + " | ".join(r) + " |" for r in fmt.astype(str).values]
    else:
        md += ["", "(no rows)"]
    with (out / f"{mode}.md").open("x") as report:
        report.write("\n".join(md) + "\n")
    payload = json.dumps(res, indent=1, default=float).encode()
    with (out / f"{mode}.json").open("xb") as report:
        report.write(payload)
    record_gate(mode, extra, payload)
    print("\n".join(md))
    sys.exit({"PASS": 0, "FAIL": 1, "REVIEW": 2}[verdict])


def cmd_stats(a):
    val, w = stats_input(a.pairs, a.stage)
    need = {"cpu_orig", "cpu_reseed", "gpu"}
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
                     p_disp_report_only=p_disp if det else np.nan,
                     disp_ratio=np.median(np.abs(dg)) / max(np.median(np.abs(dc)), lo))
        else:
            # Distance from cpu_orig (0 by definition for cpu_orig itself). The
            # GPU may be no farther than a CPU re-run is, with the family floor
            # as the tolerance when the CPU re-run is (near) identical.
            xg, xc = g.gpu.values, g.cpu_reseed.values
            lo, alarm = DETERMINISTIC_TOL[family(metric)], NOISE_ALARM[family(metric)]
            det = bool(np.all(xc < 1e-9))
            ref = np.full_like(xc, lo) if det else xc
            median_cpu, median_gpu = np.median(xc), np.median(xg)
            r.update(deterministic=det, median_gpu=median_gpu, median_cpu=median_cpu,
                     cpu_distance_k_sd_report_only=MARGIN_K * np.std(xc, ddof=1),
                     noise_alarm=bool(not det and median_cpu > alarm), alarm_at=alarm,
                     tolerance=lo if det else np.nan, p_bias=np.nan, p_tost=np.nan,
                     p_disp=wilcoxon_p(xg - ref, "greater"),
                     disp_ratio=median_gpu / max(median_cpu, lo))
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
    elif alarms:   # All gates passed, but a primary CPU noise alarm needs review.
        verdict = "REVIEW"
    else:
        verdict = "PASS"
    write(a.out, "stats", verdict, rows,
          dict(stage=a.stage, n_validation_pairs=len(val), missing_primary=sorted(missing),
               noise_alarms=alarms, alpha=ALPHA, margin_k=MARGIN_K, holm=HOLM,
               **getattr(a, "evidence", {})))


def cmd_parity(a):
    df = pd.read_csv(a.parity)
    check_rows(df, ["pair", "model", "term"], ["cns", "gpu"])
    held = set(panel("validation_pairs.txt")) & set(df.pair)
    if held:
        write(a.out, "parity", "FAIL", [], dict(stage=a.stage, reason=f"uses held-out pairs {sorted(held)}",
                                                **getattr(a, "evidence", {})))
    if a.stage in ("flexref", "emref"):
        dev = panel("dev_pairs.txt")
        terms = set(PARITY_TERMS[a.stage])
        if len(dev) != 2 or len(set(dev)) != 2 or set(df.pair) != set(dev):
            raise ValueError("parity requires both development pairs exclusively")
        if (set(df.term) != terms or
                not df.groupby(["pair", "model"]).size().eq(len(terms)).all()):
            raise ValueError("each development model needs all parity terms")
    rows = []
    for term in PARITY_TERMS[a.stage]:
        g = df[df.term == term].dropna(subset=["cns", "gpu"])
        if g.empty:
            rows.append(dict(term=term, n=0, pass_=False))
            continue
        # STATS_PLAN §6 gives BSA its own absolute tolerance in square angstroms.
        tol = PARITY_ABS["bsa"] if term == "bsa" else np.maximum(
            PARITY_ABS.get(term, 0.5), PARITY_REL * g.cns.abs())
        frac = float((np.abs(g.gpu - g.cns) <= tol).mean())
        r = None
        if g.cns.nunique() > 1 and g.gpu.nunique() > 1:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                value = float(np.corrcoef(g.cns, g.gpu)[0, 1])
            if np.isfinite(value):
                r = value
        ok = (frac >= PARITY_FRAC and r is not None and r >= PARITY_R
              and len(g) >= PARITY_MIN_MODELS)
        rows.append(dict(term=term, n=len(g), frac_within_tol=frac, pearson_r=r,
                         median_abs_err=float(np.median(np.abs(g.gpu - g.cns))), pass_=ok))
    verdict = "PASS" if all(r["pass_"] for r in rows) and df.pair.nunique() >= 2 else "FAIL"
    write(a.out, "parity", verdict, rows, dict(stage=a.stage, n_pairs=df.pair.nunique(),
                                              **getattr(a, "evidence", {})))


def perf_input(path, stage):
    val = validation_panel()
    perf = pd.read_csv(path)
    check_rows(perf, ["pair"], ["gpu_seconds", "util_median", "mem_peak_mib"])
    if set(perf.pair) != val:
        raise ValueError("expected exactly one performance row per validation pair")
    if stage in ORIG_MODULE and ("module" not in perf or not perf.module.eq(stage).all()):
        raise ValueError("missing or wrong performance module")
    if ((perf.gpu_seconds <= 0).any() or (perf.mem_peak_mib < 0).any()
            or not perf.util_median.between(0, 100).all()):
        raise ValueError("invalid performance measurement")
    cpu = pd.read_csv(GA / "analysis/out/per_run_stage_seconds.csv")
    cpu = cpu[(cpu.set == "results") & cpu.run.isin(val)].copy()
    if stage in ("integration", "final"):   # whole-run wall clock
        check_rows(cpu, ["run", "module", "occurrence"], ["seconds"])
        cpu = cpu.groupby("run").seconds.sum()
    else:
        cpu = cpu[(cpu.module == ORIG_MODULE[stage]) & (cpu.occurrence == 1)].copy()
        check_rows(cpu, ["run"], ["seconds"])
        cpu = cpu.set_index("run").seconds
    perf["cpu_seconds"] = perf.pair.map(cpu)
    if not np.isfinite(perf.cpu_seconds).all() or (perf.cpu_seconds <= 0).any():
        raise ValueError("missing or invalid CPU reference time")
    perf["speedup"] = perf.cpu_seconds / perf.gpu_seconds
    if not np.isfinite(perf.speedup).all():
        raise ValueError("non-finite speedup")
    return perf


def cmd_perf(a):
    perf = perf_input(a.perf, a.stage)
    # Scope the operator's exception to verified revision evidence. A caller
    # cannot select the larger allowance via a CSV column or CLI switch.
    evidence = getattr(a, "evidence", {})
    revision = evidence.get("validation_inputs", {}).get("revision")
    limit = (FLEXREF_V2_MAX_MEM_MIB if a.stage == "flexref" and revision == "flexref_v2"
             else PERF_MAX_MEM_MIB)
    ok = dict(complete=True,
              util=perf.util_median.median() >= PERF_MIN_UTIL,
              speedup=perf.speedup.median() >= PERF_MIN_SPEEDUP,
              memory=perf.mem_peak_mib.max() <= limit)
    verdict = "PASS" if all(ok.values()) else "FAIL"
    write(a.out, "perf", verdict, perf.to_dict("records"),
          dict(stage=a.stage, checks=ok, median_util=perf.util_median.median(),
               median_speedup=perf.speedup.median(), max_mem_mib=perf.mem_peak_mib.max(),
               memory_limit_mib=limit, **evidence))


def verify_refinement_parity(a):
    sys.path.insert(0, str(GA / "hooks"))
    sys.path.insert(0, str(GA / "analysis"))
    import guard
    from flexref_revision import parity_input

    try:
        problems = guard.blockers()
        if problems:
            sys.exit("\n".join(problems))
        data = json.loads((GA / "state/ledger.json").read_text())
        path, payload, evidence, out = parity_input(data, "flexref_v2" if a.stage == "flexref" else "emref")
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"cannot verify {a.stage} development input: {exc}")
    if Path(a.parity).absolute() != path or Path(a.out).absolute() != out:
        sys.exit(f"expected {path} and reports in {out}")
    check_repeat(data["jobs"][evidence["job"]], a.mode)
    a.parity = io.BytesIO(payload)
    a.evidence = {"development_input": evidence}


def verify_attempt(a):
    """Only published, current-attempt tables can enter the campaign gates."""
    if a.stage in ("flexref", "emref") and a.mode == "parity":
        return verify_refinement_parity(a)
    if a.stage not in ("emref", "flexref") or a.mode not in ("perf", "stats"):
        return
    path = Path(a.perf if a.mode == "perf" else a.pairs).absolute()
    root = path.parent if a.mode == "perf" else path.parent.parent
    expected = "perf_input.csv" if a.mode == "perf" else f"metrics/pairs_{a.stage}.csv"
    if path != root / expected:
        sys.exit(f"expected the published {expected} from a validation attempt")
    stage, prefix = ("emref", "em") if a.stage == "emref" else ("flexref_v2", "fr")
    helper = GA / "runs" / a.stage / "eval/scripts" / f"{prefix}_attempt.py"
    result = subprocess.run([sys.executable, "-IB", helper, "verify", root, a.mode],
                            stdout=subprocess.PIPE, text=True)
    if result.returncode:
        sys.exit(f"unverified {a.stage} inputs, no verdict issued")
    evidence = json.loads(result.stdout)
    out = GA / "runs" / stage / "eval" / f"validation_{evidence['number']:03d}"
    if Path(a.out).absolute() != out or out.resolve() != out:
        sys.exit(f"{a.stage} reports must use {out}")
    data = json.loads((GA / "state/ledger.json").read_bytes())
    check_repeat(data["jobs"][evidence["job"]], a.mode)
    if any((out / f"{a.mode}.{ext}").exists() for ext in ("md", "json")):
        sys.exit(f"refusing to repeat {a.mode} for this attempt")
    # Parse precisely the bytes checked here, even if the CSV later changes.
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != evidence["hashes"][expected]:
        sys.exit("changed validation input, no verdict issued")
    setattr(a, "perf" if a.mode == "perf" else "pairs", io.BytesIO(payload))
    a.evidence = {"validation_inputs": evidence}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stats", "parity", "perf", "check-inputs"])
    ap.add_argument("--stage", required=True, choices=list(PRIMARY))
    ap.add_argument("--pairs")
    ap.add_argument("--parity")
    ap.add_argument("--perf")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode != "check-inputs" and not a.out:
        ap.error("--out is required for a verdict")
    for field in {"stats": ["pairs"], "perf": ["perf"], "parity": ["parity"],
                  "check-inputs": ["pairs", "perf"]}[a.mode]:
        if not getattr(a, field):
            ap.error(f"--{field} is required")
    verify_attempt(a)
    try:
        if a.mode == "check-inputs":
            # No tests or verdicts during validation post-processing.
            perf_input(a.perf, a.stage)
            stats_input(a.pairs, a.stage)
            return
        {"stats": cmd_stats, "parity": cmd_parity, "perf": cmd_perf}[a.mode](a)
    except (ValueError, KeyError, OSError) as exc:
        if a.mode == "check-inputs":
            sys.exit(f"invalid inputs: {exc}")
        write(a.out, a.mode, "FAIL", [], dict(stage=a.stage, reason=str(exc), complete=False,
                                            **getattr(a, "evidence", {})))


if __name__ == "__main__":
    main()
