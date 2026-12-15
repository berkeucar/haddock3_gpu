#!/usr/bin/env python3
"""Platform check and reseed proof for stage0 (read-only on the original run).

Written by an AI agent (stage0_baseline); not yet reviewed by a human.

  compare_platform.py --pair P --try-dir RUNS/stage0_baseline/try_NNN_... --out MD

A) emref_only with the original seeds: model k of the new 3_emref against model
   k of the original 05_emref (same start, same seed): REMARK values and
   coordinates.
B) flexref_short with seeds +20000: the seeds in the CNS .inp files against the
   original seeds, and flexref_k against the original flexref_k (same start).
"""
import argparse
import csv
import glob
import gzip
import re
from pathlib import Path

import numpy as np

GA = Path(__file__).resolve().parents[4]


def opener(f):
    return gzip.open(f, "rt") if str(f).endswith(".gz") else open(f)


def find(d, stem):
    for c in (Path(d, stem), Path(d, stem + ".gz")):
        if c.exists():
            return c
    return None


def parse(f):
    rem, xyz = {}, []
    for line in opener(f):
        if line.startswith("REMARK"):
            if ":" in line and "FILENAME" not in line and "DATE:" not in line:
                k, v = line[6:].split(":", 1)
                rem[k.strip()] = v.strip()
            elif "initial structure" in line:
                rem["start"] = Path(line.split("-", 1)[1].strip()).name
        elif line.startswith(("ATOM", "HETATM")):
            xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return rem, np.array(xyz)


def nums(s):
    try:
        return np.array([float(x) for x in s.split(",")])
    except ValueError:
        return None


def compare(new, orig):
    rn, xn = parse(new)
    ro, xo = parse(orig)
    out = {"start_same": rn.get("start") == ro.get("start"),
           "remarks_identical": rn == ro,
           "coords_identical": xn.shape == xo.shape and np.array_equal(xn, xo)}
    out["max_coord_diff"] = float(np.abs(xn - xo).max()) if xn.shape == xo.shape else np.nan
    dmax = 0.0
    for k in rn:
        a, b = nums(rn[k]), nums(ro.get(k, ""))
        if a is not None and b is not None and a.shape == b.shape:
            dmax = max(dmax, float(np.abs(a - b).max()))
    out["max_remark_diff"] = dmax
    out["score_new"] = float(rn.get("HADDOCK score", "nan"))
    out["score_orig"] = float(ro.get("HADDOCK score", "nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--try-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    row = next(r for r in csv.DictReader(open(GA / "panels/pair_index.csv"))
               if r["pair"] == a.pair)
    orig = Path(row["haddock_run"])
    t = Path(a.try_dir)
    L = [f"# stage0 platform check and reseed proof: {a.pair}", "",
         f"try dir: `{t}`  ", f"original run: `{orig}`", ""]

    # A) emref, original seeds
    em_new = sorted(glob.glob(str(t / "emref_only/run/*_emref")))[0]
    res = []
    for k in range(1, 401):
        n, o = find(em_new, f"emref_{k}.pdb"), find(orig / "05_emref", f"emref_{k}.pdb")
        if n is None or o is None:
            res.append(None)
            continue
        res.append(compare(n, o))
    ok = [r for r in res if r]
    L += ["## A. emref re-run with the original seeds on hpce705", "",
          f"models compared: {len(ok)} / 400 (missing: {sum(r is None for r in res)})",
          f"- same starting structure: {sum(r['start_same'] for r in ok)}",
          f"- REMARK block identical (all energies, score, BSA, desolv; the run date "
          f"and the step-folder prefix of the start path are ignored): "
          f"{sum(r['remarks_identical'] for r in ok)}",
          f"- coordinates bit-identical: {sum(r['coords_identical'] for r in ok)}",
          f"- max |coordinate difference|: {max(r['max_coord_diff'] for r in ok):.3f} A",
          f"- max |REMARK value difference|: {max(r['max_remark_diff'] for r in ok):.4g}",
          f"- max |HADDOCK score difference|: "
          f"{max(abs(r['score_new'] - r['score_orig']) for r in ok):.4g}", ""]
    diffs = np.array([r["score_new"] - r["score_orig"] for r in ok])
    L += [f"- score difference new-orig: mean {diffs.mean():.4g}, SD {diffs.std(ddof=1):.4g}, "
          f"n nonzero {int((np.abs(diffs) > 0).sum())}", ""]

    # B) flexref short, seeds +20000
    fr_new = sorted(glob.glob(str(t / "flexref_short/run/*_flexref")))[0]
    L += ["## B. flexref reseed proof (first 10 seletop models, seeds +20000)", "",
          "| model | start | original seed | seed used (source) | +20000? | score orig | "
          "score new | max coord diff (A) |", "|---|---|---|---|---|---|---|---|"]
    import jsonpickle  # noqa: E402  (only needed here)
    sel = jsonpickle.decode((orig / "02_seletop/io.json").read_text())["output"]
    out_io = {m.file_name: m.seed for m in
              jsonpickle.decode(Path(fr_new, "io.json").read_text())["output"]}
    allok = True
    for k in range(1, 11):
        f_inp = find(fr_new, f"flexref_{k}.inp")
        if f_inp:   # HADDOCK's clean step keeps only the first .inp
            s_inp = int(re.search(r"eval \(\$seed=(\d+)\)", opener(f_inp).read()).group(1))
            src = ".inp"
        else:
            s_inp = out_io[f"flexref_{k}.pdb"]
            src = "io.json"
        s_orig = sel[k - 1].seed
        n, o = find(fr_new, f"flexref_{k}.pdb"), find(orig / "03_flexref", f"flexref_{k}.pdb")
        c = compare(n, o) if n and o else None
        good = s_inp == s_orig + 20000 and c is not None and not c["coords_identical"]
        allok &= good
        L.append(f"| {k} | {sel[k-1].file_name} | {s_orig} | {s_inp} ({src}) | "
                 f"{'yes' if s_inp == s_orig + 20000 else 'NO'} | "
                 + (f"{c['score_orig']:.2f} | {c['score_new']:.2f} | {c['max_coord_diff']:.2f} |"
                    if c else "missing | missing | |"))
    L += ["", f"reseed proof: {'PASS' if allok else 'FAIL'} (every .inp seed is the "
          "original +20000 and every model differs from the original)", ""]
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
