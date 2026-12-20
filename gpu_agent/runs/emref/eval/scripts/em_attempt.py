"""Bookkeeping and input checks for a single emref validation attempt."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

GA = Path(os.path.abspath(__file__)).parents[4]
sys.path.insert(0, str(GA / "hooks"))
import guard

EXPECTED_MODELS = 400  # STATS_PLAN §§2–3, before the common-start intersection.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)


def panel():
    pairs = (GA / "panels/validation_pairs.txt").read_text().split()
    require(len(pairs) == len(set(pairs)) == 16, "expected 16 distinct validation pairs")
    require(all(re.fullmatch(r"[\w.-]+", p) and p not in (".", "..") for p in pairs),
            "invalid pair name")
    index = {}
    with (GA / "panels/pair_index.csv").open() as f:
        for row in csv.DictReader(f):
            p = row["pair"]
            if p in pairs:
                require(p not in index, f"ambiguous pair index for {p}")
                index[p] = row
    require(set(index) == set(pairs), "missing validation pair in index")
    return {p: index[p] for p in pairs}


def plan(root, index):
    jid = os.environ["SLURM_JOB_ID"]
    require(jid.isdecimal(), "invalid allocation ID")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    require(all(devices) and len(set(devices)) == len(devices), "invalid GPU assignment")
    costs = {p: float(row["cpu_emref_s"]) for p, row in index.items()}
    require(all(math.isfinite(c) and c > 0 for c in costs.values()), "invalid lane costs")
    lanes = [[] for _ in devices]
    load = [0.0] * len(devices)
    for p in sorted(index, key=lambda p: -costs[p]):
        lane = min(range(len(devices)), key=load.__getitem__)
        lanes[lane].append(p)
        load[lane] += costs[p]
    assigned = {p: devices[i] for i, pairs in enumerate(lanes) for p in pairs}
    for name in [*index, "src_snapshot", "metrics", "perf_input.csv", "complete.json",
                 "validated_inputs.json", ".collecting"]:
        require(not os.path.lexists(root / name), f"stale attempt output: {name}")
    save(root / "attempt.json", dict(job=jid, directory=str(root), devices=assigned))
    with (root / "lanes.txt").open("x") as f:
        for i, pairs in enumerate(lanes):
            print(i, *pairs, file=f)


def fresh(path, start):
    require(path.resolve() == path and path.is_file() and path.stat().st_size
            and path.stat().st_mtime_ns >= start, f"missing, linked or stale output: {path}")
    return path


def outputs(root, index, attempt):
    """Verify the expected outputs of every worker before publishing completion."""
    start = (root / "attempt.json").stat().st_mtime_ns
    assigned = attempt["devices"]
    require(set(assigned) == set(index), "incomplete lane assignment")
    steps = {}
    for p in index:
        run = root / p / "run"
        times = fresh(root / p / "times.txt", start).read_text().splitlines()
        require(len(times) == 2 and re.fullmatch(r"start \d+ gpu " + re.escape(assigned[p]), times[0])
                and re.fullmatch(r"end \d+ rc 0", times[1]), f"{p}: missing or failed worker")
        fresh(run / "log", start)
        # --extend-run renumbers prepared folders, including 02_seletop.
        selected = [d for d in run.glob("*_seletop") if re.fullmatch(r"0*2_seletop", d.name)]
        require(len(selected) == 1, f"{p}: missing or ambiguous seletop step")
        steps[p], = run.glob("*_emref")
        require(re.fullmatch(r"0*3_emref", steps[p].name), f"{p}: unexpected emref step")
        inputs = json.loads(fresh(selected[0] / "io.json", start).read_text())["output"]
        # The selection may contain jsonpickle references. prep_arm records the
        # resolved model names separately before extending the run.
        with fresh(root / p / "seeds_in.tsv", start).open() as stream:
            starts = [Path(row["model"]).name for row in csv.DictReader(stream, delimiter="\t")]
        require(isinstance(inputs, list) and len(inputs) == len(starts) == len(set(starts))
                == EXPECTED_MODELS and all(starts), f"{p}: incomplete or duplicate prepared inputs")
        models = json.loads(fresh(steps[p] / "io.json", start).read_text())["output"]
        names = [Path(m["file_name"]).name.removesuffix(".gz") for m in models]
        origins = [Path(m["ori_name"]).name for m in models]
        files = [*steps[p].glob("*.pdb"), *steps[p].glob("*.pdb.gz")]
        found = [fresh(f, start).name.removesuffix(".gz") for f in files]
        require(sorted(origins) == sorted(starts) and len(set(names)) == EXPECTED_MODELS
                and sorted(found) == sorted(names), f"{p}: incomplete or ambiguous model output")
    return steps


def confirmed_job(root, attempt):
    jid = attempt["job"]
    require((root / "jobid").read_text().strip() == jid, "job ID mismatch")
    ledger = json.loads((GA / "state/ledger.json").read_text())
    job = ledger["jobs"][jid]
    require(ledger["stages"]["emref"]["status"] == "active" and
            job["stage"] == "emref" and job["kind"] == "validation" and
            job.get("run_dir") == str(root) and not job.get("refunded") and
            job.get("result") != "fail" and job.get("acct_state") == "COMPLETED" and
            job.get("acct_exit") == "0:0", "unconfirmed validation attempt, reconcile first")
    require(not any(other["stage"] == "emref" and other["kind"] == "validation"
                    and not other.get("refunded") and other["n"] >= job["n"]
                    for key, other in ledger["jobs"].items() if key != jid),
            "superseded or ambiguous validation attempt")
    return jid, job["n"]


def verify(root, attempt, target=None):
    jid, number = confirmed_job(root, attempt)
    evidence = json.loads((root / "validated_inputs.json").read_text())
    require(evidence["job"] == jid and evidence["number"] == number, "wrong input provenance")
    for name in ("perf_input.csv", "metrics/pairs_emref.csv"):
        path = root / name
        require(path.resolve() == path and hashlib.sha256(path.read_bytes()).hexdigest()
                == evidence["hashes"][name], f"changed validation input: {name}")
    # The same ordered checks guard both gate execution and stage completion.
    if target is not None:
        base = GA / "runs/emref/eval"
        for gate in ("parity", "perf", "stats"):
            if gate == target:
                break
            directory = base if gate == "parity" else base / f"validation_{number:03d}"
            path = directory / f"{gate}.json"
            require(path.resolve() == path and path.is_file(), f"missing emref {gate} evidence")
            record = json.loads(path.read_text())
            require(record.get("stage") == "emref" and record.get("mode") == gate
                    and record.get("verdict") == "PASS"
                    and (gate == "parity" or record.get("validation_inputs") == evidence),
                    f"emref {gate} lacks a matching PASS")
    return evidence


def post(root, index, attempt, steps, jobs):
    jid, number = confirmed_job(root, attempt)
    for name in ("metrics", "perf_input.csv", "validated_inputs.json"):
        require(not os.path.lexists(root / name), f"refusing existing {name}")
    stage = root / ".collecting"
    stage.mkdir()
    metrics = stage / "metrics/emref"
    perf = stage / "perf_input.csv"
    pairs = stage / "metrics/pairs_emref.csv"
    samples = root / "gpu_util.csv"
    require(samples.is_file() and not samples.is_symlink() and samples.stat().st_size,
            "missing GPU samples")
    collector = [sys.executable, "-B", GA / "analysis/collect_metrics.py"]
    for p, row in index.items():
        run = root / p / "run"
        dest = metrics / p
        dest.mkdir(parents=True)
        jobdir = stage / p
        jobdir.mkdir()
        (jobdir / "devices").write_text(attempt["devices"][p] + "\n")
        (jobdir / "gpu_util.csv").symlink_to(samples)
        subprocess.run([*collector, "perf", "--pair", p, "--run-dir", run, "--job-dir", jobdir,
                        "--module", "emref", "--out", perf], check=True)
        for arm in ("cpu_orig.csv", "cpu_reseed.csv"):
            shutil.copyfile(GA / "runs/stage0_baseline/eval/metrics/emref" / p / arm, dest / arm)
        subprocess.run([*collector, "models", "--stage", "emref", "--pair", p, "--arm", "gpu",
                        "--stage-dir", steps[p], "--ref", row["ref_model"], "--orig-stage-dir",
                        Path(row["haddock_run"]) / "05_emref", "--out", dest / "gpu.csv",
                        "--jobs", jobs], check=True)
    subprocess.run([*collector, "pairs", "--stage", "emref", "--metrics-dir", metrics,
                    "--out", pairs], check=True)
    subprocess.run([sys.executable, "-B", GA / "analysis/evaluate.py", "check-inputs",
                    "--stage", "emref", "--pairs", pairs, "--perf", perf], check=True)
    hashes = {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (perf, pairs)}
    (stage / "metrics").rename(root / "metrics")
    perf.rename(root / "perf_input.csv")
    save(root / "validated_inputs.json", dict(job=jid, number=number, hashes=hashes))


def main():
    problems = guard.blockers()
    require(not problems, "\n".join(problems))
    mode, directory, *args = sys.argv[1:]
    root = Path(os.path.abspath(directory))
    require(root.resolve() == root and root.parent == GA / "runs/emref"
            and root.name.startswith("validation_") and root.is_dir(),
            "expected a validation directory in this checkout")
    index = panel()
    if mode == "plan":
        plan(root, index)
        return
    attempt = json.loads((root / "attempt.json").read_text())
    require(attempt["directory"] == str(root), "wrong attempt directory")
    steps = outputs(root, index, attempt)
    if mode == "finish":
        require(attempt["job"] == os.environ["SLURM_JOB_ID"], "wrong allocation")
        save(root / "complete.json", attempt)
    elif mode in ("post", "verify"):
        require(json.loads((root / "complete.json").read_text()) == attempt,
                "missing or stale completion record")
        if mode == "verify":
            require(args in ([], ["perf"], ["stats"], ["passed"]), "invalid gate")
            print(json.dumps(verify(root, attempt, *args)))
        else:
            post(root, index, attempt, steps, *args)
    else:
        sys.exit("expected plan, finish, post or verify")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit(f"emref validation incomplete: {exc}")
