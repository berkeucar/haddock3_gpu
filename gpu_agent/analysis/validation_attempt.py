"""Bookkeeping and input checks for one emref or revised flexref validation attempt."""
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

GA = Path(os.path.abspath(__file__)).parents[1]
sys.path.insert(0, str(GA / "hooks"))
import guard
from flexref_revision import parity_pass
from model_identity import read_model
from parity_attempt import MODULE
ORIGINAL_STEP = {"emref": "05_emref", "flexref": "03_flexref"}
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


def plan(root, index, development=None):
    jid = os.environ["SLURM_JOB_ID"]
    require(jid.isdecimal(), "invalid allocation ID")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    require(all(devices) and len(set(devices)) == len(devices), "invalid GPU assignment")
    module = MODULE[root.parent.name]
    costs = {p: float(row[f"cpu_{module}_s"]) for p, row in index.items()}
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
    attempt = dict(job=jid, directory=str(root), devices=assigned)
    if development:
        attempt["development_input"] = development
    save(root / "attempt.json", attempt)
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
    module = MODULE[root.parent.name]
    steps = {}
    for p in index:
        run = root / p / "run"
        times = fresh(root / p / "times.txt", start).read_text().splitlines()
        require(len(times) == 2 and re.fullmatch(r"start \d+ gpu " + re.escape(assigned[p]), times[0])
                and re.fullmatch(r"end \d+ rc 0", times[1]), f"{p}: missing or failed worker")
        log = fresh(run / "log", start)
        require("[gpu]" in log.read_text(), f"{p}: missing GPU execution log")
        # --extend-run renumbers prepared folders, including 02_seletop.
        selected = [d for d in run.glob("*_seletop") if re.fullmatch(r"0*2_seletop", d.name)]
        require(len(selected) == 1, f"{p}: missing or ambiguous seletop step")
        matches = list(run.glob(f"*_{module}"))
        require(len(matches) == 1 and re.fullmatch(rf"0*3_{module}", matches[0].name),
                f"{p}: unexpected or ambiguous {module} step")
        steps[p] = matches[0]
        inputs = json.loads(fresh(selected[0] / "io.json", start).read_text())["output"]
        # The selection may contain jsonpickle references. prep_arm records the
        # resolved model names separately before extending the run.
        with fresh(root / p / "seeds_in.tsv", start).open() as stream:
            prepared = list(csv.DictReader(stream, delimiter="\t"))
        starts = [Path(row["model"]).name for row in prepared]
        require(isinstance(inputs, list) and len(inputs) == len(starts) == len(set(starts))
                == EXPECTED_MODELS and all(starts), f"{p}: incomplete or duplicate prepared inputs")
        models = json.loads(fresh(steps[p] / "io.json", start).read_text())["output"]
        names = [Path(m["file_name"]).name.removesuffix(".gz") for m in models]
        origins = [Path(m["ori_name"]).name for m in models]
        files = [*steps[p].glob("*.pdb"), *steps[p].glob("*.pdb.gz")]
        found = [fresh(f, start).name.removesuffix(".gz") for f in files]
        require(sorted(origins) == sorted(starts) and len(set(names)) == EXPECTED_MODELS
                and sorted(found) == sorted(names), f"{p}: incomplete or ambiguous model output")
        expected = dict(zip(names, origins))
        previous = "rigidbody" if module == "flexref" else "flexref"
        upstream = [d for d in run.glob(f"*_{previous}") if re.fullmatch(rf"0*1_{previous}", d.name)]
        require(len(upstream) == 1, f"{p}: ambiguous prepared model directory")
        for file, name in zip(files, found):
            origin = expected[name].removesuffix(".gz")
            candidates = [upstream[0] / (origin + suffix) for suffix in ("", ".gz")]
            existing = [path for path in candidates if os.path.lexists(path)]
            require(len(existing) == 1, f"{p}: missing or ambiguous starting model {origin}")
            # prep_arm copies the original timestamp along with each input.
            record, ca = read_model(file, expected=expected[name], template=fresh(existing[0], 0))
            require("score" in record and "air" in record and len(ca["A"]) >= 3 and len(ca["B"]) >= 1,
                    f"{p}: incomplete measurements or coordinates in {name}")
        seeds = {name: int(row["seed"]) for name, row in zip(starts, prepared)}
        require(all(type(m.get("seed")) is int and m["seed"] == seeds[origin]
                    for m, origin in zip(models, origins)), f"{p}: output seed mismatch")
    return steps


def matching_job(root, jid):
    stage = root.parent.name
    require(fresh(root / "jobid", 0).read_text().strip() == jid, "job ID mismatch")
    ledger = json.loads((GA / "state/ledger.json").read_text())
    job = ledger["jobs"][jid]
    require(ledger["stages"][stage]["status"] == "active" and
            job["stage"] == stage and job["kind"] == "validation" and
            job.get("run_dir") == str(root) and not job.get("refunded"),
            "unconfirmed validation attempt")
    require(not any(other["stage"] == stage and other["kind"] == "validation"
                    and not other.get("refunded") and other["n"] >= job["n"]
                    for key, other in ledger["jobs"].items() if key != jid),
            "superseded or ambiguous validation attempt")
    development = parity_pass(ledger, stage)
    require(job["source_tree"] == development["source_tree"], "different source from Gate 1")
    job["development_input"] = development
    return job


def confirmed_job(root, attempt, target=None):
    jid = attempt["job"]
    job = matching_job(root, jid)
    require(job.get("result") != "fail" and job.get("acct_state") == "COMPLETED" and
            job.get("acct_exit") == "0:0", "unconfirmed validation attempt, reconcile first")
    require(attempt["development_input"] == job["development_input"], "changed Gate 1 input")
    require(target is None or job.get("result") == "success", "record execution success first")
    return jid, job["n"]


def verify(root, attempt, target=None):
    jid, number = confirmed_job(root, attempt, target)
    evidence = json.loads(fresh(root / "validated_inputs.json", 0).read_text())
    require(evidence["job"] == jid and evidence["number"] == number, "wrong input provenance")
    job = json.loads((GA / "state/ledger.json").read_bytes())["jobs"][jid]
    if job.get("result") == "success":
        require(job.get("validation_inputs") == evidence, "changed validation receipt")
    module = MODULE[root.parent.name]
    require(evidence.get("development_input") == attempt["development_input"],
            "wrong development evidence")
    if module == "flexref":
        require(evidence.get("revision") == root.parent.name, "wrong flexref revision")
    for name in ("perf_input.csv", f"metrics/pairs_{module}.csv"):
        path = root / name
        require(path.resolve() == path and hashlib.sha256(path.read_bytes()).hexdigest()
                == evidence["hashes"][name], f"changed validation input: {name}")
    # The same ordered checks guard both gate execution and stage completion.
    if target is not None:
        base = root.parent / "eval"
        # matching_job has already verified the exact candidate's numbered Gate 1.
        for gate in ("perf", "stats"):
            if gate == target:
                break
            directory = base / f"validation_{number:03d}"
            path = directory / f"{gate}.json"
            require(path.resolve() == path and path.is_file(), f"missing {module} {gate} evidence")
            payload = path.read_bytes()
            record = json.loads(payload)
            require(job.get("gate_reports", {}).get(gate) == hashlib.sha256(payload).hexdigest()
                    and record.get("stage") == module and record.get("mode") == gate
                    and record.get("verdict") == "PASS"
                    and record.get("validation_inputs") == evidence,
                    f"{module} {gate} lacks a matching PASS")
    return evidence


def post(root, index, attempt, steps, jobs):
    jid, number = confirmed_job(root, attempt)
    for name in ("metrics", "perf_input.csv", "validated_inputs.json"):
        require(not os.path.lexists(root / name), f"refusing existing {name}")
    stage = root / ".collecting"
    stage.mkdir()
    module = MODULE[root.parent.name]
    metrics = stage / "metrics" / module
    perf = stage / "perf_input.csv"
    pairs = stage / f"metrics/pairs_{module}.csv"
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
                        "--module", module, "--out", perf], check=True)
        for arm in ("cpu_orig.csv", "cpu_reseed.csv"):
            shutil.copyfile(GA / "runs/stage0_baseline/eval/metrics" / module / p / arm, dest / arm)
        subprocess.run([*collector, "models", "--stage", module, "--pair", p, "--arm", "gpu",
                        "--stage-dir", steps[p], "--ref", row["ref_model"], "--orig-stage-dir",
                        Path(row["haddock_run"]) / ORIGINAL_STEP[module], "--out", dest / "gpu.csv",
                        "--jobs", jobs], check=True)
    subprocess.run([*collector, "pairs", "--stage", module, "--metrics-dir", metrics,
                    "--out", pairs], check=True)
    subprocess.run([sys.executable, "-B", GA / "analysis/evaluate.py", "check-inputs",
                    "--stage", module, "--pairs", pairs, "--perf", perf], check=True)
    hashes = {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (perf, pairs)}
    (stage / "metrics").rename(root / "metrics")
    perf.rename(root / "perf_input.csv")
    evidence = dict(job=jid, number=number, hashes=hashes, development_input=attempt["development_input"])
    if module == "flexref":
        evidence["revision"] = root.parent.name
    save(root / "validated_inputs.json", evidence)


def main(stage):
    problems = guard.blockers()
    require(not problems, "\n".join(problems))
    mode, directory, *args = sys.argv[1:]
    root = Path(os.path.abspath(directory))
    require(root.resolve() == root and root.parent == GA / "runs" / stage
            and root.name.startswith("validation_") and root.is_dir(),
            "expected a validation directory in this checkout")
    development = None
    if mode == "plan":
        job = matching_job(root, os.environ["SLURM_JOB_ID"])
        require(job.get("result") is None and not job.get("acct_state")
                and job["source_tree"] == os.environ["H3GPU_SOURCE_TREE"]
                and root.name.startswith(f"validation_{job['n']:03d}_"),
                "wrong or finalized validation allocation")
        development = job["development_input"]
    index = panel()
    if mode == "plan":
        plan(root, index, development)
        return
    attempt = json.loads(fresh(root / "attempt.json", 0).read_text())
    require(attempt["directory"] == str(root), "wrong attempt directory")
    steps = outputs(root, index, attempt)
    if mode == "finish":
        require(attempt["job"] == os.environ["SLURM_JOB_ID"], "wrong allocation")
        save(root / "complete.json", attempt)
    elif mode in ("post", "verify"):
        require(json.loads(fresh(root / "complete.json", 0).read_text()) == attempt,
                "missing or stale completion record")
        if mode == "verify":
            require(args in ([], ["perf"], ["stats"], ["passed"]), "invalid gate")
            print(json.dumps(verify(root, attempt, *args)))
        else:
            post(root, index, attempt, steps, *args)
    else:
        sys.exit("expected plan, finish, post or verify")


def run(stage):
    try:
        main(stage)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        sys.exit(f"{stage} validation incomplete: {exc}")
