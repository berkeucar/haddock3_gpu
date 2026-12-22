"""Compute and verify development parity inside one approved allocation.

The submission wrapper reserves '-- parity' for this worker. An ordinary
debugging try can never supply Gate 1. No scheduler or submission calls.
"""
import csv
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

GA = Path(os.path.abspath(__file__)).parents[1]
MODULE = {"flexref_v2": "flexref", "emref": "emref"}
HEADER = ["pair", "model", "term", "cns", "gpu"]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def check_device(text):
    """Require the three nvidia-smi fields for one physical device."""
    try:
        row, = csv.reader(io.StringIO(text), skipinitialspace=True, strict=True)
        uuid, name, driver = (v.strip() for v in row)
    except (csv.Error, ValueError) as exc:
        raise ValueError("ambiguous parity device") from exc
    if (not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid)
            or name.lower() in ("", "n/a", "unknown", "[not supported]")
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver)):
        raise ValueError("incomplete parity device information")


def regular(path):
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing, empty or linked parity artifact {path}")
    return path.read_bytes()


def panel():
    pairs = (GA / "panels/dev_pairs.txt").read_text().split()
    held = set((GA / "panels/validation_pairs.txt").read_text().split())
    if (len(pairs) != 2 or len(set(pairs)) != 2 or held.intersection(pairs)
            or not all(re.fullmatch(r"[\w-][\w.-]*", p) for p in pairs)):
        raise ValueError("invalid or held-out development pair")
    return pairs


def artifacts(root, module):
    """Bind both tables to the precise CNS inputs and outputs of this try."""
    hashes = {"calculation/device.txt": digest(regular(root / "calculation/device.txt"))}
    result = io.StringIO()
    writer = csv.writer(result)
    writer.writerow(HEADER)
    for pair in panel():
        work = root / "calculation" / pair
        models = regular(work / "models.txt").decode().split()
        if not models or len(set(models)) != len(models) or not all(m.isdecimal() for m in models):
            raise ValueError("missing or ambiguous model inventory")
        inputs = work / "inputs"
        for m in models:
            for name in (f"in_{m}.pdb", f"{module}_{m}.inp", f"{module}_{m}.pdb"):
                regular(inputs / name)
        for path in sorted(work.rglob("*")):
            if path.is_symlink():
                raise ValueError("linked calculation artifact")
            if path.is_file():
                # A genuinely empty restraint table is a supported input.
                hashes[str(path.relative_to(root))] = digest(path.read_bytes())
        reader = csv.reader(io.StringIO(regular(work / "terms.csv").decode()))
        if next(reader, None) != HEADER:
            raise ValueError("invalid parity header")
        found = set()
        for row in reader:
            if len(row) != len(HEADER) or row[0] != pair:
                raise ValueError("wrong pair or malformed parity row")
            found.add(row[1])
            writer.writerow(row)
        if found != set(models):
            raise ValueError("incomplete parity calculation")
    return hashes, result.getvalue().encode()


def binding(root, jid, job):
    stage, n = job["stage"], job["n"]
    if (job.get("parity_worker") is not True or job["kind"] != "try" or job.get("refunded")
            or not jid.isdecimal() or job.get("run_dir") != str(root)
            or root.parent != GA / "runs" / stage or root.resolve() != root
            or not root.name.startswith(f"try_{n:03d}_")
            or regular(root / "jobid").decode().strip() != jid):
        raise ValueError("expected the registered parity allocation")
    device = regular(root / "devices").decode().strip()
    if not device or "," in device or device in ("none", "-1"):
        raise ValueError("expected one assigned GPU")
    return dict(job=jid, number=n, revision=stage, source_tree=job["source_tree"],
                worker=digest(regular(GA / "analysis/parity_attempt.py")), device=device)


def verify_completion(jid, job):
    """Verify the worker's record and the digest captured before scheduler exit."""
    root = Path(job["run_dir"])
    expected = binding(root, jid, job)
    receipt = regular(root / "parity_complete.json")
    meta = regular(root / "meta.txt").decode().splitlines()
    if (len(meta) != 3 or meta[1] != "parity " + digest(receipt)
            or not re.fullmatch(r"end \d+ rc 0", meta[2])):
        raise ValueError("missing parity receipt at allocation completion")
    hashes, payload = artifacts(root, MODULE[job["stage"]])
    if regular(root / "parity.csv") != payload:
        raise ValueError("changed parity table")
    record = json.loads(receipt)
    if record != dict(expected, files=hashes, sha256=digest(payload)):
        raise ValueError("changed parity inputs, source, device or outputs")
    evidence = dict(expected, receipt=digest(receipt), sha256=digest(payload))
    return evidence, payload


def main():
    sys.path[:0] = [str(GA / "hooks"), str(GA / "analysis")]
    import guard
    from flexref_revision import source_tree

    if guard.blockers():
        raise ValueError("campaign paused or approvals pending")
    root = Path(os.environ["H3GPU_RUN_DIR"])
    jid = os.environ["SLURM_JOB_ID"]
    ledger = json.loads((GA / "state/ledger.json").read_bytes())
    job = ledger["jobs"][jid]
    record = binding(root, jid, job)
    if (job.get("result") or job.get("acct_state") or ledger["stages"][job["stage"]]["status"] != "active"
            or job["source_tree"] != source_tree() or os.environ["H3GPU_SOURCE_TREE"] != job["source_tree"]
            or record["device"] != os.environ["CUDA_VISIBLE_DEVICES"]):
        raise ValueError("wrong or finalized parity allocation")
    for name in ("calculation", "parity.csv", "parity_complete.json"):
        if os.path.lexists(root / name):
            raise ValueError("stale parity output")
    calc = root / "calculation"
    calc.mkdir()
    # Keep device identity and driver alongside the allocation-local ordinal.
    device = subprocess.check_output([
        "nvidia-smi", "-i", record["device"], "--query-gpu=uuid,name,driver_version",
        "--format=csv,noheader"], text=True).strip()
    check_device(device)
    (calc / "device.txt").write_text(device + "\n")
    module = MODULE[job["stage"]]
    snapshot = root / "src_snapshot"
    sys.path.insert(0, str(snapshot))
    harness = importlib.import_module(f"haddock.modules.refinement.{module}.gpu.parity")
    if Path(harness.__file__).resolve() != snapshot / f"haddock/modules/refinement/{module}/gpu/parity.py":
        raise ValueError("wrong parity harness")
    for pair in panel():
        work = calc / pair
        work.mkdir()
        common = ["--pair", pair, "--work", str(work)]
        for args in (["ref", "--jobs", os.environ["SLURM_CPUS_PER_TASK"]],
                     ["gpu", "--device", "cuda:0", "--out", str(work / "terms.csv")]):
            if guard.blockers() or harness.main(args + common) != 0:
                raise ValueError(f"parity calculation failed for {pair}")
    hashes, payload = artifacts(root, module)
    if guard.blockers() or source_tree() != job["source_tree"]:
        raise ValueError("campaign or source changed during parity")
    with (root / "parity.csv").open("xb") as f:
        f.write(payload)
    with (root / "parity_complete.json").open("x") as f:
        json.dump(dict(record, files=hashes, sha256=digest(payload)), f, sort_keys=True)


if __name__ == "__main__":
    main()
