"""Read-only binding between a flexref development try and its validation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

GA = Path(os.path.abspath(__file__)).parents[1]
REVISION = "flexref_v2"
ROOT = GA / "runs" / REVISION


def source_tree():
    git = ["git", "--no-optional-locks", "-C", GA.parent]
    if subprocess.check_output([*git, "status", "--porcelain", "--", "src"]):
        raise ValueError("uncommitted src changes")
    return subprocess.check_output([*git, "rev-parse", "HEAD:src"], text=True).strip()


def check_predecessor(data):
    """This exception is tied to the blocked campaign with validation 1 spent."""
    if data["stages"]["flexref"]["status"] != "blocked":
        raise ValueError("expected the blocked flexref predecessor")
    for kind, total in (("try", 10), ("validation", 1)):
        numbers = [job["n"] for job in data["jobs"].values()
                   if job["stage"] == "flexref" and job["kind"] == kind and not job.get("refunded")]
        if sorted(numbers) != list(range(1, total + 1)):
            raise ValueError("incomplete or unexpected predecessor budget history")


def parity_input(data):
    """Only the latest completed development try may supply Gate 1."""
    check_predecessor(data)
    row = data["stages"][REVISION]
    if (row["status"] != "active" or row["parent"] != "flexref"
            or data["stages"]["emref"]["status"] != "paused"):
        raise ValueError("inactive flexref revision")
    jobs = [(job["n"], jid, job) for jid, job in data["jobs"].items()
            if job["stage"] == REVISION and job["kind"] == "try" and not job.get("refunded")]
    if not jobs or len({n for n, _, _ in jobs}) != len(jobs):
        raise ValueError("missing or ambiguous flexref development try")
    number, jid, job = max(jobs)
    root = Path(job["run_dir"])
    if (job.get("result") != "success" or job.get("acct_state") != "COMPLETED"
            or job.get("acct_exit") != "0:0" or job.get("source_tree") != source_tree()
            or root.parent != ROOT or not root.name.startswith(f"try_{number:03d}_")
            or root.resolve() != root):
        raise ValueError("need a successful development try on the current source")
    jobid = root / "jobid"
    path = root / "parity.csv"
    if (jobid.is_symlink() or jobid.read_text().strip() != jid
            or path.is_symlink() or not path.is_file()
            or path.stat().st_mtime_ns < jobid.stat().st_mtime_ns):
        raise ValueError("missing or stale flexref parity input")
    payload = path.read_bytes()
    evidence = dict(revision=REVISION, job=jid, number=number, source_tree=job["source_tree"],
                    sha256=hashlib.sha256(payload).hexdigest())
    out = ROOT / "eval" / f"try_{number:03d}"
    if out.resolve() != out:
        raise ValueError("linked parity directory")
    return path, payload, evidence, out


def parity_pass(data):
    _, _, evidence, out = parity_input(data)
    report = out / "parity.json"
    if report.is_symlink() or not report.is_file():
        raise ValueError("missing flexref parity report")
    record = json.loads(report.read_text())
    if (record.get("stage") != "flexref" or record.get("mode") != "parity"
            or record.get("verdict") != "PASS" or record.get("development_input") != evidence):
        raise ValueError("flexref parity lacks a matching PASS")
    return evidence
