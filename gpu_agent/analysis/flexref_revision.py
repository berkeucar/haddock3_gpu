"""Read-only binding between refinement development and validation."""
import json
import os
from pathlib import Path
import subprocess

from parity_attempt import MODULE, digest, verify_completion

GA = Path(os.path.abspath(__file__)).parents[1]
REVISION = "flexref_v2"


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


def parity_input(data, stage=REVISION):
    """Only the latest completed development try may supply Gate 1."""
    if stage == REVISION:
        check_predecessor(data)
        if (data["stages"][stage]["parent"] != "flexref"
                or data["stages"]["emref"]["status"] != "paused"):
            raise ValueError("inactive flexref revision")
    if stage not in MODULE or data["stages"][stage]["status"] != "active":
        raise ValueError("inactive refinement stage")
    jobs = [(job["n"], jid, job) for jid, job in data["jobs"].items()
            if job["stage"] == stage and job["kind"] == "try" and not job.get("refunded")]
    if not jobs or len({n for n, _, _ in jobs}) != len(jobs):
        raise ValueError("missing or ambiguous development try")
    number, jid, job = max(jobs)
    root = Path(job["run_dir"])
    if (job.get("result") != "success" or job.get("acct_state") != "COMPLETED"
            or job.get("acct_exit") != "0:0" or job.get("source_tree") != source_tree()):
        raise ValueError("need a successful development try on the current source")
    path = root / "parity.csv"
    evidence, payload = verify_completion(jid, job)
    if job.get("development_input") != evidence:
        raise ValueError("parity evidence differs from the finalized job")
    out = root.parent / "eval" / f"try_{number:03d}"
    if out.resolve() != out:
        raise ValueError("linked parity directory")
    return path, payload, evidence, out


def parity_pass(data, stage=REVISION):
    _, _, evidence, out = parity_input(data, stage)
    module = MODULE[stage]
    report = out / "parity.json"
    if report.is_symlink() or not report.is_file():
        raise ValueError(f"missing {module} parity report")
    payload = report.read_bytes()
    record = json.loads(payload)
    job = data["jobs"][evidence["job"]]
    if (job.get("gate_reports", {}).get("parity") != digest(payload)
            or record.get("stage") != module or record.get("mode") != "parity"
            or record.get("verdict") != "PASS" or record.get("development_input") != evidence):
        raise ValueError(f"{module} parity lacks a matching PASS")
    return evidence
