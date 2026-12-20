"""Single-task Codex controller. No scheduler, pushes, email or automatic retries."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

GA = Path(os.path.abspath(__file__)).parents[1]
ROOT = GA.parent
STATE = GA / "state"
sys.path.insert(0, str(GA / "hooks"))
import guard
import token_watch


def git(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args], cwd=ROOT, text=True
    ).strip()


def snapshot():
    # Take a read-only snapshot without importing the ledger's shell configuration.
    data = json.loads((STATE / "ledger.json").read_text())
    stages = {s: row["status"] for s, row in data["stages"].items()}
    pending = [k for k, row in data["jobs"].items()
               if not row.get("result") and not row.get("refunded")]
    return dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                stages=stages, unrecorded_jobs=pending)


def prompt(task, status):
    rules = guard.project_rules()
    ok, bad = guard.manifest_ok(rules)
    if not ok:
        raise ValueError(f"unapproved instructions: {bad}")
    sections = [(GA / "codex/stage_prompt.md").read_text(),
                (ROOT / "AGENTS.md").read_text(), (GA / "README.md").read_text()]
    for name, data in rules.items():
        sections.append(f"Project rules from {name}\n{data.decode('utf-8')}")
    sections.append(f"Campaign snapshot\n{json.dumps(status, indent=2)}")
    for name in ("HANDOFF.md", "DECISIONS.md"):
        sections.append(f"Recorded context only, {name}\n{(STATE / name).read_text()}")
    sections.append(f"The sole operator task for this session follows.\n{task}")
    return "\n\n".join(sections)


def command(cli, directory):
    cmd = [cli, "--no-daemon", "-a", "never", "exec", "--ignore-user-config",
           "--strict-config", "--disable", "apps", "--disable", "plugins",
           "--ephemeral", "--json", "--cd", str(ROOT),
           "--output-last-message", str(directory / "result.md")]
    for setting in guard.codex_settings(cli):
        cmd.extend(["-c", setting])
    return cmd + ["-"]


def run(task, status, cli, budget):
    body = prompt(task, status)
    logs = GA / "logs"
    logs.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=time.strftime("codex_%Y%m%d_%H%M%S_"), dir=logs))
    print(f"Codex session log: {directory}", flush=True)
    events = directory / "events.jsonl"
    # Only the CLI needs its own login. The shell sandbox inherits no credentials.
    env = {key: os.environ[key] for key in (
        "HOME", "USER", "LOGNAME", "LANG", "PATH", "CODEX_HOME",
        "CODEX_API_KEY", "OPENAI_API_KEY"
    ) if key in os.environ}
    cmd = command(cli, directory)
    with events.open("x") as out, (directory / "stderr.log").open("x") as err:
        if guard.blockers():
            raise ValueError("Campaign paused during setup")
        result = subprocess.run(cmd, cwd=ROOT, input=body, text=True,
                                stdout=out, stderr=err, env=env)
    usage = token_watch.record(directory.name, events, result.returncode, budget)
    print("Reported Codex usage:", json.dumps(usage))
    if guard.blockers() or snapshot() != status:
        raise ValueError("Campaign state changed during session. Review the session log.")
    if result.returncode:
        print("Codex failed. No retry. Inspect stderr.log and events.jsonl.", file=sys.stderr)
        return result.returncode
    print((directory / "result.md").read_text())
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="offline, read-only preflight")
    mode.add_argument("--task", help="one operator-authorized local source task")
    args = parser.parse_args()
    os.umask(0o077)
    # Validate the invocation path before reading or printing a ledger snapshot.
    try:
        problems = guard.blockers()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 2
    status = snapshot()
    print(json.dumps(status, indent=2))
    cli = shutil.which("codex")
    if not cli:
        problems.append("codex is missing from PATH")
    if status["unrecorded_jobs"]:
        problems.append("reconcile outstanding jobs first")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2

    # Load the campaign configuration only after validating its hash.
    sys.path.insert(0, str(GA / "bin"))
    import ledger
    if Path(ledger.CFG["AGENT_ROOT"]).resolve() != ROOT:
        raise ValueError("expected the configured campaign checkout")
    budget = int(ledger.CFG["TOKEN_BUDGET_TOTAL"])
    if budget and token_watch.totals()[0] >= budget:
        raise ValueError("campaign token budget exhausted")
    if args.dry_run:
        prompt("offline preflight", status)
        command(cli, GA / "logs")
        print("Offline checks passed. Login and live execution were not tested.")
        return 0
    if not args.task.strip():
        parser.error("--task must be nonempty")
    with (STATE / "codex.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another Codex controller owns this campaign") from None
        if snapshot() != status or git("status", "--porcelain", "--", "src"):
            raise ValueError("campaign moved or src contains unfinished work")
        return run(args.task, status, cli, budget)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Codex controller stopped: {exc}")
