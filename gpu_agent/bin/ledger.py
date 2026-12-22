#!/usr/bin/env python3
"""Campaign ledger: stage status, job budgets and job ownership.

The ledger (gpu_agent/state/ledger.json) is the agent's source of truth for
what it has spent. Only this script writes it; the guard hook blocks direct
edits. Every submitted try counts against the budget; a job is refunded only
if Slurm shows it never started (cancelled while pending, node/boot failure).
Jobs on BASELINE_HOST ("<host>:<pgid>" ids) start at once and are never refunded.
Only a pending stage can start. Only an active stage can finish, once.
Job results describe execution. Scientific acceptance belongs to the operator.

    ledger.py status                     # human/agent summary
    ledger.py current                    # name of the stage to work on
    ledger.py start <stage>
    ledger.py start-revision flexref_v2  # operator only, pauses emref
    ledger.py resume emref               # operator only, after revision closes
    ledger.py finish <stage> passed|failed|blocked|skipped "<note>"
    ledger.py can-submit <stage> <kind>  # exit 0 if within budget
    ledger.py record-job <stage> <kind> <jobid> <partition> "<desc>"
    ledger.py job-result <jobid> success|fail "<note>"
    ledger.py owns-job <jobid>           # exit 0 if the agent submitted it
    ledger.py reconcile                  # refund jobs that never started
    ledger.py accounting <jobid>         # read-only Slurm completion check
    ledger.py local-state <host:pgid>    # final state of a BASELINE_HOST job
"""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

GA = Path(os.path.abspath(__file__)).parent.parent
LEDGER = GA / "state" / "ledger.json"
KINDS = ("try", "validation", "baseline")
TERMINAL = ("passed", "failed", "blocked", "skipped")
TERMINAL_JOBS = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                 "NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "DEADLINE", "REVOKED"}
REFUNDABLE = {"CANCELLED", "NODE_FAIL", "BOOT_FAIL"}


def load_config():
    cfg = dict(os.environ)
    for line in (GA / "config.env").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            cfg[k] = os.path.expandvars(v.strip().strip('"'))
            os.environ[k] = cfg[k]
    return cfg


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(GA / "hooks"))
    from guard import blockers, check_checkout

    try:
        check_checkout()
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        print(e, file=sys.stderr)
        sys.exit(2)

sys.path.insert(0, str(GA / "analysis"))
from flexref_revision import REVISION, check_predecessor, parity_pass, source_tree
from parity_attempt import verify_completion

CFG = load_config()
STAGES = CFG["STAGES"].split()
LIMITS = {"try": int(CFG["MAX_TRIES"]), "validation": int(CFG["MAX_VALIDATIONS"]),
          "baseline": 10**6}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def read_ledger():
    """Read an atomic snapshot. Never recreate missing history or reset budgets."""
    if not LEDGER.is_file():
        die("missing campaign ledger, operator review required")
    try:
        data = json.loads(LEDGER.read_text())
    except json.JSONDecodeError:
        die("invalid campaign ledger, operator review required")
    if not isinstance(data, dict) or not all(isinstance(data.get(key), dict)
                                             for key in ("stages", "jobs")):
        die("invalid campaign ledger, operator review required")
    revision = data["stages"].get(REVISION)
    if REVISION in STAGES:
        die("flexref_v2 is a separate revision, not a campaign stage")
    if REVISION in data["stages"]:
        require_predecessor(data)
        if (not isinstance(revision, dict) or revision.get("parent") != "flexref"
                or revision.get("status") not in ("active", *TERMINAL)):
            die("invalid flexref revision history, operator review required")
        if revision["status"] == "active":
            active = [s for s, st in data["stages"].items() if st.get("status") == "active"]
            if active != [REVISION] or data["stages"].get("emref", {}).get("status") != "paused":
                die("expected only the flexref revision to be active")
    elif any(j["stage"] == REVISION for j in data["jobs"].values()):
        die("missing flexref revision history, operator review required")
    for stage in STAGES:
        row = data["stages"].get(stage)
        if stage == "emref" and revision and isinstance(row, dict) and row.get("status") == "paused":
            continue
        if not isinstance(row, dict) or row.get("status") not in ("pending", "active", *TERMINAL):
            die(f"missing or invalid status for {stage}, operator review required")
    return data


@contextmanager
def edit_ledger():
    """Check transitions and commit changes under the same exclusive lock."""
    with LEDGER.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read_ledger()
        before = json.dumps(data, indent=1, sort_keys=True)
        yield data
        after = json.dumps(data, indent=1, sort_keys=True)
        if after != before:
            tmp = LEDGER.with_suffix(".tmp")
            tmp.write_text(after)
            tmp.replace(LEDGER)


def used(d, stage, kind):
    stages = {stage}
    if stage == REVISION and kind == "validation":
        stages.add("flexref")
    return sum(1 for j in d["jobs"].values()
               if j["stage"] in stages and j["kind"] == kind and not j.get("refunded"))


def limit(stage, kind):
    if stage == REVISION and kind == "try":
        return int(CFG["FLEXREF_V2_TRIES"])
    return LIMITS[kind]


def die(msg, code=1):
    print(msg, file=sys.stderr)
    sys.exit(code)


def cmd_status(_):
    d = read_ledger()
    stages = STAGES + ([REVISION] if REVISION in d["stages"] else [])
    for s in stages:
        st = d["stages"][s]
        print(f"{s:16s} {st['status']:8s} tries {used(d, s, 'try')}/{limit(s, 'try')}"
              f"  validations {used(d, s, 'validation')}/{LIMITS['validation']}"
              f"{' shared with flexref' if s == REVISION else ''}"
              f"  {st.get('note', '')}")
    running = [f"{k}({v['stage']}/{v['kind']})" for k, v in d["jobs"].items()
               if v.get("result") is None and not v.get("refunded")]
    print("jobs without recorded result:", " ".join(running) or "none")


def current(d):
    if d["stages"].get(REVISION, {}).get("status") == "active":
        return REVISION
    for s in STAGES:
        if d["stages"][s]["status"] not in TERMINAL:
            return s
    return None


def cmd_current(_):
    print(current(read_ledger()) or "DONE")


def require_stage(d, s, expected):
    if s not in STAGES and (s != REVISION or s not in d["stages"]):
        die(f"unknown stage {s}")
    stage = d["stages"][s]
    if stage["status"] != expected:
        die(f"{s} is {stage['status']}, expected {expected}")
    return stage


def cmd_start(a):
    s = a[0]
    with edit_ledger() as d:
        stage = require_stage(d, s, "pending")
        if s != current(d) or any(row["status"] == "active" for row in d["stages"].values()):
            die("stages must start in campaign order, one at a time")
        stage.update(status="active", started=now())


def require_predecessor(d):
    try:
        check_predecessor(d)
    except (ValueError, KeyError, TypeError) as exc:
        die(f"invalid flexref history: {exc}")


def cmd_start_revision(a):
    if a != [REVISION]:
        die("only the approved flexref_v2 revision can be started separately")
    with edit_ledger() as d:
        require_stage(d, "flexref", "blocked")
        require_predecessor(d)
        emref = require_stage(d, "emref", "active")
        if (REVISION in d["stages"] or current(d) != "emref"
                or any(s != "emref" and st["status"] == "active" for s, st in d["stages"].items())):
            die("cannot restart a revision or interrupt another stage")
        if any(not j.get("refunded") and (not j.get("result") or j.get("acct_state") not in TERMINAL_JOBS)
               for j in d["jobs"].values()):
            die("resolve all outstanding jobs before starting a revision")
        emref["status"] = "paused"
        d["stages"][REVISION] = dict(status="active", parent="flexref", started=now())


def cmd_resume(a):
    with edit_ledger() as d:
        if (a != ["emref"] or d["stages"].get(REVISION, {}).get("status") not in TERMINAL
                or any(st["status"] == "active" for st in d["stages"].values())):
            die("only paused emref can resume after the revision closes")
        require_stage(d, "emref", "paused")["status"] = "active"


VALIDATORS = {"emref": "emref/eval/scripts/em_attempt.py",
              REVISION: "flexref/eval/scripts/fr_attempt.py"}


def validation_inputs(jid, job, *target):
    helper = GA / "runs" / VALIDATORS[job["stage"]]
    if not job.get("run_dir"):
        die("missing validation directory")
    result = subprocess.run([sys.executable, "-IB", helper, "verify", job["run_dir"], *target],
                            stdout=subprocess.PIPE, text=True)
    if result.returncode:
        die(f"unverified {job['stage']} validation outputs")
    evidence = json.loads(result.stdout)
    if evidence["job"] != jid or evidence["number"] != job["n"]:
        die("validation job or attempt mismatch")
    return evidence


def require_validation_pass(d, stage):
    # Computational success cannot substitute for the evaluator's reports.
    attempts = [(j["n"], jid, j) for jid, j in d["jobs"].items()
                if j["stage"] == stage and j["kind"] == "validation" and not j.get("refunded")]
    if not attempts:
        die(f"no {stage} validation attempt")
    _, jid, job = max(attempts)
    if job.get("result") != "success":
        die(f"latest {stage} validation did not succeed")
    validation_inputs(jid, job, "passed")


def cmd_finish(a):
    s, status, note = a[0], a[1], " ".join(a[2:])
    if status not in TERMINAL:
        die(f"status must be one of {TERMINAL}")
    with edit_ledger() as d:
        stage = require_stage(d, s, "active")
        if any(j["stage"] == s and not j.get("refunded") and
               (not j.get("result") or j.get("acct_state") not in TERMINAL_JOBS)
               for j in d["jobs"].values()):
            die(f"{s} has jobs without confirmed terminal results")
        if s in VALIDATORS and status == "passed":
            require_validation_pass(d, s)
        stage.update(status=status, finished=now(), note=note[:300])


def next_job_number(d, s, kind):
    require_stage(d, s, "active")
    if kind not in KINDS:
        die(f"kind must be one of {KINDS}")
    if kind == "baseline" and s != "stage0_baseline":
        die("baseline jobs belong to stage0_baseline")
    n = used(d, s, kind)
    if n >= limit(s, kind):
        die(f"{s}: {kind} budget exhausted ({n}/{limit(s, kind)})")
    if s in VALIDATORS:
        for job in d["jobs"].values():
            if job["stage"] != s or job.get("refunded"):
                continue
            if not job.get("result") or job.get("acct_state") not in TERMINAL_JOBS:
                die("resolve the outstanding revision job first")
            # The historical failed emref run predates candidate binding.
            if (job["kind"] == "validation" and (s == REVISION or job.get("source_tree"))
                    and (kind == "try" or job["result"] == "success")):
                die("development closes at validation, only failed execution can be retried")
    return n + 1


def cmd_can_submit(a):
    s, kind = a
    d = read_ledger()
    n = next_job_number(d, s, kind)
    if s in VALIDATORS:
        try:
            tree = parity_pass(d, s)["source_tree"] if kind == "validation" else source_tree()
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            die(f"revision preflight failed: {exc}")
        print(f"{kind} {n}/{limit(s, kind)} {tree}")
        return
    print(f"{kind} {n}/{limit(s, kind) if kind != 'baseline' else 'inf'}")


def cmd_record_job(a):
    s, kind, jobid, part, desc = a[0], a[1], a[2], a[3], " ".join(a[4:])
    with edit_ledger() as d:
        if jobid in d["jobs"]:
            die(f"job {jobid} is already recorded")
        n = next_job_number(d, s, kind)
        d["jobs"][jobid] = dict(stage=s, kind=kind, partition=part, desc=desc[:200],
                                submitted=now(), n=n, result=None)
        if os.environ.get("H3GPU_RUN_DIR"):
            d["jobs"][jobid]["run_dir"] = os.environ["H3GPU_RUN_DIR"]
        if s in VALIDATORS:
            d["jobs"][jobid]["source_tree"] = os.environ.get("H3GPU_SOURCE_TREE")
            if kind == "try" and os.environ.get("H3GPU_PARITY_WORKER") == "1":
                d["jobs"][jobid]["parity_worker"] = True


def cmd_job_result(a):
    jobid, res, note = a[0], a[1], " ".join(a[2:])
    if res not in ("success", "fail"):
        die("job result must be success or fail")
    with edit_ledger() as d:
        if jobid not in d["jobs"]:
            die(f"job {jobid} is not in the ledger")
        job = d["jobs"][jobid]
        if job.get("result") is not None or job.get("refunded"):
            die(f"job {jobid} is already finalized")
        require_stage(d, job["stage"], "active")
        if (job.get("acct_state") not in TERMINAL_JOBS
                or not re.fullmatch(r"[0-9]+:[0-9]+", job.get("acct_exit", ""))):
            die("job result requires terminal accounting, reconcile first")
        if res == "success" and (job.get("acct_state") != "COMPLETED"
                                 or job.get("acct_exit") != "0:0"):
            die("success requires confirmed zero-exit accounting, reconcile first")
        if res == "success" and job["stage"] in VALIDATORS and job["kind"] == "validation":
            job["validation_inputs"] = validation_inputs(jobid, job)
        if res == "success" and job.get("parity_worker"):
            try:
                job["development_input"], _ = verify_completion(jobid, job)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                die(f"unverified parity calculation: {exc}")
        job.update(result=res, note=note[:300], recorded=now())


def cmd_owns_job(a):
    d = read_ledger()
    ids = {re.sub(r"_\d+$", "", j) for j in a}
    sys.exit(0 if ids and all(j in d["jobs"] for j in ids) else 1)


def local_state(jobid):
    """Slurm-like (state, rc, elapsed) of a finished BASELINE_HOST job, from the
    meta.txt its wrapper writes; None if it has not finished."""
    hits = [f.parent for f in GA.glob("runs/*/*/jobid")
            if f.read_text().strip() == jobid]
    if not hits or not (hits[0] / "meta.txt").exists():
        return None
    meta = dict(re.findall(r"(\w+) (-?\d+)", (hits[0] / "meta.txt").read_text()))
    if "wrapper_rc" not in meta:
        return None
    wrc = int(meta["wrapper_rc"])
    if wrc in (124, 137):
        state = "TIMEOUT"
    elif "rc" in meta:
        state = "COMPLETED" if wrc == 0 and meta["rc"] == "0" else "FAILED"
    else:
        state = "CANCELLED" if wrc == 143 else "FAILED"
    t0 = int(meta.get("start", 0))
    t1 = int(meta.get("end", 0)) or (hits[0] / "meta.txt").stat().st_mtime
    el = time.strftime("%H:%M:%S", time.gmtime(t1 - t0)) if t0 else ""
    return state, meta.get("rc", str(wrc)), el, str(hits[0])


def cmd_local_state(a):
    st = local_state(a[0])
    if st is None:
        die(f"{a[0]} has not finished (or is unknown)", 3)
    print("|".join([a[0], *st]))
    if st[0] != "COMPLETED":
        sys.exit(1)


def accounting(ids):
    """Require one terminal allocation record per requested job, never a step."""
    if not all(re.fullmatch(r"[0-9]+(?:_[0-9]+)?", jid) for jid in ids):
        die("invalid job id", 2)
    query = f"sacct -X -n -P -j {','.join(ids)} -o JobID,State,ExitCode,Start,Elapsed,NodeList"
    try:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", CFG["SLURM_HOST"], query],
                             capture_output=True, text=True, timeout=120, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        die(f"UNKNOWN: accounting query failed: {exc}", 2)
    records = {}
    for line in out.splitlines():
        fields = line.split("|")
        jid = fields[0]
        if jid not in ids:
            continue
        if jid in records or len(fields) != 6:
            die(f"UNKNOWN: duplicate or malformed accounting for {jid}", 2)
        _, state, rc, start, elapsed, node = fields
        if state.startswith("CANCELLED by "):
            state = "CANCELLED"
        if state in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING"):
            die(f"{jid} {state}", 3)
        if (state not in TERMINAL_JOBS or not re.fullmatch(r"[0-9]+:[0-9]+", rc)
                or not re.fullmatch(r"(?:[0-9]+-)?[0-9]+:[0-5][0-9]:[0-5][0-9]", elapsed)
                or not start or (state == "COMPLETED" and start in ("Unknown", "None"))):
            die(f"UNKNOWN: invalid accounting state or exit code for {jid}", 2)
        if state in REFUNDABLE and start in ("Unknown", "None") and elapsed != "00:00:00":
            die(f"UNKNOWN: conflicting start and elapsed time for {jid}", 2)
        records[jid] = (state, rc, start, elapsed, node)
    if set(ids) != set(records):
        die(f"UNKNOWN: missing accounting for {sorted(set(ids) - records.keys())}", 2)
    return records


def cmd_accounting(a):
    jid, = a
    state, rc, _, elapsed, node = accounting([jid])[jid]
    print("|".join((jid, state, rc, elapsed, node)))
    if state != "COMPLETED" or rc != "0:0":
        sys.exit(1)


def cmd_reconcile(_):
    with edit_ledger() as d:
        open_ids = []
        for k, v in d["jobs"].items():
            if (v.get("acct_state") or v.get("refunded")
                    or d["stages"][v["stage"]]["status"] != "active"):
                continue
            if ":" in k:
                st = local_state(k)
                if not st:
                    die(f"UNKNOWN: missing local result for {k}", 2)
                v.update(acct_state=st[0], acct_exit=st[1] + ":0", elapsed=st[2])
            else:
                open_ids.append(k)
        if not open_ids:
            return
        for jid, (state, rc, start, elapsed, _) in accounting(open_ids).items():
            j = d["jobs"][jid]
            j.update(acct_state=state, acct_exit=rc, elapsed=elapsed)
            if (j.get("result") is None and state in REFUNDABLE
                    and start in ("Unknown", "None") and elapsed == "00:00:00"):
                j["refunded"] = True
                print(f"refunded {jid} ({state}, never ran)")


CMDS = {"status": cmd_status, "current": cmd_current, "start": cmd_start,
        "start-revision": cmd_start_revision, "resume": cmd_resume,
        "finish": cmd_finish, "can-submit": cmd_can_submit,
        "record-job": cmd_record_job, "job-result": cmd_job_result,
        "owns-job": cmd_owns_job, "reconcile": cmd_reconcile,
        "local-state": cmd_local_state, "accounting": cmd_accounting}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        die(__doc__)
    # Preserve the ability to account for already submitted work during a pause.
    if sys.argv[1] in ("start", "finish", "can-submit", "start-revision", "resume"):
        problems = blockers()
        if problems:
            die("\n".join(problems), 2)
    # Do not switch stages between the wrapper's budget check and recording
    # the allocation. record-job itself runs under the wrapper's submit lock.
    if sys.argv[1] in ("start", "finish", "start-revision", "resume"):
        with (GA / "state/submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            CMDS[sys.argv[1]](sys.argv[2:])
    else:
        CMDS[sys.argv[1]](sys.argv[2:])
