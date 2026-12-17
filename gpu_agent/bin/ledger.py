#!/usr/bin/env python3
"""Campaign ledger: stage status, job budgets and job ownership.

The ledger (gpu_agent/state/ledger.json) is the agent's source of truth for
what it has spent. Only this script writes it; the guard hook blocks direct
edits. Every submitted try counts against the budget; a job is refunded only
if Slurm shows it never started (cancelled while pending, node/boot failure).
Jobs on BASELINE_HOST ("<host>:<pgid>" ids) start at once and are never refunded.

    ledger.py status                     # human/agent summary
    ledger.py current                    # name of the stage to work on
    ledger.py start <stage>
    ledger.py finish <stage> passed|failed|blocked|skipped "<note>"
    ledger.py can-submit <stage> <kind>  # exit 0 if within budget
    ledger.py record-job <stage> <kind> <jobid> <partition> "<desc>"
    ledger.py job-result <jobid> success|fail "<note>"
    ledger.py owns-job <jobid>           # exit 0 if the agent submitted it
    ledger.py reconcile                  # refund jobs that never started
    ledger.py local-state <host:pgid>    # final state of a BASELINE_HOST job
"""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

GA = Path(os.path.abspath(__file__)).parent.parent
LEDGER = GA / "state" / "ledger.json"
KINDS = ("try", "validation", "baseline")
TERMINAL = ("passed", "failed", "blocked", "skipped")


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
    from guard import check_checkout

    try:
        check_checkout()
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        print(e, file=sys.stderr)
        sys.exit(2)

CFG = load_config()
STAGES = CFG["STAGES"].split()
LIMITS = {"try": int(CFG["MAX_TRIES"]), "validation": int(CFG["MAX_VALIDATIONS"]),
          "baseline": 10**6}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Ledger:
    def __enter__(self):
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(LEDGER.with_suffix(".lock"), "w")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        if LEDGER.exists():
            self.d = json.loads(LEDGER.read_text())
        else:
            self.d = {"created": now(), "jobs": {},
                      "stages": {s: {"status": "pending"} for s in STAGES}}
        for s in STAGES:
            self.d["stages"].setdefault(s, {"status": "pending"})
        return self.d

    def __exit__(self, *exc):
        if exc[0] is None:
            tmp = LEDGER.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d, indent=1, sort_keys=True))
            tmp.replace(LEDGER)
        fcntl.flock(self.fh, fcntl.LOCK_UN)


def used(d, stage, kind):
    return sum(1 for j in d["jobs"].values()
               if j["stage"] == stage and j["kind"] == kind and not j.get("refunded"))


def die(msg, code=1):
    print(msg, file=sys.stderr)
    sys.exit(code)


def cmd_status(_):
    with Ledger() as d:
        for s in STAGES:
            st = d["stages"][s]
            print(f"{s:16s} {st['status']:8s} tries {used(d, s, 'try')}/{LIMITS['try']}"
                  f"  validations {used(d, s, 'validation')}/{LIMITS['validation']}"
                  f"  {st.get('note', '')}")
        running = [f"{k}({v['stage']}/{v['kind']})" for k, v in d["jobs"].items()
                   if v.get("result") is None and not v.get("refunded")]
        print("jobs without recorded result:", " ".join(running) or "none")


def current(d):
    for s in STAGES:
        if d["stages"][s]["status"] not in TERMINAL:
            return s
    return None


def cmd_current(_):
    with Ledger() as d:
        print(current(d) or "DONE")


def cmd_start(a):
    s = a[0]
    with Ledger() as d:
        if s not in STAGES:
            die(f"unknown stage {s}")
        if d["stages"][s]["status"] in TERMINAL:
            die(f"{s} is already {d['stages'][s]['status']}")
        d["stages"][s].update(status="active", started=d["stages"][s].get("started", now()))


def cmd_finish(a):
    s, status, note = a[0], a[1], " ".join(a[2:])
    if status not in TERMINAL:
        die(f"status must be one of {TERMINAL}")
    with Ledger() as d:
        d["stages"][s].update(status=status, finished=now(), note=note[:300])


def cmd_can_submit(a):
    s, kind = a
    with Ledger() as d:
        if kind not in KINDS:
            die(f"kind must be one of {KINDS}")
        if d["stages"][s]["status"] in TERMINAL:
            die(f"{s} is {d['stages'][s]['status']}; no more jobs for it")
        if kind == "baseline" and s != "stage0_baseline":
            die("baseline jobs belong to stage0_baseline")
        n = used(d, s, kind)
        if n >= LIMITS[kind]:
            die(f"{s}: {kind} budget exhausted ({n}/{LIMITS[kind]}). "
                "Email the user (notify.sh failure) and finish the stage as failed.")
        print(f"{kind} {n + 1}/{LIMITS[kind] if kind != 'baseline' else 'inf'}")


def cmd_record_job(a):
    s, kind, jobid, part, desc = a[0], a[1], a[2], a[3], " ".join(a[4:])
    with Ledger() as d:
        d["jobs"][jobid] = dict(stage=s, kind=kind, partition=part, desc=desc[:200],
                                submitted=now(), n=used(d, s, kind) + 1, result=None)


def cmd_job_result(a):
    jobid, res, note = a[0], a[1], " ".join(a[2:])
    with Ledger() as d:
        if jobid not in d["jobs"]:
            die(f"job {jobid} is not in the ledger")
        d["jobs"][jobid].update(result=res, note=note[:300], recorded=now())


def cmd_owns_job(a):
    with Ledger() as d:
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
        state = "COMPLETED" if meta["rc"] == "0" else "FAILED"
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


def cmd_reconcile(_):
    with Ledger() as d:
        for k, v in d["jobs"].items():
            if ":" in k and not v.get("acct_state"):
                st = local_state(k)
                if st:
                    v.update(acct_state=st[0], elapsed=st[2])
        open_ids = [k for k, v in d["jobs"].items()
                    if not v.get("acct_state") and ":" not in k]
        if not open_ids:
            return
        out = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", CFG["SLURM_HOST"],
             f"sacct -X -n -P -j {','.join(open_ids)} -o JobID,State,Start,Elapsed"],
            capture_output=True, text=True, timeout=120).stdout
        for line in out.splitlines():
            jid, state, start, elapsed = (line.split("|") + ["", "", ""])[:4]
            state = state.split()[0] if state else ""
            if jid not in d["jobs"] or state in ("PENDING", "RUNNING", ""):
                continue
            j = d["jobs"][jid]
            j.update(acct_state=state, elapsed=elapsed)
            if start in ("Unknown", "None", "") or state in ("NODE_FAIL", "BOOT_FAIL"):
                j["refunded"] = True
                print(f"refunded {jid} ({state}, never ran)")


CMDS = {"status": cmd_status, "current": cmd_current, "start": cmd_start,
        "finish": cmd_finish, "can-submit": cmd_can_submit,
        "record-job": cmd_record_job, "job-result": cmd_job_result,
        "owns-job": cmd_owns_job, "reconcile": cmd_reconcile,
        "local-state": cmd_local_state}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        die(__doc__)
    CMDS[sys.argv[1]](sys.argv[2:])
