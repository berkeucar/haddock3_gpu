#!/usr/bin/env python3
"""PostToolUse hook: watch token use and alert at 90%.

Two measures, both from the session transcript's API usage records:
  context  = tokens in the latest request (input + cache write + cache read
             + output) / CONTEXT_WINDOW. At >= CONTEXT_ALERT_FRACTION the user
             gets one email per session and the agent is told to hand off.
  campaign = new tokens processed over all agent sessions (input + cache write
             + output, cache reads excluded) / TOKEN_BUDGET_TOTAL, if set.
             One email at 90%; at 100% gpu_agent/STOP is written.
Exit code 2 sends the stderr message to the agent.
"""
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

GA = Path(__file__).resolve().parent.parent
STATE = GA / "state"
sys.path.insert(0, str(GA / "bin"))


def cfg():
    out = {}
    for line in (GA / "config.env").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip().strip('"')
    return out


def notify(level, subject, body):
    subprocess.run([str(GA / "bin/notify.sh"), level, subject], input=body,
                   text=True, timeout=120)


def scan(path, offset):
    """Usage records after byte offset: (last_context, new_tokens, new_offset)."""
    last, new = None, 0
    with open(path, "rb") as fh:
        fh.seek(offset)
        for raw in fh:
            if b'"usage"' not in raw:
                continue
            try:
                d = json.loads(raw)
            except ValueError:
                continue
            u = (d.get("message") or {}).get("usage")
            if d.get("type") != "assistant" or not u:
                continue
            i, cw = u.get("input_tokens", 0), u.get("cache_creation_input_tokens", 0)
            cr, o = u.get("cache_read_input_tokens", 0), u.get("output_tokens", 0)
            last = i + cw + cr + o
            new += i + cw + o
        return last, new, fh.tell()


def main():
    ev = json.load(sys.stdin)
    tp, sid = ev.get("transcript_path"), ev.get("session_id", "unknown")
    if not tp or not os.path.exists(tp):
        return 0
    c = cfg()
    window = int(c.get("CONTEXT_WINDOW", 1_000_000))
    frac = float(c.get("CONTEXT_ALERT_FRACTION", 0.9))
    budget = int(c.get("TOKEN_BUDGET_TOTAL", 0))

    STATE.mkdir(exist_ok=True)
    lock = open(STATE / "token_usage.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # parallel tool calls run hooks concurrently
    uf = STATE / "token_usage.json"
    usage = json.loads(uf.read_text()) if uf.exists() else {"sessions": {}, "alerts": []}
    s = usage["sessions"].setdefault(sid, {"offset": 0, "new_tokens": 0, "context": 0})
    last, new, s["offset"] = scan(tp, s["offset"])
    s["new_tokens"] += new
    if last is not None:
        s["context"] = last
    total = sum(v["new_tokens"] for v in usage["sessions"].values())
    usage["campaign_new_tokens"] = total
    msgs = []

    ctx = s["context"] / window
    if ctx >= frac and f"ctx90:{sid}" not in usage["alerts"]:
        usage["alerts"].append(f"ctx90:{sid}")
        notify("tokens", f"agent context at {ctx:.0%}",
               f"Session {sid} has used {s['context']:,} of {window:,} context tokens "
               f"({ctx:.0%}). The agent has been told to write its handoff, commit and "
               "end the session; the driver then starts a fresh session.")
        msgs.append(f"TOKEN ALERT: context is at {ctx:.0%} of {window:,}. The user has "
                    "been emailed. Finish the current step, update gpu_agent/state/"
                    "HANDOFF.md and PROGRESS.md, commit with bin/commit.sh, then end "
                    "this session.")
    elif ctx >= 0.95 and f"ctx95:{sid}" not in usage["alerts"]:
        usage["alerts"].append(f"ctx95:{sid}")
        msgs.append("TOKEN ALERT: context at 95%. Write HANDOFF.md, commit, end now.")

    if budget > 0:
        if total >= 0.9 * budget and "budget90" not in usage["alerts"]:
            usage["alerts"].append("budget90")
            notify("tokens", "campaign token budget at 90%",
                   f"{total:,} of {budget:,} budgeted tokens used.")
            msgs.append(f"TOKEN ALERT: campaign budget at {total / budget:.0%}.")
        if total >= budget and "budget100" not in usage["alerts"]:
            usage["alerts"].append("budget100")
            (GA / "STOP").write_text("token budget exhausted\n")
            msgs.append("TOKEN BUDGET EXHAUSTED: write HANDOFF.md, commit, end the "
                        "session. The driver will not start another.")

    tmp = uf.with_suffix(".tmp")
    tmp.write_text(json.dumps(usage, indent=1))
    tmp.replace(uf)
    if msgs:
        print("\n".join(msgs), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
