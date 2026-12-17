"""Account for Codex exec --json turns independently of the Claude transcript.

The driver holds the campaign lock. Completed turns expose usage, not live
context-window occupancy. Never infer a context percentage or plan reset.
"""
import json
from pathlib import Path

STATE = Path(__file__).resolve().parents[1] / "state"
USAGE = STATE / "codex_usage.json"


def totals():
    legacy = STATE / "token_usage.json"
    previous = json.loads(legacy.read_text())["campaign_new_tokens"] if legacy.exists() else 0
    sessions = json.loads(USAGE.read_text()) if USAGE.exists() else {}
    return previous + sum(s["new_tokens"] for s in sessions.values()), sessions


def summarize(events):
    turns = new = cached = 0
    for line in events:
        event = json.loads(line)
        if event["type"] != "turn.completed":
            continue
        usage = event["usage"]
        inputs = usage["input_tokens"]
        hits = usage.get("cached_input_tokens", 0)
        outputs = usage["output_tokens"]
        if not all(type(v) is int and v >= 0 for v in (inputs, hits, outputs)) or hits > inputs:
            raise ValueError("Invalid Codex usage")
        turns += 1
        new += inputs - hits + outputs
        cached += hits
    return dict(turns=turns, new_tokens=new, cached_input_tokens=cached)


def record(session, log, rc, budget):
    total, sessions = totals()
    with log.open() as events:
        usage = summarize(events)
    sessions[session] = dict(usage, exit_code=rc)
    tmp = USAGE.with_suffix(".tmp")
    tmp.write_text(json.dumps(sessions, indent=2) + "\n")
    tmp.replace(USAGE)
    total += usage["new_tokens"]
    if budget and total >= budget:
        try:
            with (STATE.parent / "STOP").open("x") as stop:
                stop.write("campaign token budget exhausted\n")
        except FileExistsError:
            pass
    if not rc and not usage["turns"]:
        raise ValueError("Codex returned no completed turn. Inspect the session log.")
    return usage
