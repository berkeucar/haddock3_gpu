#!/bin/bash
# HUMAN ONLY. Records your approval of STATS_PLAN.md and freezes the
# human-owned files by hash. bin/run_agent.sh refuses to start (and stops a
# running campaign) if any of them changes afterwards. Re-run after you edit
# any of them on purpose.
set -euo pipefail
GA=$(cd "$(dirname "$0")/.." && pwd)
cd "$GA"
python3 - "$@" <<'PY'
import hashlib, json, sys, time, getpass
from pathlib import Path
frozen = sorted(str(p) for g in ["STATS_PLAN.md", "AGENT_BRIEF.md", "PRIORITY.md",
         "config.env", "analysis/evaluate.py", "analysis/collect_metrics.py",
         "panels/*", "bin/*", "hooks/*", "claude/*"] for p in Path(".").glob(g)
         if p.is_file() and "__pycache__" not in p.parts)
man = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in frozen}
Path("state").mkdir(exist_ok=True)
Path("state/approvals.json").write_text(json.dumps(
    {"approved_by": getpass.getuser(), "approved_at": time.strftime("%F %T"),
     "note": " ".join(sys.argv[1:]), "manifest": man}, indent=1))
print(f"approved; {len(man)} files frozen")
# Re-arm the tamper alarm, and lift a halt that the alarm itself wrote (a STOP
# you created by hand stays until you remove it).
Path("state/tamper_notified").unlink(missing_ok=True)
stop = Path("STOP")
if stop.exists() and stop.read_text().startswith("frozen file changed"):
    stop.unlink()
    print("removed the STOP written by the tamper alarm")
elif stop.exists():
    print("note: gpu_agent/STOP exists (not from the tamper alarm); remove it to run")
PY
