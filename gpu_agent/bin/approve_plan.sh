#!/bin/bash
# HUMAN ONLY. Records your approval of STATS_PLAN.md and freezes the
# human-owned files by hash. Inspect guard.py --inventory first. Missing or
# unexpected files abort before any state is written. STOP is independent.
set -euo pipefail
GA=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L)
# Check the invocation path before cd or Path.cwd() can hide a linked gpu_agent.
python3 -IB "$GA/hooks/guard.py" --checkout
cd "$GA"
python3 -IB - "$@" <<'PY'
import json, sys, time, getpass, tempfile
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "hooks"))
from guard import check_checkout, manifest
check_checkout()
man = manifest()  # No side effects until the entire inventory has been checked.
Path("state").mkdir(exist_ok=True)
with tempfile.NamedTemporaryFile(mode="w", dir="state", suffix=".tmp", delete=False) as tmp:
    json.dump({"approved_by": getpass.getuser(), "approved_at": time.strftime("%F %T"),
               "note": " ".join(sys.argv[1:]), "manifest": man}, tmp, indent=1)
Path(tmp.name).replace("state/approvals.json")
print(f"approved; {len(man)} files frozen")
# Approval and permission to resume are separate operator decisions.
Path("state/tamper_notified").unlink(missing_ok=True)
if Path("STOP").exists():
    print("gpu_agent/STOP remains in place")
PY
