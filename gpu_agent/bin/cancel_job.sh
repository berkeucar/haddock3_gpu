#!/bin/bash
# Cancel the agent's own jobs: Slurm ids (scancel) or "<host>:<pgid>" ids of
# jobs started on BASELINE_HOST by submit_job.sh (SIGTERM to the group).
#   cancel_job.sh <jobid> [<jobid> ...]
set -uo pipefail
GA=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L) || exit 2
python3 -IB "$GA/hooks/guard.py" --checkout || exit 2
source "$GA/config.env" || exit 2
[ $# -gt 0 ] || { echo "usage: cancel_job.sh <jobid> ..." >&2; exit 2; }
rc=0
for id in "$@"; do
  if ! python3 "$GA/bin/ledger.py" owns-job "$id"; then
    echo "refused: $id is not in the agent's ledger" >&2; rc=1; continue; fi
  if [[ $id =~ ^[0-9]+(_[0-9]+)?$ ]]; then
    timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" "scancel $id" || rc=1; continue
  fi
  host=${id%%:*}; g=${id#*:}
  [[ $host = "$BASELINE_HOST" && $g =~ ^[0-9]+$ ]] || { echo "bad id $id" >&2; rc=1; continue; }
  dir=$(dirname "$(grep -lxF -- "$id" "$GA"/runs/*/*/jobid 2>/dev/null | head -1)")
  [ -f "$dir/job.local" ] || { echo "no run dir for $id" >&2; rc=1; continue; }
  # Only signal the group if it is still this job (pids get reused).
  snippet="pgrep -a -g $g 2>/dev/null | grep -qF -- '$dir/' && kill -TERM -- -$g && echo cancelled $id || echo '$id not running'"
  if [ "$(hostname -s)" = "$BASELINE_HOST" ]; then bash -c "$snippet"
  else timeout 60 ssh -o BatchMode=yes "$BASELINE_HOST" "$snippet"; fi || rc=1
done
exit $rc
