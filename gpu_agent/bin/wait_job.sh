#!/bin/bash
# Wait for a job, at most <minutes> (default 9, to stay under the tool timeout).
# Exit 0 = finished (prints its final state), 3 = still queued/running.
#   wait_job.sh <jobid> [minutes]
# <jobid> is a Slurm id or a "<host>:<pgid>" id from submit_job.sh.
GA=$(CDPATH= cd -L -- "$(dirname -- "$0")/.." && pwd -L) || exit 2
python3 -IB "$GA/hooks/guard.py" --checkout || exit 2
source "$GA/config.env" || exit 2
id=${1:?jobid}; mins=${2:-9}; end=$(( $(date +%s) + mins * 60 ))

if [[ $id == *:* ]]; then
  g=${id#*:}
  dir=$(dirname "$(grep -lxF -- "$id" "$GA"/runs/*/*/jobid 2>/dev/null | head -1)")
  [ -f "$dir/job.local" ] || { echo "no run dir for $id" >&2; exit 2; }
  alive() {
    local s="pgrep -a -g $g 2>/dev/null | grep -qF -- '$dir/'"
    if [ "$(hostname -s)" = "$BASELINE_HOST" ]; then bash -c "$s"
    else timeout 60 ssh -o BatchMode=yes "$BASELINE_HOST" "$s"; fi
  }
  while alive; do
    [ "$(date +%s)" -ge "$end" ] && { echo "$id RUNNING $dir"; exit 3; }
    sleep 30
  done
  python3 "$GA/bin/ledger.py" local-state "$id"
  exit 0
fi

while :; do
  st=$(timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" "squeue -h -j $id -o %T" 2>/dev/null)
  if [ -z "$st" ]; then
    timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" "sacct -X -n -P -j $id -o JobID,State,ExitCode,Elapsed,NodeList"
    exit 0
  fi
  [ "$(date +%s)" -ge "$end" ] && { echo "$id $st"; exit 3; }
  sleep 30
done
