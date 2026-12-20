#!/bin/bash
# Wait for a job, at most <minutes> (default 9, to stay under the tool timeout).
# Exit 0 = completed with zero exit, 1 = failed, 2 = unknown, 3 = still active.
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
  exec python3 -IB "$GA/bin/ledger.py" local-state "$id"
fi

[[ $id =~ ^[0-9]+(_[0-9]+)?$ ]] || { echo "invalid job id" >&2; exit 2; }
while :; do
  st=$(timeout 60 ssh -o BatchMode=yes "$SLURM_HOST" "squeue -h -j $id -o %T") \
    || { echo "UNKNOWN: queue query failed" >&2; exit 2; }
  if [ -z "$st" ]; then
    exec python3 -IB "$GA/bin/ledger.py" accounting "$id"
  fi
  case "$st" in
    PENDING|CONFIGURING|RUNNING|COMPLETING|SUSPENDED) ;;
    *) echo "UNKNOWN: unexpected queue state for $id: $st" >&2; exit 2 ;;
  esac
  [ "$(date +%s)" -ge "$end" ] && { echo "$id $st"; exit 3; }
  sleep 30
done
