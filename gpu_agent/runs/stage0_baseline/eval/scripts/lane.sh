#!/bin/bash
# One stage0 baseline lane: run the arms listed in a lane file one after the
# other, each with ncores=10 (the job holds --cpus 10).
# Written by an AI agent (stage0_baseline); not yet reviewed by a human.
#   lane.sh LANEFILE        lines: "<pair> <arm> <offset>"
# Each arm runs in $H3GPU_RUN_DIR/<pair>/<arm>/ ; a failed arm is logged and
# the lane goes on with the next one. Status lines go to $H3GPU_RUN_DIR/lane_status.tsv.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=${H3GPU_RUN_DIR:?}
cp "$1" "$base/lane.txt"
while read -r pair arm off; do
  [ -z "$pair" ] && continue
  mkdir -p "$base/$pair"
  t0=$(date +%s)
  H3GPU_RUN_DIR=$base/$pair bash "$here/run_arm.sh" "$pair" "$arm" "$off" \
      > "$base/$pair/$arm.log" 2>&1
  rc=$?
  printf '%s\t%s\t%s\trc=%s\t%ss\n' "$pair" "$arm" "$off" "$rc" "$(( $(date +%s) - t0 ))" \
      >> "$base/lane_status.tsv"
done < "$base/lane.txt"
grep -c 'rc=0' "$base/lane_status.tsv"
! grep -qv 'rc=0' "$base/lane_status.tsv"
