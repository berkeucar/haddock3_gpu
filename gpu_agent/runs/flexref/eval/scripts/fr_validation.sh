#!/bin/bash
# Revised flexref validation. Each pair keeps the 400 original starts and
# seeds. Only the flexref section runs. Keep each worker's exit status.
# AI-written, pending human review.
set -euo pipefail
here=$(CDPATH= cd -L -- "$(dirname -- "$0")" && pwd -L)
GA=$(CDPATH= cd -L -- "$here/../../../.." && pwd -L)
out=${H3GPU_RUN_DIR:?}
python3 -IB "$here/fr_attempt.py" plan "$out"
mkdir "$out/src_snapshot"
git -C "$GA/.." archive "${H3GPU_SOURCE_TREE:?}" haddock | tar -C "$out/src_snapshot" -xf -
(cd "$GA/.." && git rev-parse HEAD && git --no-optional-locks status --short src) > "$out/src_snapshot/GIT_STATE.txt"
export PYTHONPATH="$out/src_snapshot" H3GPU_GA="$GA"
export PATH="$GA/env/bin:$PATH" OMP_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
cat "$out/lanes.txt"

run_pair() {
  local pair=$1 gpu=$2 R=$out/$1 rc=0
  mkdir "$R"
  python -W ignore "$GA/runs/stage0_baseline/eval/scripts/prep_arm.py" --pair "$pair" \
      --arm flexref_short --nmodels 400 --offset 0 --out "$R/run" --ncores 4 > "$R/prep.log" 2>&1
  # Remove only the diagnostic flag added by prep_arm's flexref_short.
  python3 -IB - "$R/arm.cfg" <<'PYCFG'
from pathlib import Path
import sys
cfg = Path(sys.argv[1])
body = cfg.read_text()
if not body.endswith("debug = true\n") or "[flexref]" not in body.splitlines():
    sys.exit("unexpected flexref configuration")
cfg.write_text(body.removesuffix("debug = true\n") + "gpu = true\n")
PYCFG
  echo "start $(date +%s) gpu $gpu" > "$R/times.txt"
  (cd "$R" && CUDA_VISIBLE_DEVICES="$gpu" python -c "from haddock.clis.cli import maincli; maincli()" \
      arm.cfg --extend-run run > haddock.out 2>&1) || rc=$?
  echo "end $(date +%s) rc $rc" >> "$R/times.txt"
  echo "=== $pair gpu $gpu rc $rc $(date)"
  grep -hE "\[gpu\]|\[flexref\] took" "$R/run/log" 2>/dev/null | tail -4 || true
  return "$rc"
}

pids=()
while read -r k pairs; do
  ( for p in $pairs; do run_pair "$p" "${GPUS[$k]}"; done ) > "$out/lane_$k.log" 2>&1 &
  pids+=("$!")
done < "$out/lanes.txt"
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
cat "$out"/lane_*.log
(( failed == 0 )) || { echo "validation worker failed" >&2; exit 1; }
python3 -IB "$here/fr_attempt.py" finish "$out"
echo "=== done $(date)"
