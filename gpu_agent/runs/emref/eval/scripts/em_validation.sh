#!/bin/bash
# emref VALIDATION (Gates 2 and 3), written by an AI agent; not yet reviewed by
# a human.     em_validation.sh            (inside a submit_job.sh validation)
#
# The 16 held-out pairs, each a HADDOCK --extend-run from the ORIGINAL run's
# 00_topoaa / 03_flexref / 04_seletop (prep_arm.py arm emref_only), running only
# [emref] with the pair's docking.cfg parameters plus gpu = true, from the
# ORIGINAL 400 flexref models with their ORIGINAL seeds (offset 0 -- STATS_PLAN
# 3: "GPU emref from the original CPU flexref models").
#
# One lane per GPU given to the job; pairs assigned longest-first (CNS emref
# time in pair_index.csv) to the least-loaded lane; within a lane pairs run one
# after another on that GPU only, so each module's utilisation window is its own.
set -euo pipefail
here=$(CDPATH= cd -L -- "$(dirname -- "$0")" && pwd -L)
GA=$(CDPATH= cd -L -- "$here/../../../.." && pwd -L)
out=${H3GPU_RUN_DIR:?}
python3 -IB "$here/em_attempt.py" plan "$out"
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
      --arm emref_only --offset 0 --out "$R/run" --ncores "${H3GPU_NCORES:-8}" > "$R/prep.log" 2>&1
  printf '\ngpu = true\n' >> "$R/arm.cfg"
  echo "start $(date +%s) gpu $gpu" > "$R/times.txt"
  (cd "$R" && CUDA_VISIBLE_DEVICES="$gpu" python -c "from haddock.clis.cli import maincli; maincli()" \
      arm.cfg --extend-run run > haddock.out 2>&1) || rc=$?
  echo "end $(date +%s) rc $rc" >> "$R/times.txt"
  echo "=== $pair gpu $gpu rc $rc $(date)"
  grep -hE "\[gpu\]|\[emref\] took" "$R/run/log" 2>/dev/null | tail -4 || true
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
python3 -IB "$here/em_attempt.py" finish "$out"
echo "=== done $(date)"
