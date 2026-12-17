#!/bin/bash
# emref GPU end-to-end PERF probe on ONE pair (a DEV pair, passed as $1).
# Written by an AI agent (emref stage); not yet reviewed by a human.
#   em_perf_try.sh <pair>          (inside a submit_job.sh try, 1 GPU)
# --extend-run from the ORIGINAL run's 00_topoaa / 03_flexref / 04_seletop
# (prep_arm.py arm emref_only, offset 0 = ORIGINAL seeds, STATS_PLAN 3), running
# only [emref] with gpu = true (all 400 seletop models). Reports the emref module
# window time, GPU util and peak mem via the frozen collect_metrics.py perf, and
# the speedup vs the pair's original 10-core CPU emref time.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
pair=${1:?pair}
out=${H3GPU_RUN_DIR:?}
export PYTHONPATH=$GA/../src
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
R=$out/$pair
mkdir -p "$R"
python -W ignore $GA/runs/stage0_baseline/eval/scripts/prep_arm.py --pair "$pair" \
    --arm emref_only --offset 0 --out "$R/run" --ncores 8 > "$R/prep.log" 2>&1 \
    || { echo "PREP FAILED"; cat "$R/prep.log"; exit 1; }
python - "$R/arm.cfg" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()               # read BEFORE reopening for write
open(p, "w").write(s.rstrip("\n") + "\ngpu = true\n")
PY
echo "=== run start $(date +%s) ==="
(cd "$R" && python -c "from haddock.clis.cli import maincli; maincli()" \
    arm.cfg --extend-run run > haddock.out 2>&1)
rc=$?
echo "=== haddock rc $rc $(date +%s) ==="
tail -20 "$R/haddock.out"
echo "--- [gpu]/[emref] log lines ---"
grep -hE "\[gpu\]|emref" "$R/run/log" 2>/dev/null | tail -12
echo "--- perf (collect_metrics) ---"
python $GA/analysis/collect_metrics.py perf --pair "$pair" --module emref \
    --run-dir "$R/run" --job-dir "$out" --out "$out/perf.csv" || echo "perf failed"
cat "$out/perf.csv" 2>/dev/null
