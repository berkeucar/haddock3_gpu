#!/bin/bash
# emref DEV try (perf revision): GPU equality tests + the real module on DEV
# pairs, one pair per GPU lane, with the per-pair Gate 2 numbers.
# Written by an AI agent (emref stage); not yet reviewed by a human.
#   em_dev_try.sh "PAIR_A PAIR_B" [NCORES]     (inside a submit_job.sh try)
# Each pair: --extend-run from the ORIGINAL run's 00_topoaa/03_flexref/04_seletop
# (prep_arm.py emref_only, offset 0 = original seeds), only [emref], gpu = true,
# all 400 models. Per pair, frozen collect_metrics.py perf with a job dir whose
# `devices` is that lane's GPU (as em_val_post.sh), and speedup vs cpu_emref_s.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
out=${H3GPU_RUN_DIR:?}
PAIRS=(${1:?pairs})
NC=${2:-8}
for p in "${PAIRS[@]}"; do
  grep -qx "$p" $GA/panels/validation_pairs.txt && { echo "REFUSING validation pair $p"; exit 2; }
done
mkdir -p $out/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $out/src_snapshot -xf -
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $out/src_snapshot/GIT_STATE.txt
export PYTHONPATH=$out/src_snapshot
export H3GPU_GA=$GA
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
echo "GPUs ${GPUS[*]}  pairs ${PAIRS[*]}  ncores $NC  cpus $(nproc)"

echo "=== equality tests on GPU ${GPUS[0]} $(date)"
CUDA_VISIBLE_DEVICES=${GPUS[0]} timeout 600 python -W ignore \
    $GA/runs/emref/eval/scripts/t_em_device.py --device cuda --models 4 --nem 50 \
    --work $out/t_em_device_in 2>&1 | tail -20

run_pair() {   # run_pair PAIR GPU
  local pair=$1 gpu=$2 R=$out/$1
  mkdir -p $R
  python -W ignore $GA/runs/stage0_baseline/eval/scripts/prep_arm.py --pair $pair \
      --arm emref_only --offset 0 --out $R/run --ncores $NC > $R/prep.log 2>&1 \
      || { echo "PREP FAILED $pair"; return 1; }
  python - $R/arm.cfg <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()               # read BEFORE reopening for write
open(p, "w").write(s.rstrip("\n") + "\ngpu = true\n")
PY
  echo "start $(date +%s) gpu $gpu" > $R/times.txt
  (cd $R && CUDA_VISIBLE_DEVICES=$gpu python -c "from haddock.clis.cli import maincli; maincli()" \
      arm.cfg --extend-run run > haddock.out 2>&1)
  local rc=$?
  echo "end $(date +%s) rc $rc" >> $R/times.txt
  echo "=== $pair gpu $gpu rc $rc $(date)"
  grep -hE "\[gpu\]|\[emref\] took|Error|error" $R/haddock.out 2>/dev/null | tail -40
  local J=$R/jobdir
  mkdir -p $J
  echo "$gpu" > $J/devices
  ln -sf $out/gpu_util.csv $J/gpu_util.csv
  python $GA/analysis/collect_metrics.py perf --pair $pair --run-dir $R/run --job-dir $J \
      --module emref --out $R/perf.csv || echo "PERF FAILED $pair"
  cat $R/perf.csv
}

k=0
for p in "${PAIRS[@]}"; do
  run_pair $p ${GPUS[$((k % ${#GPUS[@]}))]} > $out/lane_$k.log 2>&1 &
  k=$((k + 1))
done
wait
cat $out/lane_*.log
echo "=== done $(date)"
