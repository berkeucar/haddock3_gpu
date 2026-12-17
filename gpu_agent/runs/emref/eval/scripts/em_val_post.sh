#!/bin/bash
# emref validation post-processing (Gate 2 and Gate 3 inputs), written by an AI
# agent; not yet reviewed by a human.   em_val_post.sh VALIDATION_RUN_DIR [JOBS]
# - perf: frozen collect_metrics.py perf per pair, per-pair job dir (devices =
#   that pair's GPU only, gpu_util.csv = the job's 1 Hz samples)
# - metrics: frozen collect_metrics.py models for the gpu arm (the run's emref
#   step vs the original 05_emref), plus the stage0 cpu_orig/cpu_reseed tables,
#   then pairs
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
export PATH=$GA/env/bin:$PATH
V=${1:?validation run dir}; jobs=${2:-4}
M=$V/metrics/emref
B0=$GA/runs/stage0_baseline/eval/metrics/emref
mkdir -p $M
rm -f $V/perf_input.csv
for pair in $(cat $GA/panels/validation_pairs.txt); do
  R=$V/$pair
  [ -f $R/times.txt ] || { echo "NO RUN $pair"; continue; }
  read -r orig ref < <(python3 - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["haddock_run"] + "/05_emref", r["ref_model"])
PY
)
  gpu=$(awk '/^start/{print $4}' $R/times.txt)
  J=$R/jobdir; mkdir -p $J
  echo "$gpu" > $J/devices
  ln -sf $V/gpu_util.csv $J/gpu_util.csv
  python $GA/analysis/collect_metrics.py perf --pair $pair --run-dir $R/run --job-dir $J \
      --module emref --out $V/perf_input.csv || echo "PERF FAILED $pair"
  sd=$(ls -d $R/run/*_emref 2>/dev/null | head -1)
  mkdir -p $M/$pair
  cp $B0/$pair/cpu_orig.csv $B0/$pair/cpu_reseed.csv $M/$pair/
  if [ -n "$sd" ]; then
    python $GA/analysis/collect_metrics.py models --stage emref --pair $pair --arm gpu \
        --stage-dir $sd --ref $ref --orig-stage-dir $orig --out $M/$pair/gpu.csv --jobs $jobs \
        || echo "METRICS FAILED gpu $pair"
  fi
done
python $GA/analysis/collect_metrics.py pairs --stage emref --metrics-dir $M --out $V/metrics/pairs_emref.csv
echo "=== post done $(date)"
