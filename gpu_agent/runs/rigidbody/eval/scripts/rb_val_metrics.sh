#!/bin/bash
# rigidbody validation metrics (STATS_PLAN Gate 3 inputs): per-model tables
# for the cpu_orig arm (original 01_rigidbody, both seed sets) and the gpu arm
# (validation run's 1_rigidbody), then pair-level metrics. Uses only the frozen
# analysis/collect_metrics.py. Written by an AI agent; not yet reviewed by a
# human.      [ARMS="cpu_orig gpu"] rb_val_metrics.sh VALIDATION_RUN_DIR [JOBS]
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
V=${1:?validation run dir}; jobs=${2:-${SLURM_CPUS_PER_TASK:-8}}
M=$V/metrics/rigidbody
ARMS=${ARMS:-cpu_orig gpu}
mkdir -p $M
for pair in $(cat $GA/panels/validation_pairs.txt); do
  read -r orig ref < <(python - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["haddock_run"] + "/01_rigidbody", r["ref_model"])
PY
)
  mkdir -p $M/$pair
  [[ " $ARMS " == *" cpu_orig "* ]] && { [ -s $M/$pair/cpu_orig.csv ] || python $GA/analysis/collect_metrics.py models --stage rigidbody \
      --pair $pair --arm cpu_orig --stage-dir $orig --ref $ref --out $M/$pair/cpu_orig.csv --jobs $jobs \
      || echo "METRICS FAILED cpu_orig $pair"; }
  if [[ " $ARMS " != *" gpu "* ]]; then :
  elif [ -d $V/$pair/run/1_rigidbody ]; then
    python $GA/analysis/collect_metrics.py models --stage rigidbody --pair $pair --arm gpu \
      --stage-dir $V/$pair/run/1_rigidbody --ref $ref --orig-stage-dir $orig \
      --out $M/$pair/gpu.csv --jobs $jobs || echo "METRICS FAILED gpu $pair"
  else
    echo "NO GPU RUN $pair"
  fi
done
[[ " $ARMS " == *" gpu "* ]] && python $GA/analysis/collect_metrics.py pairs --stage rigidbody --metrics-dir $M --out $V/metrics/pairs_rigidbody.csv
echo "=== metrics done $(date)"
