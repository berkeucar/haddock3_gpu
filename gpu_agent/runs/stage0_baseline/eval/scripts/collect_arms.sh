#!/bin/bash
# stage0 step 4: per-model metric tables for the cpu_orig and cpu_reseed arms
# of one stage (emref | flexref), the 16 validation pairs, with the frozen
# analysis/collect_metrics.py, then pair-level metrics. Written by an AI agent;
# not yet reviewed by a human.
#   collect_arms.sh emref|flexref [JOBS]
# cpu_reseed comes from runs/stage0_baseline/baseline_*/<pair>/<arm>/run:
#   emref   -> emref_only/run/3_emref      (original 03_flexref models, seeds +20000)
#   flexref -> flexref_end/run/<n>_flexref (original 02_seletop models, seeds +20000)
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
stage=${1:?emref|flexref}; jobs=${2:-2}
B=$GA/runs/stage0_baseline
M=$B/eval/metrics/$stage
case $stage in
  emref) arm=emref_only; ostep=05_emref ;;
  flexref) arm=flexref_end; ostep=03_flexref ;;
  *) echo "stage?"; exit 2 ;;
esac
for pair in $(cat $GA/panels/validation_pairs.txt); do
  read -r orun ref < <(python - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["haddock_run"], r["ref_model"])
PY
)
  rr=$(ls -d $B/baseline_*/$pair/$arm/run 2>/dev/null | head -1)
  sdir=$(ls -d $rr/*_$stage 2>/dev/null | sort -t_ -k1,1n | head -1)
  if [ -z "$rr" ] || [ -z "$sdir" ] || ! grep -qP "^$pair\t$arm\t20000\trc=0"  $B/baseline_*/lane_status.tsv; then
    echo "NOT READY $pair ($arm)"; continue
  fi
  mkdir -p $M/$pair
  [ -s $M/$pair/cpu_orig.csv ] || python $GA/analysis/collect_metrics.py models --stage $stage --pair $pair \
      --arm cpu_orig --stage-dir $orun/$ostep --ref $ref --out $M/$pair/cpu_orig.csv --jobs $jobs \
      || echo "FAILED cpu_orig $pair"
  [ -s $M/$pair/cpu_reseed.csv ] || python $GA/analysis/collect_metrics.py models --stage $stage --pair $pair \
      --arm cpu_reseed --stage-dir $sdir --ref $ref --orig-stage-dir $orun/$ostep \
      --out $M/$pair/cpu_reseed.csv --jobs $jobs || echo "FAILED cpu_reseed $pair"
done
python $GA/analysis/collect_metrics.py pairs --stage $stage --metrics-dir $M --out $B/eval/pairs_$stage.csv
