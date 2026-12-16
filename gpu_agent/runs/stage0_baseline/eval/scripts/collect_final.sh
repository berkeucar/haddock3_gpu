#!/bin/bash
# stage0 step 4: integration arms (cpu_orig = original run, cpu_reseed =
# flexref_end reseed run) with the frozen collect_metrics.py `final`.
# Written by an AI agent; not yet reviewed by a human. Read-only on the
# original runs (cmd_final only reads capri tables and the best model).
#   collect_final.sh  -> runs/stage0_baseline/eval/final_integration.csv
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
B=$GA/runs/stage0_baseline
OUT=$B/eval/final_integration.csv
rm -f "$OUT"   # cmd_final appends; start clean (our own file)
for pair in $(cat $GA/panels/validation_pairs.txt); do
  read -r orun ref < <(python - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["haddock_run"], r["ref_model"])
PY
)
  rr=$(ls -d $B/baseline_*/$pair/flexref_end/run 2>/dev/null | head -1)
  if [ -z "$rr" ] || ! grep -qP "^$pair\tflexref_end\t20000\trc=0" $B/baseline_*/lane_status.tsv; then
    echo "NOT READY $pair"; continue
  fi
  python $GA/analysis/collect_metrics.py final --pair $pair --arm cpu_orig \
      --run-dir $orun --orig-best $ref --out $OUT || echo "FAILED cpu_orig $pair"
  python $GA/analysis/collect_metrics.py final --pair $pair --arm cpu_reseed \
      --run-dir $rr --orig-best $ref --out $OUT || echo "FAILED cpu_reseed $pair"
done
echo "done: $(wc -l < $OUT) rows in $OUT"
