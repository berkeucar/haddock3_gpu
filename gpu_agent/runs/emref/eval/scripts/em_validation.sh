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
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
out=${H3GPU_RUN_DIR:?}
mkdir -p $out/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $out/src_snapshot -xf -
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $out/src_snapshot/GIT_STATE.txt
export PYTHONPATH=$out/src_snapshot
export H3GPU_GA=$GA
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
NL=${#GPUS[@]}
echo "lanes: $NL on GPUs ${GPUS[*]}"

python - "$NL" > $out/lanes.txt <<'PY'
import csv, sys
nl = int(sys.argv[1])
GA = "/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent"
val = [l.strip() for l in open(f"{GA}/panels/validation_pairs.txt") if l.strip()]
cost = {r["pair"]: float(r["cpu_emref_s"]) for r in csv.DictReader(open(f"{GA}/panels/pair_index.csv"))}
load = [0.0] * nl
lanes = [[] for _ in range(nl)]
for p in sorted(val, key=lambda p: -cost[p]):
    k = min(range(nl), key=lambda i: load[i])
    lanes[k].append(p)
    load[k] += cost[p]
for k, ps in enumerate(lanes):
    print(k, " ".join(ps))
PY
cat $out/lanes.txt

run_pair() {   # run_pair PAIR GPU
  local pair=$1 gpu=$2 R=$out/$1
  mkdir -p $R
  python -W ignore $GA/runs/stage0_baseline/eval/scripts/prep_arm.py --pair $pair \
      --arm emref_only --offset 0 --out $R/run --ncores ${H3GPU_NCORES:-8} > $R/prep.log 2>&1 \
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
  grep -hE "\[gpu\]|\[emref\] took" $R/run/log 2>/dev/null | tail -4
}

for k in $(seq 0 $((NL - 1))); do
  ( read -r _ pairs < <(sed -n "$((k + 1))p" $out/lanes.txt)
    for p in $pairs; do run_pair $p ${GPUS[$k]}; done ) > $out/lane_$k.log 2>&1 &
done
wait
cat $out/lane_*.log
echo "=== done $(date)"
