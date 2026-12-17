#!/bin/bash
# flexref try 9 (written by an AI agent), 2 GPUs, from a SNAPSHOT of src/.
# Measurement try: where the time and the memory go in the production path.
#  lane A (1st GPU): the real module (haddock3 --extend-run, flexref gpu=true,
#     default gpu_batch=200, allocator cap gpu_mem_gib=20.5) on 200 dev PeNi4
#     seletop models (prep_arm.py, as the validation), full protocol; the log
#     now has per-stage ms/step, captures, pair rebuilds and peak memory.
#  lane B (2nd GPU): (1) eager profile of cool2/cool3 at B=200 on PeNi4 (where
#     cool2's 202 ms/step of try 8 goes); (2) the largest dev system (LoGi1,
#     sltY, 6135+ atoms): timing passes B=200/100 (memory, projected full
#     time), then a full run with what is left.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
S=$GA/runs/flexref/eval/scripts
D=$GA/runs/flexref/dev
OUT=${H3GPU_RUN_DIR:?}
mkdir -p $OUT/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $OUT/src_snapshot -xf -
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $OUT/src_snapshot/GIT_STATE.txt
export PYTHONPATH=$OUT/src_snapshot
export H3GPU_GA=$GA      # parity.py finds gpu_agent/ through this when run from a copy
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=4
T0=$(date +%s)
el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
left() { echo $(( 28 * 60 - ($(date +%s) - T0) )); }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import haddock; print('haddock from', haddock.__file__)"
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs}"
echo "GPUs: ${GPUS[*]}"
GA_=${GPUS[0]}; GB_=${GPUS[1]:-${GPUS[0]}}

(
  el "A. module run, 200 dev PeNi4 models, GPU $GA_"
  cd $D/module_PeNi4_gpu200 && CUDA_VISIBLE_DEVICES=$GA_ timeout $(left) \
      python -c "from haddock.clis.cli import maincli; maincli()" arm.cfg --extend-run run > $OUT/module.log 2>&1
  el "A. module rc=$?"
  grep -E "\[gpu\]|EM done|hightemp|cool[123]:|took|ERROR|Error" $OUT/module.log | cut -c1-600
) > $OUT/laneA.log 2>&1 &

(
  el "B1. eager profile cool2/cool3, B=200 PeNi4, GPU $GB_"
  CUDA_VISIBLE_DEVICES=$GB_ timeout 420 python $S/t_bench.py --pair PeNi4_vs_ompC_ATCC_25922 \
      --work $D/try_PeNi4 --B 200 --nstep 40 --stages cool2,cool3 --configs 11 \
      --profile-steps 6 --profile-stages cool2,cool3
  el "B2. LoGi1 (largest dev system): timing passes B=200/100, then a full run"
  L=$(( $(left) - 60 ))
  CUDA_VISIBLE_DEVICES=$GB_ timeout $L python $S/try_dev.py run --pair LoGi1_vs_sltY_BAA_2469 \
      --work $D/try_LoGi1 --out $OUT/gpu_out_LoGi1 --budget-min $(( L / 60 )) --pair-dtype 32 \
      --device cuda --threads 4 --big-b 200 --small-b 100 --short-nstep 8 --mem-gib 20.5
  el "B. done rc=$?"
) > $OUT/laneB.log 2>&1 &

wait
cat $OUT/laneA.log
echo "================ lane B"
cat $OUT/laneB.log
el "done"
