#!/bin/bash
# flexref try 10 (written by an AI agent), 2 GPUs, from a SNAPSHOT of src/.
# Fixes since try 9: pair kernel no longer lets fixed-capacity padding lanes
# add to F[0] (single-address atomic contention); prefix-sum TAD tree sums
# (TADBatchTree, default now); CNS-identical torsion trees for disulfide loops
# and prolines + bond/angle terms of cut bonds in the TAD forces;
# gpu_mem_gib (with precision) and gpu_batch=200.
#  lane A (1st GPU): real module, 200 dev PeNi4 seletop models, full protocol.
#  lane B (2nd GPU): GPU equality tests (TAD tree vs dense, BatchPotential vs
#     reference, Triton vs PyTorch incl. padded lists); bench cool2/cool3 B=200
#     fast vs tree TAD + eager profile (tree); then LoGi1 (largest dev system,
#     disulfide): timing passes B=200/100 (memory, projected full time) and a
#     full run with what is left.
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
  grep -E "\[gpu\]|EM done|hightemp|cool[123]:|took|ERROR|Error" $OUT/module.log | cut -c1-700
) > $OUT/laneA.log 2>&1 &

(
  export CUDA_VISIBLE_DEVICES=$GB_
  el "B1. TAD tree sums vs dense on GPU (LoGi1, 6 models)"
  timeout 240 python $S/cnstad/t_tad_tree.py LoGi1_vs_sltY_BAA_2469 $D/try_LoGi1 6 cuda 2>&1 | tail -4
  el "B2. BatchPotential (production GPU path) vs MDPotential reference"
  timeout 240 python $S/cnstad/t_batch_pot.py $D/full_PeNi4 cuda 2>&1 | tail -16
  el "B3. Triton pair kernel vs PyTorch (incl. padded static lists)"
  timeout 240 python $S/cnstad/t_triton_nb.py $D/full_PeNi4 cuda 2>&1 | tail -8
  el "B4. bench cool2/cool3 B=200: TAD fast vs tree (graphs on), profile cool3 (tree)"
  H3GPU_TAD=fast timeout 300 python $S/t_bench.py --pair PeNi4_vs_ompC_ATCC_25922 \
      --work $D/try_PeNi4 --B 200 --nstep 40 --stages cool2,cool3 --configs 11 --profile-steps 0
  H3GPU_TAD=tree timeout 360 python $S/t_bench.py --pair PeNi4_vs_ompC_ATCC_25922 \
      --work $D/try_PeNi4 --B 200 --nstep 40 --stages cool2,cool3 --configs 11 \
      --profile-steps 6 --profile-stages cool3
  el "B5. LoGi1: timing passes B=200/100, then a full run"
  L=$(( $(left) - 60 ))
  timeout $L python $S/try_dev.py run --pair LoGi1_vs_sltY_BAA_2469 \
      --work $D/try_LoGi1 --out $OUT/gpu_out_LoGi1 --budget-min $(( L / 60 )) --pair-dtype 32 \
      --device cuda --threads 4 --big-b 200 --small-b 100 --short-nstep 8 --mem-gib 20.5
  el "B. done rc=$?"
) > $OUT/laneB.log 2>&1 &

wait
cat $OUT/laneA.log
echo "================ lane B"
cat $OUT/laneB.log
el "done"
