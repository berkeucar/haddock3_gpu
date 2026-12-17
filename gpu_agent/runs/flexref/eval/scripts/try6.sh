#!/bin/bash
# flexref try 6 (written by an AI agent): pair-kernel variants on the real
# B=400 TAD pair lists (atomic semantics, launch shape, scan, symmetric list),
# then the B=400 timing projection and a timed full run with the fastest
# variant whose forces agree (H3GPU_NB_CFG).
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
S=$GA/runs/flexref/eval/scripts
D=$GA/runs/flexref/dev
OUT=${H3GPU_RUN_DIR:?}
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=8
T0=$(date +%s)
el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
el "1. kernel variants"
python $S/t_kernel_bench.py --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 --out $OUT --B 400
CFG=$(python -c "import json; print(json.dumps(json.load(open('$OUT/kernel_choice.json'))['best']))")
el "chosen: $CFG"
el "2. timing pass B=400 + full run with the chosen variant"
LEFT=$(( (27 * 60 - ($(date +%s) - T0)) / 60 ))
H3GPU_NB_CFG="$CFG" python $S/try_dev.py run --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 \
    --out $OUT/gpu_out --budget-min $LEFT --pair-dtype 32 --device cuda --threads 8 \
    --small-b 200 --short-nstep 8
el "done"
