#!/bin/bash
# flexref GPU try on a dev pair (written by an AI agent). Usage: try_dev_run.sh PAIR WORKNAME BUDGET_MIN
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
export PATH=$GA/env/bin:$PATH
export OMP_NUM_THREADS=8
PAIR=$1; W=$GA/runs/flexref/dev/$2; BUD=${3:-22}; shift 3; EXTRA="$*"
OUT=${H3GPU_RUN_DIR:-$W}/gpu_out
nvidia-smi --query-gpu=name,memory.total --format=csv
python $GA/runs/flexref/eval/scripts/try_dev.py run --pair $PAIR --work $W --out $OUT \
    --budget-min $BUD --pair-dtype 32 --device cuda --threads 8 ${EXTRA:-}
