#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/try_002_20261217-042056
bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/eval/scripts/parity_try.sh /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/eval/parity_data 110
