#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/try_002_20261215-122233
bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/eval/scripts/parity_try.sh /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/eval/parity_data 120
