#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref/try_007_20261216-174636
/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref/eval/scripts/try7.sh
