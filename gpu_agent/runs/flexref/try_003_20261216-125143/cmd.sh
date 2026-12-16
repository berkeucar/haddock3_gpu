#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref/try_003_20261216-125143
/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref/eval/scripts/try_dev_run.sh PeNi4_vs_ompC_ATCC_25922 try_PeNi4 25 --small-b 100 --short-nstep 8
