#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/try_005_20261217-090111
bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/emref/eval/scripts/em_perf_try.sh PeNi4_vs_ompC_ATCC_25922
