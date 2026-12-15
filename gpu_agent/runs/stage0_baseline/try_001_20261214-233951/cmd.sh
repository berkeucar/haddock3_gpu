#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/try_001_20261214-233951
bash gpu_agent/runs/stage0_baseline/eval/scripts/try_platform.sh PeNi4_vs_ompC_ATCC_25922
