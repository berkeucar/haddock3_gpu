#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/baseline_003_20261214-235238
bash gpu_agent/runs/stage0_baseline/eval/scripts/lane.sh gpu_agent/runs/stage0_baseline/eval/lanes/lane3.txt
