#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/baseline_007_20261216-110356
bash -c export PATH=/home/bucar/miniconda3/bin:$PATH; bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/eval/scripts/collect_arms.sh flexref 8 > /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/eval/collect_flexref.log 2>&1; bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/eval/scripts/collect_final.sh > /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/stage0_baseline/eval/collect_final.log 2>&1
