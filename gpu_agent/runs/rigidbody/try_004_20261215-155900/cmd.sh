#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/try_004_20261215-155900
bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/eval/scripts/rb_gpu_try.sh 512 PeNi4_vs_ompC_ATCC_25922 LoGi1_vs_sltY_BAA_2469
