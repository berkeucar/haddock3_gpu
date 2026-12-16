#!/bin/bash
set -eo pipefail
cd /projects/btl_scratch/bucar/haddock3_gpu
[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ] && export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:$PATH
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912
bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/eval/scripts/rb_validation.sh 4096
