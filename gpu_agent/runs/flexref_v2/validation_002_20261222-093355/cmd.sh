#!/bin/bash
set -eo pipefail
cd -- /projects/btl_scratch/bucar/haddock3_gpu
if [[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ]]; then export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:"$PATH"; fi
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref_v2/validation_002_20261222-093355
export H3GPU_SOURCE_TREE=6cb2f199e046f86b652839c7090b87bbcf547f0f
for i in {1..60}; do
  [[ -s $H3GPU_RUN_DIR/jobid ]] && break
  sleep 1
done
[[ -s $H3GPU_RUN_DIR/jobid && $(cat "$H3GPU_RUN_DIR/jobid") == "${SLURM_JOB_ID:?}" ]]
python3 -IB gpu_agent/hooks/guard.py --check
[[ $(git rev-parse HEAD:src) == "$H3GPU_SOURCE_TREE" ]]
set -- bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref/eval/scripts/fr_validation.sh
"$@"
