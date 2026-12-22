#!/bin/bash
set -eo pipefail
cd -- /projects/btl_scratch/bucar/haddock3_gpu
if [[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ]]; then export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:"$PATH"; fi
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref_v2/try_002_20261221-213139
export H3GPU_SOURCE_TREE=1c8f883815d5bc8e1788a127e5ae70d5c25a508d
for i in {1..60}; do
  [[ -s $H3GPU_RUN_DIR/jobid ]] && break
  sleep 1
done
[[ -s $H3GPU_RUN_DIR/jobid && $(cat "$H3GPU_RUN_DIR/jobid") == "${SLURM_JOB_ID:?}" ]]
python3 -IB gpu_agent/hooks/guard.py --check
[[ $(git rev-parse HEAD:src) == "$H3GPU_SOURCE_TREE" ]]
mkdir "$H3GPU_RUN_DIR/src_snapshot"
git archive "$H3GPU_SOURCE_TREE" haddock | tar -C "$H3GPU_RUN_DIR/src_snapshot" -xf -
export PYTHONPATH="$H3GPU_RUN_DIR/src_snapshot" H3GPU_GA="$PWD/gpu_agent"
set -- python3 -IB /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref_v2/eval/scripts/dev_dynamics.py 475cf98c61bb90649924beb991054a153d58143415661ecccff6a7c55df59683
"$@"
