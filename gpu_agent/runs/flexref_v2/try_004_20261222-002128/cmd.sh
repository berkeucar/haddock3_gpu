#!/bin/bash
set -eo pipefail
cd -- /projects/btl_scratch/bucar/haddock3_gpu
if [[ -x /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin/python ]]; then export PATH=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/env/bin:"$PATH"; fi
export H3GPU_RUN_DIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref_v2/try_004_20261222-002128
export H3GPU_SOURCE_TREE=6cb2f199e046f86b652839c7090b87bbcf547f0f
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
set -- python3 -IB /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/flexref_v2/eval/scripts/dev_dynamics.py c05854193b477f90df6d72e7121e8347ee6dbcea7d1602cb39fe255def69e380 4
"$@"
