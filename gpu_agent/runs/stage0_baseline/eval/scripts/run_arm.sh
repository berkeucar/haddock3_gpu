#!/bin/bash
# Run one stage0 cpu_reseed arm with the unmodified reference HADDOCK3 install.
# Written by an AI agent (stage0_baseline); not yet reviewed by a human.
#   run_arm.sh PAIR ARM OFFSET [NMODELS]   (inside a submit_job.sh job)
# Builds $H3GPU_RUN_DIR/<ARM>/run with prep_arm.py, then runs
# `haddock3 arm.cfg --extend-run run` from $H3GPU_RUN_DIR/<ARM>.
set -euo pipefail
pair=$1; arm=$2; off=$3; nmod=${4:-10}
REF=/projects/btl_scratch/bucar/.conda/envs_dir/docking
export PATH=$REF/bin:$PATH
export LD_LIBRARY_PATH=$REF/lib:${LD_LIBRARY_PATH:-}
here=$(cd "$(dirname "$0")" && pwd)
D=${H3GPU_RUN_DIR:?}/$arm
mkdir -p "$D"
echo "[$(date '+%F %T')] $pair $arm offset=$off host=$(hostname -s) $(haddock3 --version 2>&1 | tail -1)"
python -W ignore "$here/prep_arm.py" --pair "$pair" --arm "$arm" --offset "$off" \
    --out "$D/run" --nmodels "$nmod"
cd "$D"
haddock3 arm.cfg --extend-run run
echo "[$(date '+%F %T')] $pair $arm done"
