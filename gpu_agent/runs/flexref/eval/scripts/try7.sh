#!/bin/bash
# flexref try 7 (written by an AI agent), from a SNAPSHOT of src/ (edits made
# while the job runs cannot leak in): production path with symmetric pair
# lists + tiled AIR. (1) t_batch_pot.py on GPU = BatchPotential (Triton,
# symmetric lists, tiled AIR) vs the independent per-model MDPotential;
# (2) B=400 bench of the three trees + cool3 profile; (3) B=400 timing
# projection and a timed full run in the remaining time.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
S=$GA/runs/flexref/eval/scripts
D=$GA/runs/flexref/dev
OUT=${H3GPU_RUN_DIR:?}
mkdir -p $OUT/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $OUT/src_snapshot -xf -
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $OUT/src_snapshot/GIT_STATE.txt
export PYTHONPATH=$OUT/src_snapshot
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=8
T0=$(date +%s)
el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import haddock; print('haddock from', haddock.__file__)"
el "1. BatchPotential (production GPU path) vs MDPotential reference"
python $S/cnstad/t_batch_pot.py $D/full_PeNi4 cuda 2>&1 | tail -16
el "2. bench B=400"
python $S/t_bench.py --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 --B 400 --nstep 40 \
    --stages cool1,cool2,cool3 --configs 11 --profile-steps 4 --profile-stages cool3
el "3. timing pass + full run"
LEFT=$(( (27 * 60 - ($(date +%s) - T0)) / 60 ))
python $S/try_dev.py run --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 --out $OUT/gpu_out \
    --budget-min $LEFT --pair-dtype 32 --device cuda --threads 8 --small-b 200 --short-nstep 8
el "done"
