#!/bin/bash
# flexref try 8 = try 7 repeated with H3GPU_GA (written by an AI agent), from a SNAPSHOT of src/ (edits made
# while the job runs cannot leak in): production path with symmetric pair
# lists + tiled AIR. (1) t_batch_pot.py on GPU = BatchPotential (Triton,
# symmetric lists, tiled AIR) vs the independent per-model MDPotential;
# (2) the real module (haddock3 --extend-run, flexref gpu=true) on all 400
# dev PeNi4 seletop models at full step counts.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
S=$GA/runs/flexref/eval/scripts
D=$GA/runs/flexref/dev
OUT=${H3GPU_RUN_DIR:?}
mkdir -p $OUT/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $OUT/src_snapshot -xf -
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $OUT/src_snapshot/GIT_STATE.txt
export PYTHONPATH=$OUT/src_snapshot
export H3GPU_GA=$GA      # parity.py finds gpu_agent/ through this when run from a copy
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=8
T0=$(date +%s)
el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import haddock; print('haddock from', haddock.__file__)"
el "1. BatchPotential (production GPU path) vs MDPotential reference"
python $S/cnstad/t_batch_pot.py $D/full_PeNi4 cuda 2>&1 | tail -16
el "2. module run: all 400 dev PeNi4 models, full protocol (real per-pair GPU time)"
cd $D/module_PeNi4_gpu400 && timeout $(( 28 * 60 - ($(date +%s) - T0) )) \
    python -c "from haddock.clis.cli import maincli; maincli()" arm.cfg --extend-run run > $OUT/module.log 2>&1
el "module rc=$?"
grep -E "\[gpu\]|EM done|hightemp|cool[123]:|took|ERROR" $OUT/module.log | cut -c1-240
el "done"
