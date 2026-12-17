#!/bin/bash
# flexref try 5 (written by an AI agent): GPU checks of the segmented-scan
# pair kernel, Gate-1 GPU scoring of LoGi1, B=400 bench of all three trees,
# then the REAL module path (haddock3 --extend-run, flexref gpu=true) on 100
# dev PeNi4 models at full step counts.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
S=$GA/runs/flexref/eval/scripts
D=$GA/runs/flexref/dev
OUT=${H3GPU_RUN_DIR:?}
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=8
T0=$(date +%s)
el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
el "1. scan kernel vs PyTorch on GPU"
python $S/cnstad/t_triton_scan.py $D/full_PeNi4 cuda
python $S/cnstad/t_triton_nb.py $D/full_PeNi4 cuda | tail -3
el "2. Gate-1 GPU scoring LoGi1"
python -m haddock.modules.refinement.flexref.gpu.parity gpu --pair LoGi1_vs_sltY_BAA_2469 \
    --work $D/parity_LoGi1 --out $OUT/parity_LoGi1.csv
el "3. bench B=400, production config"
python $S/t_bench.py --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 --B 400 --nstep 40 \
    --stages cool1,cool2,cool3 --configs 11 --profile-steps 4 --profile-stages cool3
el "4. module run: 100 models, full protocol"
cd $D/module_PeNi4_gpu100 && timeout $(( 28 * 60 - ($(date +%s) - T0) )) \
    python -m haddock.clis.cli arm.cfg --extend-run run > $OUT/module.log 2>&1
el "module rc=$?"
grep "\[gpu\]\|ERROR\|Error" $OUT/module.log | head -20
ls $D/module_PeNi4_gpu100/run/*_flexref 2>/dev/null | head -3
el "done"
