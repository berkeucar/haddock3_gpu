#!/bin/bash
# flexref try 4 (written by an AI agent): GPU checks of the Triton kernel,
# Gate-1 GPU scoring of the CNS-rescored dev models, micro-benchmark
# (Triton/graphs on/off + profiles), then the timed full run on dev PeNi4.
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
S=$GA/runs/flexref/eval/scripts
D=$GA/runs/flexref/dev
OUT=${H3GPU_RUN_DIR:?}
export PATH=$GA/env/bin:$PATH OMP_NUM_THREADS=8
T0=$(date +%s)
el() { echo "[t+$(( $(date +%s) - T0 ))s] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv
el "1. Triton kernel vs PyTorch on GPU"
python $S/cnstad/t_triton_nb.py $D/full_PeNi4 cuda
el "2. Gate-1 GPU scoring"
for P in PeNi4_vs_ompC_ATCC_25922:parity_PeNi4 LoGi1_vs_sltY_BAA_2469:parity_LoGi1; do
  python -m haddock.modules.refinement.flexref.gpu.parity gpu --pair ${P%%:*} \
      --work $D/${P##*:} --out $OUT/parity_${P##*:}.csv
done
el "3. micro-benchmark"
python $S/t_bench.py --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 --B 400 --nstep 60 \
    --stages cool1,cool3
el "4. timed full run"
LEFT=$(( (27 * 60 - ($(date +%s) - T0)) / 60 ))
el "budget for run: $LEFT min"
python $S/try_dev.py run --pair PeNi4_vs_ompC_ATCC_25922 --work $D/try_PeNi4 --out $OUT/gpu_out \
    --budget-min $LEFT --pair-dtype 32 --device cuda --threads 8 --small-b 100 --short-nstep 8
el "done"
