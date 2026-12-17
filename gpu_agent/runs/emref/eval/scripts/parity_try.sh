#!/bin/bash
# Gate-1 parity for the emref GPU energy terms on the two DEV pairs.
# Written by an AI agent (emref stage); not yet reviewed by a human.
#   parity_try.sh OUTDIR [N_PER_PAIR]   (inside a submit_job.sh try)
# ref: emref.cns with its unconditional final minimisation removed (CNS
# "minimize powell nstep=0" minimises to CONVERGENCE, not zero steps -- see
# parity.energy_only_cns), so CNS reports energies for the INPUT coordinates;
# gpu: engine.emref_terms on the same coordinates. Fresh work dirs (eparity_*)
# -- the old parity_* dirs hold stale fully-minimised refs and must not be used.
set -euo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
out=${1:?outdir}; n=${2:-110}
export PYTHONPATH=$GA/../src
mkdir -p "$out"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for pair in PeNi4_vs_ompC_ATCC_25922 LoGi1_vs_sltY_BAA_2469; do
  w=$GA/runs/emref/dev/eparity_$pair
  python -m haddock.modules.refinement.emref.gpu.parity ref --pair $pair --work $w \
      --n $n --jobs ${SLURM_CPUS_PER_TASK:-8}
  python -m haddock.modules.refinement.emref.gpu.parity gpu --pair $pair --work $w \
      --out "$out/parity_$pair.csv" --device cuda
done
python - "$out" <<'PY'
import sys, pandas as pd, glob
d = sys.argv[1]
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/parity_*_*.csv"))]).to_csv(f"{d}/parity.csv", index=False)
PY
python $GA/analysis/evaluate.py parity --stage emref --parity "$out/parity.csv" --out $GA/runs/emref/eval || true
cat $GA/runs/emref/eval/parity.md 2>/dev/null || ls $GA/runs/emref/eval
