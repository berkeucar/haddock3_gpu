#!/bin/bash
# rigidbody VALIDATION (Gates 2 and 3): the 16 held-out pairs, one after the
# other on one GPU (so each module's utilisation window is its own), each a
# fresh HADDOCK run of topoaa + rigidbody with the original rigidbody
# parameters (docking.cfg) plus gpu = true. Written by an AI agent; not yet
# reviewed by a human.      rb_validation.sh [SLOTS]
set -uo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
slots=${1:-4096}
out=${H3GPU_RUN_DIR:?}
mkdir -p $out/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $out/src_snapshot -xf -
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $out/src_snapshot/GIT_STATE.txt
export PYTHONPATH=$out/src_snapshot
export H3GPU_GA=$GA
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for pair in $(cat $GA/panels/validation_pairs.txt); do
  W=$(python - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["work_dir"])
PY
)
  R=$out/$pair; mkdir -p $R
  cp $W/receptor_rechain.pdb $W/peptide_rechain.pdb $W/${pair}_ambig.tbl $R/
  cat > $R/gpu.cfg <<CFG
run_dir = "run"
mode = "local"
postprocess = false
ncores = ${SLURM_CPUS_PER_TASK:-8}
molecules = ["receptor_rechain.pdb", "peptide_rechain.pdb"]
[topoaa]
[rigidbody]
sampling = 10000
ntrials = 1
ambig_fname = "${pair}_ambig.tbl"
npart = 2
gpu = true
gpu_slots = $slots
gpu_writers = 6
CFG
  echo "=== $pair $(date)"
  (cd $R && python -c "from haddock.clis.cli import maincli; maincli()" gpu.cfg > haddock.out 2>&1) \
    && echo "ok $pair" || echo "FAILED $pair"
  grep -hE "gpu\] (system|10000 models)|\[rigidbody\] took" $R/run/log || true
done
echo "=== done $(date)"
