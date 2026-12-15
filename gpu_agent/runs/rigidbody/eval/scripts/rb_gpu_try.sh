#!/bin/bash
# rigidbody GPU engine: fp32 checks, throughput probe, and a full HADDOCK run
# (topoaa + rigidbody gpu=true) on one DEV pair. Written by an AI agent; not
# yet reviewed by a human.   rb_gpu_try.sh NBENCH PAIR [PAIR ...]
set -euo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
nbench=${1:?nbench}; shift
for ps in "$@"; do
  pair=${ps%%:*}
  grep -qx "$pair" $GA/panels/dev_pairs.txt || { echo "not a dev pair: $pair"; exit 2; }
done
out=${H3GPU_RUN_DIR:?}
# run from a frozen copy of the source tree, so that edits made while the job
# runs cannot leak into it (try 5 failed that way)
mkdir -p $out/src_snapshot
tar -C $GA/../src --exclude=__pycache__ -cf - haddock | tar -C $out/src_snapshot -xf -
export PYTHONPATH=$out/src_snapshot
export H3GPU_GA=$GA
(cd $GA/.. && git rev-parse HEAD && git status --short src | head -20) > $out/src_snapshot/GIT_STATE.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python $GA/runs/rigidbody/eval/scripts/t_gpu.py ${1%%:*} $nbench $out/proj.json
T0=$(date +%s)
for ps in "$@"; do
pair=${ps%%:*}; slots=${ps##*:}; [ "$slots" = "$ps" ] && slots=2048
el=$(( $(date +%s) - T0 ))
if [ "$el" -gt 1200 ]; then echo "skip $pair: ${el}s used"; continue; fi
samp=10000
W=$(python - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["work_dir"])
PY
)
R=$out/hrun_${pair}_$slots; mkdir -p $R
cp $W/receptor_rechain.pdb $W/peptide_rechain.pdb $W/${pair}_ambig.tbl $R/
cat > $R/gpu.cfg <<CFG
run_dir = "run"
mode = "local"
postprocess = false
clean = false
ncores = ${SLURM_CPUS_PER_TASK:-8}
molecules = ["receptor_rechain.pdb", "peptide_rechain.pdb"]
[topoaa]
[rigidbody]
sampling = $samp
ntrials = 1
ambig_fname = "${pair}_ambig.tbl"
npart = 2
gpu = true
gpu_slots = $slots
gpu_writers = 6
CFG
cd $R
python -c "from haddock.clis.cli import maincli; maincli()" gpu.cfg
grep -E "rigidbody|gpu" run/log | head -40
ls run/*_rigidbody | wc -l
cd $out
done
