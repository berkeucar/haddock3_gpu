#!/bin/bash
# rigidbody GPU engine: fp32 checks, throughput probe, and a full HADDOCK run
# (topoaa + rigidbody gpu=true) on one DEV pair. Written by an AI agent; not
# yet reviewed by a human.   rb_gpu_try.sh PAIR NBENCH
set -euo pipefail
GA=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent
pair=${1:?pair}; nbench=${2:-1024}
grep -qx "$pair" $GA/panels/dev_pairs.txt || { echo "not a dev pair: $pair"; exit 2; }
export PYTHONPATH=$GA/../src
out=${H3GPU_RUN_DIR:?}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python $GA/runs/rigidbody/eval/scripts/t_gpu.py $pair $nbench $out/proj.json
proj=$(python -c "import json;print(int(json.load(open('$out/proj.json'))['projected_s']))")
samp=10000; [ "$proj" -gt 1100 ] && samp=2000
echo "projected ${proj}s per 10000 -> sampling=$samp"
W=$(python - <<PY
import csv
for r in csv.DictReader(open("$GA/panels/pair_index.csv")):
    if r["pair"] == "$pair": print(r["work_dir"])
PY
)
R=$out/hrun; mkdir -p $R
cp $W/receptor_rechain.pdb $W/peptide_rechain.pdb $W/${pair}_ambig.tbl $R/
cat > $R/gpu.cfg <<CFG
run_dir = "run"
mode = "local"
ncores = ${SLURM_CPUS_PER_TASK:-8}
molecules = ["receptor_rechain.pdb", "peptide_rechain.pdb"]
[topoaa]
[rigidbody]
sampling = $samp
ntrials = 1
ambig_fname = "${pair}_ambig.tbl"
npart = 2
gpu = true
gpu_slots = 2048
gpu_writers = 6
CFG
cd $R
python -c "from haddock.clis.cli import maincli; maincli()" gpu.cfg
grep -E "rigidbody|gpu" run/log | head -40
ls run/*_rigidbody | head -3; ls run/*_rigidbody | wc -l
