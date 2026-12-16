#!/bin/bash
#SBATCH -J h3gpu-rigidbody-validation1
#SBATCH -p gpuA6000
#SBATCH -t 06:00:00
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -o /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912/slurm.out
#SBATCH -e /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912/slurm.err
export TMPDIR=/projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912/tmp
cd /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912
echo "host $(hostname) start $(date +%s) gpus=${CUDA_VISIBLE_DEVICES:-none}" > meta.txt
echo "${CUDA_VISIBLE_DEVICES:-}" > devices
MON=""
if [ 1 -gt 0 ] && [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  # -i: these nodes expose every GPU on the host, so sample only ours.
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
    --query-gpu=timestamp,index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits -lms 1000 > gpu_util.csv 2>/dev/null & MON=$!
fi
bash /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912/cmd.sh; rc=$?
[ -n "$MON" ] && kill $MON 2>/dev/null
echo "end $(date +%s) rc $rc" >> meta.txt
[ -s gpu_util.csv ] && python3 /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/bin/gpu_util.py /projects/btl_scratch/bucar/haddock3_gpu/gpu_agent/runs/rigidbody/validation_001_20261215-212912 > gpu_summary.json
exit $rc
