#!/bin/bash
#SBATCH --job-name=t182_scr75
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
# Host-scratch step 3 (Ke 4ca850f8): (H2O)75 cc-pVDZ BUG-dRPA host-backed with --scratch on node-local
# /tmp, 120 GB RAM (model in-core ~230 GB), one V100.  Same settings as the Fig. 2 series.
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c182scr
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$PWD/pytc_pkg:$PWD
S=/tmp/pytc_scr_$SLURM_JOB_ID; mkdir -p $S
df -h /tmp | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY bug_rpa_water.py water_75.xyz w75_scr_$SLURM_JOB_ID.json --scratch $S --memfrac 0.3 > w75_scr_$SLURM_JOB_ID.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  echo "$(date +%T) $(grep -E 'RssAnon|RssFile' /proc/$P/status | tr -s ' ' | tr '\n' ' ') scratch=$(du -sh $S 2>/dev/null | cut -f1)" >> w75_scr_$SLURM_JOB_ID.mem
  sleep 60
done
wait $P; echo "exit=$?"
rm -rf $S
