#!/bin/bash
#SBATCH --job-name=t190_w130sv
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=600G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
# Task #190 stage 3: (H2O)130 BUG-dRPA solver from inputs_w130/ on one H200, host buffers on node /tmp
# (shared scratch if /tmp is too small).  tau 1e-4, aug_k 0.35, residual -- as for the 5-100 series.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c182b
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD/pytc_19af7f2/pytc_pkg:$PWD
AV=$(df --output=avail -B1G /tmp | tail -1); S=/tmp/w130_$SLURM_JOB_ID; [ "$AV" -lt 600 ] && S=$PWD/hscr_sv_$SLURM_JOB_ID
mkdir -p $S; echo "host scratch $S (/tmp avail ${AV}G)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY bug_rpa_water.py water_130.xyz w130_solve_$SLURM_JOB_ID.json --scratch $S --load-inputs $PWD/${INPUTS:-inputs_w130} \
    > w130_solve_$SLURM_JOB_ID.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  echo "$(date +%T) $(grep -E 'RssAnon|RssFile' /proc/$P/status | tr -s ' ' | tr '\n' ' ') $(ls -la $S 2>/dev/null | awk '{s+=$5} END {printf "%.1f GB", s/1e9}')" >> w130_solve_$SLURM_JOB_ID.mem
  sleep 120
done
wait $P; echo "exit=$?"
rm -rf $S
