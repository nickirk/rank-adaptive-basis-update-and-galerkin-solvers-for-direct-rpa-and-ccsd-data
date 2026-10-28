#!/bin/bash
#SBATCH --job-name=t184_atz34b
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.out
# Task #184 BACKUP (runs only if 29111433 on gpu_devel fails/times out): gpu_h200, 24 h, 500 GB.
# Task #184: streamed (T) for the PD aug-cc-pVTZ dimer at tau 3e-4 (r = 2937) with the few-pass
# kernels (each core read O(1) times; 29080311 read them once per virtual block, ~40 TB, and was
# cancelled at 3 h).  r^3 buffers: node /tmp first (C_sym, the most re-read), then shared scratch.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTC_T_COPY_THREADS=8
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
R=atzT_tight
S0=/tmp/pytc_t_$SLURM_JOB_ID; S1=$PWD/$R/scr_$SLURM_JOB_ID; mkdir -p $S0 $S1
export PYTC_T_SCRATCH=$S0:$S1
df -h /tmp $S1 | tail -2
$PY t_from_amps.py $R/bug_s22_11_dimer_atz_tau0.0003.json --stream > $R/T_dimer_0.0003.$SLURM_JOB_ID.log 2>&1
echo "dimer 3e-4 (T) exit=$?"
grep -h "^streamed_t" $R/T_dimer_0.0003.$SLURM_JOB_ID.log
rmdir $S1; rm -rf $S0
