#!/bin/bash
#SBATCH --job-name=t184_t20T
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184 T-shaped dimer: aTZ dimer (T) at 1e-3 (r ~ 1800, in-memory energy route), then the staged build
# of the 3e-4 cores into t20_tight/stage_3e4 (energy stage: t20_energy.sbatch).
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 PYTC_T_COPY_THREADS=12
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
R=t20_tight; D=$PWD/$R/stage_3e4; S=/tmp/pytc_t_$SLURM_JOB_ID; mkdir -p $D $S
PYTC_T_SCRATCH=$S $PY t_from_amps.py $R/bug_s22_20_dimer_atz_tau0.001.json --stream > $R/T_dimer_atz_0.001.$SLURM_JOB_ID.log 2>&1
echo "dimer 1e-3 (T) exit=$?"; rm -rf $S
$PY t_from_amps.py $R/bug_s22_20_dimer_atz_tau0.0003.json --t-stage build --t-stage-dir $D > $R/T_stage_build.$SLURM_JOB_ID.log 2>&1
echo "build exit=$?"; ls -la $D
