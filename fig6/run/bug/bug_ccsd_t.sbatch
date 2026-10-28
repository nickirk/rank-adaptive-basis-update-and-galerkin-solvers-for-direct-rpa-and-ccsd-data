#!/bin/bash
#SBATCH --job-name=t184_bugt
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184: BUG-CCSD(T).  GPU 0: water 5/10/15 at tau 3e-3 (Fig. 5 setting) and 1e-3.
# GPU 1: S22 benzene dimers PD (11) and T (20), dimer + CP monomers, tau scan.
# pytc = private main adf0f56 (pytc_adf0f56.tar.gz, unpacked to pytc_pkg/).
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
mkdir -p run_$SLURM_JOB_ID; R=run_$SLURM_JOB_ID
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
(
  export CUDA_VISIBLE_DEVICES=0
  for n in 5 10 15; do
    $PY bug_ccsd_t.py water_$n $R/bug_water_$n --tau 3e-3,1e-3 > $R/bug_water_$n.log 2>&1
  done
) &
(
  export CUDA_VISIBLE_DEVICES=1
  for s in s22_11_dimer s22_11_A s22_11_B s22_20_dimer s22_20_A s22_20_B; do
    $PY bug_ccsd_t.py $s $R/bug_$s --tau 1e-2,3e-3,1e-3,3e-4 > $R/bug_$s.log 2>&1
  done
) &
wait
