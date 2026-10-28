#!/bin/bash
#SBATCH --job-name=t184_atzT2
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184 follow-up: T-shaped benzene dimer in aug-cc-pVTZ (+ aQZ PD monomer B) (strict-CP fitting basis), BUG-CCSD(T)
# with the blocked (T); compare with the canonical aTZ references on Grace.  GPU 0: dimer;
# GPU 1: the two CP monomers.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
mkdir -p atzT_$SLURM_JOB_ID; R=atzT_$SLURM_JOB_ID
TAUS=3e-2,1e-2,3e-3
( export CUDA_VISIBLE_DEVICES=0
  $PY bug_ccsd_t.py s22_20_dimer@aug-cc-pvtz $R/bug_s22_20_dimer_atz --tau $TAUS > $R/bug_s22_20_dimer_atz.log 2>&1
  $PY bug_ccsd_t.py s22_11_B@aug-cc-pvqz $R/bug_s22_11_B_aqz --tau 1e-2,3e-3 --quadratic host > $R/bug_s22_11_B_aqz.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=1
  for p in A B; do
    $PY bug_ccsd_t.py s22_20_${p}@aug-cc-pvtz $R/bug_s22_20_${p}_atz --tau $TAUS > $R/bug_s22_20_${p}_atz.log 2>&1
  done ) &
wait
