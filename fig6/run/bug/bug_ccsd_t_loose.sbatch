#!/bin/bash
#SBATCH --job-name=t184_loose
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184: loose-tau end of the benzene-dimer IE convergence (Ke 7fefe435), (T) in-process on GPU
# (small ranks).  GPU 0: PD (S22 #11); GPU 1: T-shaped (S22 #20).
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
mkdir -p loose_$SLURM_JOB_ID; R=loose_$SLURM_JOB_ID
for g in 11 20; do
  (
    export CUDA_VISIBLE_DEVICES=$([ $g = 11 ] && echo 0 || echo 1)
    for p in dimer A B; do
      $PY bug_ccsd_t.py s22_${g}_$p $R/bug_s22_${g}_$p --tau 2e-1,1e-1,5e-2,3e-2 > $R/bug_s22_${g}_$p.log 2>&1
    done
  ) &
done
wait
