#!/bin/bash
#SBATCH --job-name=t184_bugt2
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184 rerun of the points whose (T) ran out of HBM in job 28746728, with the
# memory-lean (T) of bug_ccsd_t.py (s22_20 already ran with it inside 28746728); amplitudes are saved so any remaining OOM point can be
# finished on the host with t_from_amps.py.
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
  $PY bug_ccsd_t.py water_15 $R/bug_water_15 --tau 3e-3,1e-3 > $R/bug_water_15.log 2>&1
) &
(
  export CUDA_VISIBLE_DEVICES=1
  for s in s22_11_dimer; do
    $PY bug_ccsd_t.py $s $R/bug_$s --tau 1e-3,3e-4 > $R/bug_$s.log 2>&1
  done
) &
wait
