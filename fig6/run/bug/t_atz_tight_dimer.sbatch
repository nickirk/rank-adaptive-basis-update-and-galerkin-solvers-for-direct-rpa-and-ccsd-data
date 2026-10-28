#!/bin/bash
#SBATCH --job-name=t184_atzTd
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184: streamed (T) for the PD aug-cc-pVTZ dimer at tau 1e-3 (GPU 0) and 3e-4 (GPU 1), from the
# amplitudes of bug_atz_tight.sbatch.  Host r^3 buffers disk-backed: node /tmp for 1e-3, the shared
# scratch for 3e-4 (3 x 8 r^3 ~ 0.5 TB exceeds the node disk).
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTC_T_COPY_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
R=atzT_tight
S0=/tmp/pytc_t0_$SLURM_JOB_ID; S1=$PWD/$R/scr_$SLURM_JOB_ID; mkdir -p $S0 $S1
df -h /tmp $S1 | tail -2
( export CUDA_VISIBLE_DEVICES=0 PYTC_HOST_SCRATCH=$S0
  $PY t_from_amps.py $R/bug_s22_11_dimer_atz_tau0.001.json --stream > $R/T_dimer_0.001.$SLURM_JOB_ID.log 2>&1
  echo "dimer 1e-3 (T) exit=$?" ) &
( export CUDA_VISIBLE_DEVICES=1 PYTC_HOST_SCRATCH=$S1
  $PY t_from_amps.py $R/bug_s22_11_dimer_atz_tau0.0003.json --stream > $R/T_dimer_0.0003.$SLURM_JOB_ID.log 2>&1
  echo "dimer 3e-4 (T) exit=$?" ) &
wait
grep -h "^streamed_t" $R/T_dimer_*.$SLURM_JOB_ID.log
rm -rf $S0 $S1
