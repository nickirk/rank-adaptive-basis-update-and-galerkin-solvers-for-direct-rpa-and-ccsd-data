#!/bin/bash
#SBATCH --job-name=t184_t20E
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184 T-shaped dimer (S22 #20): staged streamed (T), stage 2 of 2: the cycle (GPU 0, Ch_cycle on node /tmp) and trans (GPU 1,
# Ch_trans on shared scratch) energy parts at once from stage_3e4/, then combine into the receipt's e_t.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTC_T_COPY_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
R=t20_tight; D=$PWD/$R/stage_3e4; J=$R/bug_s22_20_dimer_atz_tau0.0003.json
S0=/tmp/pytc_t_$SLURM_JOB_ID; S1=$PWD/$R/scr_$SLURM_JOB_ID; mkdir -p $S0 $S1
( export CUDA_VISIBLE_DEVICES=0 PYTC_T_SCRATCH=$S0
  $PY t_from_amps.py $J --t-stage cycle --t-stage-dir $D > $R/T_stage_cycle.$SLURM_JOB_ID.log 2>&1; echo "cycle exit=$?" ) &
( export CUDA_VISIBLE_DEVICES=1 PYTC_T_SCRATCH=$S1
  $PY t_from_amps.py $J --t-stage trans --t-stage-dir $D > $R/T_stage_trans.$SLURM_JOB_ID.log 2>&1; echo "trans exit=$?" ) &
wait
cat $D/cycle.json $D/trans.json
[ -s $D/cycle.json ] && [ -s $D/trans.json ] && \
  CUDA_VISIBLE_DEVICES=0 $PY t_from_amps.py $J --t-stage combine --t-stage-dir $D > $R/T_stage_combine.$SLURM_JOB_ID.log 2>&1
echo "combine exit=$?"
rm -rf $S0; rmdir $S1
