#!/bin/bash
#SBATCH --job-name=t184_t20c
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184 (Ke e38e5916 "the other configuration at the same tau"): T-shaped benzene dimer (S22 #20).
# GPU 0: aTZ dimer BUG-CCSD at 1e-3, 3e-4 (amplitudes + orbitals), then the aDZ dimer (T) at 3e-4 (r=1923,
#        streamed) from amps_28772514.  GPU 1: aTZ monomers CCSD at 1e-3, 3e-4 + their (T).
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTC_T_COPY_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
R=t20_tight; mkdir -p $R
cp amps_28772514/bug_s22_20_dimer_tau0.0003.{json,amps.npz} $R/
( export CUDA_VISIBLE_DEVICES=0
  $PY bug_ccsd_t.py s22_20_dimer@aug-cc-pvtz $R/bug_s22_20_dimer_atz --tau 1e-3,3e-4 --no-t --quadratic host \
      --aux-chunk-gb 1.5 --resident-gb 8 > $R/ccsd_dimer_atz.$SLURM_JOB_ID.log 2>&1; echo "dimer CCSD exit=$?"
  S=/tmp/pytc_t_$SLURM_JOB_ID; mkdir -p $S
  PYTC_T_SCRATCH=$S $PY t_from_amps.py $R/bug_s22_20_dimer_tau0.0003.json --stream > $R/T_dimer_adz_0.0003.$SLURM_JOB_ID.log 2>&1
  echo "aDZ dimer 3e-4 (T) exit=$?"; rm -rf $S ) &
( export CUDA_VISIBLE_DEVICES=1
  for p in A B; do
    $PY bug_ccsd_t.py s22_20_${p}@aug-cc-pvtz $R/bug_s22_20_${p}_atz --tau 1e-3,3e-4 --no-t --quadratic host \
        > $R/ccsd_${p}_atz.$SLURM_JOB_ID.log 2>&1; echo "$p CCSD exit=$?"
  done
  for p in A B; do for t in 0.001 0.0003; do
    $PY t_from_amps.py $R/bug_s22_20_${p}_atz_tau$t.json --stream > $R/T_${p}_$t.$SLURM_JOB_ID.log 2>&1; echo "$p $t (T) exit=$?"
  done; done ) &
wait
