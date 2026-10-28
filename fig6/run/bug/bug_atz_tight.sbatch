#!/bin/bash
#SBATCH --job-name=t184_atzT
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# Task #184 (Ke 10117d67 "get the results first for the dimer"): PD aug-cc-pVTZ BUG-CCSD at tau 1e-3 and
# 3e-4 (strict-CP fitting basis), amplitudes + orbitals saved, no (T) here.  The monomer (T) follows in this
# job (in-memory route); the dimer (T) (r ~ 1800 / 2700) runs streamed in t_atz_tight_dimer.sbatch.
# GPU 0: dimer; GPU 1: the two CP monomers.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
R=atzT_tight; mkdir -p $R          # fixed name: the dimer (T) job reads from here
TAUS=1e-3,3e-4
( export CUDA_VISIBLE_DEVICES=0
  $PY bug_ccsd_t.py s22_11_dimer@aug-cc-pvtz $R/bug_s22_11_dimer_atz --tau $TAUS --no-t --quadratic host \
      --aux-chunk-gb 1.5 --resident-gb 8 > $R/bug_s22_11_dimer_atz.$SLURM_JOB_ID.log 2>&1
  echo "dimer CCSD exit=$?" ) &
( export CUDA_VISIBLE_DEVICES=1
  for p in A B; do
    $PY bug_ccsd_t.py s22_11_${p}@aug-cc-pvtz $R/bug_s22_11_${p}_atz --tau $TAUS --no-t --quadratic host \
        > $R/bug_s22_11_${p}_atz.$SLURM_JOB_ID.log 2>&1
    echo "$p CCSD exit=$?"
  done
  for p in A B; do for t in 0.001 0.0003; do
    $PY t_from_amps.py $R/bug_s22_11_${p}_atz_tau$t.json --stream > $R/T_${p}_$t.$SLURM_JOB_ID.log 2>&1
    echo "$p $t (T) exit=$?"
  done; done ) &
wait
