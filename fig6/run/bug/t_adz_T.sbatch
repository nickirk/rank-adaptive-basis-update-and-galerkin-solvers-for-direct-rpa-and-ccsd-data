#!/bin/bash
#SBATCH --job-name=t184_adzT
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# Task #184: (T) for the PD aDZ amplitudes that carry orbitals (amps_28772514), so the MP2 coverage ratios
# (mp2r_*) and the (T) come from the same pair spaces.  tau 1e-2, 3e-3, 1e-3, 3e-4 (the 3e-4 dimer is in
# streamT_29007608).  In-memory blocked_t, preallocated pool.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c184ccsdt
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0
export PYTHONPATH=$PWD/pytc_pkg:$PWD
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
R=adzT_$SLURM_JOB_ID; mkdir -p $R
for t in 0.01 0.003 0.001 0.0003; do for s in A B dimer; do
  [ "$t$s" = "0.0003dimer" ] && continue
  cp amps_28772514/bug_s22_11_${s}_tau$t.json amps_28772514/bug_s22_11_${s}_tau$t.amps.npz $R/
  $PY t_from_amps.py $R/bug_s22_11_${s}_tau$t.json > $R/T_${s}_$t.log 2>&1; echo "T $s $t exit=$?"
done; done
