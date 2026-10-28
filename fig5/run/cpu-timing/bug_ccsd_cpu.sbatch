#!/bin/bash
#SBATCH --job-name=t189_bug
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
# Task #189 A1: BUG-CCSD on one 48-core Sapphire Rapids 6442Y node, CPU NumPy/BLAS path (pytc d5a8bab, local; Ke 26b7ecac),
# water_N TZVP (jgauss-tzp1), O 1s frozen, tau 3e-3.  --quadratic device, block 16 (tuning probe 61675842: 10% faster per
# iteration than the host/8 GPU-memory setting of the first 10/15/20 runs).  --export=ALL,N=..
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c189speed
sha256sum -c --quiet CHECKSUMS.txt || exit 3
echo "N=$N QMODE=${QMODE:-device} QBLOCK=${QBLOCK:-16}"
RUN=bug_${N}_$SLURM_JOB_ID; mkdir -p $RUN && tar xzf pytc_d5a8bab.tar.gz -C $RUN
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48
export PYTC_BUG_HOST_BLAS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
lscpu | grep "Model name"
SRC=$(sha256sum pytc_d5a8bab.tar.gz | awk '{print $1}')
F="--damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --basis-file jgauss-tzp1.nw --frozen per-water"
PYTHONPATH=$RUN/pytc_pkg /home/kl2252/.conda/envs/pytc/bin/python3.13 profile_bugccsd_main.py manifest_water_martinez.json \
  martinez_water_$N $RUN/water_$N.json --repo $RUN/pytc_pkg --maxiter 45 --source "pytc d5a8bab sha256 $SRC" \
  --quadratic ${QMODE:-device} --quadratic-block ${QBLOCK:-16} --tol 3e-3 $F > $RUN/water_$N.log 2>&1
echo "water_$N rc=$?"
