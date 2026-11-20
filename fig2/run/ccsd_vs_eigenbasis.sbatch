#!/bin/bash
#SBATCH --job-name=c36ccsdbasis
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# #manuscript-bug-cc:#36 (Ke 9a6828e6, fb75102f): BUG-CCSD core and basis against the exact CCSD doubles, (H2O)5 cc-pVDZ,
# six thresholds, same settings as the Fig. 2(b) series.  pytc = 19af7f2 (the commit of that series), from
# pytc_19af7f2.tar.gz, gated by checksum.
set -euo pipefail
set -x
cd /nfs/roberts/scratch/pi_tz324/kl2252/c36ccsdbasis
sha256sum -c CHECKSUMS.txt || exit 3
rm -rf pytc_pkg && tar xzf pytc_19af7f2.tar.gz
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD/pytc_pkg
R=$PWD/run_$SLURM_JOB_ID; mkdir -p $R; cd $R
hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import jax, pyscf, pytc; print('jax', jax.__version__, jax.devices(), 'pyscf', pyscf.__version__, pytc.__file__)"
$PY ../ccsd_vs_eigenbasis.py ../manifest_water_martinez.json ../full_mp2_ccsd.json
date
