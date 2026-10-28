#!/bin/bash
#SBATCH --job-name=t192_projT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out
# Projected BUG-(T) (t_from_amps.py, CPU JAX) on amplitude sets that already carry an unprojected (T), so both
# triples evaluations use the same amplitudes.  SETS = ':'-separated receipt paths (under c191); each is copied with
# its .amps.npz into projT/<parent dir>/ (t_from_amps.py rewrites the receipt it is given).
set -uo pipefail
# pytc adf0f56 (the code of the original projected BUG-(T) receipts) must be on PYTHONPATH; without it an old
# ~/src/pytc install is imported and every run dies on import (first submission 61646073/61657137).
cd /vast/palmer/scratch/zhu/kl2252/c191
sha256sum -c --quiet CHECKSUMS.txt || exit 3
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 PYTHONUNBUFFERED=1 PYSCF_MAX_MEMORY=160000
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
mkdir -p pytc_projT && [ -d pytc_projT/pytc_pkg ] || tar xzf pytc_adf0f56.tar.gz -C pytc_projT
export PYTHONPATH=$PWD/pytc_projT/pytc_pkg:$PWD TMPDIR=/tmp/t192q_$SLURM_JOB_ID PYSCF_TMPDIR=/tmp/t192q_$SLURM_JOB_ID; mkdir -p $TMPDIR
IFS=: read -ra RS <<< "$SETS"
for r in "${RS[@]}"; do
  d=projT/$(basename $(dirname $r)); mkdir -p $d
  cp -n ${r%.json}.json ${r%.json}.amps.npz $d/
  q=$d/$(basename $r)
  /home/kl2252/.conda/envs/pytc/bin/python3.13 t_from_amps.py $q > ${q%.json}.projT.log 2>&1; echo "$q rc=$?"
done
rm -rf $TMPDIR
