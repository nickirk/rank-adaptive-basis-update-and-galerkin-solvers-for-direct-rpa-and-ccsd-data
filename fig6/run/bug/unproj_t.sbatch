#!/bin/bash
#SBATCH --job-name=t192_unpT
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
# Task #192 (Ke fb456ca1): unprojected (T) (PySCF DF (T) on t2 = U S U^T, saved orbitals) for the benzene
# dimer amplitude sets used in Fig. 6.  RECEIPTS = ':'-separated receipt paths under unproj/.
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c191
sha256sum -c --quiet CHECKSUMS.txt || exit 3
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYSCF_MAX_MEMORY=440000
export PYTHONPATH=$PWD TMPDIR=/tmp/t192_$SLURM_JOB_ID PYSCF_TMPDIR=/tmp/t192_$SLURM_JOB_ID; mkdir -p $TMPDIR
lscpu | grep "Model name"
IFS=: read -ra RS <<< "$RECEIPTS"
for r in "${RS[@]}"; do
  /home/kl2252/.conda/envs/pytc/bin/python3.13 unproj_t.py $r > ${r%.json}.unproj_t.log 2>&1; echo "$r rc=$?"
done
rm -rf $TMPDIR
