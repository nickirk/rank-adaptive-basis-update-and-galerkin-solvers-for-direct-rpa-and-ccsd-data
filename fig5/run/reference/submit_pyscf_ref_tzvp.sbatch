#!/bin/bash
#SBATCH --job-name=t169_ref_tzvp
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Task #169: PySCF DF-CCSD references in the RR-CCSD reference setup: jgauss-tzp1 (TZVP), frozen O 1s.
set -uo pipefail
set -x
cd /nfs/roberts/scratch/pi_tz324/kl2252/c169ccsd
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYSCF_TMPDIR=$PWD
for N in ${SIZES:-10}; do
  echo "=== water_$N $(date -Is) ==="
  "$PY" pyscf_ccsd_ref.py manifest_water_martinez.json martinez_water_$N pyscf_ref_tzvp_water_$N.json basis/jgauss-tzp1.nw $N > pyscf_ref_tzvp_water_$N.log 2>&1
  echo "=== rc=$? $(date -Is) ==="
done
