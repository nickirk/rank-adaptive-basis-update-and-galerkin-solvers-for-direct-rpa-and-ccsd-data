#!/bin/bash
#SBATCH --job-name=t189_canT
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
# Task #189 B1/B2: canonical PySCF DF-CCSD(T) for the PD dimer on the same node type.  --export=ALL[,BAS=aug-cc-pvtz|aug-cc-pvqz]
# PySCF temp files (incl. the (T) vvop array, ~0.8 TB at aQZ) on the node's local bigtmp /tmp.
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c189speed
sha256sum -c --quiet CHECKSUMS.txt || exit 3
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD
BAS=${BAS:-aug-cc-pvtz}; export PYSCF_TMPDIR=/tmp/pyscf_$SLURM_JOB_ID TMPDIR=/tmp/pyscf_$SLURM_JOB_ID; mkdir -p $TMPDIR; df -h /tmp | tail -1
lscpu | grep "Model name"
/home/kl2252/.conda/envs/pytc/bin/python3.13 pyscf_ccsd_t_ref.py s22_11_dimer@$BAS canon_t_${BAS}_dimer.$SLURM_JOB_ID.json --max-memory 440000 > canon_t_${BAS}_dimer.$SLURM_JOB_ID.log 2>&1
echo "canon (T) $BAS rc=$?"; rm -rf $TMPDIR
