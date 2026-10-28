#!/bin/bash
#SBATCH --job-name=t189_can_ccsd
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
# Task #189 B2: canonical PySCF DF-CCSD(T) for the PD dimer split into two jobs on the same node type
# (stage ccsd saves t1/t2 + orbitals to AMPS; stage t times ao2mo + (T) from them).  --export=ALL,BAS=..,AMPS=..
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c189speed
sha256sum -c --quiet CHECKSUMS.txt || exit 3
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD
BAS=${BAS:-aug-cc-pvqz}; : "${AMPS:?}"
export PYSCF_TMPDIR=/tmp/pyscf_$SLURM_JOB_ID TMPDIR=/tmp/pyscf_$SLURM_JOB_ID; mkdir -p $TMPDIR; df -h /tmp | tail -1
lscpu | grep "Model name"
/home/kl2252/.conda/envs/pytc/bin/python3.13 pyscf_ccsd_t_ref.py s22_11_dimer@$BAS canon_ccsd_${BAS}_dimer.$SLURM_JOB_ID.json \
    --max-memory 440000 --stage ccsd --amps $AMPS > canon_ccsd_${BAS}_dimer.$SLURM_JOB_ID.log 2>&1
rc=$?; echo "canon ccsd $BAS rc=$rc"; rm -rf $TMPDIR; exit $rc
