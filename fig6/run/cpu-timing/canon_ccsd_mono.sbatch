#!/bin/bash
#SBATCH --job-name=t189_can_mono
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
# Every output line is prefixed with the Unix time (tstamp.py) for per-cycle wall times (Ke c3836461).
# Task #189 / Ke 6dc1abc7: canonical PySCF DF-CCSD for one PD monomer in the CP dimer basis, same node type and
# script as the canonical aQZ dimer (canon_ccsd_stage.sbatch, stage ccsd).  --export=ALL,SYS=s22_11_A@aug-cc-pvqz
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c189speed
sha256sum -c --quiet CHECKSUMS.txt || exit 3
: "${SYS:?}"; echo "SYS=$SYS"
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYTHONPATH=$PWD
export PYSCF_TMPDIR=/tmp/pyscf_$SLURM_JOB_ID TMPDIR=/tmp/pyscf_$SLURM_JOB_ID; mkdir -p $TMPDIR; df -h /tmp | tail -1
lscpu | grep "Model name"
O=canon_ccsd_${SYS/@/_}.$SLURM_JOB_ID
/home/kl2252/.conda/envs/pytc/bin/python3.13 pyscf_ccsd_t_ref.py $SYS $O.json --max-memory 440000 --stage ccsd \
    --amps $O.amps.npz 2>&1 | /usr/bin/python3 -u tstamp.py > $O.log
rc=${PIPESTATUS[0]}; echo "canon ccsd $SYS rc=$rc"; rm -rf $TMPDIR; exit $rc
