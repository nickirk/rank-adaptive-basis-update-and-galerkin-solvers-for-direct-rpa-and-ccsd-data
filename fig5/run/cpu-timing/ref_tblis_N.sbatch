#!/bin/bash
#SBATCH --job-name=t189_ref_tblis
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
# Every output line is prefixed with the Unix time (tstamp.py) for per-cycle wall times (Ke c3836461).
# Task #189 / Ke f0c6b308: canonical PySCF DF-CCSD with the TBLIS einsum backend for martinez_water_N, the same
# script as ref25/ref30 (61408455/54), so the canonical water series 5-30 uses one backend.  Tuning probe 61675842:
# PYSCF_TMPDIR on local NVMe /tmp (not /vast), max_memory 440 GB; thread pinning had no effect and is left unset.  --export=ALL,N=..
cd /vast/palmer/scratch/zhu/kl2252/c181probe
: "${N:?}"; echo "N=$N"
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYSCF_TBLIS=1
export PYSCF_TMPDIR=/tmp/pyscf_$SLURM_JOB_ID TMPDIR=/tmp/pyscf_$SLURM_JOB_ID PYTHONPATH=$PWD:/vast/palmer/scratch/zhu/kl2252/pytblis_pkg
mkdir -p $PYSCF_TMPDIR; df -h /tmp | tail -1
lscpu | grep "Model name"
/home/kl2252/.conda/envs/pytc/bin/python3.13 pyscf_ccsd_ref_tblis.py manifest_water_martinez.json martinez_water_$N \
  pyscf_ref_tzvp_water_${N}_tblis_$SLURM_JOB_ID.json basis/jgauss-tzp1.nw $N 440000 2>&1 \
  | /usr/bin/python3 -u tstamp.py > ref${N}_$SLURM_JOB_ID.log
echo "ref water_$N rc=${PIPESTATUS[0]}"
rm -rf $PYSCF_TMPDIR
