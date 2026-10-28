#!/bin/bash
#SBATCH --job-name=t184_ref
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --output=%x-%j.out
# Task #184 canonical DF-MP2/CCSD/(T), one system per job (Grace):
#   sbatch -p pi_zhu --mem=300G -t 2-00:00:00 --export=ALL,SYS=water_15 pyscf_ref.sbatch
set -euo pipefail
: "${SYS:?}"
cd /vast/palmer/scratch/zhu/kl2252/c184ref
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYSCF_TMPDIR=$PWD/tmp_$SLURM_JOB_ID PYTHONPATH=$PWD
mkdir -p $PYSCF_TMPDIR
/home/kl2252/.conda/envs/pytc/bin/python pyscf_ccsd_t_ref.py $SYS ref_${SYS}_${SLURM_JOB_ID}.json \
  --max-memory $(( SLURM_MEM_PER_NODE * 85 / 100 )) ${MP2ONLY:+--mp2-only} > ref_${SYS}_${SLURM_JOB_ID}.log 2>&1
rm -rf $PYSCF_TMPDIR
