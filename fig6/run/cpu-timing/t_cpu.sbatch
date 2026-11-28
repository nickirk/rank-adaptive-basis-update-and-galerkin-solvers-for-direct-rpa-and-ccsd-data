#!/bin/bash
#SBATCH --job-name=t189_T
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
# Task #189 B1: BUG-(T) on one 48-core Sapphire Rapids 6442Y node from saved PD aug-cc-pVTZ dimer amplitudes
# (Bouchet atzT_tight / aqzD, pytc adf0f56 + ccsd_t scripts as used for the GPU runs).
#   --export=ALL,TAU=0.001|0.0003|0.003,STREAM=0|1[,BAS=atz|aqz]
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c189speed
sha256sum -c --quiet CHECKSUMS.txt || exit 3
BAS=${BAS:-atz}
RUN=T_${BAS}_${TAU}_$SLURM_JOB_ID; mkdir -p $RUN && tar xzf pytc_adf0f56.tar.gz -C $RUN
cp $BAS/bug_s22_11_dimer_${BAS}_tau$TAU.json $BAS/bug_s22_11_dimer_${BAS}_tau$TAU.amps.npz $RUN/
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYTC_T_COPY_THREADS=12
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD/$RUN/pytc_pkg:$PWD PYTC_HOST_SCRATCH=/tmp/pytc_t_$SLURM_JOB_ID
mkdir -p $PYTC_HOST_SCRATCH; df -h /tmp | tail -1; lscpu | grep "Model name"
X=""; [ "${STREAM:-0}" = 1 ] && X="--stream"
/home/kl2252/.conda/envs/pytc/bin/python3.13 t_from_amps.py $RUN/bug_s22_11_dimer_${BAS}_tau$TAU.json $X > $RUN/T.log 2>&1
echo "T $TAU rc=$?"; rm -rf $PYTC_HOST_SCRATCH
