#!/bin/bash
#SBATCH --job-name=t189_loose
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
# Task #189 / Ke 6dc1abc7: loose-tau BUG-CCSD interaction energies, PD benzene dimer (S22 #11, CP dimer basis,
# frozen core), on one 48-core 6442Y node: driver as the tau = 1e-3 timing points, but the CPU NumPy/BLAS path (pytc d5a8bab, local; Ke 26b7ecac)
# (bug_ccsd_pd_cpu.sbatch), but with the driver default --quadratic device, block 16 (tuning probe 61675842: 10% faster
# per iteration than host/8 on CPU, where host and device share memory).  Systems run one after another; each writes its own receipt
# with wall_ccsd_s.  --export=ALL,SUF=<''|@aug-cc-pvtz|@aug-cc-pvqz>,TAG=<adz|atz|aqz>,TAU=<1e-2|3e-3>
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c189speed
sha256sum -c --quiet CHECKSUMS.txt || exit 3
: "${TAG:?}" "${TAU:?}"; SUF=${SUF:-}
echo "TAG=$TAG TAU=$TAU SUF=$SUF"
RUN=loose_${TAG}_${TAU}_$SLURM_JOB_ID; mkdir -p $RUN && tar xzf pytc_d5a8bab.tar.gz -C $RUN
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48
export PYTC_BUG_HOST_BLAS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD/$RUN/pytc_pkg:$PWD
lscpu | grep "Model name"
for s in dimer A B; do
  P=$RUN/bug_s22_11_${s}_$TAG
  /home/kl2252/.conda/envs/pytc/bin/python3.13 bug_ccsd_t.py s22_11_${s}$SUF $P --tau $TAU --no-t \
      > $P.log 2>&1
  echo "bug ccsd $s $TAG $TAU rc=$?"
done
