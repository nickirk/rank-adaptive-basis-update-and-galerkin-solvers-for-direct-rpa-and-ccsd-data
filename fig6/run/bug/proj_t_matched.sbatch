#!/bin/bash
#SBATCH --job-name=t192_projT
#SBATCH --partition=pi_zhu
#SBATCH --constraint=6442Y
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
# Task #192 / manuscript task #9 (Alice de99fdfe): projected BUG-(T) on the SAME amplitude sets as the unprojected
# (T) rows, for T-shaped aDZ 1e-2 / 3e-3 (the Fig. 6 receipts of Bouchet run 28746728 saved no orbitals, so their
# unprojected (T) used the orbital-carrying rerun amps_28772514).  Copies under projT/ (receipts are rewritten
# by t_from_amps.py); controls: PD aDZ 1e-2 A and dimer, whose projected e_t is in benzene-dimer.json.
set -uo pipefail
# pytc adf0f56 (the code of the original projected BUG-(T) receipts) must be on PYTHONPATH; without it an old
# ~/src/pytc install is imported and every run dies on import (first submission 61646073/61657137).
cd /vast/palmer/scratch/zhu/kl2252/c191
sha256sum -c --quiet CHECKSUMS.txt || exit 3
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 PYTHONUNBUFFERED=1 PYSCF_MAX_MEMORY=440000
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
mkdir -p pytc_projT && [ -d pytc_projT/pytc_pkg ] || tar xzf pytc_adf0f56.tar.gz -C pytc_projT
export PYTHONPATH=$PWD/pytc_projT/pytc_pkg:$PWD TMPDIR=/tmp/t192p_$SLURM_JOB_ID PYSCF_TMPDIR=/tmp/t192p_$SLURM_JOB_ID; mkdir -p $TMPDIR
lscpu | grep "Model name"
mkdir -p projT/ts_adz projT/pd_adz
for s in A B dimer; do for t in 0.01 0.003; do
  cp -n unproj/ts_adz/bug_s22_20_${s}_tau$t.{json,amps.npz} projT/ts_adz/; done; done
for s in A dimer; do cp -n unproj/pd_adz/bug_s22_11_${s}_tau0.01.{json,amps.npz} projT/pd_adz/; done
for r in projT/pd_adz/bug_s22_11_A_tau0.01.json projT/ts_adz/*.json projT/pd_adz/bug_s22_11_dimer_tau0.01.json; do
  /home/kl2252/.conda/envs/pytc/bin/python3.13 t_from_amps.py $r > ${r%.json}.projT.log 2>&1; echo "$r rc=$?"
done
rm -rf $TMPDIR
