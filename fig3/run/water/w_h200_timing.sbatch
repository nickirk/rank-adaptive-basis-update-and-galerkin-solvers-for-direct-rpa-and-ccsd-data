#!/bin/bash
#SBATCH --job-name=t7_wh200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%j.out
# Manuscript task #7 item 2 (Ke 6a73efc0): water-cluster BUG-dRPA solver timing on one H200, host-backed
# (block_rows 8192), the dataflow of the C70-C130 alkane timing panel, with the water-series settings
# (cc-pVDZ, all electrons, tau 1e-4, aug_k 0.35, residual).  Same pytc (19af7f2) and 8 CPUs for every size.
# Inputs from gpu4pyscf (gpu_inputs.py) if INPUTS/inputs.json is missing.
#   sbatch -p gpu_devel --mem=250G -t 06:00:00 --export=ALL,XYZ=water_75.xyz,INPUTS=inputs_w75_gpu w_h200_timing.sbatch
#   sbatch -p gpu_h200  --mem=600G -t 2-00:00:00 --export=ALL,XYZ=water_130.xyz,INPUTS=inputs_w130_gpu w_h200_timing.sbatch
set -uo pipefail
: "${XYZ:?}" "${INPUTS:?}"
cd /nfs/roberts/scratch/pi_tz324/kl2252/c182b
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# XYZ / INPUTS may be colon-separated lists (gpu_devel allows one job per user): sizes run in order.
IFS=: read -ra XS <<< "$XYZ"; IFS=: read -ra IS <<< "$INPUTS"
G=/home/kl2252/.conda/envs/gpu4pyscf; PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
for k in "${!XS[@]}"; do
  X=${XS[$k]}; I=${IS[$k]}; B=$(basename $X .xyz)
  if [ ! -f $I/inputs.json ]; then
    ( export LD_LIBRARY_PATH=$(ls -d $G/lib/python3.13/site-packages/nvidia/*/lib | paste -sd:):${LD_LIBRARY_PATH:-} OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
      $G/bin/python gpu_inputs.py $X $I > ${I}_$SLURM_JOB_ID.log 2>&1 ) || { echo "$B inputs failed"; exit 1; }
    echo "$B inputs: $(grep 'B rows' ${I}_$SLURM_JOB_ID.log | tail -1)"
  fi
  ( export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
    export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
    export PYTHONPATH=$PWD/pytc_19af7f2/pytc_pkg:$PWD
    S=/tmp/wh200_${SLURM_JOB_ID}_$k; mkdir -p $S
    $PY bug_rpa_water.py $X ${B}_h200_$SLURM_JOB_ID.json --scratch $S --load-inputs $PWD/$I > ${B}_h200_$SLURM_JOB_ID.log 2>&1
    echo "$B exit=$?"; rm -rf $S )
done
