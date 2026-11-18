#!/bin/bash
#SBATCH --job-name=t7_wh200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%j.out
# Manuscript task #7 item 2 (Ke 6a73efc0): water-cluster BUG-dRPA solver timing on one H200, host-backed
# (block_rows 8192), the dataflow of the C70-C130 alkane timing panel, with the water-series settings
# (cc-pVDZ, all electrons, tau 1e-4, aug_k 0.35, residual).  Same pytc (19af7f2) and 8 CPUs for 50-100; gpu_h200 caps jobs at 6 CPUs per GPU since 2026-11-04 (threads follow -c).
# Inputs from gpu4pyscf (gpu_inputs.py) if INPUTS/inputs.json is missing.
#   sbatch -p gpu_devel --mem=250G -t 06:00:00 --export=ALL,XYZ=water_75.xyz,INPUTS=inputs_w75_gpu w_h200_timing.sbatch
#   sbatch -p gpu_h200  --mem=600G -t 2-00:00:00 --export=ALL,XYZ=water_130.xyz,INPUTS=inputs_w130_gpu,NEED_GB=700 w_h200_timing.sbatch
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
  ( C=${SLURM_CPUS_PER_TASK:-8}; export OMP_NUM_THREADS=$C MKL_NUM_THREADS=$C OPENBLAS_NUM_THREADS=$C
    export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
    export PYTHONPATH=$PWD/pytc_19af7f2/pytc_pkg:$PWD
    # Host buffers need node-local NVMe with NEED_GB free: (H2O)130 peaks near 570 GB, and gpu_h200 /tmp is a
    # 400 GB partition (SIGBUS in 30043132 and 30856229).  Prefer this GPU's /local/gpuN-nvme (3.5 TB), then any.
    D=""
    for c in /local/gpu${SLURM_JOB_GPUS:-x}-nvme /local/gpu*-nvme /tmp; do
      [ -d "$c" ] && [ "$(df --output=avail -B1G "$c" | tail -1)" -ge "${NEED_GB:-700}" ] \
        && mkdir -p "$c/wh200_${SLURM_JOB_ID}_$k" 2>/dev/null && { D=$c; break; }
    done
    [ -n "$D" ] || { echo "$B: no local disk with ${NEED_GB:-700}G free"; df -h /tmp /local/gpu*-nvme; exit 2; }
    S=$D/wh200_${SLURM_JOB_ID}_$k; echo "$B host scratch $S ($(df --output=avail -B1G $D | tail -1)G free)"
    $PY bug_rpa_water.py $X ${B}_h200_$SLURM_JOB_ID.json --scratch $S --load-inputs $PWD/$I > ${B}_h200_$SLURM_JOB_ID.log 2>&1
    rc=$?; echo "$B exit=$rc"; rm -rf $S; exit $rc ) || fail=1
done
exit ${fail:-0}
