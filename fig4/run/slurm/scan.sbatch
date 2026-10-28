#!/bin/bash
#SBATCH --job-name=cocu_scan
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# BUG-RPA scan of one saved state.  One job per expensive threshold: Grace bigmem caps jobs at 24 h.
# 3x3 metal, 24 cores, relative tau: 0.01 35 min, 0.003 1.6 h, 0.001 3.9 h, 0.0003 8.5-10.7 h; peak RSS ~220 GB.
#   sbatch -p bigmem --mem=300G -t 12:00:00 --export=ALL,COCU=..,PY=..,PYTC=..,RUN_DIR=..,SYSTEM=cu_smeared,RULE=relative,TAUS="0.01",TAG=rel01[,ACCEPT=..][,REFERENCE="400:0.005"] scan.sbatch
set -euo pipefail
: "${COCU:?}" "${PY:?}" "${PYTC:?}" "${RUN_DIR:?}" "${SYSTEM:?}" "${TAUS:?}" "${TAG:?}"
cd "$RUN_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONPATH="$COCU:$PYTC"
"$PY" "$COCU/scan.py" "$SYSTEM.npz" "scan_${SYSTEM}_${TAG}_${SLURM_JOB_ID}.json" --rule "${RULE:-relative}" --tau $TAUS \
    ${REFERENCE:+--reference $REFERENCE} ${ACCEPT:+--accept "$ACCEPT"} > "scan_${SYSTEM}_${TAG}_${SLURM_JOB_ID}.log" 2>&1
