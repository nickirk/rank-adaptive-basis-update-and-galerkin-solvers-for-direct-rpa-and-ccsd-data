#!/bin/bash
#SBATCH --job-name=t182_fcdmft
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# One fcdmft dRPA reference per cluster (Grace):
#   sbatch -p pi_zhu --mem=350G -t 2-00:00:00 --export=ALL,N=100,PY=..,DRV=<this dir>,FCDMFT=..,FCDMFT_DEPS=..,MPI_LIB=..,RUN_DIR=.. [OUTCORE=1] water_fcdmft_ref.sbatch
set -euo pipefail
: "${N:?}" "${PY:?}" "${DRV:?}" "${FCDMFT:?}" "${FCDMFT_DEPS:?}" "${MPI_LIB:?}" "${RUN_DIR:?}"
cd "$RUN_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYSCF_MAX_MEMORY=$(( SLURM_MEM_PER_NODE * 9 / 10 )) PYSCF_TMPDIR="$RUN_DIR/tmp_${SLURM_JOB_ID}"
mkdir -p "$PYSCF_TMPDIR"
export PYTHONPATH="$DRV:$FCDMFT:$FCDMFT_DEPS" LD_LIBRARY_PATH="$MPI_LIB:${LD_LIBRARY_PATH:-}"
"$PY" "$DRV/water_fcdmft_ref.py" "$DRV/water_${N}.xyz" "fcdmft_water_${N}_${SLURM_JOB_ID}.json" --nw "${NW:-40,60}" \
  ${OUTCORE:+--outcore} > "fcdmft_water_${N}_${SLURM_JOB_ID}.log" 2>&1
rm -rf "$PYSCF_TMPDIR"
