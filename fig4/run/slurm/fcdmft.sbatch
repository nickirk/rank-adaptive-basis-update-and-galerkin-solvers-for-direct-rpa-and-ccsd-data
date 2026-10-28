#!/bin/bash
#SBATCH --job-name=cocu_fcdmft
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# Exact fcdmft RPA reference for each system of the triad (3x3: ~35 min per metal at 100 points, 24 cores).
#   sbatch -p bigmem --mem=300G -t 6:00:00 --export=ALL,COCU=..,PY=..,PYTC=..,FCDMFT=<fcdmft source>,FCDMFT_DEPS=<mpi4py>,MPI_LIB=<libmpi dir>,RUN_DIR=..[,ACCEPT=..] fcdmft.sbatch
set -euo pipefail
: "${COCU:?}" "${PY:?}" "${PYTC:?}" "${FCDMFT:?}" "${FCDMFT_DEPS:?}" "${MPI_LIB:?}" "${RUN_DIR:?}"
cd "$RUN_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONPATH="$COCU:$PYTC:$FCDMFT:$FCDMFT_DEPS" LD_LIBRARY_PATH="$MPI_LIB:${LD_LIBRARY_PATH:-}"
for S in ${SYSTEMS:-co_smeared cu_smeared co_cu_smeared}; do
  "$PY" "$COCU/fcdmft_ref.py" "$S.npz" "fcdmft_${S}_${SLURM_JOB_ID}.json" ${ACCEPT:+--accept "$ACCEPT"} > "fcdmft_${S}_${SLURM_JOB_ID}.log" 2>&1
done
