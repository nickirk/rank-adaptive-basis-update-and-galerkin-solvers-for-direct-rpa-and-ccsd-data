#!/bin/bash
#SBATCH --job-name=alk_fcdmft
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# One fcdmft dRPA reference per chain length:
#   sbatch -p pi_zhu --mem=350G -t 2-00:00:00 --export=ALL,NC=20,PY=..,DRV=<this dir>,MANIFEST=<rpa-scaling dir>,FCDMFT=..,FCDMFT_DEPS=..,MPI_LIB=..,RUN_DIR=.. alkane_ref.sbatch
set -euo pipefail
: "${NC:?}" "${PY:?}" "${DRV:?}" "${MANIFEST:?}" "${FCDMFT:?}" "${FCDMFT_DEPS:?}" "${MPI_LIB:?}" "${RUN_DIR:?}"
cd "$RUN_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYSCF_MAX_MEMORY=$(( SLURM_MEM_PER_NODE * 9 / 10 )) PYSCF_TMPDIR="$RUN_DIR/tmp"
mkdir -p "$PYSCF_TMPDIR"
export PYTHONPATH="$DRV:$MANIFEST:$FCDMFT:$FCDMFT_DEPS" LD_LIBRARY_PATH="$MPI_LIB:${LD_LIBRARY_PATH:-}"
REC="$MANIFEST/alkane_C${NC}H$(( 2 * NC + 2 )).json"
"$PY" "$DRV/alkane_fcdmft_ref.py" "$NC" "fcdmft_C${NC}_${SLURM_JOB_ID}.json" --nw "${NW:-40,80}" \
  $( [ -f "$REC" ] && echo --bug-record "$REC" ) ${OUTCORE:+--outcore} ${MEMFRAC:+--memfrac "$MEMFRAC"} > "fcdmft_C${NC}_${SLURM_JOB_ID}.log" 2>&1
