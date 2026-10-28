#!/bin/bash
#SBATCH --job-name=cocu_scf
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# SCF of the CO/Cu triad, in order co, cu, co_cu (co_cu starts from the two fragment densities).
# Grace bigmem: 3x3 300G (~1 h), 4x4 800G (~5 h; 148 GB cderi, 80 GB saved B per metal).
#   sbatch -p bigmem --mem=800G -t 24:00:00 --export=ALL,COCU=<this dir>,PY=<python>,PYTC=<pytc root>,RUN_DIR=<dir>,N=4 scf.sbatch
set -euo pipefail
: "${COCU:?}" "${PY:?}" "${PYTC:?}" "${RUN_DIR:?}" "${N:?}"
GEOM="atop${N}x${N}_surf+mol"
mkdir -p "$RUN_DIR" && cd "$RUN_DIR"
[ -e "$GEOM.xyz" ] || "$PY" "$COCU/geometry.py" "$N" "$COCU/data/atop_surf+mol"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYSCF_MAX_MEMORY="${PYSCF_MAX_MEMORY:-600000}" PYTHONPATH="$COCU:$PYTC" TMPDIR="$PWD/tmp" PYSCF_TMPDIR="$PWD/tmp"
mkdir -p tmp
for S in ${SYSTEMS:-co cu co_cu}; do
  F=""; [ "$S" = co_cu ] && F=--fragments
  "$PY" "$COCU/cocu.py" scf "$S" "$GEOM" $F > "scf_$S.log" 2>&1
done
