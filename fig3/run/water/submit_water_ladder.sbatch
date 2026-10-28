#!/bin/bash
#SBATCH --job-name=t168_water
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Task #168: BUG-RPA rank on the Hohenstein-Martinez water clusters (H2O)_5..50
# (JCP 155, 184110 SI), cc-pVDZ, tau 1e-4 -- does linear rank hold in 3D?
#
# Same pins and controls as the published alkane ladder: fixtures from the
# generator pin 5181a66 (RHF, bare density_fit() = cc-pVDZ-JKFIT, ov-only DF),
# solver pin 076a063, arm A (tau 1e-4, aug_k 0.35, residual selection), no
# preconditioner, panel 8192.  Only the geometry gate differs (water_stage.py).
# Every rung stays below the C60 resident footprint, so the resident dataflow is
# used throughout.
#
# gpu_devel allows ONE job, so the rungs run smallest first in one job, each
# stage and solve in a FRESH process, and deliberately WITHOUT set -e: a failure
# at a large rung is preserved as that rung's result and cannot erase the rungs
# below it.

set -uo pipefail
set -x
R=/nfs/roberts/scratch/pi_tz324/kl2252/c168water
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
GEN=5181a66bd8e6af20ba8740ad7a63eb96bcb31abe
PIN=076a063
PIN_FULL=076a063ccd96b37ebbeb796afa81a3cf8c802105
MANIFEST=manifest_water_martinez.json
SIZES="${SIZES:-5 10 15 20 25 30 35 40 45 50}"

cd "$R"
sha256sum -c CHECKSUMS.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
: "${SLURM_JOB_ID:?SLURM_JOB_ID unset}"
RUN="$R/run_${SLURM_JOB_ID}"
mkdir "$RUN" || { echo RUN_DIR_EXISTS >&2; exit 3; }
mkdir "$RUN/gen" "$RUN/pin"
tar xzf "pytc_${GEN}.tar.gz" -C "$RUN/gen"
tar xzf "pytc_${PIN}.tar.gz" -C "$RUN/pin"

ARCHIVE_SHA=$(sha256sum "pytc_${PIN}.tar.gz" | awk '{print $1}')
DRIVER_SHA=$(sha256sum rpa_jax_arms_driver.py | awk '{print $1}')
CARD_SHA=$(sha256sum "$0" | awk '{print $1}')

NT="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT"
export MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE

hostname; nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used \
           --format=csv,noheader -l 30 > "$RUN/gpuutil.csv" 2>/dev/null &
GPUPROBE=$!
trap 'kill $GPUPROBE 2>/dev/null' EXIT

for N in $SIZES; do
  TAG="martinez_water_${N}"
  FIX="$RUN/fixture_${N}"
  echo "=== ${TAG} stage $(date -Is) ==="
  PYTHONPATH="$RUN/gen/pytc_pkg" JAX_PLATFORMS=cpu "$PY" water_stage.py \
      --manifest "$MANIFEST" --tag "$TAG" --generator-pin "$GEN" --fixture "$FIX" \
      > "$RUN/stage_${N}.log" 2>&1
  stage_rc=$?
  "$PY" validate_fixture.py --fixture "$FIX" --manifest "$MANIFEST" --tag "$TAG" \
      > "$FIX/validation.json" 2> "$RUN/validate_${N}.log"
  val_rc=$?
  if [ $stage_rc -ne 0 ] || [ $val_rc -ne 0 ]; then
    echo "${TAG}_FIXTURE_INVALID stage_rc=$stage_rc validate_rc=$val_rc" >&2
    tail -20 "$RUN/stage_${N}.log" >&2
    continue
  fi
  VAL_SHA=$(sha256sum "$FIX/validation.json" | awk '{print $1}')

  echo "=== ${TAG} solve $(date -Is) ==="
  JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 \
  PYTHONPATH="$RUN/pin/pytc_pkg:$R" "$PY" rpa_jax_arms_driver.py \
      --arm A --fixture "$FIX" --repeat 1 --solver-pin "$PIN_FULL" \
      --archive-sha "$ARCHIVE_SHA" --driver-sha "$DRIVER_SHA" --card-sha "$CARD_SHA" \
      --fixture-validation-sha "$VAL_SHA" \
      --preconditioner none --accepted-rank $((95 * N)) \
      --execution-mode resident --block-rows 8192 \
      --output "$RUN/${TAG}.json" > "$RUN/solve_${N}.log" 2>&1
  rc=$?
  echo "=== ${TAG} rc=$rc $(date -Is) ==="
  [ $rc -eq 0 ] && echo "${TAG}_RUNG_DONE" || { echo "RUNG_FAILED_${TAG}" >&2; tail -20 "$RUN/solve_${N}.log" >&2; }
done
echo "LADDER_END $RUN"
