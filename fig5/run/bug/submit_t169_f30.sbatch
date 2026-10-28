#!/bin/bash
#SBATCH --job-name=t169_f30
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Task #169: TZVP series point 30 waters with the folded X (e85c833), full solve on gpu_h200
# (Ke 2026-09-28 7e9729bd; replaces the pre-fold 30w repeat 27745939).
# pytc e85c833 staged from an archive.
# Fresh process per point, smallest first, no set -e.

set -uo pipefail
set -x
R=/nfs/roberts/scratch/pi_tz324/kl2252/c169ccsd
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
cd "$R"
sha256sum -c CHECKSUMS_fold.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
: "${SLURM_JOB_ID:?}"
RUN="$R/prof_${SLURM_JOB_ID}"
mkdir "$RUN" || exit 3
tar xzf pytc_e85c833.tar.gz -C "$RUN"
cp profile_bugccsd_e85c833.py "$RUN/profile_bugccsd.py"  # frozen per job
SRC=$(sha256sum pytc_e85c833.tar.gz | awk "{print \$1}")
NT="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT"
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0  # autotuner candidate faults (CUDA illegal address), 2026-09-26
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 15 > "$RUN/gpuutil.csv" 2>/dev/null &
PROBE=$!; trap 'kill $PROBE 2>/dev/null' EXIT

run() {  # N MAXITER QUADRATIC TOL [extra solver flags]
  echo "=== water_$1 maxiter=$2 $(date -Is) ==="
  PYTHONPATH="$RUN/pytc_pkg" "$PY" "$RUN/profile_bugccsd.py" manifest_water_martinez.json \
      "martinez_water_$1" "$RUN/water_$1_$3_$4_it$2.json" --repo "$RUN/pytc_pkg" --maxiter "$2" --source "pytc e85c833 sha256 $SRC" \
      --quadratic "$3" --tol "$4" "${@:5}" > "$RUN/water_$1_$3_$4_it$2.log" 2>&1
  echo "=== water_$1 rc=$? $(date -Is) ==="
}
# Ke 2026-09-28 7e9729bd: measured 30-water numbers with the folded operator.
F="--damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --basis-file basis/jgauss-tzp1.nw --frozen per-water"
run 30 45 host 3e-3 --quadratic-block 8 $F
echo PROFILE_END "$RUN"
