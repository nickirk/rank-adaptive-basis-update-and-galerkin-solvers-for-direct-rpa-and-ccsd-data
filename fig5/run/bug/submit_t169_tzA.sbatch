#!/bin/bash
#SBATCH --job-name=t169_tzA
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Task #169: where does a BUG-CCSD iteration spend its time?  A few outer
# RR-CCSD reference setup (Ke 2026-09-26 93bf12b4/e85821c6): TZVP (jgauss-tzp1, sph), frozen O 1s, tau 3e-3, latest code 5acdbdc; waters 5-25.
# JAX-compiled factorized kernels, pytc 5acdbdc staged from an archive.
# Fresh process per point, smallest first, no set -e.

set -uo pipefail
set -x
R=/nfs/roberts/scratch/pi_tz324/kl2252/c169ccsd
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
cd "$R"
sha256sum -c CHECKSUMS_tzvp.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
: "${SLURM_JOB_ID:?}"
RUN="$R/prof_${SLURM_JOB_ID}"
mkdir "$RUN" || exit 3
tar xzf pytc_5acdbdc.tar.gz -C "$RUN"
cp profile_bugccsd_5acdbdc_tzvp.py "$RUN/profile_bugccsd.py"  # frozen per job
SRC=$(sha256sum pytc_5acdbdc.tar.gz | awk "{print \$1}")
NT="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT"
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONFAULTHANDLER=1 XLA_FLAGS=--xla_gpu_autotune_level=0  # autotuner candidate faults (CUDA illegal address), 2026-09-26
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 15 > "$RUN/gpuutil.csv" 2>/dev/null &
PROBE=$!; trap 'kill $PROBE 2>/dev/null' EXIT

run() {  # N CONFIG MAXITER QUADRATIC TOL [extra solver flags]
  echo "=== water_$1 $2 maxiter=$3 $(date -Is) ==="
  PYTHONPATH="$RUN/pytc_pkg" "$PY" "$RUN/profile_bugccsd.py" manifest_water_martinez.json \
      "martinez_water_$1" "$2" "$RUN/water_$1_$2_$4_${5:-1e-4}_it$3.json" --repo "$RUN/pytc_pkg" --maxiter "$3" --source "pytc 5acdbdc sha256 $SRC" \
      --quadratic "$4" --tol "${5:-1e-4}" "${@:6}" > "$RUN/water_$1_$2_$4_${5:-1e-4}_it$3.log" 2>&1
  echo "=== water_$1 $2 rc=$? $(date -Is) ==="
}
# GPU path only (Ke 2026-09-22: the NumPy kernels serve no production purpose;
# the compiled run's own kernel_times already show what still runs on the host).
run 5 compiled 45 device 3e-3 --damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --projected-remeasurement --basis-file basis/jgauss-tzp1.nw --frozen per-water
run 10 compiled 45 device 3e-3 --damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --projected-remeasurement --basis-file basis/jgauss-tzp1.nw --frozen per-water
run 15 compiled 45 device 3e-3 --damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --projected-remeasurement --basis-file basis/jgauss-tzp1.nw --frozen per-water
run 20 compiled 45 device 3e-3 --damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --projected-remeasurement --basis-file basis/jgauss-tzp1.nw --frozen per-water
run 25 compiled 45 host 3e-3 --quadratic-block 8 --damp 1.0 --aug-precond jacobi --aug-warmup --aug-sel svd --aug-k 32 --projected-remeasurement --basis-file basis/jgauss-tzp1.nw --frozen per-water
echo PROFILE_END "$RUN"
