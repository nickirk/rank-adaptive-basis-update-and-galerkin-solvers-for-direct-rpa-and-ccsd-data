#!/usr/bin/env bash
#SBATCH --job-name=rpa_cseries
#SBATCH --partition=gpu_devel
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# THE C-SERIES LADDER -- scaling, timing and energies.  Requested by Ke.
#
#   pytc          a7420aac533d0d89945215ea4e138125ece4bf66
#   working-docs  0fc2e0eceed5a20d428b8e80b168d7676d39d967
#
# This is the run task #60 was always for.  It is only possible now: on the old
# code C50 died of a device out-of-memory, and the ladder stopped at C40.  On the
# accepted content C50 completes with peak HBM 54.30 GB and BUG wall 4.93x
# faster, so the upper rungs are reachable for the first time.
#
# ONE JOB, smallest first, fresh process per rung, NO set -e.  A rung that does
# not fit is a RESULT and must not destroy the rungs below it -- and C70 is
# expected to be exactly that case.
#
# PROJECTED from the measured C50 point (peak HBM scaled on nov*r, HF on
# nov^1.79, BUG on nov*r^2):
#     C40   28 GB    C50   54 GB    C60   94 GB    C70  148 GB
# The arena at FRAC=0.90 is 135.10 GB, so C60 should fit and C70 should not.
# C70 is attempted anyway because the failure point is itself the measurement
# we want, and it costs nothing after the rungs below it are banked.
# Whole ladder projects to ~2 h against a 6 h wall.
#
# PREALLOCATE=true / FRAC=0.90 uniformly: a fixed arena at every size, so the
# allocator is not a variable across the series.  On-demand caps at 74.7% of the
# card and grows in powers of two, which would confound a scaling measurement.
#
# Geometry is the CORRECTED all-trans manifest; the driver refuses the banked
# folded-chain one on a 1,3-carbon certificate.
#
# Provenance by checksum: this cluster cannot reach the private remote.

set -uo pipefail
set -x

R=/nfs/roberts/scratch/pi_tz324/kl2252/cseries
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
PYTC_SHA=a7420aac533d0d89945215ea4e138125ece4bf66

cd "$R"
sha256sum -c CHECKSUMS.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
rm -rf pytc_pkg
tar xzf "pytc_${PYTC_SHA}.tar.gz"
[ -d pytc_pkg/pytc/solver ] || { echo BAD_ARCHIVE_LAYOUT >&2; exit 3; }

hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2

export PYTHONPATH="$R/pytc_pkg"
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export SOURCE_SHA="pytc:${PYTC_SHA}+wdocs:0fc2e0eceed5a20d428b8e80b168d7676d39d967"
export MANIFEST_SHA=$(sha256sum dev_rpa_manifest_alkane_v2.json | cut -d' ' -f1)
mkdir -p results

"$PY" -c "
import inspect, pytc.solver.low_scaling_rpa as m
assert 'memory_stats' in inspect.getsource(m), 'allocator instrumentation missing'
print('rpa-cseries-import-ok')
" || { echo IMPORT_GATE_FAILED >&2; exit 3; }

rc_any=0
for NC in 5 10 15 20 25 30 35 40 50 60 70; do
  case $NC in
    5) TAG=alkane_C5H12;;   10) TAG=alkane_C10H22;;  15) TAG=alkane_C15H32;;
    20) TAG=alkane_C20H42;; 25) TAG=alkane_C25H52;;  30) TAG=alkane_C30H62;;
    35) TAG=alkane_C35H72;; 40) TAG=alkane_C40H82;;  50) TAG=alkane_C50H102;;
    60) TAG=alkane_C60H122;; 70) TAG=alkane_C70H142;;
  esac
  echo "=== RUNG $TAG $(date -Is) ==="
  "$PY" rpa_v2_driver.py --manifest dev_rpa_manifest_alkane_v2.json \
      --tag "$TAG" --backend jax --memprof \
      --output "$R/results/${TAG}.json"
  rc=$?
  echo "=== RUNG $TAG exit=$rc ==="
  [ $rc -eq 0 ] || rc_any=1
done

echo RPA_CSERIES_DONE rc_any=$rc_any
