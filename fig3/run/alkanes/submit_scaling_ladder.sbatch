#!/usr/bin/env bash
#SBATCH --job-name=t81_scaling
#SBATCH --partition=gpu_h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Task #81 -- the C70/C80/C90/C100 scaling ladder on head 076a063.
#
# ONE dataflow at all four rungs: explicit host-backed, fixed panel 8192, same
# controls. Three different modes cannot form one scaling series -- the
# exponent would measure the implementations, not the algorithm.
#
# 512 GB host: C100 needs 272.4 GiB of host arrays. At 256G the job would clear
# every HBM gate and then be OOM-killed on the host.
#
# Partition gpu_h200, not gpu_devel: part_gpu_devel caps mem at 256G PER USER,
# so it structurally cannot run C100 whatever the node has. gpu_h200 is an
# ordinary (non-priority) h200 partition with a 2-day wall and no per-user
# memory cap. priority_gpu is never used.
#
# Append-only, job-ID-scoped. A failed rung is preserved and the ladder stops:
# a larger rung after a failure would be uninterpretable.

set -uo pipefail
set -x
R=/nfs/roberts/scratch/pi_tz324/kl2252/t81scaling
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
PIN=076a063
PIN_FULL=076a063ccd96b37ebbeb796afa81a3cf8c802105

cd "$R"
sha256sum -c CHECKSUMS.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
: "${SLURM_JOB_ID:?SLURM_JOB_ID unset}"
OUT="$R/results_${SLURM_JOB_ID}"; PIN_DIR="$R/pin_${SLURM_JOB_ID}"
mkdir "$OUT"     || { echo OUTPUT_DIR_EXISTS >&2; exit 3; }
mkdir "$PIN_DIR" || { echo PIN_DIR_EXISTS >&2; exit 3; }
tar xzf "pytc_${PIN}.tar.gz" -C "$PIN_DIR"

ARCHIVE_SHA=$(sha256sum "pytc_${PIN}.tar.gz" | awk "{print \$1}")
DRIVER_SHA=$(sha256sum rpa_jax_arms_driver.py | awk "{print \$1}")
CARD_SHA=$(sha256sum "$0" | awk "{print \$1}")
for v in ARCHIVE_SHA DRIVER_SHA CARD_SHA; do
  eval "val=\$$v"; [ -n "$val" ] || { echo "PROVENANCE_EMPTY: $v" >&2; exit 3; }
  echo "$v=$val"
done

hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export PP="$PIN_DIR/pytc_pkg:$R"

PYTHONPATH="$PP" "$PY" -c "
import importlib.util as u, sys
for m in ('rpa_jax_arms_driver','residual_check','memanalysis_hostbacked_c100'):
    if u.find_spec(m) is None: print('MISSING '+m, file=sys.stderr); raise SystemExit(1)
from pytc.solver.low_scaling_rpa import BUILT_MODES
assert 'host-backed' in BUILT_MODES, 'pin lacks the host-backed dataflow'
print('preflight-ok', BUILT_MODES)" || { echo PREFLIGHT_FAILED >&2; exit 3; }

# C100 kernel memory analysis BEFORE any solve, failing closed (exit 6)
PYTHONPATH="$PP" "$PY" memanalysis_hostbacked_c100.py \
    --nov 805609 --naux 11646 --rank 11890 --aug-rank 16883 --ksel 4820 \
    --panel 8192 --nocc 401 --nvir 2009 \
    --arena-bytes 135098888709 --host-bytes-limit 549755813888 \
    --label "C100 host-backed kernels on H200" \
    --output "$OUT/memanalysis_c100_h200.json"
rc=$?; echo "memanalysis rc=$rc"
[ "$rc" -eq 0 ] || { echo KERNEL_LEDGER_FAILED >&2; exit 6; }

run () {   # $1 = rung label, $2 = fixture path, $3 = accepted rank hint
  echo "=== rung $1 $(date -Is) ==="
  PYTHONPATH="$PP" "$PY" rpa_jax_arms_driver.py \
      --arm A --fixture "$2" --repeat 1 --solver-pin "$PIN_FULL" \
      --archive-sha "$ARCHIVE_SHA" --driver-sha "$DRIVER_SHA" \
      --card-sha "$CARD_SHA" \
      --preconditioner none --accepted-rank "$3" \
      --execution-mode host-backed --block-rows 8192 \
      --output "$OUT/$1.json"
  rc=$?; echo "=== rung $1 rc=$rc ==="
  [ "$rc" -eq 0 ] || { echo "LADDER_STOPPED_AT_$1" >&2; exit "$rc"; }
}

F=/nfs/roberts/scratch/pi_tz324/kl2252
run C70  "$F/c70/fixture_c70"                      7924
run C80  "$F/c81fixtures/fixture_C80_23508277"     9050
run C90  "$F/c81fixtures/fixture_C90_23527803"    10180
run C100 "$F/c81fixtures/fixture_C100_23527804"   11890

echo SCALING_LADDER_DONE
