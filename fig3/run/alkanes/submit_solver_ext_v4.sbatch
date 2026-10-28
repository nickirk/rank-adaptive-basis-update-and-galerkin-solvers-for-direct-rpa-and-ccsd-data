#!/bin/bash
#SBATCH --job-name=c81x_solve
#SBATCH --partition=gpu_h200
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Solver rung for the C110-C140 extension of task #81.
# --mem, --time, --job-name per-rung on the command line; NRUNG and FIXDIR
# arrive in the environment.  FIXDIR is built from the fixture job's ID, which
# is known at submit time because this job is chained --dependency=afterok.
#
# CONTROLS ARE IDENTICAL TO THE BANKED C70-C100 RUNGS -- same pin, same
# preconditioner, same execution mode, same panel.  A different panel or mode
# here would confound the scaling measurement with a policy change, and the
# exponent would stop meaning anything.

set -uo pipefail
set -x
R=/nfs/roberts/scratch/pi_tz324/kl2252/c81ext
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
PIN=076a063
PIN_FULL=076a063ccd96b37ebbeb796afa81a3cf8c802105
: "${NRUNG:?NRUNG unset}"
: "${FIXDIR:?FIXDIR unset}"

cd "$R"
sha256sum -c CHECKSUMS.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
: "${SLURM_JOB_ID:?SLURM_JOB_ID unset}"

# The fixture job may have "succeeded" while writing an invalid fixture; the
# dependency only guarantees exit 0.  Re-check the validator's own verdict.
[ -d "$FIXDIR" ] || { echo "FIXTURE_MISSING $FIXDIR" >&2; exit 4; }
"$PY" -c "
import json,sys
v=json.load(open('$FIXDIR/validation.json'))
if not v.get('validated'): print('FIXTURE_NOT_VALIDATED',v,file=sys.stderr); raise SystemExit(4)
print('fixture ok:',v['tag'],'nov',v['nov'],'naux',v['naux'])" || exit 4

OUT="$R/results_${SLURM_JOB_ID}"; PIN_DIR="$R/pin_${SLURM_JOB_ID}"
mkdir "$OUT"     || { echo OUTPUT_DIR_EXISTS >&2; exit 3; }
mkdir "$PIN_DIR" || { echo PIN_DIR_EXISTS >&2; exit 3; }
tar xzf "pytc_${PIN}.tar.gz" -C "$PIN_DIR"

ARCHIVE_SHA=$(sha256sum "pytc_${PIN}.tar.gz" | awk "{print \$1}")
DRIVER_SHA=$(sha256sum rpa_jax_arms_driver.py | awk "{print \$1}")
CARD_SHA=$(sha256sum "$0" | awk "{print \$1}")
# v2 FIX: v1 omitted this entire block and the C110 solver (23644079) died in
# 8m32s with "the BUG JAX backend requires float64".  MEM_FRACTION matters just
# as much and more quietly: it is what makes the arena 135098888709 B (125.82
# GiB), the number every ledger/memanalysis figure in this campaign assumes.
# JAX defaults to 0.75, which would have silently changed the arena underneath
# the gate even once x64 was fixed.
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
# ---- v3: host-thread control + startup provenance -------------------------
# v1/v2 -- and the ORIGINAL C70-C100 ladder card -- left host threading
# completely unpinned, while the fixture cards pinned it to 64.  That is an
# uncontrolled variable under every solver wall time in the campaign.
#
# DO NOT copy the fixture's 64 here: this job allocates --cpus-per-task, and 64
# threads on a 12-CPU allocation is 5x oversubscription dressed up as control.
# Pin to the ALLOCATION.
NT="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT"
export MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE

# Record the thread state AT STARTUP.  Without this it is unrecoverable after
# the fact -- which is exactly why the fast/slow C120 pair could not be
# explained: the fast run's thread configuration is simply gone.
"$PY" - <<'PYPROV' > "$OUT/thread_provenance.json" 2>/dev/null || true
import json, os
rec = {"SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"),
       "affinity_len": len(os.sched_getaffinity(0)),
       "affinity": sorted(os.sched_getaffinity(0)),
       "env": {k: v for k, v in os.environ.items()
               if any(t in k for t in ("OMP_", "MKL_", "OPENBLAS", "NUMEXPR", "VECLIB"))}}
try:
    import threadpoolctl
    rec["threadpool_info"] = threadpoolctl.threadpool_info()
except Exception as e:
    rec["threadpool_info_error"] = repr(e)
print(json.dumps(rec, indent=2))
PYPROV
cat "$OUT/thread_provenance.json" 2>/dev/null | head -40

export PP="$PIN_DIR/pytc_pkg:$R"

hostname; nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2

PYTHONPATH="$PP" "$PY" -c "
import importlib.util as u, sys
for m in ('rpa_jax_arms_driver','residual_check','memanalysis_hostbacked_c100'):
    if u.find_spec(m) is None: print('MISSING '+m, file=sys.stderr); raise SystemExit(1)
from pytc.solver.low_scaling_rpa import BUILT_MODES
assert 'host-backed' in BUILT_MODES, 'pin lacks the host-backed dataflow'
print('preflight-ok', BUILT_MODES)" || { echo PREFLIGHT_FAILED >&2; exit 3; }

# Shapes are CLOSED FORMS verified against all four banked rungs:
#   nocc = 4N+1, nmo = 24N+10, nvir = 20N+9, naux = 116N+46 (cc-pVDZ/JKFIT)
NOCC=$((4*NRUNG+1)); NVIR=$((20*NRUNG+9)); NAUX=$((116*NRUNG+46))
NOV=$((NOCC*NVIR))
# rank/N measured flat at 113.21 across C70-C100; aug and ksel ratios from C100.
RANK=$(( (11321*NRUNG+50)/100 ))
AUG=$(( RANK*1420/1000 )); KSEL=$(( RANK*405/1000 ))
HOSTLIM=$(( ${MEMGIB:?MEMGIB unset} * 1073741824 ))

# Kernel memory ledger BEFORE any solve, failing closed (exit 6).
PYTHONPATH="$PP" "$PY" memanalysis_hostbacked_c100.py \
    --nov "$NOV" --naux "$NAUX" --rank "$RANK" --aug-rank "$AUG" --ksel "$KSEL" \
    --panel 8192 --nocc "$NOCC" --nvir "$NVIR" \
    --arena-bytes 135098888709 --host-bytes-limit "$HOSTLIM" \
    --label "C${NRUNG} host-backed kernels on H200" \
    --output "$OUT/memanalysis_C${NRUNG}_h200.json"
rc=$?; echo "memanalysis rc=$rc"
[ "$rc" -eq 0 ] || { echo KERNEL_LEDGER_FAILED >&2; exit 6; }


# --- utilisation sampler (task #127): the blocked/serial-host state seen 2026-08-27
# (0% GPU util, 1.00 core, device memory held) was only ever inferred after the fact
# because nothing sampled it live. 30 s cadence, negligible cost.
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,temperature.gpu \
           --format=csv,noheader -l 30 > "gpuutil_${SLURM_JOB_ID}.csv" 2>/dev/null &
GPUPROBE=$!
trap 'kill $GPUPROBE 2>/dev/null' EXIT

echo "=== rung C${NRUNG} $(date -Is) ==="
PYTHONPATH="$PP" "$PY" rpa_jax_arms_driver.py \
    --arm A --fixture "$FIXDIR" --repeat ${REPEAT:-3} --solver-pin "$PIN_FULL" \
    --archive-sha "$ARCHIVE_SHA" --driver-sha "$DRIVER_SHA" \
    --card-sha "$CARD_SHA" \
    --preconditioner none --accepted-rank "$RANK" \
    --execution-mode host-backed --block-rows 8192 \
    --output "$OUT/C${NRUNG}.json"
rc=$?; echo "=== rung C${NRUNG} rc=$rc ==="
[ "$rc" -eq 0 ] || { echo "RUNG_FAILED_C${NRUNG}" >&2; exit "$rc"; }
echo "C${NRUNG}_RUNG_DONE $OUT/C${NRUNG}.json"
