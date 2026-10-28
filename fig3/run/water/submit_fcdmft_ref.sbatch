#!/bin/bash
#SBATCH --job-name=t168_fcdmft
#SBATCH --partition=devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Task #168: fcdmft frequency-integration dRPA references for the Martinez
# water clusters, against the BUG-RPA run in run_27142580.  fcdmft main
# 0f9e6ae is staged from an archive (not installed); mpi4py is a one-process
# stand-in on PYTHONPATH because gw_ac imports it at module load while the
# molecular RPA energy never communicates.  One fresh process per cluster,
# smallest first, no set -e.  devel caps a user at 4 CPUs / 60G, so the
# 50-water cluster runs fcdmft's outcore response with an on-disk DF tensor
# (identical to in-core on (H2O)5: -1.1680072926118592 both ways) and nw=40 only.

set -uo pipefail
set -x
R=/nfs/roberts/scratch/pi_tz324/kl2252/c168water
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
PIN=0f9e6ae8bd8a0484ee440295eb1d663a8a44974f
BUG=$R/run_27142580
SIZES="${SIZES:-5 10 30 50}"

cd "$R"
sha256sum -c CHECKSUMS_fcdmft.txt || { echo STAGING_CHECKSUM_MISMATCH >&2; exit 3; }
: "${SLURM_JOB_ID:?}"
RUN="$R/fcdmft_${SLURM_JOB_ID}"
mkdir "$RUN" || exit 3
tar xzf fcdmft_0f9e6ae.tar.gz -C "$RUN"
tar xzf mpistub.tar.gz -C "$RUN"
NT="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT"
export PYSCF_TMPDIR="$RUN"
hostname; nproc; free -g | head -2

for N in $SIZES; do
  TAG="martinez_water_${N}"
  FIXJ="$BUG/fixture_${N}/fixture.json"
  [ -f "$FIXJ" ] || { echo "NO_BUG_FIXTURE_${TAG}" >&2; continue; }
  echo "=== ${TAG} $(date -Is) ==="
  PYTHONPATH="$RUN/mpistub:$RUN/fcdmft_pkg" "$PY" fcdmft_water_rpa.py \
      --manifest manifest_water_martinez.json --tag "$TAG" --fixture-json "$FIXJ" \
      --fcdmft-pin "$PIN" $([ "$N" -ge 50 ] && echo "--outcore --max-memory-mb 20000 --nw 40") --output "$RUN/${TAG}.fcdmft.json" > "$RUN/${TAG}.log" 2>&1
  rc=$?
  echo "=== ${TAG} rc=$rc $(date -Is) ==="
  [ $rc -eq 0 ] && echo "${TAG}_REF_DONE" || { echo "REF_FAILED_${TAG}" >&2; tail -20 "$RUN/${TAG}.log" >&2; }
done
echo "REF_END $RUN"
