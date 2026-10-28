#!/bin/bash
#SBATCH --job-name=t182_scr100c
#SBATCH --partition=pi_zhu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=340G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
# Task #182: (H2O)100 on CPU (pi_zhu, 48 cores): three V100 attempts (61418129, 61423238, 61433913/61437755)
# OOMed in the solver; the working set at rank ~15000 does not fit 32 GB.  Restarts from scr_w100.
# Task #182: (H2O)100 retry 2 (61423238 OOMed again in the core eigensolve on the V100 after the restartable SCF).
# Task #182: (H2O)100 retry.  61418129 converged the SCF (5.5 h) then OOMed in the first core eigensolve
# (BFC growth-mode fragmentation, as in the (T) runs): now a preallocated pool, and the DF tensor + SCF
# checkpoint persist in scr_w100 so a further failure restarts without the SCF.
set -uo pipefail
cd /vast/palmer/scratch/zhu/kl2252/c182scr
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=48 MKL_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD/pytc_3d94cfb/pytc_pkg:$PWD   # 3d94cfb: dense core steps fall back to the host on device OOM
S=/vast/palmer/scratch/zhu/kl2252/c182scr/scr_w100; mkdir -p $S     # kept across runs: cderi.h5 + scf.chk restart
df -h $S | tail -1
AV=$(df --output=avail -B1G $S | tail -1); [ "$AV" -lt 700 ] && [ ! -e $S/cderi.h5.done ] && { echo "only ${AV}G free on scratch; need ~650G"; exit 3; }

$PY bug_rpa_water.py water_100.xyz w100_vscr_$SLURM_JOB_ID.json --scratch $S --chk $S/scf.chk --memfrac 0.3 > w100_vscr_$SLURM_JOB_ID.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  echo "$(date +%T) $(grep -E 'RssAnon|RssFile' /proc/$P/status | tr -s ' ' | tr '\n' ' ') scratch=$(du -sh $S 2>/dev/null | cut -f1)" >> w100_vscr_$SLURM_JOB_ID.mem
  sleep 60
done
wait $P; rc=$?; echo "exit=$rc"
[ $rc -eq 0 ] && rm -rf $S       # keep the DF tensor and SCF checkpoint for a restart on failure
