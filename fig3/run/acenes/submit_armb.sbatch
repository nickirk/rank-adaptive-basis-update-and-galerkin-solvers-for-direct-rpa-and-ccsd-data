#!/bin/bash
#SBATCH --job-name=ye126b
#SBATCH --partition=pi_zhu
#SBATCH --account=zhu
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=8:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/b_%A_%a.out
#SBATCH --error=logs/b_%A_%a.out
set -euo pipefail
R=/vast/palmer/scratch/zhu/kl2252/task126_ye
cd "$R"
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48
export PYTHONPATH="$R/pytc-ccsd-audit:${PYTHONPATH:-}"
SYS=(Li_clusters_40 Li_clusters_50 Acenes_nonacene)
TAG=${SYS[$SLURM_ARRAY_TASK_ID]}
echo "=== $TAG our arm only, SCF+drCCD already banked $(hostname) $(date -Is) ==="
# The dense reference arm already failed on all three (Li40 3.4e20, Li50 diverged,
# nonacene 9.13) so there is nothing left to learn from re-running it. freq_ref is
# NOT that arm -- it is the exact frequency-form diagonalisation and is what our
# energy is validated against, so it stays.
$PY run_arms.py "fixtures/${TAG}_pbe.npz" --out "results/${TAG}_armB.json" \
    --arms B --backend numpy
$PY freq_ref.py "fixtures/${TAG}_pbe.npz" --out "results/${TAG}_freq.json"
echo "=== done $TAG $(date -Is) ==="
