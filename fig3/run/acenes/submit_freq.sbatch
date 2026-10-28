#!/bin/bash
#SBATCH --job-name=ye126f
#SBATCH --partition=day
#SBATCH --cpus-per-task=32
#SBATCH --mem=250G
#SBATCH --time=6:00:00
#SBATCH --array=0-6%4
#SBATCH --output=logs/freq_%A_%a.out
#SBATCH --error=logs/freq_%A_%a.out
set -euo pipefail
R=/nfs/roberts/scratch/pi_tz324/kl2252/task126_ye
cd "$R"
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
export PYTHONPATH="$R/pytc-ccsd-audit:${PYTHONPATH:-}"
SYS=(Li_clusters_30 Li_clusters_40 Li_clusters_50 \
     Acenes_pentacene Acenes_hexacene Acenes_heptacene Acenes_octacene)
TAG=${SYS[$SLURM_ARRAY_TASK_ID]}
echo "=== freq $TAG $(date -Is) ==="
$PY freq_ref.py "fixtures/${TAG}_pbe.npz" --out "results/${TAG}_freq.json"
