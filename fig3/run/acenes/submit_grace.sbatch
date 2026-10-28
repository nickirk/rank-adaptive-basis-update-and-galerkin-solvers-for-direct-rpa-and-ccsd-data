#!/bin/bash
#SBATCH --job-name=ye126g
#SBATCH --partition=pi_zhu
#SBATCH --account=zhu
#SBATCH --cpus-per-task=48
#SBATCH --mem=450G
#SBATCH --time=24:00:00
#SBATCH --array=0-4%3
#SBATCH --output=logs/g_%A_%a.out
#SBATCH --error=logs/g_%A_%a.out
set -euo pipefail
R=/vast/palmer/scratch/zhu/kl2252/task126_ye
cd "$R"
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48
export OMP_PROC_BIND=close OMP_PLACES=cores
export PYTHONPATH="$R/pytc-ccsd-audit:${PYTHONPATH:-}"

SYS=(Li_clusters/30 Li_clusters/40 Li_clusters/50 Acenes/nonacene Acenes/decacene)
S=${SYS[$SLURM_ARRAY_TASK_ID]}
TAG=$(echo "$S" | tr '/' '_')
echo "=== $TAG host=$(hostname) $(date -Is) ==="
git -C pytc-ccsd-audit rev-parse --short HEAD 2>/dev/null | sed 's/^/pytc commit: /' || true

$PY build_fixture.py "geom/${S}.xyz" --ref pbe --ncore-mode 1s \
    --max-memory 400000 --out "fixtures/${TAG}_pbe.npz"
$PY run_arms.py "fixtures/${TAG}_pbe.npz" --out "results/${TAG}_pbe.json" \
    --backend-a numpy --backend numpy --maxiter 50 --diis 8
$PY freq_ref.py "fixtures/${TAG}_pbe.npz" --out "results/${TAG}_freq.json"
echo "=== done $TAG $(date -Is) ==="
