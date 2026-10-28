#!/bin/bash
#SBATCH --job-name=ye126
#SBATCH --partition=PART
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --array=0-6%4
#SBATCH --output=logs/ye_%A_%a.out
#SBATCH --error=logs/ye_%A_%a.out

set -euo pipefail
R=/nfs/roberts/scratch/pi_tz324/kl2252/task126_ye
cd "$R"
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export PYTHONPATH="$R/pytc-ccsd-audit:${PYTHONPATH:-}"

SYS=(Li_clusters/30 Li_clusters/40 Li_clusters/50 \
     Acenes/pentacene Acenes/hexacene Acenes/heptacene Acenes/octacene)
S=${SYS[$SLURM_ARRAY_TASK_ID]}
TAG=$(echo "$S" | tr '/' '_')

echo "=== $TAG  host=$(hostname)  $(date -Is) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
git -C pytc-ccsd-audit rev-parse --short HEAD 2>/dev/null | sed 's/^/pytc commit: /' || true

# frozen core: freeze the 1s of every Z>2 atom, which is what the paper means
# and what PySCF's chemcore() does NOT do for lithium.
$PY build_fixture.py "geom/${S}.xyz" --ref pbe --ncore-mode 1s \
    --max-memory 360000 --out "fixtures/${TAG}_pbe.npz"

$PY run_arms.py "fixtures/${TAG}_pbe.npz" --out "results/${TAG}_pbe.json" \
    --backend-a numpy --backend numpy --maxiter 50 --diis 8

echo "=== done $TAG $(date -Is) ==="
