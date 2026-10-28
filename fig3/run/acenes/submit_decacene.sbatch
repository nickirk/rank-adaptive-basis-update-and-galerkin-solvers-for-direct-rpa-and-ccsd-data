#!/bin/bash
#SBATCH --job-name=ye126dec
#SBATCH --partition=pi_zhu
#SBATCH --account=zhu
#SBATCH --cpus-per-task=48
#SBATCH --mem=450G
#SBATCH --time=24:00:00
#SBATCH --output=logs/dec_%j.out
#SBATCH --error=logs/dec_%j.out
set -euo pipefail
R=/vast/palmer/scratch/zhu/kl2252/task126_ye
cd "$R"
PY=/home/kl2252/.conda/envs/pytc/bin/python3.13
export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48
export PYTHONPATH="$R/pytc-ccsd-audit:${PYTHONPATH:-}"
echo "=== decacene arms, SCF banked $(hostname) $(date -Is) ==="
# nov=54720 -> each nov^2 matrix is 24 GB. A depth-8 DIIS history is ~380 GB on
# top of ~170 GB of working arrays, which OOM'd job 60430065_4 at 450 GB.
# Depth 4 keeps the history at ~190 GB; the H2 controls showed depth is not
# critical, only that SOME extrapolation is present to reach the wrong branch.
$PY run_arms.py "fixtures/Acenes_decacene_pbe.npz" --out "results/Acenes_decacene_pbe.json" \
    --backend-a numpy --backend numpy --maxiter 50 --diis 4
$PY freq_ref.py "fixtures/Acenes_decacene_pbe.npz" --out "results/Acenes_decacene_freq.json"
echo "=== done $(date -Is) ==="
