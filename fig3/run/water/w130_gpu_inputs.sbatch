#!/bin/bash
#SBATCH --job-name=t190_w130gi
#SBATCH --partition=gpu_devel
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu:h200|gpu:b200
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# Task #190 stages 1+2 on the GPU: (H2O)130 cc-pVDZ gpu4pyscf DF-RHF, then B (o, v, naux) and eia written to
# inputs_w130_gpu/ for w130_bouchet_solve.sbatch (INPUTS=inputs_w130_gpu).  gpu_devel allows one job per user,
# so a single job takes whichever FP64 GPU (H200 or B200) frees first; rerun skips if inputs.json exists.
set -uo pipefail
cd /nfs/roberts/scratch/pi_tz324/kl2252/c182b
O=inputs_w130_gpu
[ -f $O/inputs.json ] && { echo "$O already complete"; exit 0; }
G=/home/kl2252/.conda/envs/gpu4pyscf
export LD_LIBRARY_PATH=$(ls -d $G/lib/python3.13/site-packages/nvidia/*/lib | paste -sd:):${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h . | tail -1
# gate: the blocked B writer must reproduce pytc's CPU inputs on (H2O)5 (several 8-row blocks)
rm -rf g4check_w5b; GPU_INPUTS_NB=8 $G/bin/python gpu_inputs.py water_5m.xyz g4check_w5b > g4check_w5b_$SLURM_JOB_ID.log 2>&1 || { echo "w5 gpu failed"; exit 1; }
CHK=$(JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONPATH=$PWD/pytc_19af7f2/pytc_pkg:$PWD \
      /home/kl2252/.conda/envs/pytc/bin/python3.13 check_gpu_inputs.py water_5m.xyz g4check_w5b 2>&1 | tail -1); echo "$CHK"
echo "$CHK" | $G/bin/python -c "import json,sys; r=json.load(sys.stdin); sys.exit(0 if abs(r['de_rhf'])<1e-8 and r['max_d_absV']<1e-5 and r['max_d_diagV']<1e-5 and r['max_deia']<1e-5 else 1)" || { echo "w5 check FAILED"; exit 1; }
$G/bin/python gpu_inputs.py water_130.xyz $O > w130_gi_$SLURM_JOB_ID.log 2>&1; rc=$?
echo "exit=$rc"; ls -la $O
