# Archived BUG-CCSD solver for the Fig. 5(b) CPU timings (pytc d5a8bab)

The CPU timings in Fig. 5(b) used a NumPy/BLAS implementation of the large BUG-CCSD contractions
(`bug_ccsd_blas.py`, selected by `PYTC_BUG_HOST_BLAS=1`). The released `pytc` keeps one JAX
contraction backend and does not contain this path, so the solver source used for those runs is
archived here.

- `pytc/solver/bug_{ccsd,ccsd_blas,core,helper,mp2}.py` are byte-identical to pytc commit
  `d5a8babc51676a9e22949eec8154c25cb4b3a68e` (2026-10-23). Git blob ids:

  | file | blob |
  |---|---|
  | `bug_ccsd.py` | `8959324f0931d03de6567bd9f034f60f45f21e4d` |
  | `bug_ccsd_blas.py` | `a697cfbf389ab8410333b08f3f9807a8991bb516` |
  | `bug_core.py` | `187dde291d5c33c7935b7cfe66b1b526d0ccfc9c` |
  | `bug_helper.py` | `a8028f4264e7d3927887c7e5a04d7c043a9e7cee` |
  | `bug_mp2.py` | `677c07048d8f52c637e505eac8630ff78d3eb982` |

  Check with `git hash-object pytc/solver/*.py`.
- `pytc/__init__.py` and `pytc/solver/__init__.py` are empty, so only these five modules load.
  This directory shadows any installed `pytc`; run it in its own process.

## Run

`../profile_bugccsd_main.py` is the driver of the timed runs and `../bug_ccsd_cpu.sbatch` the job card
(one 48-core Xeon Gold 6442Y node). To rerun water N with the settings of Fig. 5(b), from `fig5/run/cpu-timing`:

```
export PYTC_BUG_HOST_BLAS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48
python profile_bugccsd_main.py ../manifest_water_martinez.json martinez_water_N water_N.json \
  --repo pytc_d5a8bab --source "pytc d5a8bab (archived)" --maxiter 45 \
  --quadratic device --quadratic-block 16 --tol 3e-3 --damp 1.0 --aug-precond jacobi --aug-warmup \
  --aug-sel svd --aug-k 32 --basis-file ../jgauss-tzp1.nw --frozen per-water
```

Requirements: Python 3.13, NumPy with its bundled OpenBLAS (pip wheel), JAX (CPU), PySCF 2.11.0.

## Check

`python pytc_d5a8bab/check_archive.py` runs the archived solver on water / 6-31G on both its BLAS and its
JAX path and compares with PySCF DF-RCCSD (agreement to 5e-8 Eh with PySCF and 1e-10 Eh between the paths).
