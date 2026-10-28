"""Task #189 profile (pytc main API): where a BUG-CCSD iteration spends its time.

Same as profile_bugccsd_e85c833.py, for the current low_rank_ccsd signature
(tau=, LowRankResult).  The receipt records the CPU contraction backend
(PYTC_BUG_HOST_BLAS: NumPy/BLAS kernels "1" or JAX "0").


Original description: runs a few outer iterations of low_rank_ccsd on one Martinez water cluster and
dumps the solver's own diagnostics (per-iteration wall, per-stage and per-kernel
timings, rank and augmentation history) plus process peak RSS.  One cluster and
one configuration per fresh process.

Uses the consolidated pytc.solver.bug_ccsd (JAX only; always projected
remeasurement).  Frozen per-job copies of older versions are kept alongside.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("manifest", type=Path)
p.add_argument("tag")
p.add_argument("output", type=Path)
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--maxiter", type=int, default=3)
p.add_argument("--tol", type=float, default=1e-4)
p.add_argument("--quadratic", choices=("host", "device"), default="device")
p.add_argument("--quadratic-block", type=int, default=16)
p.add_argument("--damp", type=float, default=0.7)
p.add_argument("--aug-precond", default=None, choices=["jacobi"])
p.add_argument("--aug-sel", default="residual", choices=["residual", "svd"])
p.add_argument("--aug-k", type=float, default=None)
p.add_argument("--aug-warmup", action="store_true")
p.add_argument("--basis-file", type=Path, default=None, help="NWChem basis for H and O (overrides manifest basis)")
p.add_argument("--cart", action="store_true")
p.add_argument("--frozen", type=str, default="0", help="frozen core orbitals: an integer, or 'per-water' (one O 1s per water)")
p.add_argument("--amplitude-tol", type=float, default=None)
p.add_argument("--plateau", type=float, default=None, help="energy plateau tolerance; default: the solver's tau-tied rule")
p.add_argument("--source", required=True, help="pinned source identity, e.g. pytc 47bab06 archive sha256")
a = p.parse_args()
sys.path.insert(0, str(a.repo))

import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pytc.solver.bug_ccsd import low_rank_ccsd  # noqa: E402

row = [r for r in json.loads(a.manifest.read_text()) if r["system"] == a.tag][0]
SCALE = 2**30 if sys.platform == "darwin" else 2**20
rec = {"tag": a.tag, "quadratic": a.quadratic, "quadratic_block": a.quadratic_block, "maxiter": a.maxiter, "tol": a.tol, "damp": a.damp,
       "aug_precond": a.aug_precond, "aug_sel": a.aug_sel, "aug_k": a.aug_k, "aug_warmup": a.aug_warmup, "plateau": a.plateau, "basis_file": str(a.basis_file), "cart": a.cart, "frozen": a.frozen, "amplitude_tol": a.amplitude_tol,
       "source": a.source, "host_blas_env": os.environ.get("PYTC_BUG_HOST_BLAS", "auto")}
try:
    import jax
    rec["devices"] = [str(d) for d in jax.devices()]
except Exception as exc:  # recorded, not fatal: the cpu arm does not need JAX
    rec["devices"] = repr(exc)

t0 = time.perf_counter()
basis = row["basis"]
if a.basis_file:
    text = a.basis_file.read_text()
    basis = {e: gto.basis.parse(text, e) for e in ("H", "O")}
mol = gto.M(atom=row["atom"], basis=basis, cart=a.cart, verbose=0)
frozen = (mol.nelectron // 10) if a.frozen == "per-water" else int(a.frozen)
mf = scf.RHF(mol).density_fit()
mf.conv_tol = 1e-10
mf.run()
assert mf.converged
rec.update(nmo=int(mol.nao), nocc=int(mol.nelectron // 2), frozen_orbitals=int(frozen),
           naux=int(mf.with_df.get_naoaux()), wall_hf_s=time.perf_counter() - t0,
           rss_after_hf_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / SCALE)

history = []


def report(info):
    # Per-iteration record on disk, so a run cut by the wall limit keeps its data.
    history.append({k: v for k, v in info.items()})
    partial = a.output.with_suffix(".partial.json")
    partial.write_text(json.dumps({**rec, "history": history}, indent=1))
    print(f"it {info['iteration']} rank {info['rank']} E {info['energy']:.10f} "
          f"res {info['relative_residual']:.2e} t {time.perf_counter() - t0:.0f}s", flush=True)


t0 = time.perf_counter()
out = low_rank_ccsd(mf, tau=a.tol, maxiter=a.maxiter, aug_sel=a.aug_sel, damp=a.damp,
                    frozen=frozen, amplitude_tol=a.amplitude_tol, aug_precond=a.aug_precond,
                    aug_k=a.aug_k, aug_warmup=a.aug_warmup, energy_plateau_tolerance=a.plateau,
                    quadratic_mode=a.quadratic, quadratic_block=a.quadratic_block,
                    callback=report)
rec["wall_solver_s"] = time.perf_counter() - t0
from pytc.solver.bug_helper import host_blas  # noqa: E402

rec["host_blas"] = bool(host_blas())
rec["e_corr"] = float(out.energy)
diag = dict(out.diagnostics, converged=out.converged, stop_reason=out.stop_reason,
            final_rank=int(out.S.size))
rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / SCALE


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value if isinstance(value, (int, float, str, bool, type(None))) else repr(value)


rec["diag"] = plain(diag)
a.output.write_text(json.dumps(rec, indent=1))
print(json.dumps({k: v for k, v in rec.items() if k != "diag"}))
