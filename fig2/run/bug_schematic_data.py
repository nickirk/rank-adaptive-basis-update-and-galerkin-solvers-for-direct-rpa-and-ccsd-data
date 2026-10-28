"""Data for the BUG schematic (manuscript task #4): a Hohenstein-Martinez water cluster,
cc-pVDZ, DF-RHF, all electrons.  The figure uses martinez_water_5.

  JAX_ENABLE_X64=1 PYTHONPATH=<pytc checkout> python bug_schematic_data.py MANIFEST.json OUT.json martinez_water_5

MANIFEST is task168-water-clusters/geometries/manifest_water_martinez.json (pytc-working-docs 67a51ca).

* exact dRPA amplitude spectrum: the dense Riccati solution T of
  2V + A T + T A + 2 T V T = 0 (A = D + 2V, V = B B^T = (ia|jb) from pytc's rpa_inputs), from the
  Casida eigenproblem, so it is independent of the BUG solver;
* one BUG-dRPA run at tau = 1e-4 with the manuscript water settings
  (aug_k = 0.35, residual selection): rank and energy per iteration.
The dense energy tr(V T) is checked against the BUG energy and against
E_c = (tr Omega - tr A)/2 from the same eigenproblem.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
from pyscf import gto, scf

import pytc
from pytc.solver.bug_rpa import kernel, rpa_inputs


def dense_drpa(B, eia):
    """Exact Riccati amplitude T and the plasmon energy for direct RPA.

    pytc's B carries no spin factor: V = B B^T = (ia|jb), singlet A = D + 2V, B = 2V, and
    E_c = tr(B T)/2 = tr(V T) is pytc's energy for T = U S U^T.
    """
    n = eia.size
    Bm = np.asarray(B).reshape(n, -1)
    d = -np.asarray(eia).reshape(n)                      # pytc: eia = e_i - e_a < 0
    V = Bm @ Bm.T
    sd = np.sqrt(d)
    w2, Z = sla.eigh(sd[:, None] * (np.diag(d) + 4 * V) * sd[None, :], driver="evr")
    w = np.sqrt(w2)
    XpY = sd[:, None] * Z / np.sqrt(w)[None, :]          # X + Y
    XmY = (Z * np.sqrt(w)[None, :]) / sd[:, None]        # X - Y
    X, Y = (XpY + XmY) / 2, (XpY - XmY) / 2
    T = np.linalg.solve(X.T, Y.T).T                       # T = Y X^-1
    T = (T + T.T) / 2
    e_plasmon = 0.5 * (w.sum() - np.trace(np.diag(d) + 2 * V))
    return T, V, e_plasmon


def main(manifest, out):
    row = [r for r in json.loads(Path(manifest).read_text()) if r["system"] == sys.argv[3]][0]
    mol = gto.M(atom=row["atom"], basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-11
    mf.kernel()
    B, eia = rpa_inputs(mf)
    t0 = time.perf_counter()
    T, V, e_plasmon = dense_drpa(B, eia)
    s = sla.eigh(T, eigvals_only=True, driver="evr")
    e_dense = float(np.sum(V * T))
    t_dense = time.perf_counter() - t0
    res = kernel(B, eia, tau=1e-4, aug_k=0.35, aug_sel="residual")
    rec = {
        "system": sys.argv[3], "basis": "cc-pvdz", "auxbasis": str(mf.with_df.auxbasis),
        "nocc": int(np.asarray(eia).shape[0]), "nvir": int(np.asarray(eia).shape[1]),
        "nov": int(np.asarray(eia).size), "e_rhf": float(mf.e_tot),
        "dense": {"e_corr_trVT": e_dense, "e_corr_plasmon": float(e_plasmon), "seconds": t_dense,
                  "eig_T_sorted_abs_desc": sorted(np.abs(s).tolist(), reverse=True),
                  "n_negative": int((s < 0).sum()), "n_positive": int((s > 0).sum())},
        "bug": {"tau": 1e-4, "aug_k": 0.35, "aug_sel": "residual", "energy": float(res.energy),
                "rank": int(np.asarray(res.S).size), "iterations": int(res.iterations),
                "converged": bool(res.converged), "stop_reason": str(res.stop_reason),
                "rank_hist": [int(x) for x in res.rank_hist], "e_hist": [float(x) for x in res.e_hist],
                "aug_rank_hist": [int(x) for x in res.diagnostics["aug_rank_hist"]],
                "s_abs_sorted_desc": sorted(np.abs(np.asarray(res.S)).tolist(), reverse=True)},
        "provenance": {"pytc_commit": subprocess.run(["git", "-C", Path(pytc.__file__).resolve().parent.as_posix(),
                                                      "rev-parse", "--short", "HEAD"],
                                                     capture_output=True, text=True).stdout.strip(),
                       "geometry_source": row["geometry_certificate"]["source"]},
    }
    Path(out).write_text(json.dumps(rec, indent=1))
    print({k: rec[k] for k in ("nov", "e_rhf")}, "dense", e_dense, e_plasmon, "bug", res.energy,
          res.S.size, res.iterations, res.rank_hist)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
