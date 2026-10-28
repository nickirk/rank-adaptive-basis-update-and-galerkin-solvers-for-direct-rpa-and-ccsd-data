"""BUG-RPA threshold scan of a saved smeared state, with an optional frequency-integration reference.

  python scan.py SYSTEM_smeared.npz OUT.json --rule relative --tau 0.05 0.01 0.003
                 [--reference 100:0.05 400:0.005] [--accept acceptance.json]

Each tau is solved independently from scratch; OUT.json is rewritten after every row, so a job that
hits its walltime keeps the finished ones.  Split expensive thresholds into separate jobs: cost roughly
doubles per step below tau = 0.003 (3x3 CO/Cu: 1.6 h at 0.003, 3.9 h at 0.001, 10.7 h at 0.0003).

The SCF must report converged=True unless its NPZ is listed, with its SHA-256, in ``--accept``
({"authorizing_message": ..., "references": {"cu_smeared.npz": {"sha256": ...}}}): the owner's
explicit acceptance of an exact saved state whose final extra-cycle check failed.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from cocu import load_pairs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def acceptance(npz, receipt, accept):
    digest = sha256(npz)
    approval = json.loads(Path(accept).read_text()) if accept else {"references": {}}
    ref = approval["references"].get(Path(npz).name)
    if ref is None:
        assert receipt["converged"] is True, f"{npz}: SCF not converged and not in --accept"
        return {"basis": "SCF receipt converged", "npz_sha256": digest}
    assert digest == ref["sha256"], f"{npz} changed after acceptance"
    return {"basis": "owner accepted saved state", "authorizing_message": approval["authorizing_message"],
            "npz_sha256": digest}


def frequency_drpa(B_ov, eia, nw, w0):
    """Closed-shell dRPA by Gauss-Legendre imaginary-frequency integration in the aux space,
    E = 1/(2 pi) int dw Tr[ln(1 + Q) - Q],  Q_PQ(w) = 4 sum_ia B_iaP B_iaQ d_ia / (w^2 + d_ia^2).
    A small gap puts the integrand's structure at w ~ min gap: use w0 ~ 0.05 Ha for metals."""
    x, wx = np.polynomial.legendre.leggauss(nw)
    w = w0 * (1 + x) / (1 - x)
    jac = w0 * 2 / (1 - x) ** 2
    d = -eia.reshape(-1)
    B = B_ov.reshape(d.size, -1)
    e = 0.0
    for wi, ji, wti in zip(w, jac, wx):
        Bs = B * np.sqrt(4 * d / (wi ** 2 + d ** 2))[:, None]
        lam = np.linalg.eigvalsh(Bs.T @ Bs)
        e += wti * ji * float(np.sum(np.log1p(lam) - lam))
    return e / np.pi / 2


def main(npz, out, rule, taus, grids=(), accept=None):
    from pytc.solver.low_scaling_rpa import low_rank_rpa
    B_ov, eia, window, receipt = load_pairs(npz)
    rec = {"scf": receipt, "scf_acceptance": acceptance(npz, receipt, accept), "window": window,
           "rule": rule, "runs": []}
    if grids:
        t0 = time.time()
        rec["reference"] = {f"nw{nw}_w{w0}": frequency_drpa(B_ov, eia, nw, w0) for nw, w0 in grids}
        rec["reference"].update(min_gap=float((-eia).min()), seconds=time.time() - t0)
        print(json.dumps(rec["reference"]), flush=True)
        Path(out).write_text(json.dumps(rec, indent=1))
    for tau in taus:
        t0 = time.time()
        _, S, it, e_c, diag = low_rank_rpa(B_ov, eia, tau=tau, truncation=rule, backend="numpy", maxiter=200)
        row = {"rule": rule, "tau": tau, "e_c": float(e_c), "rank": int(S.shape[0]), "iterations": int(it),
               "converged": bool(diag.converged), "stop_reason": getattr(diag, "stop_reason", None),
               "max_s": float(np.max(np.abs(S))), "discarded_energy": diag.discarded_energy_hist[-1],
               "rank_hist": diag.rank_hist, "e_hist": diag.e_hist, "seconds": time.time() - t0}
        rec["runs"].append(row)
        print(json.dumps({k: row[k] for k in ("tau", "e_c", "rank", "iterations", "converged", "seconds")}),
              flush=True)
        Path(out).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("out")
    p.add_argument("--rule", choices=["relative", "absolute", "energy"], default="relative")
    p.add_argument("--tau", type=float, nargs="+", required=True)
    p.add_argument("--reference", nargs="*", default=[], help="NW:W0 frequency grids, e.g. 400:0.005")
    p.add_argument("--accept")
    a = p.parse_args()
    grids = [(int(g.split(":")[0]), float(g.split(":")[1])) for g in a.reference]
    main(a.npz, a.out, a.rule, a.tau, grids, a.accept)
