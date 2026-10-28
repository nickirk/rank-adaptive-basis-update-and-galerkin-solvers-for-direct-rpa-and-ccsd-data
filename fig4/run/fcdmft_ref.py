"""Exact RPA correlation of a saved smeared state with fcdmft's periodic Gamma RPA kernel.

  python fcdmft_ref.py SYSTEM_smeared.npz OUT.json [--nw 100] [--w0 0.05] [--accept acceptance.json]

No SCF or AO->MO step: fcdmft.rpa.pbc.rpa.RPA inherits fcdmft.rpa.mol.rpa.get_rpa_ecorr, which is called
unchanged on the saved, unweighted MO factors (aux-major), with the metallic response for a smeared
reference.  fcdmft keeps every pair of the 1e-6 window; pytc.weighted_pairs drops pairs whose occupation
difference is <= 1e-6, which moved the 3x3 metals by ~2e-6 Ha (CO: 1.5e-10 Ha, no such pairs).
Needs fcdmft and its mpi4py/MPI runtime on PYTHONPATH / LD_LIBRARY_PATH.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fcdmft.ac.grids import _get_scaled_legendre_roots
from fcdmft.rpa.mol.rpa import get_idx_metal, get_rpa_ecorr
from fcdmft.rpa.pbc.rpa import RPA

from scan import acceptance


class SavedRPA(RPA):
    """Correlation-only view of a saved state (no MO coefficients): only get_rpa_ecorr may be called."""

    def __init__(self, e, f, sigma, max_memory):
        self._scf = SimpleNamespace(mo_energy=e, mo_occ=f, sigma=sigma)
        self.mo_energy, self.mo_occ = e, f
        self.frozen, self.outcore, self.grids_alg = None, False, "legendre"
        self.max_memory, self._nmo, self._nocc = max_memory, None, None


def main(npz, out, nw=100, w0=0.05, accept=None, max_memory=280000):
    from pytc.solver.low_scaling_rpa import pair_window
    with np.load(npz) as data:
        e, f = data["mo_energy"], data["mo_occ"]
        receipt = json.loads(str(data["receipt"]))
        O, V = pair_window(f)
        iocc, ifrac, ivir = get_idx_metal(f)
        assert np.array_equal(O, np.r_[iocc, ifrac]) and np.array_equal(V, np.r_[ifrac, ivir])
        Lpq = np.ascontiguousarray(data["B"][np.isin(data["O"], O)][:, np.isin(data["V"], V)].transpose(2, 0, 1))
    rec = {"scf": receipt, "scf_acceptance": acceptance(npz, receipt, accept)}
    rpa = SavedRPA(e, f, float(receipt["sigma"]), max_memory)
    freqs, wts = _get_scaled_legendre_roots(nw, x0=w0)
    t0, energy = time.time(), 0.0
    for start in range(0, nw, 5):                     # progress every 5 points
        energy += float(get_rpa_ecorr(rpa, Lpq, freqs[start:start + 5], wts[start:start + 5]))
        print(json.dumps({"points_done": min(start + 5, nw), "seconds": time.time() - t0}), flush=True)
    rec["reference"] = {f"nw{nw}_w{w0}": energy, "nw": nw, "w0": w0, "seconds": time.time() - t0,
                        "implementation": "fcdmft periodic Gamma RPA, get_rpa_ecorr", "Lpq_shape": list(Lpq.shape)}
    Path(out).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("out")
    p.add_argument("--nw", type=int, default=100)
    p.add_argument("--w0", type=float, default=0.05)
    p.add_argument("--accept")
    p.add_argument("--max-memory", type=int, default=280000, help="MB")
    a = p.parse_args()
    main(a.npz, a.out, a.nw, a.w0, a.accept, a.max_memory)
