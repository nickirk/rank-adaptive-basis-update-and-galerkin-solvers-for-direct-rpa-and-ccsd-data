"""Frequency-form dRPA reference for the BUG-RPA alkane ladder, with fcdmft's molecular RPA.

  python alkane_fcdmft_ref.py NC OUT.json [--nw 40,80] [--bug-record alkane_CnH2n+2.json]

Same setup as the BUG-RPA runs: all-trans C_nH_2n+2 from make_alkane_manifest.alkane (identical to
the banked manifest), cc-pVDZ, DF-RHF with PySCF's default auxiliary basis, all electrons correlated.
The ov DF factor is built once; fcdmft.rpa.mol.rpa.get_rpa_ecorr is then called unchanged for each
Legendre grid, so the grid error is visible in the receipt.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from fcdmft.rpa.mol.rpa import RPA, get_rpa_ecorr

from make_alkane_manifest import alkane


def main(nc, out, grids, bug_record=None, outcore=False, memfrac=0.85):
    """``memfrac`` of the job memory is offered to PySCF; below 1 it leaves room for the ov factor
    and its response copy once the AO DF tensor has moved to disk."""
    t0 = time.perf_counter()
    mol = gto.M(atom=alkane(nc), basis="cc-pvdz", unit="Angstrom", verbose=4,
                max_memory=int(memfrac * float(lib.param.MAX_MEMORY)))
    mf = scf.RHF(mol).density_fit()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    t_scf = time.perf_counter() - t0
    nocc = mol.nelectron // 2
    receipt = {
        "system": f"alkane_C{nc}H{2 * nc + 2}", "basis": "cc-pvdz", "auxbasis": str(mf.with_df.auxbasis),
        "nao": mol.nao, "nocc": nocc, "nvir": mol.nao - nocc, "naux": mf.with_df.get_naoaux(),
        "e_rhf": float(mf.e_tot), "scf_s": t_scf, "pyscf": pyscf.__version__,
        "host": platform.node(), "threads": lib.num_threads(), "outcore": outcore, "e_corr": {},
        "wall_s": {},
    }
    rpa = RPA(mf)
    rpa.outcore = outcore
    rpa.initialize_df()
    Lpq = None
    if not outcore:
        t = time.perf_counter()
        Lpq = rpa.ao2mo(mf.mo_coeff)
        receipt["ao2mo_s"] = time.perf_counter() - t
    for nw in grids:
        t = time.perf_counter()
        freqs, wts = rpa.get_grids(nw=nw)
        if outcore:
            from fcdmft.rpa.mol.rpa import get_rpa_ecorr_outcore
            ec = get_rpa_ecorr_outcore(rpa, mf.mo_coeff, freqs, wts)
        else:
            ec = get_rpa_ecorr(rpa, Lpq, freqs, wts)
        receipt["e_corr"][str(nw)] = float(ec)
        receipt["wall_s"][str(nw)] = time.perf_counter() - t
        Path(out).write_text(json.dumps(receipt, indent=1))     # keep each grid as it lands
    if bug_record:
        bug = json.loads(Path(bug_record).read_text())
        receipt["bug"] = {k: bug[k] for k in ("bug_energy_ha", "rhf_energy_ha", "rank", "tau", "nov", "naux")}
        receipt["rhf_diff"] = receipt["e_rhf"] - bug["rhf_energy_ha"]
        receipt["bug_minus_ref"] = bug["bug_energy_ha"] - receipt["e_corr"][str(max(grids))]
    receipt["total_s"] = time.perf_counter() - t0
    Path(out).write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("nc", type=int)
    p.add_argument("out")
    p.add_argument("--nw", default="40,80")
    p.add_argument("--bug-record")
    p.add_argument("--outcore", action="store_true")
    p.add_argument("--memfrac", type=float, default=0.85)
    a = p.parse_args()
    main(a.nc, a.out, [int(x) for x in a.nw.split(",")], a.bug_record, a.outcore, a.memfrac)
