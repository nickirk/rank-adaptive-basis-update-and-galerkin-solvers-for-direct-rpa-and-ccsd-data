"""Frequency-form dRPA reference for the large water clusters, with fcdmft's molecular RPA.

  python water_fcdmft_ref.py water_100.xyz OUT.json [--nw 40,60] [--outcore]

Same setup as bug_rpa_water.py: cc-pVDZ, DF-RHF with PySCF's default auxiliary basis
(cc-pVDZ-JKFIT), all electrons correlated. The ov DF factor is built once; fcdmft's
get_rpa_ecorr (or its outcore twin) is called unchanged for each Gauss-Legendre grid, so the
grid error is visible in the receipt. Matches the (H2O)5-50 references (nw 40, 60 as grid check).
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import pyscf
from pyscf import gto, lib, scf
from fcdmft.rpa.mol.rpa import RPA, get_rpa_ecorr, get_rpa_ecorr_outcore


def main(xyz, out, grids, outcore=False, memfrac=0.85):
    t0 = time.perf_counter()
    lines = Path(xyz).read_text().splitlines()
    mol = gto.M(atom="\n".join(lines[2:2 + int(lines[0])]), basis="cc-pvdz", verbose=4,
                max_memory=int(memfrac * float(lib.param.MAX_MEMORY)))
    mf = scf.RHF(mol).density_fit()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    nocc = mol.nelectron // 2
    receipt = {
        "geometry": str(xyz), "geometry_sha256": hashlib.sha256(Path(xyz).read_bytes()).hexdigest(),
        "n_water": mol.natm // 3, "basis": "cc-pvdz", "auxbasis": str(mf.with_df.auxbasis),
        "nao": mol.nao, "nocc": nocc, "nvir": mol.nao - nocc, "naux": mf.with_df.get_naoaux(),
        "e_rhf": float(mf.e_tot), "scf_s": time.perf_counter() - t0, "pyscf": pyscf.__version__,
        "host": platform.node(), "threads": lib.num_threads(), "outcore": outcore,
        "e_corr": {}, "wall_s": {},
    }
    Path(out).write_text(json.dumps(receipt, indent=1))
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
        ec = (get_rpa_ecorr_outcore(rpa, mf.mo_coeff, freqs, wts) if outcore
              else get_rpa_ecorr(rpa, Lpq, freqs, wts))
        receipt["e_corr"][str(nw)] = float(ec)
        receipt["wall_s"][str(nw)] = time.perf_counter() - t
        Path(out).write_text(json.dumps(receipt, indent=1))     # keep each grid as it lands
    receipt["total_s"] = time.perf_counter() - t0
    Path(out).write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xyz")
    p.add_argument("out")
    p.add_argument("--nw", default="40,60")
    p.add_argument("--outcore", action="store_true")
    p.add_argument("--memfrac", type=float, default=0.85)
    a = p.parse_args()
    main(a.xyz, a.out, [int(x) for x in a.nw.split(",")], a.outcore, a.memfrac)
