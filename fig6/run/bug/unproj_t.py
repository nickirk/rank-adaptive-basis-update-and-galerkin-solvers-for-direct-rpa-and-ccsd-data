"""Task #192 (Ke fb456ca1): unprojected (T) from BUG-CCSD amplitudes.

t2 = U S U^T and t1 are rebuilt in the orbitals saved with the amplitudes, and PySCF's DF-RCCSD (T)
(canonical orbital denominators, no projection of the triples) is evaluated on them.  This is the
value the memory-lean factorized implementation must reproduce; its cost is that of canonical (T).
  python unproj_t.py RECEIPT.json [OUT.json]   (RECEIPT.amps.npz next to it; system name from the receipt)
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import cc, lib

from systems import df_rhf, molecule


def t2_from_factors(U, S, o, v):
    U = np.asarray(U).reshape(o * v, -1)
    M = (U * np.asarray(S)) @ U.T                       # M[(i,a),(j,b)] = t_ij^ab
    return np.ascontiguousarray(M.reshape(o, v, o, v).transpose(0, 2, 1, 3))


def main(receipt, out=None):
    receipt = Path(receipt)
    rec = json.loads(receipt.read_text())
    z = np.load(receipt.with_suffix(".amps.npz"))
    mol, frozen, _ = molecule(rec["system"], max_memory=int(0.85 * float(lib.param.MAX_MEMORY)))
    mf = df_rhf(mol, rec["system"])
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = z["mo_coeff"], z["mo_energy"], z["mo_occ"]
    mycc = cc.CCSD(mf, frozen=frozen)
    o, v = int(mycc.nocc), int(mycc.nmo - mycc.nocc)
    t1 = np.asarray(z["t1"]).reshape(o, v)
    t2 = t2_from_factors(z["U"], z["S"], o, v)
    t0 = time.perf_counter()
    eris = mycc.ao2mo(mf.mo_coeff)
    e_ccsd_check = float(mycc.energy(t1, t2, eris))
    print(f"E_CCSD from rebuilt amplitudes {e_ccsd_check:.12f}  receipt {rec['e_ccsd']:.12f}", flush=True)
    e_t = float(mycc.ccsd_t(t1, t2, eris))
    res = dict(system=rec["system"], tau=rec["tau"], rank=int(np.asarray(z["S"]).size), nocc_active=o, nvir=v,
               e_ccsd_receipt=rec["e_ccsd"], e_ccsd_from_rebuilt_amps=e_ccsd_check,
               e_t_projected_receipt=rec.get("e_t"), e_t_unprojected=e_t, wall_s=time.perf_counter() - t0,
               peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 * (1 if sys.platform != "darwin" else 1 / 1024),
               receipt=str(receipt))
    Path(out or receipt.with_name(receipt.stem + ".unproj_t.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
