"""Fig. 1(d) companion (manuscript task #7, item 1, Ke 2026-10-19): energy errors of BUG and of the spectral
truncation of the exact amplitudes for FULL MP2 (with exchange) and CCSD, on the Fig. 1 system.

System: Hohenstein-Martinez (H2O)5, cc-pVDZ / cc-pVDZ-JKFIT, DF-RHF (conv_tol 1e-11), all electrons,
pair dimension 2375 -- exactly as bug_vs_eigenbasis.py, whose direct-MP2 rows are reproduced as a check.

MP2:  the amplitude equation has no exchange (T = V / (D + D^T), the BUG-MP2 amplitudes of
      bug_vs_eigenbasis.py); the full energy is E = tr[(2V - K) T] with K_{ia,jb} = (ib|ja).
      dE_bug  = E_full(T_BUG) - E_full(T*),  dE_eig = E_full(top-r eigen-truncation of T*) - E_full(T*).
CCSD: canonical PySCF DF-RCCSD (same mf, all electrons, conv 1e-10) gives T1*, T2*; T2* as the pair matrix
      M_{ia,jb} = t_ij^ab.  BUG-CCSD (pytc low_rank_ccsd, the manuscript CCSD settings) at each tau gives
      its own energy; the spectral reference keeps T1* and truncates M to the top-r eigenpairs by |s|
      (r = BUG rank), energy from PySCF's CCSD energy functional.  Neither error has a sign guarantee.
Writes full_mp2_ccsd.json next to this script.
  JAX_ENABLE_X64=1 PYTHONPATH=<pytc>:<this dir>/../ccsd_t python full_mp2_ccsd.py
"""
import json
import time
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf

from pytc.solver.bug_ccsd import low_rank_ccsd
from pytc.solver.bug_mp2 import bug_mp2_amplitudes, df_kernel
from pytc.solver.bug_rpa import rpa_inputs

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "ccsd_t" / "manifest_water_martinez.json"
TAUS = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
CCSD_SETTINGS = dict(maxiter=45, damp=1.0, aug_precond="jacobi", aug_sel="svd", aug_k=32,
                     aug_warmup=True, quadratic_mode="device", quadratic_block=16)

row = [r for r in json.loads(MANIFEST.read_text()) if r["system"] == "martinez_water_5"][0]
mol = gto.M(atom=row["atom"], basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-11; mf.kernel()
B, eia = rpa_inputs(mf)
B, eia = np.asarray(B), np.asarray(eia)
o, v = eia.shape; N = o * v
Bm = B.reshape(N, -1); V = Bm @ Bm.T
d = eia.reshape(-1)
B4 = B.reshape(o, v, -1)
K = np.einsum("ibQ,jaQ->iajb", B4, B4, optimize=True).reshape(N, N)


def eig_desc(T):
    s, Q = np.linalg.eigh(T)
    idx = np.argsort(-np.abs(s))
    return s[idx], Q[:, idx]


def trunc(s, Q, r):
    return (Q[:, :r] * s[:r]) @ Q[:, :r].T


out = {"system": "martinez_water_5", "basis": "cc-pvdz", "auxbasis": "cc-pvdz-jkfit", "electrons": "all",
       "nov": N, "taus": TAUS, "e_rhf": float(mf.e_tot), "mp2_full": [], "ccsd": []}

# ---- full MP2 ----
Tm = V / (d[:, None] + d[None, :])
sm, Qm = eig_desc(Tm)
e_full = lambda T: float(np.sum((2 * V - K) * T))
e_dir = lambda T: 2.0 * float(np.sum(V * T))
out["mp2_exact"] = dict(E_full=e_full(Tm), E_direct=e_dir(Tm))
for tau in TAUS:
    t0 = time.perf_counter()
    res = bug_mp2_amplitudes(df_kernel(B, direct_only=True), eia, tau=tau, conv=1e-12)
    U = np.asarray(res.U).reshape(N, -1); S = np.asarray(res.S); r = U.shape[1]
    Tb, Te = (U * S) @ U.T, trunc(sm, Qm, r)
    rec = dict(tau=tau, rank=int(r), dE_full_bug=e_full(Tb) - e_full(Tm), dE_full_eig=e_full(Te) - e_full(Tm),
               dE_direct_bug=e_dir(Tb) - e_dir(Tm), dE_direct_eig=e_dir(Te) - e_dir(Tm),
               seconds=time.perf_counter() - t0)
    out["mp2_full"].append(rec); print("mp2", json.dumps(rec), flush=True)

# ---- CCSD ----
t0 = time.perf_counter()
mycc = cc.CCSD(mf); mycc.conv_tol = 1e-10; mycc.conv_tol_normt = 1e-8
mycc.kernel()
assert mycc.converged
eris = mycc.ao2mo()
t1x, t2x = mycc.t1, mycc.t2
M = t2x.transpose(0, 2, 1, 3).reshape(N, N)                 # M[(i,a),(j,b)] = t_ij^ab
asym = float(np.abs(M - M.T).max())
sc, Qc = eig_desc((M + M.T) / 2)
E_exact = float(mycc.e_corr)
assert abs(mycc.energy(t1x, t2x, eris) - E_exact) < 1e-10
out["ccsd_exact"] = dict(E=E_exact, seconds=time.perf_counter() - t0, pair_matrix_asymmetry=asym,
                         pyscf_class=type(mycc).__module__ + "." + type(mycc).__name__)
print("ccsd exact", json.dumps(out["ccsd_exact"]), flush=True)
for tau in TAUS:
    t0 = time.perf_counter()
    res = low_rank_ccsd(mf, tau=tau, frozen=0, **CCSD_SETTINGS)
    r = int(np.asarray(res.S).size)
    t2e = trunc(sc, Qc, r).reshape(o, v, o, v).transpose(0, 2, 1, 3)
    E_eig = float(mycc.energy(t1x, t2e, eris))
    rec = dict(tau=tau, rank=r, iterations=int(res.iterations), converged=bool(res.converged),
               stop_reason=str(res.stop_reason), dE_bug=float(res.energy) - E_exact, dE_eig=E_eig - E_exact,
               seconds=time.perf_counter() - t0)
    out["ccsd"].append(rec); print("ccsd", json.dumps(rec), flush=True)
(HERE / "full_mp2_ccsd.json").write_text(json.dumps(out, indent=1))
