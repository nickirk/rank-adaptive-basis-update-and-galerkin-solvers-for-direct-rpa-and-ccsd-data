"""Does the BUG-CCSD core track the eigenvalues of the exact CCSD doubles?  (#manuscript-bug-cc:#36, Ke 9a6828e6)

Same system and settings as full_mp2_ccsd.py (Fig. 2(b) CCSD series): Hohenstein-Martinez (H2O)5,
cc-pVDZ / cc-pVDZ-JKFIT, DF-RHF (conv_tol 1e-11), all electrons, pair dimension 2375; canonical PySCF
DF-RCCSD (conv 1e-10) gives T1*, T2*; M_{ia,jb} = t_ij^ab = sum_x s_x q_x q_x^T, sorted by |s|.
New here: the BUG-CCSD core S, basis U and t1 are KEPT at every tau and compared with M:
  * spectra: s of M, the BUG core, and the spectrum of U^T M U;
  * principal angles between span(U) and the top-r eigenvectors of M;
  * captured norm |U^T M U|_F^2 / |M|_F^2 against the optimum sum_{top r} s^2 / |M|^2;
  * per exact eigenvector (up to 3r): captured fraction |U^T q_x|^2;
  * energies with PySCF's CCSD functional: BUG's own; exact T1 + top-r truncation of M (the Fig. 2(b)
    reference); exact T1 + BUG T2; exact T1 + M projected on span(U); BUG t1 + exact T2.
Check before use: ranks and dE_bug must reproduce full_mp2_ccsd.json; E[t1_BUG, T2_BUG] from the PySCF
functional must equal the solver's energy (tests the U/S index convention).
Writes ccsd_vs_eigenbasis.json and ccsd_vs_eigenbasis_tau<tau>.npz (S, U, t1), ccsd_exact_t2_eig.npz.
  JAX_ENABLE_X64=1 PYTHONPATH=<pytc> python ccsd_vs_eigenbasis.py <manifest.json> <old full_mp2_ccsd.json> [tau ...]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf

from pytc.solver.bug_ccsd import low_rank_ccsd

OUT = Path.cwd()
MANIFEST, OLD = Path(sys.argv[1]), Path(sys.argv[2])
TAUS = [float(t) for t in sys.argv[3:]] or [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
CCSD_SETTINGS = dict(maxiter=45, damp=1.0, aug_precond="jacobi", aug_sel="svd", aug_k=32,
                     aug_warmup=True, quadratic_mode="device", quadratic_block=16)

row = [r for r in json.loads(MANIFEST.read_text()) if r["system"] == "martinez_water_5"][0]
old = {r["tau"]: r for r in json.loads(OLD.read_text())["ccsd"]}
atom = row["atom"]
if os.environ.get("SMOKE_NWATER"):                       # local smoke test only: the first n molecules
    atom = ";".join(atom.split(";")[:3 * int(os.environ["SMOKE_NWATER"])])
mol = gto.M(atom=atom, basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-11; mf.kernel()

t0 = time.perf_counter()
mycc = cc.CCSD(mf); mycc.conv_tol = 1e-10; mycc.conv_tol_normt = 1e-8
mycc.kernel()
assert mycc.converged
eris = mycc.ao2mo()
t1x, t2x = mycc.t1, mycc.t2
o, v = t1x.shape; N = o * v
M = t2x.transpose(0, 2, 1, 3).reshape(N, N); M = (M + M.T) / 2
s, Q = np.linalg.eigh(M)
idx = np.argsort(-np.abs(s)); s, Q = s[idx], Q[:, idx]
tot = float(np.sum(s ** 2))
E_exact = float(mycc.e_corr)
np.savez(OUT / "ccsd_exact_t2_eig.npz", s=s, Q=Q, t1=t1x, e_corr=E_exact, mo_coeff=mf.mo_coeff, mo_energy=mf.mo_energy)
print("ccsd exact", E_exact, "seconds", time.perf_counter() - t0, "n(s>0)", int(np.sum(s > 0)),
      "positive share of |M|^2", float(np.sum(s[s > 0] ** 2) / tot), flush=True)


def t2_of(P):
    return P.reshape(o, v, o, v).transpose(0, 2, 1, 3)


def energy(t1, P):
    return float(mycc.energy(t1, t2_of(P), eris))


out = {"system": "martinez_water_5", "basis": "cc-pvdz", "auxbasis": "cc-pvdz-jkfit", "electrons": "all",
       "nov": N, "taus": TAUS, "settings": CCSD_SETTINGS, "E_exact": E_exact, "norm2_exact": tot,
       "t1_norm_exact": float(np.linalg.norm(t1x)), "s_exact": s.tolist(), "ccsd": []}
for tau in TAUS:
    t0 = time.perf_counter()
    res = low_rank_ccsd(mf, tau=tau, frozen=0, **CCSD_SETTINGS)
    sec = time.perf_counter() - t0
    U = np.asarray(res.U).reshape(N, -1); S = np.asarray(res.S); t1 = np.asarray(res.t1); r = S.size
    np.savez(OUT / f"ccsd_vs_eigenbasis_tau{tau:g}.npz", U=U, S=S, t1=t1, energy=float(res.energy))
    Tb = (U * S) @ U.T
    Qr = Q[:, :r]
    cos = np.clip(np.linalg.svd(U.T @ Qr, compute_uv=False), 0, 1)
    ang = np.degrees(np.arccos(cos))
    Mp = U.T @ M @ U
    keep = min(N, 3 * r)
    capx = np.sum((U.T @ Q[:, :keep]) ** 2, axis=0)
    sp = np.linalg.eigvalsh(Mp); sp = sp[np.argsort(-np.abs(sp))]
    sb = S[np.argsort(-np.abs(S))]
    E_self = energy(t1, Tb)
    rec = dict(tau=tau, rank=int(r), iterations=int(res.iterations), converged=bool(res.converged),
               stop_reason=str(res.stop_reason), seconds=sec,
               orthonormality=float(np.abs(U.T @ U - np.eye(r)).max()),
               dE_bug=float(res.energy) - E_exact,
               functional_check=E_self - float(res.energy),          # must be ~0: U/S convention and DF integrals agree
               dE_eig=energy(t1x, (Qr * s[:r]) @ Qr.T) - E_exact,    # Fig. 2(b) reference
               dE_bugT2_exactT1=energy(t1x, Tb) - E_exact,
               dE_projected_exactT1=energy(t1x, U @ Mp @ U.T) - E_exact,
               dE_exactT2_bugT1=energy(t1, M) - E_exact,
               t1_error=float(np.linalg.norm(t1 - t1x)), t2_error=float(np.linalg.norm(Tb - M)),
               t2_best_error=float(np.sqrt(np.sum(s[r:] ** 2))),
               angle_max_deg=float(ang.max()), angle_median_deg=float(np.median(ang)),
               mean_cos2=float(np.mean(cos ** 2)),
               captured_bug=float(np.sum(Mp ** 2)) / tot, captured_opt=float(np.sum(s[:r] ** 2)) / tot,
               discarded_weight=float(np.sum(s[r:] ** 2) / tot),
               old_rank=old.get(tau, {}).get("rank"), old_dE_bug=old.get(tau, {}).get("dE_bug"),
               per_direction=dict(s_bug=sb.tolist(), s_projected=sp.tolist(), captured=capx.tolist()))
    out["ccsd"].append(rec)
    print("ccsd", json.dumps({k: v for k, v in rec.items() if k != "per_direction"}), flush=True)
    (OUT / "ccsd_vs_eigenbasis.json").write_text(json.dumps(out, indent=1))
