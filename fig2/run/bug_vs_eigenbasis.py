"""How close is the BUG basis to the eigenbasis of the exact amplitudes?  (manuscript task #6, Ke 2026-10-15)

System: Hohenstein-Martinez (H2O)5, cc-pVDZ / cc-pVDZ-JKFIT, DF-RHF, all electrons (the Fig. 1 system).
Exact amplitudes:
  MP2 (direct amplitude equation, as in pytc's BUG-MP2):  D T + T D = V,  D = diag(e_i - e_a) < 0,
       E_d = 2 tr(V T) (direct part of the MP2 energy; E = tr((2V - K) T) also reported);
  dRPA (pytc convention): 2V + A T + T A + 2 T V T = 0, A = D+ + 2V, D+ = diag(e_a - e_i), E = tr(V T).
For each tau, BUG runs to convergence (relative truncation) and gives U (N x r), S.  Compared with the
exact T* = sum_x s_x u_x u_x^T:
  * principal angles between span(U) and the top-r eigenvectors of T* (by |s|);
  * captured norm |U^T T* U|_F^2 / |T*|_F^2 vs the optimum sum_{top r} s^2 / |T*|^2;
  * energy error of BUG, of the eigen-truncation of T* at the same r, and the exact eigen-truncation
    identities  MP2: dE_d = 4 sum_disc s^2 <u|D+|u>;  dRPA: dE = sum_disc s^2 <u|A|u> / (1 + s^2).
  * per direction: |s_x| of T*, the core spectrum of BUG, the spectrum of U^T T* U, and the captured
    fraction |U^T u_x|^2 of every exact eigenvector up to rank 3r.
Writes bug_vs_eigenbasis.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sla
from pyscf import gto, scf

from pytc.solver.bug_mp2 import bug_mp2_amplitudes, bug_mp2_energy, df_kernel
from pytc.solver.bug_rpa import kernel as rpa_kernel, rpa_inputs

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "ccsd_t" / "manifest_water_martinez.json"
TAUS = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]

row = [r for r in json.loads(MANIFEST.read_text()) if r["system"] == "martinez_water_5"][0]
mol = gto.M(atom=row["atom"], basis="cc-pvdz", verbose=0)
mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-11; mf.kernel()
B, eia = rpa_inputs(mf)
B, eia = np.asarray(B), np.asarray(eia)
o, v = eia.shape; N = o * v
Bm = B.reshape(N, -1); V = Bm @ Bm.T
d = eia.reshape(-1)                                   # e_i - e_a < 0
dp = -d
# exchange kernel K_{ia,jb} = (ib|ja)
B4 = B.reshape(o, v, -1)
K = np.einsum("ibQ,jaQ->iajb", B4, B4, optimize=True).reshape(N, N)


def eig_desc(T):
    s, Q = np.linalg.eigh(T)
    idx = np.argsort(-np.abs(s))
    return s[idx], Q[:, idx]


def compare(T, s, Q, U, r, metric, e_fun, e_bug, kind):
    Qr = Q[:, :r]
    cos = np.clip(np.linalg.svd(U.T @ Qr, compute_uv=False), 0, 1)
    ang = np.degrees(np.arccos(cos))
    tot = float(np.sum(s ** 2))
    cap_bug = float(np.sum((U.T @ T @ U) ** 2)) / tot
    cap_opt = float(np.sum(s[:r] ** 2)) / tot
    Tr = (Qr * s[:r]) @ Qr.T
    E = e_fun(T)
    disc_s, disc_Q = s[r:], Q[:, r:]
    mexp = np.einsum("ix,ij,jx->x", disc_Q, metric, disc_Q)
    pred = float(np.sum(disc_s ** 2 * mexp * (4.0 if kind == "mp2" else 1.0 / (1.0 + disc_s ** 2))))
    keep = min(len(s), 3 * r)
    capx = np.sum((U.T @ Q[:, :keep]) ** 2, axis=0)            # |U^T u_x|^2 per exact eigenvector
    sb = np.sort(np.abs(np.linalg.eigvalsh(U.T @ T @ U)))[::-1]
    return dict(per_direction=dict(s_exact_abs=np.abs(s[:keep]).tolist(), captured=capx.tolist(),
                                   s_projected_abs=sb.tolist()),
                rank=int(r), angle_max_deg=float(ang.max()), angle_median_deg=float(np.median(ang)),
                mean_cos2=float(np.mean(cos ** 2)), captured_bug=cap_bug, captured_opt=cap_opt,
                dE_bug=float(e_bug - E), dE_eig=float(e_fun(Tr) - E), dE_eig_identity=pred,
                discarded_weight=float(np.sum(disc_s ** 2) / tot))


out = {"system": "martinez_water_5", "basis": "cc-pvdz", "nov": N, "taus": TAUS, "mp2": [], "rpa": []}
# ---- MP2 (direct amplitude equation) ----
Tm = V / (d[:, None] + d[None, :])
sm, Qm = eig_desc(Tm)
e_d = lambda T: 2.0 * float(np.sum(V * T))
out["mp2_exact"] = dict(E_direct=e_d(Tm), E_full=float(np.sum((2 * V - K) * Tm)))
for tau in TAUS:
    t0 = time.perf_counter()
    res = bug_mp2_amplitudes(df_kernel(B, direct_only=True), eia, tau=tau, conv=1e-12)
    U = np.asarray(res.U).reshape(N, -1); S = np.asarray(res.S)
    Tb = (U * S) @ U.T
    rec = compare(Tm, sm, Qm, U, U.shape[1], np.diag(dp), e_d, e_d(Tb), "mp2")
    rec["per_direction"]["s_bug_abs"] = sorted(np.abs(S).tolist(), reverse=True)
    rec.update(tau=tau, iterations=int(res.iterations), E_full_bug=float(np.sum((2 * V - K) * Tb)),
               seconds=time.perf_counter() - t0)
    out["mp2"].append(rec); print("mp2", json.dumps({k: v for k, v in rec.items() if k != "per_direction"}), flush=True)
# ---- dRPA ----
sd = np.sqrt(dp)
w2, Z = sla.eigh(sd[:, None] * (np.diag(dp) + 4 * V) * sd[None, :], driver="evr")
w = np.sqrt(w2)
XpY = sd[:, None] * Z / np.sqrt(w)[None, :]; XmY = (Z * np.sqrt(w)[None, :]) / sd[:, None]
X, Y = (XpY + XmY) / 2, (XpY - XmY) / 2
Tr_ = np.linalg.solve(X.T, Y.T).T; Tr_ = (Tr_ + Tr_.T) / 2
A = np.diag(dp) + 2 * V
print("dRPA Riccati residual", np.abs(2 * V + A @ Tr_ + Tr_ @ A + 2 * Tr_ @ V @ Tr_).max(), flush=True)
sr, Qr_ = eig_desc(Tr_)
e_r = lambda T: float(np.sum(V * T))
out["rpa_exact"] = dict(E=e_r(Tr_))
for tau in TAUS:
    t0 = time.perf_counter()
    res = rpa_kernel(B, eia, tau=tau, aug_k=0.35, aug_sel="residual", conv=1e-12)
    U = np.asarray(res.U).reshape(N, -1); S = np.asarray(res.S)
    rec = compare(Tr_, sr, Qr_, U, U.shape[1], A, e_r, float(res.energy), "rpa")
    rec["per_direction"]["s_bug_abs"] = sorted(np.abs(S).tolist(), reverse=True)
    rec.update(tau=tau, iterations=int(res.iterations), seconds=time.perf_counter() - t0)
    out["rpa"].append(rec); print("rpa", json.dumps({k: v for k, v in rec.items() if k != "per_direction"}), flush=True)
(HERE / "bug_vs_eigenbasis.json").write_text(json.dumps(out, indent=1))
