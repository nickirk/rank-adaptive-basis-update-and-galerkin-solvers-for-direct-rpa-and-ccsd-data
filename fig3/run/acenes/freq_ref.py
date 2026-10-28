"""Exact frequency-form direct-RPA energy -- independent ground truth.

Ec = 1/2 (sum_n omega_n - Tr A),  omega_n = sqrt(eig(D^1/2 (D + 4K) D^1/2)),
with D the diagonal of orbital-energy differences and K_{ia,jb} = (ia|jb).
This is O(nov^3) and shares no code path with either arm, so agreement is
evidence and not a tautology. It also yields the RPA frequencies themselves,
which is what lets us check the paper's claim that an unphysical solution sits
below the physical one by exactly a sum of omega_n.
"""
import argparse, json, time
import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fixture"); p.add_argument("--out")
    a = p.parse_args()
    z = np.load(a.fixture, allow_pickle=True)
    meta = json.loads(str(z["meta"])); B_ov, eia = z["B_ov"], z["eia"]
    o, v, naux = B_ov.shape; nov = o * v
    t0 = time.time()
    Bm = B_ov.reshape(nov, naux); K = Bm @ Bm.T
    D = (-eia).reshape(nov)
    Dh = np.sqrt(D)
    M = Dh[:, None] * (np.diag(D) + 4.0 * K) * Dh[None, :]
    w = np.sqrt(np.linalg.eigvalsh(M))
    Ec = 0.5 * (w.sum() - D.sum() - 2.0 * np.trace(K))
    out = dict(system=meta.get("system"), nov=nov, Ec_freq=float(Ec),
               omega_min=float(w.min()), omega_max=float(w.max()),
               wall=time.time() - t0)
    print("FREQ " + json.dumps(out))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
