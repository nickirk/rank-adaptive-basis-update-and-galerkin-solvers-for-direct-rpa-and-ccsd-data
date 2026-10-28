"""Arm A -- standard drCCD, the scheme the paper reports failing.

Dense MP2-preconditioned quadratic fixed point on

    B + E T + T E + T B T = 0

with Pulay DIIS. Two implementation notes that matter for correctness/cost:

* DIIS is required, not cosmetic. Without it the iteration diverges, and a
  divergence is not the paper's claim -- their unphysical solutions are
  *converged* fixed points with finite lam_max. DIIS is what stabilises the
  iteration onto the wrong branch, so it reproduces the failure instead of
  merely failing.

* lam_max(T^dag T) is obtained by power iteration on the matrix-free product
  v -> T (T^T v), which is O(nov^2) per matvec. A dense eigvalsh would be
  O(nov^3) with a large constant and would dominate the whole arm at decacene
  (nov = 54,720), where it costs more than the residual it is monitoring.

DIIS history is held on the host even for the GPU backend: at decacene a single
nov x nov array is 24 GB, so a depth-8 history would not fit in HBM alongside
the working set.
"""
import time
import numpy as np


def _lam_max_power(matvec, n, xp, iters=60, tol=1e-10):
    """lam_max of a symmetric PSD operator by power iteration."""
    v = xp.asarray(np.random.default_rng(0).standard_normal(n))
    v = v / xp.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = matvec(v)
        nw = float(xp.linalg.norm(w))
        if not np.isfinite(nw) or nw == 0.0:
            return nw
        v = w / nw
        if abs(nw - lam) < tol * max(nw, 1.0):
            lam = nw
            break
        lam = nw
    return lam


def run(B_ov, eia, maxiter=50, conv=1e-7, diis_depth=8, backend="numpy",
        lam_iters=60):
    if backend == "jax":
        import jax, jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        xp = jnp
        to_host = lambda a: np.asarray(a)
    else:
        xp = np
        to_host = lambda a: a

    o, v, naux = B_ov.shape
    nov = o * v
    B = xp.asarray(np.ascontiguousarray(B_ov.reshape(nov, naux)))
    d = xp.asarray(np.ascontiguousarray((-eia).reshape(nov)))   # e_a - e_i > 0
    Dsum = d[:, None] + d[None, :]
    # Direct-RPA ring-CCD Riccati, in the standard convention:
    #     A = Delta + 2K,   Bmat = 2K,   Bmat + A T + T A + T Bmat T = 0
    # with K_{ia,jb} = (ia|jb).  Splitting off the diagonal Delta gives the
    # MP2-preconditioned fixed point used below.  Ec = Tr(K T).
    K = B @ B.T                                    # (ia|jb)
    Bmat = 2.0 * K
    T = -Bmat / Dsum                               # MP2 start

    hist, t0 = [], time.time()
    status, ts, es = "max-iterations", [], []
    for it in range(1, maxiter + 1):
        lam = _lam_max_power(lambda x: T @ (T.T @ x), nov, xp, iters=lam_iters)
        Ec = float(xp.sum(K * T))
        hist.append(dict(it=it, lam_max=float(lam), Ec=Ec))
        if not np.isfinite(lam) or lam > 1e30 or not np.isfinite(Ec):
            status = "diverged"
            break
        KT = K @ T
        Tn = -(Bmat + 2.0 * (KT + KT.T) + T @ Bmat @ T) / Dsum
        err = Tn - T
        dn = float(xp.max(xp.abs(err)))
        if dn < conv:
            T, status = Tn, "converged"
            break
        if diis_depth:
            ts.append(to_host(Tn).ravel().copy())
            es.append(to_host(err).ravel().copy())
            if len(ts) > diis_depth:
                ts.pop(0); es.pop(0)
            k = len(ts)
            Bm = np.empty((k + 1, k + 1)); Bm[-1, :] = -1.0
            Bm[:, -1] = -1.0; Bm[-1, -1] = 0.0
            for i in range(k):
                for j in range(i, k):
                    Bm[i, j] = Bm[j, i] = float(es[i] @ es[j])
            rhs = np.zeros(k + 1); rhs[-1] = -1.0
            try:
                c = np.linalg.solve(Bm, rhs)[:k]
                Tn = xp.asarray(sum(ci * tv for ci, tv in zip(c, ts))
                                .reshape(nov, nov))
            except np.linalg.LinAlgError:
                pass
        T = Tn

    lam = _lam_max_power(lambda x: T @ (T.T @ x), nov, xp, iters=lam_iters)
    Ec = float(xp.sum(K * T))
    KT = K @ T
    res = float(xp.max(xp.abs(Bmat + Dsum * T + 2.0 * (KT + KT.T)
                              + T @ Bmat @ T))) \
        if np.isfinite(lam) and lam < 1e30 else float("inf")
    return dict(arm="A-standard-drCCD", status=status, iters=len(hist),
                lam_max=float(lam), physical=bool(lam < 1.0), Ec=Ec,
                care_residual=res, diis_depth=diis_depth, backend=backend,
                nov=nov, wall=time.time() - t0, hist=hist)
