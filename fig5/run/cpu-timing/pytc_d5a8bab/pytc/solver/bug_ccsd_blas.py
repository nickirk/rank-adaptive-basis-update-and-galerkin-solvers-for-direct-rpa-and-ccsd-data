"""NumPy/BLAS kernels of BUG-CCSD for CPU runs.

XLA's float64 GEMM on a CPU runs well below the platform BLAS: an 8192^2
GEMM on a 48-core Xeon Gold 6442Y ran at 1.45 TFLOP/s in jax.numpy against
3.35 in NumPy/OpenBLAS.  When ``bug_helper.host_blas()`` is set (the default
when JAX runs on the CPU), :mod:`pytc.solver.bug_ccsd` routes its sixth- and
fifth-order contractions through the kernels below: the same quantities as
the JAX kernels, as NumPy GEMMs on host arrays.  Index orders are chosen so
that every large contraction is one GEMM (or a batch of GEMMs) without
transposing a pair-space array, and running sums use BLAS ``beta = 1``
accumulation instead of a separate array addition.
"""

from __future__ import annotations

import ctypes
import glob
import os
import time

import numpy as np

from pytc.solver.bug_helper import _aux_major

# Scratch target for one auxiliary panel (bytes).
PANEL_BYTES = 8e9


def _numpy_cblas_dgemm():
    """``cblas_dgemm`` of the OpenBLAS that NumPy itself links, or None.

    SciPy wheels bundle a second OpenBLAS with its own thread pool; alternating
    NumPy GEMMs with ``scipy.linalg.blas.dgemm`` made two 48-thread pools contend
    and ran the ladder ~50x slow on a 48-core node.  Accumulation therefore calls
    NumPy's own library (ILP64 ``scipy_cblas_dgemm64_`` in NumPy wheels).
    """
    libs = glob.glob(os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs",
                                  "libscipy_openblas64_*.so*"))
    for path in libs:
        try:
            fn = ctypes.CDLL(path).scipy_cblas_dgemm64_
        except (OSError, AttributeError):
            continue
        i64, dbl, ptr = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i64, i64, i64, dbl, ptr, i64,
                       ptr, i64, dbl, ptr, i64]
        fn.restype = None
        return fn
    return None


_DGEMM = _numpy_cblas_dgemm()
_ROW, _N, _T = 101, 111, 112


def _operand(X):
    """(array, transpose flag, leading dimension) for a row-major cblas operand."""
    if X.flags.c_contiguous:
        return X, _N, max(1, X.shape[1])
    if X.flags.f_contiguous:
        return X, _T, max(1, X.shape[0])
    s0, s1 = X.strides
    if s1 == X.itemsize and s0 >= X.itemsize * X.shape[1]:
        return X, _N, s0 // X.itemsize
    if s0 == X.itemsize and s1 >= X.itemsize * X.shape[0]:
        return X, _T, s1 // X.itemsize
    X = np.ascontiguousarray(X)
    return X, _N, max(1, X.shape[1])


def _ldc(C):
    """Leading dimension of a row-major output with contiguous rows, else None."""
    if C.flags.c_contiguous:
        return max(1, C.shape[1])
    s0, s1 = C.strides
    if s1 == C.itemsize and s0 >= C.itemsize * C.shape[1]:
        return s0 // C.itemsize
    return None


def gemm_acc(C, A, B, alpha=1.0):
    """``C += alpha * A @ B`` in place (BLAS beta = 1); ``C`` has contiguous rows."""
    if C.size == 0 or A.shape[1] == 0:
        return
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ldc = _ldc(C) if C.dtype == np.float64 else None
    if _DGEMM is None or ldc is None:
        C += alpha * (A @ B)
        return
    a, ta, lda = _operand(A)
    b, tb, ldb = _operand(B)
    m, k = A.shape
    n = B.shape[1]
    _DGEMM(_ROW, ta, tb, m, n, k, alpha, a.ctypes.data, lda, b.ctypes.data, ldb, 1.0,
           C.ctypes.data, ldc)


def _step(bytes_per_aux, cap):
    return max(1, min(int(cap), int(PANEL_BYTES // max(bytes_per_aux, 1))))


def _per_state_aux_major(a):
    return np.ascontiguousarray(np.moveaxis(a, -1, 0))


def _blocks(n, size):
    return [slice(start, min(start + size, n)) for start in range(0, n, size)]


# --------------------------------------------------------------------------
# DF exchange, energy and the crossed amplitude
# --------------------------------------------------------------------------
def exchange_action(B_ov, V):
    """``result[k,c,z] = sum_{Q,l,d} B[k,d,Q] V[l,d,z] B[l,c,Q]``.

    Per occupied k, M[Q,(l,z)] = B[Q,k,:] V and result[k] = B[(Q,l),:]^T M:
    two GEMMs with no transposed copy of the (Q, k, l, z) intermediate.
    """
    V = np.asarray(V)
    o, v, width = V.shape
    B = _aux_major(B_ov)  # [Q,l,c]
    V_dlz = np.ascontiguousarray(V.transpose(1, 0, 2)).reshape(v, o * width)
    out = np.zeros((o, v, width))
    step = _step(8 * o * width, 512)
    for q0 in range(0, B.shape[0], step):
        panel = B[q0:q0 + step]
        nq = panel.shape[0]
        lc = panel.reshape(nq * o, v)
        for k in range(o):
            middle = np.ascontiguousarray(panel[:, k, :]) @ V_dlz  # [Q,(l,z)]
            gemm_acc(out[k], lc.T, middle.reshape(nq * o, width))
    return out


def exchange_energy(B_ov, V):
    """``result[z] = sum_{k,c,l,d} (kd|lc) V[k,c,z] V[l,d,z]``.

    The exchange action keeps the reduction inside GEMMs; the elementwise
    form of the JAX kernel would be a single-threaded NumPy sum.
    """
    V = np.asarray(V)
    return np.einsum("kcz,kcz->z", V, exchange_action(B_ov, V))


def crossed_amplitude_action(U, S, V, *, rank_block=32):
    """``result[i,a,z] = sum_{k,c} T[i,c,k,a] V[k,c,z]``, T = U diag(S) U^T.

    Per rank block, A[i,(x,k),z] = sum_c U[i,c,x] V[k,c,z] is one GEMM and
    the sum over (x, k) a batch of GEMMs over i.
    """
    U, S, V = np.asarray(U), np.asarray(S), np.asarray(V)
    o, v, rank = U.shape
    width = V.shape[2]
    V_ckz = np.ascontiguousarray(V.transpose(1, 0, 2)).reshape(v, o * width)
    out = np.zeros((o, v, width))
    nb = _step(8 * o * o * width, rank_block)
    for x0 in range(0, rank, nb):
        x1 = min(x0 + nb, rank)
        n = x1 - x0
        left = np.ascontiguousarray(U[:, :, x0:x1].transpose(0, 2, 1)).reshape(o * n, v)
        A = (left @ V_ckz).reshape(o, n * o, width)  # [i, (x,k), z]
        right = np.ascontiguousarray(
            (U[:, :, x0:x1] * S[x0:x1]).transpose(2, 0, 1)).reshape(n * o, v)  # [(x,k), a]
        for i in range(o):
            gemm_acc(out[i], right.T, A[i])
    return out


# --------------------------------------------------------------------------
# The particle ladder Wvvvv.tau
# --------------------------------------------------------------------------
def _ladder_factors(t1, U, S):
    o, v, rank = U.shape
    factors = np.concatenate((U, t1[:, :, None]), axis=2)
    weights = np.concatenate((S, np.ones(1)))
    F_c = np.ascontiguousarray(factors.transpose(1, 0, 2)).reshape(v, o * (rank + 1))
    return F_c, weights


def vvvv_action(B_ov, B_vv, t1, U, S, V, block_q=16):
    """Complete dressed ``Wvvvv.tau`` group applied to ``V``, (o, v, w)."""
    o, v, rank = U.shape
    width = V.shape[2]
    rt = rank + 1
    F_c, weights = _ladder_factors(t1, U, S)
    V_m = np.ascontiguousarray(V.transpose(1, 0, 2)).reshape(v * o, width)
    t1_V = np.ascontiguousarray(np.matmul(t1, V).transpose(1, 0, 2)).reshape(o * o, width)
    vv, ov = _aux_major(B_vv), _aux_major(B_ov)
    acc = np.zeros((v * o, width))
    acc_v = acc.reshape(v, o * width)
    step = _step(8 * (v + o) * o * rt, block_q)
    for q0 in range(0, vv.shape[0], step):
        nq = min(step, vv.shape[0] - q0)
        RB = (vv[q0:q0 + nq].reshape(nq * v, v) @ F_c).reshape(nq, v * o, rt)
        Z = (ov[q0:q0 + nq].reshape(nq * o, v) @ F_c).reshape(nq, o * o, rt)
        for q in range(nq):
            HB = RB[q].T @ V_m
            HA = Z[q].T @ t1_V
            gemm_acc(acc, RB[q], weights[:, None] * (HB - HA))
            Y = Z[q] @ (weights[:, None] * HB)
            gemm_acc(acc_v, t1.T, Y.reshape(o, o * width), alpha=-1.0)
    return np.ascontiguousarray(acc.reshape(v, o, width).transpose(1, 0, 2))


def vvvv_projected(B_ov, B_vv, t1, U, S, Q, block_q=16):
    """``Q^T Wvvvv.tau Q`` with one projection per side."""
    o, v, rank = U.shape
    k = Q.shape[2]
    rt = rank + 1
    F_c, weights = _ladder_factors(t1, U, S)
    Q_m = np.ascontiguousarray(Q.transpose(1, 0, 2)).reshape(v * o, k)
    t1_Q = np.ascontiguousarray(np.matmul(t1, Q).transpose(1, 0, 2)).reshape(o * o, k)
    vv, ov = _aux_major(B_vv), _aux_major(B_ov)
    core = np.zeros((k, k))
    step = _step(8 * (v + o) * o * rt, block_q)
    for q0 in range(0, vv.shape[0], step):
        nq = min(step, vv.shape[0] - q0)
        RB = (vv[q0:q0 + nq].reshape(nq * v, v) @ F_c).reshape(nq, v * o, rt)
        Z = (ov[q0:q0 + nq].reshape(nq * o, v) @ F_c).reshape(nq, o * o, rt)
        for q in range(nq):
            virtual = RB[q].T @ Q_m
            occupied = Z[q].T @ t1_Q
            core += (virtual.T @ (weights[:, None] * (virtual - occupied))
                     - occupied.T @ (weights[:, None] * virtual))
    return core


# --------------------------------------------------------------------------
# Ring intermediates
# --------------------------------------------------------------------------
def w2_direct(t1, normal_probe, transpose_probe, B_oo, B_ov, B_vv, block_q=8):
    """Dressed direct half of the Wvovo ring and of its transpose.

    Per occupied k (or i) one GEMM over a whole auxiliary panel,
    [(Q,a), b] @ probe[k] -> [k,(Q,a),z]; the occupied factor then contracts
    (k, Q) in one GEMM.  ``block_q`` is the JAX panel size and only a floor here.
    """
    normal_probe = np.asarray(normal_probe)
    transpose_probe = np.asarray(transpose_probe)
    o, v, width = normal_probe.shape
    oo, ov, vv = _aux_major(B_oo), _aux_major(B_ov), _aux_major(B_vv)
    normal = np.zeros((o, v * width))
    transpose = np.zeros((o, v * width))
    step = _step(8 * o * v * width, max(block_q, 64))
    middle = np.empty((o, step, v, width))
    for q0 in range(0, ov.shape[0], step):
        nq = min(step, ov.shape[0] - q0)
        occupied = oo[q0:q0 + nq] + np.matmul(ov[q0:q0 + nq], t1.T)          # [Q,k,i]
        virtual = vv[q0:q0 + nq] - np.matmul(t1.T, ov[q0:q0 + nq])           # [Q,a,b]
        mid = middle[:, :nq]
        # mid[k,Q,a,z] = sum_b virtual[Q,a,b] normal_probe[k,b,z]
        rows = virtual.reshape(nq * v, v)
        for k in range(o):
            np.matmul(rows, normal_probe[k], out=mid[k].reshape(nq * v, width))
        occ_kq = np.ascontiguousarray(occupied.transpose(1, 0, 2)).reshape(o * nq, o)  # [(k,Q), i]
        gemm_acc(normal, occ_kq.T, mid.reshape(o * nq, v * width))
        # mid[i,Q,c,z] = sum_a virtual[Q,a,c] transpose_probe[i,a,z]
        rows = np.ascontiguousarray(virtual.transpose(0, 2, 1)).reshape(nq * v, v)
        for i in range(o):
            np.matmul(rows, transpose_probe[i], out=mid[i].reshape(nq * v, width))
        occ_k_iq = np.ascontiguousarray(occupied.transpose(1, 2, 0)).reshape(o, o * nq)  # [k,(i,Q)]
        gemm_acc(transpose, occ_k_iq, mid.reshape(o * nq, v * width))
    return normal.reshape(o, v, width), transpose.reshape(o, v, width)


def w1_outer_factors(t1, U, S, B_oo, B_ov, B_vv, crossed_df, *, aux_block=32):
    """``Wvoov`` left DF factors (o*v, naux) and the crossed tau DF block."""
    o, v, naux = B_ov.shape
    U2 = U.reshape(o * v, -1)
    weighted = U2 * S[None]
    oo, ov, vv = _aux_major(B_oo), _aux_major(B_ov), _aux_major(B_vv)
    crossed = _per_state_aux_major(crossed_df)
    result = np.empty((o * v, naux))
    crossed_tau = np.empty((o, v, naux))
    for q0 in range(0, naux, aux_block):
        Q = slice(q0, min(q0 + aux_block, naux))
        nq = Q.stop - Q.start
        t1_crossed = np.matmul(np.matmul(t1, ov[Q].transpose(0, 2, 1)), t1)
        value = (ov[Q] + np.matmul(t1, vv[Q].transpose(0, 2, 1))
                 - np.matmul(oo[Q].transpose(0, 2, 1), t1)
                 - t1_crossed - 0.5 * crossed[Q])
        overlap = ov[Q].reshape(nq, o * v) @ U2
        value += (overlap @ weighted.T).reshape(nq, o, v)
        result[:, Q] = value.reshape(nq, o * v).T
        crossed_tau[:, :, Q] = np.moveaxis(crossed[Q] + t1_crossed, 0, 2)
    return result, crossed_tau


def w1_actions(U, S, B_ov, normal_probe, transpose_probe, cache):
    """Apply Wvoov and its transpose to two probe blocks in one DF pass."""
    o, v, naux = B_ov.shape
    rank = S.size
    left = cache["w1_left"]
    B_flat = B_ov.reshape(o * v, naux)
    normal_flat = normal_probe.reshape(o * v, -1)
    transpose_flat = transpose_probe.reshape(o * v, -1)
    normal = left @ (B_flat.T @ normal_flat)
    transpose = B_flat @ (left.T @ transpose_flat)
    U_flat = U.reshape(o * v, rank)
    right = cache["exchange_u"].reshape(o * v, rank)
    gemm_acc(transpose, right, S[:, None] * (U_flat.T @ transpose_flat), alpha=-0.5)
    gemm_acc(normal, U_flat, S[:, None] * (right.T @ normal_flat), alpha=-0.5)
    return normal.reshape(o, v, -1), transpose.reshape(o, v, -1)


def pair_amplitude_action(U, S, V):
    """Apply ``U diag(S) U^T`` to a probe block."""
    o, v, rank = U.shape
    U_flat = U.reshape(o * v, rank)
    V_flat = V.reshape(o * v, V.shape[2])
    return (U_flat @ (S[:, None] * (U_flat.T @ V_flat))).reshape(V.shape)


def one_body_actions(U, S, V, Lvv, Loo):
    """Apply the virtual and occupied one-body groups with GEMMs."""
    o, v, rank = U.shape
    width = V.shape[2]
    U_flat = U.reshape(o * v, rank)
    V_flat = V.reshape(o * v, width)
    overlap = U_flat.T @ V_flat
    virtual_u = np.matmul(Lvv, U).reshape(o * v, rank)
    n5 = virtual_u @ (S[:, None] * overlap)
    gemm_acc(n5, U_flat, S[:, None] * (virtual_u.T @ V_flat))
    occupied_u = np.tensordot(Loo.T, U, axes=(1, 0)).reshape(o * v, rank)
    n6 = -(occupied_u @ (S[:, None] * overlap))
    gemm_acc(n6, U_flat, S[:, None] * (occupied_u.T @ V_flat), alpha=-1.0)
    return n5.reshape(o, v, width), n6.reshape(o, v, width)


# --------------------------------------------------------------------------
# The pair operator X (see bug_ccsd: occupied ladder and crossed ring)
#
# Kept in GEMM-friendly orders:
#   D[k,l,c,d] = (kc|ld)                    (direct rows, a batch of B_k B_l^T)
#   T[i,j,c,d] = sum_x U[i,c,x] S_x U[j,d,x] (a batch of (U_i S) U_j^T)
#   O[k,l,i,j] = D[(k,l),(c,d)] T[(i,j),(c,d)]^T
#   Z[i,k,c,b] = sum_{l,d} D[k,l,d,c] T[i,l,d,b]   (Z[k,c,i,b] of bug_ccsd)
#   F[i,b,j,a] = sum_{k,c} Z[i,k,c,b] t[k,c,j,a]
# --------------------------------------------------------------------------
class DFDirectBlocks:
    """(kc|ld) for occupied row blocks K, rebuilt from B_ov by one GEMM per block."""

    def __init__(self, B_ov):
        self._B = B_ov
        self._flat = B_ov.reshape(-1, B_ov.shape[2])

    def kcld(self, K):
        """[k,c,l,d] = (kc|ld)."""
        o, v, naux = self._B.shape
        return (self._B[K].reshape(-1, naux) @ self._flat.T).reshape(-1, v, o, v)

    def __getitem__(self, K):
        """[k,l,c,d] = (kc|ld)."""
        return np.ascontiguousarray(self.kcld(K).transpose(0, 2, 1, 3))


def _pair_rows(U_rows, S, U):
    """T[i,j,c,d] = sum_x U[i,c,x] S_x U[j,d,x] for the rows i of U_rows (one GEMM)."""
    ni, v, rank = U_rows.shape
    o = U.shape[0]
    T = ((U_rows * S).reshape(ni * v, rank) @ U.reshape(o * v, rank).T).reshape(ni, v, o, v)
    return np.ascontiguousarray(T.transpose(0, 2, 1, 3))


def _forward_rows(U_rows, S, U_cj):
    """t[k,c,j,a] = sum_x U[k,a,x] S_x U[j,c,x] for the rows k of U_rows;
    ``U_cj`` is U as [(c,j), x]."""
    return np.matmul(U_cj[None], (U_rows * S).transpose(0, 2, 1))  # (k, (c,j), a)


class QuadraticOperator:
    """Exact quadratic operator X (as ``bug_ccsd.QuadraticOperator``), on the host.

    ``direct`` gives (kc|ld) row blocks: a :class:`DFDirectBlocks` (as [k,l,c,d])
    or an (o, v, o, v) array in the [k,c,l,d] order of ``bug_ccsd``.
    ``resident=False`` keeps only the upper triangle of the symmetric X.
    """

    def __init__(self, t1, U, S, direct, B=None, *, block=8, resident=True, apply_rows=8192):
        t1, U, S = (np.asarray(x, dtype=np.float64) for x in (t1, U, S))
        o, v, _ = U.shape
        nov = o * v
        self._resident = bool(resident)
        self.timings = {"device_build": 0.0, "device_to_host": 0.0, "apply": 0.0}
        # Sub-stage walls (host_*), reported as state_quadratic_host_* kernel times.
        for name in ("occupied", "ladder", "ring", "dressed", "forward", "assemble"):
            self.timings["host_" + name] = 0.0
        clock = [time.perf_counter()]

        def lap(name):
            now = time.perf_counter()
            self.timings["host_" + name] += now - clock[0]
            clock[0] = now

        if isinstance(direct, DFDirectBlocks):
            rows, kcld = direct.__getitem__, direct.kcld
        else:
            dense = np.asarray(direct)  # [k,c,l,d]
            rows = lambda K: np.ascontiguousarray(dense[K].transpose(0, 2, 1, 3))  # noqa: E731
            kcld = lambda K: dense[K]  # noqa: E731
        blocks = _blocks(o, int(block))
        start = clock[0] = time.perf_counter()
        O = np.empty((o, o, o, o))
        for K in blocks:
            D = rows(K).reshape(-1, v * v)
            for I in blocks:
                T = _pair_rows(U[I], S, U).reshape(-1, v * v)
                O[K, :, I, :] = (D @ T.T).reshape(K.stop - K.start, o, I.stop - I.start, o)
        W = np.ascontiguousarray(O.transpose(2, 3, 0, 1))  # [i,j,k,l]
        O = D = T = None
        if B is not None:
            B_oo, B_ov, B_vv = B
            occupied = B_oo + np.einsum("kaQ,ia->kiQ", B_ov, t1, optimize=True)  # [k,i,Q]
            occ_flat = occupied.reshape(o * o, -1)
            W += (occ_flat @ occ_flat.T).reshape(o, o, o, o).transpose(1, 3, 0, 2)
        U_cj = np.ascontiguousarray(U.transpose(1, 0, 2)).reshape(nov, -1)
        U_flat = U.reshape(nov, -1)
        U_tau = np.concatenate((U, t1[:, :, None]), axis=2)
        S_tau = np.concatenate((S, np.ones(1)))
        self._panels = []
        lap("occupied")
        for I in blocks:
            ni = I.stop - I.start
            R = np.zeros((ni * o, v * v))  # [(i,j),(a,b)]: ladder R, then + forward ring F
            for K in blocks:
                W_IK = np.ascontiguousarray(W[I][:, :, K, :]).reshape(ni * o, -1)
                gemm_acc(R, W_IK, _pair_rows(U_tau[K], S_tau, U_tau).reshape(-1, v * v))
            lap("ladder")
            # Crossed ring Z[k,c,i,b] = sum_{l,d} (kd|lc) t[i,d,l,b] and forward ring
            # F[j,a,i,b] = sum_{k,c} t[k,a,j,c] Z[k,c,i,b], both as large GEMMs.
            # Tt[(d,l),(i,b)] = t[i,d,l,b]; per k, (kc|ld) read as [(c,l),d] is
            # (kd|lc) as [(d,l),c] after renaming c<->d.
            Tt = ((U[I] * S).reshape(ni * v, -1) @ U_flat.T).reshape(ni, v, o, v)
            Tt = np.ascontiguousarray(Tt.transpose(1, 2, 0, 3)).reshape(nov, ni * v)
            Zd = None
            if B is not None:
                Zd = _dressed_crossed(t1, B_ov, B_vv, occupied[:, I])  # [i,k,c,b]
                Zd = np.ascontiguousarray(Zd.transpose(1, 2, 0, 3)).reshape(nov, ni * v)
            lap("dressed")
            F = np.zeros((nov, ni * v))  # [(j,a),(i,b)]
            for K in blocks:
                nk = K.stop - K.start
                G = kcld(K)
                Z = np.empty((nk * v, ni * v))  # [(k,c),(i,b)]
                for k in range(nk):
                    np.matmul(G[k].reshape(v * o, v).T, Tt, out=Z[k * v:(k + 1) * v])
                if Zd is not None:
                    Z -= 2 * Zd[K.start * v:K.stop * v]
                G = None
                lap("ring")
                gemm_acc(F, _forward_rows(U[K], S, U_cj).reshape(nk * v, nov).T, Z)
                lap("forward")
            Tt = Zd = Z = None
            panel = np.empty((ni, v, o, v))  # [i,a,j,b]
            np.add(R.reshape(ni, o, v, v).transpose(0, 2, 1, 3),
                   F.reshape(o, v, ni, v).transpose(2, 1, 0, 3), out=panel)
            panel *= 0.5
            panel = panel.reshape(ni * v, nov)
            R = F = None
            r0, r1 = I.start * v, I.stop * v
            if self._resident:
                self._panels.append((r0, r1, panel))
            else:
                # Row panel J stores X[J, J.start:]; the part of Y left of the
                # diagonal goes, transposed, into the earlier panels.
                right = panel[:, r0:].copy()
                right[:, :r1 - r0] += panel[:, r0:r1].T
                left = panel[:, :r0].T
                for j0, j1, earlier in self._panels:
                    earlier[:, r0 - j0:r1 - j0] += left[j0:j1]
                self._panels.append((r0, r1, right))
            panel = None
            lap("assemble")
        self.timings["device_build"] += time.perf_counter() - start

    def __matmul__(self, M):
        start = time.perf_counter()
        M = np.ascontiguousarray(M, dtype=np.float64)
        out = np.zeros(M.shape)
        if self._resident:
            for r0, r1, panel in self._panels:
                gemm_acc(out[r0:r1], panel, M)
                gemm_acc(out, panel.T, M[r0:r1])
        else:
            for j0, j1, stored in self._panels:
                gemm_acc(out[j0:j1], stored, M[j0:])
                gemm_acc(out[j1:], stored[:, j1 - j0:].T, M[j0:j1])
        self.timings["apply"] += time.perf_counter() - start
        return out


def _dressed_crossed(t1, B_ov, B_vv, occupied):
    """(ki|bc)^ for the occupied columns i of ``occupied`` (o, ni, naux), as [i,k,c,b]."""
    o, ni, naux = occupied.shape
    v = B_vv.shape[0]
    vv, ov = _aux_major(B_vv), _aux_major(B_ov)
    occ = np.ascontiguousarray(occupied.transpose(1, 0, 2)).reshape(ni * o, naux)  # [(i,k),Q]
    out = np.zeros((ni * o, v * v))
    step = _step(8 * v * v, 256)
    for q0 in range(0, naux, step):
        q1 = min(q0 + step, naux)
        # virtual^T[Q,c,b] = B_vv[c,b,Q]^T - sum_k B_ov[k,c,Q] t1[k,b]
        virtual = (vv[q0:q1].transpose(0, 2, 1)
                   - np.matmul(ov[q0:q1].transpose(0, 2, 1), t1))
        gemm_acc(out, occ[:, q0:q1], np.ascontiguousarray(virtual).reshape(q1 - q0, v * v))
    return out.reshape(ni, o, v, v)
