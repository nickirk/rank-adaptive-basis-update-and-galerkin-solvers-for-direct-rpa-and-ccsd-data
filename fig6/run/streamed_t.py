"""BUG-(T) energy contraction with the r^3 cores streamed host -> device in slabs (task #184).

Same algebra as pytc.solver.bug_t.energy_cycle / energy_trans, reorganised so that no r^3 array
is ever resident on the device.  With Ub = U[:, v-block, :] and
Pj[x,j,m,y] = sum_a U[m,a,x] U[j,a,y] (one occupied block j):

cycle   A[m,b,y,z]   = sum_x Ub[m,b,x] C_sym[x,y,z]
        T1[x,j,b,y]  = sum_{m,z} Pj[x,j,m,z] A[m,b,y,z]
        T2[x,b,y',m] = sum_{j,y} T1[x,j,b,y] Pj[y,j,m,y']
        val          = sum_{m,b,w} Ub[m,b,w] sum_{x,y'} T2[x,b,y',m] Ch_cycle[x,y',w]
        T2 is linear in C_sym through y, so C_sym is streamed in slabs of y (its first index,
        C_sym being fully symmetric) and T2 accumulates over slabs and occupied blocks; then
        Ch_cycle is streamed in slabs of w (the host copy is stored w-first).
trans   P1[p,q,m,b]  = sum_x C_sym[p,q,x] Ub[m,b,x],  P2[p,q,m,b] = sum_w Ch_trans[p,q,w] Ub[m,b,w]
        Q[p,b,m,y]   = sum_{q,j} P1[p,q,j,b] Pj[q,j,m,y]
        val          = sum Q[p,b,m,y] P2[p,y,m,b]
        both cores are streamed in matching slabs of p, their first index.

Per block of virtual orbitals each core crosses the bus once: O(r^3) bytes against
O(o^2 b_v r^3) flops.  Device memory is O(r^2 o max(b_v, b_o)) plus two slabs.
"""
import json
import os
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _layout(U, bv, bo):
    """Zero-pad U to whole blocks; Up[(m,x), a] = U[m,a,x] (bug_t._energy_layout)."""
    o, v, r = U.shape
    vpad = -(-v // bv) * bv
    opad = -(-o // bo) * bo
    U = jnp.pad(jnp.asarray(U), ((0, opad - o), (0, vpad - v), (0, 0)))
    return U, jnp.transpose(U, (0, 2, 1)).reshape(opad * U.shape[2], vpad)


def _pair_block(U, Up, j0, bo):
    """Pj[x, j, m, y] = sum_a U[m, a, x] U[j0 + j, a, y]."""
    opad, vpad, r = U.shape
    Uj = jax.lax.dynamic_slice(U, (j0, 0, 0), (bo, vpad, r))
    Ujg = jnp.transpose(Uj, (0, 2, 1)).reshape(bo * r, vpad)
    return jnp.transpose((Up @ Ujg.T).reshape(opad, r, bo, r), (1, 2, 0, 3))


@partial(jax.jit, static_argnames=("bo",), donate_argnums=(0,))
def _cycle_slab(T2, U, Up, Ub, Cs_slab, y0, bo):
    """T2 += the part of the cycle T2 from C_sym[y0:y0+s], all occupied blocks in one scan."""
    s = Cs_slab.shape[0]
    A = jnp.einsum("mbx,yxz->mbyz", Ub, Cs_slab)

    def step(T2, io):
        Pj = _pair_block(U, Up, io * bo, bo)
        T1 = jnp.einsum("xjmz,mbyz->xjby", Pj, A)
        Pjs = jax.lax.dynamic_slice_in_dim(Pj, y0, s, axis=0)
        return T2 + jnp.einsum("xjby,yjmw->xbwm", T1, Pjs), None

    T2, _ = jax.lax.scan(step, T2, jnp.arange(U.shape[0] // bo))
    return T2


@partial(jax.jit, donate_argnums=(0,))
def _cycle_close(val, T2, Ub, ChT_slab, w0):
    """val += sum_{m,b,w in slab} Ub[m,b,w] sum_{x,y'} T2[x,b,y',m] Ch_cycle[x,y',w]."""
    s = ChT_slab.shape[0]
    T3 = jnp.einsum("xbym,wxy->mbw", T2, ChT_slab)            # ChT_slab[w,x,y] = Ch[x,y,w]
    return val + jnp.sum(T3 * jax.lax.dynamic_slice_in_dim(Ub, w0, s, axis=2))


@partial(jax.jit, static_argnames=("bo",))
def _trans_slab(U, Up, Ub, Cs_slab, Cht_slab, bo):
    """Contribution of p in one slab of C_sym[p] and Ch_trans[p] to the trans phase."""
    opad = U.shape[0]
    P1 = jnp.einsum("pqx,mbx->pqmb", Cs_slab, Ub)
    P2 = jnp.einsum("pqw,mbw->pqmb", Cht_slab, Ub)

    def occupied_step(acc, io):
        j0 = io * bo
        Pj = _pair_block(U, Up, j0, bo)
        P1j = jax.lax.dynamic_slice_in_dim(P1, j0, bo, axis=2)        # [p,q,j,b]
        Q = jnp.einsum("pqjb,qjmy->pbmy", P1j, Pj)
        return acc + jnp.einsum("pbmy,pymb->", Q, P2), None

    val, _ = jax.lax.scan(occupied_step, jnp.zeros((), Ub.dtype), jnp.arange(opad // bo))
    return val


def _slabs(n, s):
    return [(a, min(n, a + s)) for a in range(0, n, s)]


_POOL = ThreadPoolExecutor(int(os.environ.get("PYTC_T_COPY_THREADS", "8")))


def host_read(view):
    """A contiguous copy of a (possibly strided, possibly disk-backed) host view, the leading
    axis split over a thread pool: numpy copies release the GIL, one thread reaches ~0.4 GB/s."""
    if view.flags.c_contiguous:                           # one memcpy beats the pool here
        return np.array(view)
    out = np.empty(view.shape, view.dtype)
    n = view.shape[0]
    step = max(1, -(-n // _POOL._max_workers))

    def cp(a):
        out[a:a + step] = view[a:a + step]
    list(_POOL.map(cp, range(0, n, step)))
    return out


class SlabFeed:
    """Device slabs ``arr[a:b]`` of a host array in order, the next one read and sent in a
    background thread while the device works.  Slabs that fit ``keep_bytes`` stay on the
    device after first use, so a core that fits is sent once rather than once per virtual block."""

    def __init__(self, arr, bounds, put=jnp.asarray, keep_bytes=0):
        self.arr, self.bounds, self.put = arr, bounds, put
        per = [(b - a) * int(np.prod(arr.shape[1:])) * arr.dtype.itemsize for a, b in bounds]
        self.keep = set()
        tot = 0
        for i, nb in enumerate(per):
            if tot + nb > keep_bytes:
                break
            self.keep.add(i)
            tot += nb
        self.cache = {}
        self._io = ThreadPoolExecutor(1)

    def _load(self, i):
        a, b = self.bounds[i]
        return self.put(host_read(self.arr[a:b]))

    def __iter__(self):
        todo = [i for i in range(len(self.bounds)) if i not in self.cache]
        fut = {}
        if todo:
            fut[todo[0]] = self._io.submit(self._load, todo[0])
        k = 0
        for i, (a, b) in enumerate(self.bounds):
            if i in self.cache:
                yield a, b, self.cache[i]
                continue
            x = fut.pop(i).result()
            k += 1
            if k < len(todo):
                fut[todo[k]] = self._io.submit(self._load, todo[k])
            if i in self.keep:
                self.cache[i] = x
            yield a, b, x
            del x


def energy_cycle_streamed(et, C_sym, ChT, U, block_v=8, block_o=4, slab=None, put=jnp.asarray,
                          feeds=None):
    """bug_t.energy_cycle with C_sym (r,r,r, fully symmetric) and ChT = Ch_cycle.transpose(2,0,1)
    held on the host (numpy or memmap) and streamed ``slab`` rows at a time.  ``feeds`` may pass
    prepared SlabFeeds (C_sym, ChT) that cache slabs on the device."""
    o, v, r = np.shape(U)
    slab = slab or r
    fCs, fCh = feeds or (SlabFeed(C_sym, _slabs(r, slab), put), SlabFeed(ChT, _slabs(r, slab), put))
    U, Up = _layout(U, block_v, block_o)
    opad = U.shape[0]
    val = jnp.asarray(et)
    for b0 in range(0, U.shape[1], block_v):
        Ub = U[:, b0:b0 + block_v, :]
        T2 = jnp.zeros((r, block_v, r, opad), U.dtype)
        for y0, y1, Cs in fCs:
            T2 = _cycle_slab(T2, U, Up, Ub, Cs, y0, bo=block_o)
        for w0, w1, Ch in fCh:
            val = _cycle_close(val, T2, Ub, Ch, w0)
        del T2
    return val


def energy_trans_streamed(C_sym, Ch_trans, U, block_v=8, block_o=4, slab=None, put=jnp.asarray,
                          feeds=None):
    """bug_t.energy_trans with both cores on the host, streamed in slabs of their first index."""
    o, v, r = np.shape(U)
    slab = slab or r
    fCs, fCh = feeds or (SlabFeed(C_sym, _slabs(r, slab), put), SlabFeed(Ch_trans, _slabs(r, slab), put))
    U, Up = _layout(U, block_v, block_o)
    val = jnp.zeros((), U.dtype)
    for b0 in range(0, U.shape[1], block_v):
        Ub = U[:, b0:b0 + block_v, :]
        for (p0, p1, Cs), (_, _, Ch) in zip(fCs, fCh):
            val = val + _trans_slab(U, Up, Ub, Cs, Ch, bo=block_o)
    return val


# ----------------------------------------------- few-pass streaming (cores read O(1) times) ---
# The kernels above read both cores once per virtual block, i.e. n_v times; past device memory
# with disk-backed host arrays that is the whole cost (r = 2937: ~40 TB of reads).  Below, the
# slab loops are outermost and the virtual blocks innermost:
#   trans: val = sum over p-slabs of sum over v-blocks -> each core read once;
#   cycle: val = sum_{x,b,y',m} T2[x,b,y',m] G[x,y',m,b], G = Ch_cycle[x,y',:] . Ub[m,b,:], and T2 is
#          linear in the x rows of Pj, so for each x-slab X of Ch_cycle (read once) the C_sym
#          y-slabs are streamed and every v-block contributes T2[X] . G[X] -- C_sym is read once
#          per x-slab, no T2 accumulator lives across slabs.

@partial(jax.jit, static_argnames=("sx",))
def _pair_rows(U, x0, sx):
    """Pj[x, j, m, z] = sum_a U[m, a, x] U[j, a, z] for the rows x0:x0+sx and every j, m."""
    Ux = jax.lax.dynamic_slice_in_dim(U, x0, sx, axis=2)
    return jnp.einsum("max,jaz->xjmz", Ux, U)


@partial(jax.jit, static_argnames=("bo",))
def _cycle_xy(Ub, Ch_x, Cs_y, PjX, PjY, bo):
    """sum over occupied blocks of T2[x in X, b, y', m] G[x, y', m, b] for one v-block: T2 from
    the C_sym rows y in Y, G from the Ch_cycle rows x in X; PjX / PjY are the pair rows for X / Y."""
    G = jnp.einsum("xyw,mbw->xymb", Ch_x, Ub)
    A = jnp.einsum("mbx,yxz->mbyz", Ub, Cs_y)

    def step(acc, io):
        Px = jax.lax.dynamic_slice_in_dim(PjX, io * bo, bo, axis=1)       # [x, j, m, z]
        Py = jax.lax.dynamic_slice_in_dim(PjY, io * bo, bo, axis=1)       # [y, j, m, y']
        T1 = jnp.einsum("xjmz,mbyz->xjby", Px, A)
        T2 = jnp.einsum("xjby,yjmw->xbwm", T1, Py)
        return acc + jnp.einsum("xbwm,xwmb->", T2, G), None

    val, _ = jax.lax.scan(step, jnp.zeros((), Ub.dtype), jnp.arange(PjX.shape[1] // bo))
    return val


def energy_cycle_fewpass(et, C_sym, Ch_cycle, U, block_v=8, block_o=4, slab_x=None, slab_y=None,
                         put=jnp.asarray):
    """bug_t.energy_cycle with C_sym and Ch_cycle (natural layout) on the host: Ch_cycle is read
    once in x-slabs of ``slab_x`` rows, C_sym once per x-slab in y-slabs of ``slab_y`` rows.  The
    pair rows of Pj are formed once per slab and shared by every virtual block."""
    o, v, r = np.shape(U)
    slab_x, slab_y = slab_x or r, slab_y or r
    U, _ = _layout(U, block_v, block_o)
    val = jnp.asarray(et)
    for x0, x1 in _slabs(r, slab_x):
        Chx = put(host_read(Ch_cycle[x0:x1]))
        PjX = _pair_rows(U, x0, sx=x1 - x0)
        for y0, y1, Cs in SlabFeed(C_sym, _slabs(r, slab_y), put):
            PjY = _pair_rows(U, y0, sx=y1 - y0)
            for b0 in range(0, U.shape[1], block_v):
                val = val + _cycle_xy(U[:, b0:b0 + block_v, :], Chx, Cs, PjX, PjY, bo=block_o)
            del PjY
        del Chx, PjX
    return val


def energy_trans_fewpass(C_sym, Ch_trans, U, block_v=8, block_o=4, slab=None, put=jnp.asarray):
    """bug_t.energy_trans with both cores on the host, each read once (slab loop outermost)."""
    o, v, r = np.shape(U)
    slab = slab or r
    U, Up = _layout(U, block_v, block_o)
    val = jnp.zeros((), U.dtype)
    bounds = _slabs(r, slab)
    for (p0, p1, Cs), (_, _, Ch) in zip(SlabFeed(C_sym, bounds, put), SlabFeed(Ch_trans, bounds, put)):
        for b0 in range(0, U.shape[1], block_v):
            val = val + _trans_slab(U, Up, U[:, b0:b0 + block_v, :], Cs, Ch, bo=block_o)
    return val


# ------------------------------------------------------------ host buffers and core build ---

_RESERVED = {}


def host_cube(r):
    """An r^3 host buffer.  PYTC_T_SCRATCH may list several directories (':'-separated, fastest
    first; default PYTC_HOST_SCRATCH); the buffer is an unlinked np.memmap in the first one with
    room for it (as pytc's bug_helper.host_empty, inlined so older pytc trees work).  Unset:
    np.empty."""
    dirs = [d for d in (os.environ.get("PYTC_T_SCRATCH") or os.environ.get("PYTC_HOST_SCRATCH", "")).split(":") if d]
    if not dirs:
        return np.empty((r, r, r))
    need = 1.05 * 8 * float(r) ** 3
    # The memmaps are sparse until written, so free space alone would put every buffer in the first
    # directory (SIGBUS once they fill it, job 29106256): count what this process already reserved.
    free = lambda d: os.statvfs(d).f_bavail * os.statvfs(d).f_frsize - _RESERVED.get(d, 0)
    d = next((d for d in dirs if free(d) > need), dirs[-1])
    _RESERVED[d] = _RESERVED.get(d, 0) + need
    fd, path = tempfile.mkstemp(dir=d, prefix="pytc_t_", suffix=".mm")
    os.close(fd)
    try:
        return np.memmap(path, dtype=np.float64, mode="w+", shape=(r, r, r))
    finally:
        os.unlink(path)


def permute_sum(src, terms, dst, slab=64, put=jnp.asarray):
    """dst = sum_k c_k src.transpose(p_k), one slab of dst's first index at a time, the
    transposes done on the device.  src.transpose(p)[S] = (src restricted to S on axis p[0])
    .transpose(p), so each slab needs at most three host reads (src[S], src[:,S], src[:,:,S])."""
    r = src.shape[0]
    axes = sorted({p[0] for p, _ in terms})
    for a, b in _slabs(r, slab):
        X = {k: put(host_read(src[(slice(None),) * k + (slice(a, b),)])) for k in axes}
        acc = None
        for p, c in terms:
            t = c * jnp.transpose(X[p[0]], p)
            acc = t if acc is None else acc + t
        dst[a:b] = np.asarray(acc)
        del X, acc
    return dst


@jax.jit
def _gh_slab(G, H, Pz):
    return (G - H) @ Pz


def core_W_streamed(U, S, B_oo, B_ov, B_vv, out, block_q=8, slab=64, put=jnp.asarray):
    """Projected W core into the host buffer ``out``, one slab of its middle index at a time.

    bug_t.core_W_blocked: C_W[x, a, y] = S[y] sum_q b[q,x] (g - h)[q,y,a], with
    (g - h)[q,y,a] = (G - H)[(q,y), :] @ P[:, a].  The aux blocks are re-formed per slab;
    that is O(naux (o+v) o v r) per slab against the O(naux o v r^2) total of the GEMM it feeds.
    """
    o, v, r = U.shape
    n = o * v
    U = jnp.asarray(U)
    P = U.reshape(n, r)
    nq = B_ov.shape[-1]
    b = jnp.asarray(B_ov).reshape(n, nq).T @ P                        # [q, x]
    Uv = U.transpose(1, 0, 2).reshape(v, o * r)
    Uo = U.reshape(o, v * r)
    Sd = jnp.asarray(S)
    for a0, a1 in _slabs(r, slab):
        Pz = P[:, a0:a1]
        A = jnp.zeros((r, r, a1 - a0), P.dtype)                       # [x, y, a]
        for q0 in range(0, nq, block_q):
            q1 = min(nq, q0 + block_q)
            qb = q1 - q0
            Bv = put(np.asarray(B_vv[:, :, q0:q1])).transpose(2, 1, 0).reshape(qb * v, v)
            G = (Bv @ Uv).reshape(qb, v, o, r).transpose(0, 3, 2, 1).reshape(qb * r, n)
            Bo = put(np.asarray(B_oo[:, :, q0:q1])).transpose(2, 0, 1).reshape(qb * o, o)
            H = (Bo @ Uo).reshape(qb, o, v, r).transpose(0, 3, 1, 2).reshape(qb * r, n)
            gh = _gh_slab(G, H, Pz).reshape(qb, r * (a1 - a0))
            A = A + (b[q0:q1].T @ gh).reshape(r, r, a1 - a0)
            del G, H, gh
        out[:, a0:a1, :] = np.asarray(jnp.transpose(A, (0, 2, 1)) * Sd[None, None, :])
    return out


@jax.jit
def _rot23(X, V):
    """X[x, y, z] -> sum_{y,z} X[x,y,z] V[y,b] V[z,c]: modes 2 and 3 of one first-index slab."""
    return jnp.einsum("xyz,yb,zc->xbc", X, V, V)


@jax.jit
def _rot1_divide(Xc, V, den):
    """Mode-1 forward rotation, division, mode-1 back rotation of a column block: columns (y,z)
    never mix, so the whole mode-1 leg of the Sylvester divide is one pass over the array."""
    Z = V.T @ Xc
    return V @ (Z / den)


def sylvester_fused(X, U, mo_e, nocc, slab=64, cols=4096, put=jnp.asarray, core_V=None):
    """bug_t.sylvester_divide in place on the host array X, in three passes:
    A: modes 2, 3 forward, slab by slab of the first index (contiguous), with ``core_V(a, b)``
       (a slab of the V core to add first) fused in;
    B: mode 1 forward, the division by lam_a + lam_b + lam_c, mode 1 back, by column blocks;
    C: modes 2, 3 back, slab by slab."""
    o, v, r = U.shape
    d = jnp.asarray(mo_e[:nocc][:, None] - mo_e[nocc:][None, :]).reshape(o * v)
    P = jnp.asarray(U).reshape(o * v, r)
    Am = (P * d[:, None]).T @ P
    lam, Vr = jnp.linalg.eigh(0.5 * (Am + Am.T))
    for a, b in _slabs(r, slab):
        x = put(host_read(X[a:b]))
        if core_V is not None:
            x = x + put(core_V(a, b))
        X[a:b] = np.asarray(_rot23(x, Vr))
    lam23 = (lam[:, None] + lam[None, :]).reshape(-1)
    X2 = X.reshape(r, r * r)
    for c0 in range(0, r * r, cols):
        c1 = min(r * r, c0 + cols)
        den = lam[:, None] + lam23[None, c0:c1]
        X2[:, c0:c1] = np.asarray(_rot1_divide(put(host_read(X2[:, c0:c1])), Vr, den))
    for a, b in _slabs(r, slab):
        X[a:b] = np.asarray(_rot23(put(host_read(X[a:b])), Vr.T))
    return X


def core_V_slabs(U, S, t1, fvo, B_ov):
    """A function (a, b) -> 0.5 * bug_t.core_V(...)[a:b] on the host."""
    r = U.shape[-1]
    P = jnp.asarray(U).reshape(-1, r)
    bq = jnp.asarray(B_ov).reshape(-1, B_ov.shape[-1]).T @ P
    M = np.asarray(bq.T @ bq)
    tau = np.asarray(P.T @ jnp.asarray(t1).reshape(-1))
    phi = np.asarray(P.T @ jnp.asarray(fvo).T.reshape(-1))
    S = np.asarray(S)

    def blk(a, b):
        out = 0.5 * M[a:b, :, None] * tau[None, None, :]
        idx = np.arange(a, b)
        out[idx - a, idx, :] += 0.5 * S[idx, None] * phi[None, :]
        return out
    return blk


def dot_host(A, B, slab=256):
    return float(sum(np.dot(np.asarray(A[i:j]).reshape(-1), np.asarray(B[i:j]).reshape(-1))
                     for i, j in _slabs(A.shape[0], slab)))


def _peak(fn, *args, **kw):
    """Arguments + outputs + temporaries of one compiled call, from XLA's memory analysis."""
    m = fn.lower(*args, **kw).compile().memory_analysis()
    return m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes


def stream_blocks(o, v, r, budget, itemsize=8):
    """(block_v, block_o, slab, peak bytes) for the streamed energy, such that every compiled step
    fits 0.8 * budget (XLA's memory analysis; a word-count model prunes before compiling).
    The largest block_v first (it sets how often each core crosses the bus), then the largest
    slab, then block_o.  (When both cores fit, streamed_t uses blocked_t's in-memory kernels.)"""
    f = jnp.float64
    sd = jax.ShapeDtypeStruct
    words = 0.8 * budget / itemsize
    slabs = sorted({r, -(-r // 2), -(-r // 4), -(-r // 8), 256, 128, 64, 32, 16, 8} - {0}, reverse=True)
    cands = [(bv, sl, bo) for bv in (64, 32, 16, 8, 4, 2, 1) for sl in slabs if sl <= r
             for bo in (16, 8, 4, 2, 1)]
    for bv, slab, bo in cands:
        bv, bo = min(bv, v), min(bo, o)
        vpad = -(-v // bv) * bv
        opad = -(-o // bo) * bo
        work = (r * r * bv * opad + opad * bv * slab * r + 2 * r * r * bo * opad
                + r * bo * bv * slab + 3 * slab * r * opad * bv)
        if 2 * work + 2 * slab * r * r > words:          # XLA keeps ~2x the work; the slabs once
            continue
        Ud, Upd = sd((opad, vpad, r), f), sd((opad * r, vpad), f)
        Ubd, cs = sd((opad, bv, r), f), sd((slab, r, r), f)
        peak = max(_peak(_cycle_slab, sd((r, bv, r, opad), f), Ud, Upd, Ubd, cs, 0, bo=bo),
                   _peak(_cycle_close, sd((), f), sd((r, bv, r, opad), f), Ubd, cs, 0),
                   _peak(_trans_slab, Ud, Upd, Ubd, cs, cs, bo=bo))
        if peak <= 0.8 * budget:
            return bv, bo, slab, peak
    raise MemoryError(f"no streamed (T) block fits: r={r}, o={o}, budget {budget / 1e9:.1f} GB")


def fewpass_blocks(o, v, r, budget, itemsize=8):
    """Sizes for the few-pass kernels: cycle (slab_x, block_v, slab_y, block_o) -- the largest Ch
    x-slab first (C_sym is read r/slab_x times), then block_v, slab_y, block_o -- and trans
    (slab, block_v, block_o).  Each compiled step plus the prefetched next slab(s) must fit
    0.8 * budget (XLA memory analysis; a word model prunes first)."""
    f = jnp.float64
    sd = jax.ShapeDtypeStruct
    words = 0.8 * budget / itemsize
    fr = sorted({r, -(-r // 2), -(-r // 3), -(-r // 4), -(-r // 6), -(-r // 8), -(-r // 12), -(-r // 16),
                 -(-r // 24), -(-r // 32)}, reverse=True)
    ys = sorted({r, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 32, 16, 8}, reverse=True)
    # Cost model (seconds): each C_sym pass moves 8 r^3 bytes and recomputes A (~2 o v r^3 flops);
    # each y-slab recomputes G for every x-slab and v-block (~2 o v r^3 flops per y-slab overall).
    bw = 1.5e9 if (os.environ.get("PYTC_T_SCRATCH") or os.environ.get("PYTC_HOST_SCRATCH")) else 8e9
    fl = 2.0 * o * v * float(r) ** 3 / 3e13
    cost = lambda sx, sy: -(-r // sx) * (8.0 * r ** 3 / bw + fl) + -(-r // sy) * fl
    cands = sorted(((cost(sx, sy), sx, sy) for sx in fr for sy in ys if sy <= r), key=lambda t: t[0])
    cyc = None
    for _, sx, sy in cands:
        for bv in (16, 8, 4, 2, 1):
            bv = min(bv, v)
            for bo in (4, 2, 1):
                bo = min(bo, o)
                opad, vpad = -(-o // bo) * bo, -(-v // bv) * bv
                work = 2 * sx * r * opad * bv + opad * bv * sy * r + sx * bo * bv * sy
                pj = (sx + sy) * opad * opad * r
                if 2 * work + pj + sx * r * r + 2 * sy * r * r > words:
                    continue
                peak = _peak(_cycle_xy, sd((opad, bv, r), f), sd((sx, r, r), f), sd((sy, r, r), f),
                             sd((sx, opad, opad, r), f), sd((sy, opad, opad, r), f), bo=bo) \
                    + itemsize * sy * r * r
                if peak <= 0.8 * budget:
                    cyc = (sx, bv, sy, bo, peak)
                    break
            if cyc:
                break
        if cyc:
            break
    if cyc is None:
        raise MemoryError(f"no few-pass cycle block fits: r={r}, budget {budget / 1e9:.1f} GB")
    tr = None
    for sl in fr + [256, 128, 64, 32, 16, 8]:
        if sl > r:
            continue
        for bv in (32, 16, 8, 4, 2, 1):
            bv = min(bv, v)
            for bo in (8, 4, 2, 1):
                bo = min(bo, o)
                opad, vpad = -(-o // bo) * bo, -(-v // bv) * bv
                work = 3 * sl * r * opad * bv + 2 * r * r * bo * opad
                if 2 * work + 4 * sl * r * r > words:
                    continue
                peak = _peak(_trans_slab, sd((opad, vpad, r), f), sd((opad * r, vpad), f), sd((opad, bv, r), f),
                             sd((sl, r, r), f), sd((sl, r, r), f), bo=bo) + 2 * itemsize * sl * r * r
                if peak <= 0.8 * budget:
                    tr = (sl, bv, bo, peak)
                    break
            if tr:
                break
        if tr:
            break
    if tr is None:
        raise MemoryError(f"no few-pass trans block fits: r={r}, budget {budget / 1e9:.1f} GB")
    return cyc, tr


def build_blocks(o, v, r, budget, itemsize=8):
    """(block_q, slab, rows) for the core build and the Sylvester rotations."""
    words = 0.3 * budget / itemsize
    slab = int(max(1, min(r, words // (3 * r * r))))
    bq = int(max(1, min(64, words // (6 * r * o * v + 1))))
    rows = int(max(1, min(r * r, words // (4 * r))))
    return bq, slab, rows


def streamed_t(mf, ccsd, frozen, block_v=None, block_o=None, slab=None, block_q=None, rows=None,
               build_slab=None, put=jnp.asarray, log=print, stage=None, stage_dir=None):
    """(T) of a converged BUG-CCSD result (U, S, t1) with no r^3 array on the device.

    Host: three r^3 buffers (disk-backed under PYTC_HOST_SCRATCH).  Device: slabs of
    ``slab`` x r x r plus the O(r^2 o b) energy intermediates.  Unset sizes come from
    stream_blocks / build_blocks and the free device memory.

    ``stage`` splits the work across jobs (each under a queue's time limit), through files in
    ``stage_dir``: "build" writes C_sym.npy, C_hat.npy and build.json (the identity term);
    "cycle" and "trans" (independent, e.g. on two GPUs at once) read them and write cycle.json /
    trans.json; :func:`stage_energy` combines the three.  Returns None for a stage."""
    from blocked_t import free_bytes
    from pytc.solver import bug_t
    from pytc.solver.bug_core import extract_df_factors
    nocc = mf.mol.nelectron // 2 - frozen
    mo_coeff = np.asarray(mf.mo_coeff)[:, frozen:]
    mo_e = np.asarray(mf.mo_energy)[frozen:]
    nvir = mo_coeff.shape[1] - nocc
    B_oo, B_ov, B_vv = extract_df_factors(mf, nocc, mo_coeff=mo_coeff)
    fock = mo_coeff.T @ np.asarray(mf.get_fock()) @ mo_coeff
    U = np.asarray(ccsd.U).reshape(nocc, nvir, -1)
    S = np.asarray(ccsd.S)
    r = S.size
    T0 = time.perf_counter()
    times = {}

    def lap(name):
        nonlocal T0
        times[name] = round(time.perf_counter() - T0, 1)
        T0 = time.perf_counter()
    budget = free_bytes(contiguous=True)
    if stage in ("cycle", "trans"):
        sd_ = Path(stage_dir)
        meta = json.loads((sd_ / "build.json").read_text())
        C_sym = np.load(sd_ / "C_sym.npy", mmap_mode="r")
        C_hat = np.load(sd_ / "C_hat.npy", mmap_mode="r")
        pslab = int(max(1, min(r, 0.5 * budget // (48 * r * r))))
        (sx, cbv, sy, cbo, cpk), (ts, tbv, tbo, tpk) = fewpass_blocks(nocc, nvir, r, budget)
        free = host_cube(r)
        if stage == "cycle":
            log(f"streamed_t stage cycle r={r}: slab_x {sx} bv {cbv} slab_y {sy} bo {cbo} (peak {cpk / 2**30:.1f} GiB)")
            Ch = permute_sum(C_hat, [((1, 2, 0), 1.0), ((2, 1, 0), 1.0)], free, pslab, put)
            lap("Ch_cycle")
            out = {"et": float(energy_cycle_fewpass(meta["et0"], C_sym, Ch, U, cbv, cbo, sx, sy, put))}
            lap("energy_cycle")
        else:
            log(f"streamed_t stage trans r={r}: slab {ts} bv {tbv} bo {tbo} (peak {tpk / 2**30:.1f} GiB)")
            Ch = permute_sum(C_hat, [((1, 2, 0), 1.0), ((2, 1, 0), 1.0), ((0, 2, 1), 1.0)], free, pslab, put)
            lap("Ch_trans")
            out = {"t_trans": float(energy_trans_fewpass(C_sym, Ch, U, tbv, tbo, ts, put))}
            lap("energy_trans")
        out["seconds"] = times
        (sd_ / f"{stage}.json").write_text(json.dumps(out))
        log(f"streamed_t stage {stage} {out}")
        return None
    bq, bs, rw = build_blocks(nocc, nvir, r, budget)
    block_q, build_slab, rows = block_q or bq, build_slab or slab or bs, rows or rw
    peak = 0
    cube = 8 * float(r) ** 3
    # Both cores fit on the device: the energy step is blocked_t's in-memory kernels (fastest);
    # otherwise the streamed kernels, with as many slabs cached on the device as fit.
    resident = 2.2 * cube < 0.8 * budget and not os.environ.get("PYTC_T_NOCACHE")
    if not resident and (block_v is None or block_o is None or slab is None):
        bv, bo, sl, peak = stream_blocks(nocc, nvir, r, budget)
        block_v, block_o, slab = block_v or bv, block_o or bo, slab or sl
    slab = slab or r
    pslab = int(max(1, min(r, 0.5 * budget // (48 * r * r))))
    keep = 0.0 if os.environ.get("PYTC_T_NOCACHE") else max(0.0, 0.8 * budget - peak - 4 * 8 * slab * r * r)
    keep_cs = min(cube, keep)
    keep_ch = min(cube, keep - keep_cs)
    log(f"streamed_t r={r} o={nocc} v={nvir}: budget {budget / 2**30:.1f} GiB; build q{block_q} "
        f"slab{build_slab} rows{rows}; permute slab{pslab}; energy "
        + ("in-memory (both cores on the device)" if resident else
           f"streamed bv{block_v} bo{block_o} slab{slab} peak {peak / 2**30:.1f} GiB; device-cached "
           f"C_sym {keep_cs / cube:.0%} Ch {keep_ch / cube:.0%}"))
    if stage == "build":                                 # persistent: later jobs read them
        Path(stage_dir).mkdir(parents=True, exist_ok=True)
        mm = lambda name: np.lib.format.open_memmap(Path(stage_dir) / name, mode="w+", shape=(r, r, r))
        buf = [mm("C_hat.npy"), mm("C_sym.npy"), None]
    else:
        cs_buf = host_cube(r)                            # C_sym first: it is re-read most, so it
        buf = [host_cube(r), cs_buf, host_cube(r)]       # gets the fastest scratch directory
    C_W = core_W_streamed(U, S, B_oo, B_ov, B_vv, buf[0], block_q, build_slab, put)
    del B_oo, B_vv
    lap("core_W")
    sym = [(p, 1.0) for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))]
    C_sym = permute_sum(C_W, sym, buf[1], pslab, put)
    lap("symmetrize")
    C_hat = sylvester_fused(C_W, U, mo_e, nocc, pslab, max(1, rows // r), put,
                            core_V_slabs(U, S, np.asarray(ccsd.t1), fock[nocc:, :nocc], B_ov))
    free = buf[2]
    lap("core_V+sylvester")
    et = 4.0 * dot_host(C_sym, C_hat)
    if stage == "build":
        C_sym.flush()
        C_hat.flush()
        (Path(stage_dir) / "build.json").write_text(json.dumps({"et0": et, "r": r, "nocc": nocc, "nvir": nvir,
                                                                 "seconds": times}))
        log(f"streamed_t stage build done: et0 {et!r}, {times}")
        return None
    if resident:
        from blocked_t import _cycle_jit, _trans_jit, energy_blocks
        Cs_dev = put(np.asarray(C_sym))
        Ch = permute_sum(C_hat, [((1, 2, 0), 1.0), ((2, 1, 0), 1.0)], free, pslab, put)   # Ch_cycle
        Ch_dev = put(np.asarray(Ch))
        lap("Ch_cycle")
        bv, bo = energy_blocks(nocc, nvir, r, free_bytes(contiguous=True))
        et = float(_cycle_jit(jnp.asarray(et), Cs_dev, Ch_dev, jnp.asarray(U), block_v=bv, block_o=bo))
        del Ch_dev
        lap("energy_cycle")
        Ch = permute_sum(C_hat, [((1, 2, 0), 1.0), ((2, 1, 0), 1.0), ((0, 2, 1), 1.0)], free, pslab, put)
        Ch_dev = put(np.asarray(Ch))
        lap("Ch_trans")
        bv, bo = energy_blocks(nocc, nvir, r, free_bytes(contiguous=True))
        t_trans = float(_trans_jit(Cs_dev, Ch_dev, jnp.asarray(U), block_v=bv, block_o=bo))
        del Ch_dev, Cs_dev
        lap("energy_trans")
        log(f"streamed_t phase seconds {times}")
        return float(2 * (et - 2.0 * t_trans))
    (sx, cbv, sy, cbo, cpk), (ts, tbv, tbo, tpk) = fewpass_blocks(nocc, nvir, r, free_bytes(contiguous=True))
    log(f"streamed_t few-pass: cycle slab_x {sx} bv {cbv} slab_y {sy} bo {cbo} (C_sym read {-(-r // sx)}x, "
        f"peak {cpk / 2**30:.1f} GiB); trans slab {ts} bv {tbv} bo {tbo} (peak {tpk / 2**30:.1f} GiB)")
    Ch = permute_sum(C_hat, [((1, 2, 0), 1.0), ((2, 1, 0), 1.0)], free, pslab, put)          # Ch_cycle
    lap("Ch_cycle")
    et = float(energy_cycle_fewpass(et, C_sym, Ch, U, cbv, cbo, sx, sy, put))
    lap("energy_cycle")
    Ch_trans = permute_sum(C_hat, [((1, 2, 0), 1.0), ((2, 1, 0), 1.0), ((0, 2, 1), 1.0)], free, pslab, put)
    lap("Ch_trans")
    t_trans = float(energy_trans_fewpass(C_sym, Ch_trans, U, tbv, tbo, ts, put))
    lap("energy_trans")
    log(f"streamed_t phase seconds {times}")
    return float(2 * (et - 2.0 * t_trans))


def stage_energy(stage_dir):
    """E(T) from the files of a staged run (build, cycle and trans all done)."""
    d = Path(stage_dir)
    cyc = json.loads((d / "cycle.json").read_text())
    tr = json.loads((d / "trans.json").read_text())
    return float(2 * (cyc["et"] - 2.0 * tr["t_trans"]))
