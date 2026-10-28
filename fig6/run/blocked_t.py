"""BUG-(T) with at most two r^3 cores on the device (task #184).

Same algebra and kernels as pytc.solver.bug_t.low_rank_t (energy_cycle / energy_trans are
reused unchanged); only the r^3 bookkeeping differs:

* C_W is accumulated in place, one block of its last index at a time, with every block
  update a donated dynamic_update_slice -- the device never holds a second copy;
* the projected V core, the add, the symmetrisation and the permuted C_hat operands are
  formed on the host (numpy, in place where possible);
* the eigenbasis rotation of the Sylvester divide is one donated tensordot per mode
  (input + output), and the division is in place.

Peak device memory is 2 r^3 words plus O(r^2) blocks; host memory ~4 r^3.  Block sizes are
chosen by auto_blocks() from the memory actually free on the device that runs the step
(GPU allocator limit, or the binding host limit on CPU), largest blocks first, since the
small default blocks leave the CPU GEMMs far below peak.
"""
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from pytc.solver import bug_helper, bug_t
from pytc.solver.bug_core import extract_df_factors


def free_bytes(contiguous=False):
    """Bytes the current default device can still allocate (host limit on CPU).

    With ``contiguous`` the answer is the largest single buffer the allocator can be relied on to
    hand out; XLA takes a kernel's temporaries as one buffer.  Without preallocation the BFC pool
    grows in separate regions and a buffer cannot span two of them, so once the pool has grown, its
    free bytes are no guarantee: only the part of the limit not yet in the pool is (the PD/aTZ dimer
    energy kernels OOMed with 86% of the limit free and the pool at the limit, 2026-10-10).  With
    preallocation the pool is one region and freed chunks coalesce, so limit - in_use holds.
    """
    dev = jax.config.jax_default_device or jax.devices()[0]
    stats = None
    try:
        stats = dev.memory_stats()
    except Exception:                                    # CPU devices have no allocator stats
        pass
    if stats and stats.get("bytes_limit"):
        limit = int(stats["bytes_limit"])
        free = limit - int(stats.get("bytes_in_use", 0))
        growing = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true").lower() in ("false", "0")
        if contiguous and growing and "pool_bytes" in stats:
            free = min(free, max(int(stats.get("largest_free_block_bytes", 0)),
                                 limit - int(stats["pool_bytes"])))
        if os.environ.get("PYTC_T_MEMLOG"):
            print(f"free_bytes(contiguous={contiguous}) = {free / 2**30:.2f} GiB; stats {stats}", flush=True)
        return free
    return int(bug_helper.host_memory_limits()[0])


def auto_blocks(o, v, r, naux, budget, itemsize=8, cores=2):
    """Largest (block_q, block_z, block_v, block_o) whose temporaries fit ``budget`` bytes.

    The resident set is ``cores`` r^3 arrays.  Core build (one r^3 accumulator resident):
    G and H with their transposed copies are ~6 qb r o v words, a z update 2 r^2 zb.  Energy (two r^3 cores resident): one
    scan step of the cycle/transposition chains holds about r^2 o (4 bv + 3 bo) + 2 r^2 bv bo
    words (A, Ag, T2, T2g; three copies of the pair block; T1, T1g); XLA was measured to keep
    about twice that (H200 OOM at r=1485, o=60), so the model doubles it and uses half of
    what remains.
    """
    words = 0.5 * (budget / itemsize - cores * float(r) ** 3)
    if words <= 0:
        raise MemoryError(f"{cores} r^3 cores at r={r} exceed the {budget / 1e9:.0f} GB budget")
    w_build = 0.8 * (budget / itemsize - float(r) ** 3)
    # G and H: the GEMM outputs plus their transposed copies, ~6 qb r o v words (aQZ dimer OOM at 2x)
    bq = int(max(1, min(naux, 64, w_build // (6 * r * o * v + 1))))
    bz = int(max(8, min(r, 512, w_build // (2 * float(r) ** 2 + 1))))
    best = None
    for cand_v in (v, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        for cand_o in (o, 64, 32, 16, 8, 4, 2, 1):
            cv, co = min(cand_v, v), min(cand_o, o)
            need = float(r) ** 2 * (o * (8 * cv + 6 * co) + 4 * cv * co)   # 2x the op count: XLA keeps copies
            if need <= words and (best is None or cv * co > best[0] * best[1]):
                best = (cv, co)
    if best is None:
        raise MemoryError(f"no (T) energy block fits at r={r}, o={o}: free {budget / 1e9:.0f} GB")
    return bq, bz, best[0], best[1]


_cycle_jit = jax.jit(bug_t.energy_cycle, static_argnames=("block_v", "block_o"))
_trans_jit = jax.jit(bug_t.energy_trans, static_argnames=("block_v", "block_o"))


def energy_blocks(o, v, r, budget, itemsize=8):
    """Largest (block_v, block_o) whose compiled energy kernels fit ``budget`` bytes.

    The temporaries come from XLA's own memory analysis of the jitted kernels
    (``compile().memory_analysis()``) at the real shapes, so no op-count model is
    involved; ``budget`` is the device memory still free with both r^3 cores resident.  Called
    eagerly the kernels also copied a core on each reshape (23 GiB at r=1456).
    """
    f = jnp.float64
    core = jax.ShapeDtypeStruct((r, r, r), f)
    Us = jax.ShapeDtypeStruct((o, v, r), f)
    sc = jax.ShapeDtypeStruct((), f)
    for bv, bo in ((64, 16), (32, 16), (32, 8), (16, 8), (8, 8), (8, 4), (4, 4), (2, 2), (1, 1)):
        bv, bo = min(bv, v), min(bo, o)
        temp = max(_cycle_jit.lower(sc, core, core, Us, block_v=bv, block_o=bo).compile()
                   .memory_analysis().temp_size_in_bytes,
                   _trans_jit.lower(core, core, Us, block_v=bv, block_o=bo).compile()
                   .memory_analysis().temp_size_in_bytes)
        if os.environ.get("PYTC_T_MEMLOG"):
            print(f"energy_blocks r={r} bv={bv} bo={bo} temp {temp / 2**30:.2f} GiB budget {budget / 2**30:.2f} GiB",
                  flush=True)
        if temp <= 0.8 * budget:
            return bv, bo
    raise MemoryError(f"no (T) energy block fits: r={r}, budget {budget / 1e9:.0f} GB")


@partial(jax.jit, donate_argnums=0, static_argnums=(5,))
def _accumulate(A, b_blk, G, H, z0, zb):
    """A[:, :, z0:z0+zb] += b_blk^T (g - h) for one aux block and one z block."""
    qb, r = b_blk.shape
    gh = (G - H).reshape(qb, r * zb)                     # rows q, columns (y, z)
    upd = (b_blk.T @ gh).reshape(r, r, zb)
    cur = lax.dynamic_slice(A, (0, 0, z0), (r, r, zb))
    return lax.dynamic_update_slice(A, cur + upd, (0, 0, z0))


@partial(jax.jit, donate_argnums=0)
def _rotate(X, M):
    """Contract the first mode of X with M; the rotated mode moves last."""
    return jnp.tensordot(X, M, axes=(0, 0))


@partial(jax.jit, donate_argnums=0)
def _divide(X, lam):
    return X / (lam[:, None, None] + lam[None, :, None] + lam[None, None, :])


def core_W_host(U, S, B_oo, B_ov, B_vv, block_q=8, block_z=64):
    """Projected W core as a host array, built on the device with one r^3 buffer."""
    o, v, r = U.shape
    n = o * v
    zb = min(block_z, r)
    rp = -(-r // zb) * zb                                 # pad r to a multiple of zb
    U = jnp.asarray(U)
    P = U.reshape(n, r)
    Pp = jnp.pad(P, ((0, 0), (0, rp - r)))
    nq = B_ov.shape[-1]
    b = jnp.asarray(B_ov).reshape(n, nq).T @ P                         # [q, x]
    Uv = U.transpose(1, 0, 2).reshape(v, o * r)
    Uo = U.reshape(o, v * r)
    A = jnp.zeros((r, r, rp), dtype=P.dtype)
    for q0 in range(0, nq, block_q):
        q1 = min(nq, q0 + block_q)
        qb = q1 - q0
        Bv = jnp.asarray(B_vv[:, :, q0:q1]).transpose(2, 1, 0).reshape(qb * v, v)
        Gf = (Bv @ Uv).reshape(qb, v, o, r).transpose(0, 3, 2, 1).reshape(qb * r, n)
        Bo = jnp.asarray(B_oo[:, :, q0:q1]).transpose(2, 0, 1).reshape(qb * o, o)
        Hf = (Bo @ Uo).reshape(qb, o, v, r).transpose(0, 3, 1, 2).reshape(qb * r, n)
        for z0 in range(0, rp, zb):
            Pz = lax.dynamic_slice(Pp, (0, z0), (n, zb))
            A = _accumulate(A, b[q0:q1], (Gf @ Pz).reshape(qb, r, zb), (Hf @ Pz).reshape(qb, r, zb),
                            z0, zb)
        del Gf, Hf
    A = np.asarray(A)[:, :, :r]
    # bug_t.core_W_blocked: C[x, a, b] = A[x, b, a] * S[b]
    return np.ascontiguousarray(A.transpose(0, 2, 1)) * np.asarray(S)[None, None, :]


def sylvester_divide_device(X, U, mo_e, nocc):
    """bug_t.sylvester_divide with donated rotations; X is a host array, returns host."""
    o, v, r = U.shape
    d = jnp.asarray(mo_e[:nocc][:, None] - mo_e[nocc:][None, :]).reshape(o * v)
    P = jnp.asarray(U).reshape(o * v, r)
    Am = (P * d[:, None]).T @ P
    lam, Vr = jnp.linalg.eigh(0.5 * (Am + Am.T))
    Y = jnp.asarray(X)
    for _ in range(3):
        Y = _rotate(Y, Vr)
    Y = _divide(Y, lam)
    for _ in range(3):
        Y = _rotate(Y, Vr.T)
    return np.asarray(Y)


def blocked_t(mf, ccsd, frozen, block_q=None, block_z=None, block_v=None, block_o=None):
    """(T) of a converged BUG-CCSD result (U, S, t1) with <= 2 r^3 device arrays.

    Unset block sizes come from auto_blocks() and the free memory of the default device."""
    nocc = mf.mol.nelectron // 2 - frozen
    mo_coeff = np.asarray(mf.mo_coeff)[:, frozen:]
    mo_e = np.asarray(mf.mo_energy)[frozen:]
    nvir = mo_coeff.shape[1] - nocc
    B_oo, B_ov, B_vv = extract_df_factors(mf, nocc, mo_coeff=mo_coeff)
    fock = mo_coeff.T @ np.asarray(mf.get_fock()) @ mo_coeff
    U = jnp.reshape(jnp.asarray(np.asarray(ccsd.U)), (nocc, nvir, -1))
    S = np.asarray(ccsd.S)
    energy_auto = block_v is None and block_o is None
    auto = auto_blocks(nocc, nvir, S.size, B_ov.shape[-1], free_bytes())
    block_q, block_z, block_v, block_o = (a if a is not None else b for a, b in
                                          zip((block_q, block_z, block_v, block_o), auto))
    C_W = core_W_host(U, S, B_oo, B_ov, B_vv, block_q, block_z)
    del B_oo, B_vv
    X = C_W + 0.5 * np.asarray(bug_t.core_V(U, jnp.asarray(S), jnp.asarray(np.asarray(ccsd.t1)),
                                            fock[nocc:, :nocc], B_ov))
    C_hat = sylvester_divide_device(X, U, mo_e, nocc)
    del X
    C_sym = C_W.copy()
    for p in ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        C_sym += C_W.transpose(p)
    del C_W
    et = 4.0 * float(np.dot(C_sym.reshape(-1), C_hat.reshape(-1)))
    Ch = C_hat.transpose(1, 2, 0) + C_hat.transpose(2, 1, 0)
    Cs_dev = jnp.asarray(C_sym)
    del C_sym
    Ch_dev = jnp.asarray(Ch)
    if energy_auto:
        block_v, block_o = energy_blocks(nocc, nvir, S.size, free_bytes(contiguous=True))   # cores resident
    et = _cycle_jit(jnp.asarray(et), Cs_dev, Ch_dev, U, block_v=block_v, block_o=block_o)
    del Ch_dev
    Ch += C_hat.transpose(0, 2, 1)
    del C_hat
    Ch_dev = jnp.asarray(Ch)
    del Ch
    if energy_auto:                                      # the pool was reshuffled by the core swap
        block_v, block_o = energy_blocks(nocc, nvir, S.size, free_bytes(contiguous=True))
    t_trans = _trans_jit(Cs_dev, Ch_dev, U, block_v=block_v, block_o=block_o)
    return float(2 * (et - 2.0 * t_trans))
