"""BUG-CCSD(T) for one system at one or more tau (task #184).

  JAX_ENABLE_X64=1 python bug_ccsd_t.py SYSTEM OUT_PREFIX --tau 3e-3[,1e-3,...] [--t-device cpu | --no-t]

Solver settings are those of the manuscript water series (Fig. 5): damp 1, Jacobi-
preconditioned SVD augmentation of width 32 with warm-up, at most 45 iterations,
device quadratic blocks of 16.  One receipt per tau, written after CCSD and again after (T);
the converged (U, S, t1) are saved next to it.  --checkpoint F.npz writes (U, S, t1) and the orbitals
after every iteration and, when F.npz exists, restarts from it (single tau; past the warm-up).

(T) is blocked_t.blocked_t: pytc.solver.bug_t's algebra with at most two r^3 cores on the
device (low_rank_t keeps ~10 alive and exhausts an H200 at r ~ 1100; lean_t below, ~6, at
r ~ 1300).  --t-device cpu runs the (T) step on the host.
"""
import argparse
import json
import os
import time
from pathlib import Path

# A growing (non-preallocated) JAX pool splits into regions that a large buffer cannot span: three OOMs
# on 2026-10-10 with most of the limit free.  Preallocate unless PYTC_JAX_GROWTH asks otherwise
# (set before jax is imported, so queued job cards that export PREALLOCATE=false are covered too).
if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").lower() == "false" and not os.environ.get("PYTC_JAX_GROWTH"):
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    print("bug_ccsd_t: XLA_PYTHON_CLIENT_PREALLOCATE=false overridden to true "
          "(set PYTC_JAX_GROWTH=1 to keep a growing pool)", flush=True)

import jax
import jax.numpy as jnp
import numpy as np
from pyscf import lib, scf

import pytc
from pytc.solver.bug_ccsd import low_rank_ccsd
from pytc.solver import bug_t
from pytc.solver.bug_core import extract_df_factors
from blocked_t import blocked_t
from systems import df_rhf, molecule

SETTINGS = dict(maxiter=45, damp=1.0, aug_precond="jacobi", aug_sel="svd", aug_k=32,
                aug_warmup=True, quadratic_mode="device", quadratic_block=16)


def lean_t(mf, ccsd, frozen, block_q=8, block_v=8, block_o=4):
    """low_rank_t with each r^3 core freed after its last use."""
    nocc = mf.mol.nelectron // 2 - frozen
    mo_coeff = np.asarray(mf.mo_coeff)[:, frozen:]
    mo_e = np.asarray(mf.mo_energy)[frozen:]
    nvir = mo_coeff.shape[1] - nocc
    B_oo, B_ov, B_vv = extract_df_factors(mf, nocc, mo_coeff=mo_coeff)
    fock = mo_coeff.T @ np.asarray(mf.get_fock()) @ mo_coeff
    U = jnp.reshape(jnp.asarray(np.asarray(ccsd.U)), (nocc, nvir, -1))   # host copy: follows default_device
    S = jnp.asarray(np.asarray(ccsd.S))
    C_W = bug_t.core_W_blocked(U, S, B_oo, B_ov, B_vv, block_q)
    del B_oo, B_vv
    X = C_W + 0.5 * bug_t.core_V(U, S, jnp.asarray(np.asarray(ccsd.t1)), fock[nocc:, :nocc], B_ov)
    C_hat, _ = bug_t.sylvester_divide(X, U, mo_e, nocc)
    del X
    C_sym = bug_t.symmetrize_core_W(C_W)
    del C_W
    et = 4.0 * jnp.dot(C_sym.reshape(-1), C_hat.reshape(-1))
    Ch = C_hat.transpose(1, 2, 0) + C_hat.transpose(2, 1, 0)
    et = bug_t.energy_cycle(et, C_sym, Ch, U, block_v, block_o)
    Ch = Ch + C_hat.transpose(0, 2, 1)
    del C_hat
    t_trans = bug_t.energy_trans(C_sym, Ch, U, block_v, block_o)
    return float(2 * (et - 2.0 * t_trans))


def augment_for_t(mf, U, frozen, k):
    """U extended by the top-k left singular vectors of (I - U U^T) B_ov.

    W's (ia) slot lies in span(B_ov), so these are the out-of-span directions the projected
    (T) misses there; S is zero on them, so T itself is unchanged."""
    if k <= 0:
        return U
    nocc = mf.mol.nelectron // 2 - frozen
    _, B_ov, _ = extract_df_factors(mf, nocc, mo_coeff=np.asarray(mf.mo_coeff)[:, frozen:])
    B = np.asarray(B_ov).reshape(U.shape[0], -1)
    Bc = B - U @ (U.T @ B)
    W = np.linalg.svd(Bc, full_matrices=False)[0][:, :k]
    W -= U @ (U.T @ W)                                  # re-orthogonalise against U
    W = np.linalg.qr(W)[0]
    return np.hstack([U, W])


def save_checkpoint(path, mf, info, done, e_hist, rank_hist):
    """The current (U, S, t1) with the orbitals they belong to, written atomically."""
    U, S, t1 = info["state"]
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, U=np.asarray(U), S=np.asarray(S), t1=np.asarray(t1), iterations=done + info["iteration"] + 1,
             e_hist=np.asarray(e_hist), rank_hist=np.asarray(rank_hist), e_rhf=mf.e_tot,
             mo_coeff=np.asarray(mf.mo_coeff), mo_energy=np.asarray(mf.mo_energy), mo_occ=np.asarray(mf.mo_occ))
    os.replace(tmp, path)


def main(system, prefix, taus, t_device="default", memfrac=0.4, quadratic=None, quadratic_block=None,
         checkpoint=None):
    mol, frozen, rec0 = molecule(system, max_memory=int(memfrac * float(lib.param.MAX_MEMORY)))
    t0 = time.perf_counter()
    mf = df_rhf(mol, system)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    ckpt = Path(checkpoint) if checkpoint else None
    if ckpt and len(taus) != 1:
        raise ValueError("--checkpoint takes a single tau")
    start, done, e_prev, r_prev = "mf", 0, [], []
    if ckpt and ckpt.exists():                           # restart: the saved orbitals, then (U, S, t1)
        c = np.load(ckpt)
        if abs(float(c["e_rhf"]) - mf.e_tot) > 1e-8:
            raise RuntimeError(f"RHF differs from the checkpoint by {abs(float(c['e_rhf']) - mf.e_tot):.2e}")
        mf.mo_coeff, mf.mo_energy, mf.mo_occ = c["mo_coeff"], c["mo_energy"], c["mo_occ"]
        start, done = (c["U"], c["S"], c["t1"]), int(c["iterations"])
        e_prev, r_prev = [float(x) for x in c["e_hist"]], [int(x) for x in c["rank_hist"]]
        print(f"restart from {ckpt}: {done} iterations done, rank {c['S'].size}, E {e_prev[-1]:.12f}", flush=True)
    nocc = mol.nelectron // 2 - frozen
    rec0.update(nao=mol.nao, nocc_active=nocc, nvir=mol.nao - mol.nelectron // 2,
                naux=mf.with_df.get_naoaux(), auxbasis=str(mf.with_df.auxbasis), e_rhf=float(mf.e_tot),
                wall_scf_s=time.perf_counter() - t0, settings=SETTINGS, device=str(jax.devices()[0]),
                pytc=Path(pytc.__file__).resolve().parent.parent.name)
    for tau in taus:
        out = Path(f"{prefix}_tau{tau:g}.json")
        rec = dict(rec0, tau=tau)
        t1 = time.perf_counter()
        opts = dict(SETTINGS, **({"quadratic_mode": quadratic} if quadratic else {}),
                    **({"quadratic_block": quadratic_block} if quadratic_block else {}))
        e_run, r_run = [], []

        t_it = [time.perf_counter()]

        def keep(info):                                  # progress line every iteration; checkpoint if asked
            e_run.append(info["energy"])
            r_run.append(info["rank"])
            now = time.perf_counter()
            de = e_run[-1] - e_run[-2] if len(e_run) > 1 else float("nan")
            print(f"bug_ccsd it {done + len(e_run):3d} rank {info['rank']:6d} E {info['energy']:.10f} dE {de:+.2e} "
                  f"t_it {now - t_it[-1]:8.1f}s t {now - t1:9.1f}s", flush=True)
            t_it.append(now)
            if ckpt:
                if "state" not in info:
                    raise RuntimeError("--checkpoint needs a pytc whose callback passes the solver state")
                save_checkpoint(ckpt, mf, info, done, e_prev + e_run, r_prev + r_run)
        if done:                                         # warm-up is per run; a restart is past it
            opts.update(aug_warmup=False, maxiter=max(1, SETTINGS["maxiter"] - done))
        res = low_rank_ccsd(mf, tau=tau, frozen=frozen, init=start, callback=keep, **opts)
        rec.update(e_ccsd=float(res.energy), rank=int(np.asarray(res.S).size), iterations=done + int(res.iterations),
                   converged=bool(res.converged), stop_reason=str(res.stop_reason),
                   rank_hist=r_prev + [int(x) for x in res.rank_hist], wall_ccsd_s=time.perf_counter() - t1,
                   restarted_after=done or None)
        out.write_text(json.dumps(rec, indent=1))
        # The orbitals go with the amplitudes: a fresh SCF on another node can flip MO signs or
        # rotate degenerate pairs (benzene), which silently invalidates U, S and t1.
        np.savez(out.with_suffix(".amps.npz"), U=np.asarray(res.U), S=np.asarray(res.S), t1=np.asarray(res.t1),
                 mo_coeff=np.asarray(mf.mo_coeff), mo_energy=np.asarray(mf.mo_energy),
                 mo_occ=np.asarray(mf.mo_occ))
        t2 = time.perf_counter()
        rec["t_device"] = t_device
        if t_device == "none":
            continue
        try:
            if t_device == "cpu":
                with jax.default_device(jax.devices("cpu")[0]):
                    rec["e_t"] = blocked_t(mf, res, frozen)
            else:
                rec["e_t"] = blocked_t(mf, res, frozen)
        except Exception as exc:                       # e.g. the r^3 core not fitting in HBM
            rec["e_t_error"] = f"{type(exc).__name__}: {exc}"[:500]
        rec["wall_t_s"] = time.perf_counter() - t2
        out.write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: v for k, v in rec.items() if not isinstance(v, (list, dict))}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("system")
    p.add_argument("prefix")
    p.add_argument("--tau", default="3e-3")
    p.add_argument("--t-device", default="default", choices=("default", "cpu"))
    p.add_argument("--no-t", action="store_true", help="CCSD and amplitudes only")
    p.add_argument("--quadratic", choices=("device", "host"), help="override quadratic_mode")
    p.add_argument("--quadratic-block", type=int, help="occupied block of the quadratic operator (default 16)")
    p.add_argument("--aux-chunk-gb", type=float, help="bug_helper.AUX_CHUNK_BYTES (default 6)")
    p.add_argument("--resident-gb", type=float, help="bug_helper.RESIDENT_LIMIT_BYTES (default 24)")
    p.add_argument("--checkpoint", help="npz written after every iteration; if it exists, restart from it")
    a = p.parse_args()
    from pytc.solver import bug_helper
    if a.aux_chunk_gb:
        bug_helper.AUX_CHUNK_BYTES = a.aux_chunk_gb * 1e9
    if a.resident_gb:
        bug_helper.RESIDENT_LIMIT_BYTES = a.resident_gb * 1e9
    main(a.system, a.prefix, [float(t) for t in a.tau.split(",")], "none" if a.no_t else a.t_device,
         quadratic=a.quadratic, quadratic_block=a.quadratic_block, checkpoint=a.checkpoint)
