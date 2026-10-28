#!/usr/bin/env python3
"""Task #80 -- matched certified-C30 JAX A/A'/B/C card.

  A   accepted a7420aa, legacy controls          (baseline)
  A'  dd73eae, legacy controls                   (Bill's Cholesky port ALONE)
  B   PR head e1dbc09, identical legacy controls (loop + port)
  C   PR head e1dbc09, production policy         (matches CPU arm C)

A' exists because the PR head's JAX production `core_sym_eig` IS the Cholesky
form, so a B-vs-A delta would conflate Tianyu's loop changes with Bill's port.
A -> A' isolates the port; A' -> B isolates the loop.

Input is the SAME certified C30 fixture the CPU card staged, verified by
checksum, so every task-#80 card consumes byte-identical B_ov/eia.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import math
import socket
import time
from pathlib import Path

import numpy as np

from residual_check import residual_fro

JAX_STAGES = ("matvec", "qr", "blocks", "core", "residual")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rhs_fro(Vm) -> float:
    return float(np.sqrt(4.0 * float(np.sum((Vm.T @ Vm) ** 2))))


def arm_controls(arm: str, nov: int, accepted_rank: int) -> dict:
    """Legacy controls for A/A'/B; production policy for C.

    aug_sel is passed EXPLICITLY for every arm: the PR defaults it to
    'amplitude' while the accepted path uses 'residual', so relying on the
    default would silently unpair arm B from its baseline.
    """
    if arm in ("A", "Aprime", "B"):
        return {"tau": 1e-4, "aug_k": 0.35, "aug_sel": "residual"}
    guard = max(512, math.ceil(0.2 * nov), math.ceil(1.5 * accepted_rank))
    return {
        "tau": 1e-4, "residual_tol": 1e-4,
        "preconditioner": "sylvester", "step_control": "backtracking",
        "aug_res_tol": 0.3,
        "aug_min": min(math.ceil(math.sqrt(nov)), 128), "aug_max": 128,
        # 0.2*nov = 14738 at C30, far above the accepted rank 3398: a guard,
        # non-binding here, and not to be credited with any speedup.
        "max_rank": guard, "max_aug_rank": guard,
        "matvec_refresh": 10,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--arm", choices=("A", "Aprime", "B", "C"), required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--solver-pin", default="")
    p.add_argument("--accepted-rank", type=int, default=3398)
    p.add_argument("--preconditioner", default=None,
                   choices=("none", "row", "shifted", "sylvester"),
                   help="only for the accepted-policy arm; 'none' means None")
    p.add_argument("--execution-mode", default="resident",
                   choices=("resident", "input-streamed", "host-backed"),
                   help="where B_ov lives: on device, or host-streamed in panels")
    p.add_argument("--archive-sha", default="",
                   help="sha256 of the pytc source archive under test")
    p.add_argument("--driver-sha", default="",
                   help="sha256 of THIS driver, computed by the card at runtime")
    p.add_argument("--fixture-validation-sha", default="",
                   help="sha256 of the fixture validation record")
    p.add_argument("--card-sha", default="",
                   help="sha256 of the submitting sbatch card")
    p.add_argument("--block-rows", type=int, default=None,
                   help="explicit row panel for the streamed basis update; "
                        "omitted means the automatic policy")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    meta = json.loads((args.fixture / "fixture.json").read_text())
    b_path, e_path = args.fixture / "B_ov.npy", args.fixture / "eia.npy"
    for path, key in ((b_path, "B_ov_sha256"), (e_path, "eia_sha256")):
        got = sha256_file(path)
        if got != meta[key]:
            raise RuntimeError(f"fixture checksum mismatch {path.name}")

    import jax
    from pytc.solver import bug_jax
    import pytc.solver.low_scaling_rpa as rpa

    B_ov = np.load(b_path)
    eia = np.load(e_path)
    nov, naux = meta["nov"], meta["naux"]
    controls = arm_controls(args.arm, nov, args.accepted_rank)
    # The four-mode JAX preconditioner group varies ONLY this control; every
    # other accepted control stays fixed, so the arms are separable.
    if args.preconditioner is not None:
        controls["preconditioner"] = (None if args.preconditioner == "none"
                                      else args.preconditioner)
    # The gate varies ONLY this control between its two arms.
    if args.block_rows is not None:
        controls["block_rows"] = args.block_rows
    if args.execution_mode != "resident":
        controls["execution_mode"] = args.execution_mode

    # Arm A' pins 09c648f, which keeps the two-eigendecomposition form as
    # production and ships the Cholesky form as a SEPARATE opt-in entry point.
    # Without this rebinding A' would silently run the same kernel as A and
    # measure nothing.  Arity is compatible: 09c648f's Cholesky entry returns
    # (T, min_w2) with the failed-factorization guard folded into min_w2 as
    # -inf, which the a7420aa-era caller unpacks and tests correctly.
    # Arms B and C need no rebinding: on the PR head core_sym_eig already IS
    # the Cholesky form.
    rebound = False
    if args.arm == "Aprime":
        if not hasattr(bug_jax, "core_sym_eig_cholesky"):
            raise RuntimeError("pin for arm A' lacks core_sym_eig_cholesky")
        bug_jax.core_sym_eig = bug_jax.core_sym_eig_cholesky
        rebound = True
    bound_callable = getattr(bug_jax.core_sym_eig, "__name__",
                             str(bug_jax.core_sym_eig))

    # What the pin ships by default, recorded separately from what is bound,
    # so an arm can never be mislabelled after the fact.
    try:
        import inspect
        core_src = inspect.getsource(bug_jax._core_sym_eig_kernel)
        core_form = "cholesky" if "cholesky" in core_src.lower() else "two-eigh"
    except Exception:
        core_form = "unknown"

    # compile INCLUDED, per the gate contract
    t0 = time.perf_counter()
    U, S, iterations, e_bug, diag = rpa.low_rank_rpa(
        B_ov, eia, backend="jax", memprof=True, **controls)
    wall = time.perf_counter() - t0

    t_xfer0 = time.perf_counter()
    Uf = np.asarray(jax.device_get(U)).reshape(nov, -1)
    Sf = np.asarray(jax.device_get(S))
    transfer_s = time.perf_counter() - t_xfer0
    Vm = B_ov.reshape(nov, naux)
    d_pair = (-eia).reshape(-1)

    # The HBM result is complete here; residual_fro is host-side verification
    # that allocates ~141 GB at C70.  Land the solver stage first, atomically,
    # so a host-memory failure cannot destroy a capacity result that has already
    # been obtained.  A partial receipt is explicitly marked so it can never be
    # mistaken for a full one.
    # This file becomes the ONLY HBM receipt if verification dies, so it must
    # stand alone: it names the exact code, the exact input, and the exact
    # allocator policy without relying on the surrounding job log.
    _arena = next((int(e[2]["bytes_limit"])
                   for e in reversed(diag.device_memstats or [])
                   if isinstance(e[2], dict) and e[2].get("bytes_limit")), None)
    _stage = dict(
        stage="solver-complete-residual-pending",
        # code identity
        solver_pin=args.solver_pin, source_archive_sha256=args.archive_sha,
        driver_sha256=args.driver_sha, card_sha256=args.card_sha,
        fixture_validation_sha256=args.fixture_validation_sha,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        # input identity
        fixture={k: meta.get(k) for k in
                 ("tag", "manifest_sha", "generator_pin",
                  "B_ov_sha256", "eia_sha256", "nov", "naux")},
        # allocator policy and outcome
        prealloc=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        mem_fraction=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        arena_bytes_limit=_arena,
        device_peak_bytes=getattr(diag, "device_peak_bytes", None),
        # solver outcome
        arm=args.arm, nov=int(nov), naux=int(naux),
        block_rows=controls.get("block_rows"),
        preconditioner=str(controls.get("preconditioner")),
        bug_energy_ha=float(e_bug), iterations=int(iterations),
        rank=int(Uf.shape[1]), converged=bool(getattr(diag, "converged", None)),
        stop_reason=getattr(diag, "stop_reason", None),
        wall_solver_s_including_compile=wall, transfer_s=transfer_s,
        controls={k: str(v) for k, v in controls.items()},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _tmp = args.output.with_suffix(".solver.tmp")
    with open(_tmp, "w") as _fh:
        json.dump(_stage, _fh, indent=2, default=str)
        _fh.flush()
        os.fsync(_fh.fileno())
    os.replace(_tmp, args.output.with_suffix(".solver.json"))
    print(f"solver stage landed: {args.output.with_suffix('.solver.json')}", flush=True)

    # Residency diagnostic, deliberately AFTER the solver receipt is durable so
    # its allocator high-water can never be confused with the solver-stage peak
    # that acceptance uses.  One pass at the solver's final production width.
    panel_trace = {}
    residency_status = None
    if args.execution_mode == "input-streamed" and args.block_rows:
        sink = []
        # Use the device-resident solver outputs.  Passing the host copies would
        # stage the whole final basis back across the boundary -- reintroducing
        # the very object the diagnostic exists to show is absent.
        o_, v_ = int(B_ov.shape[0]), int(B_ov.shape[1])
        r_final = int(U.shape[-1])
        # The matvec result is a full-height nov x r array.  Dropping the
        # reference is not a release -- the same distinction that caused the
        # first gate failure -- so it is deleted explicitly before the energy
        # traversal, or its bytes would sit inside the energy series.
        bu = bug_jax.df_matvec_host_streamed(
            B_ov, U.reshape(o_, v_, r_final), block_rows=args.block_rows,
            trace_sink=sink)
        bug_jax.block_until_ready(bu)
        bu.delete()
        del bu
        e_diag = bug_jax.df_weighted_energy_host_streamed(
            B_ov, U.reshape(nov, r_final), S, block_rows=args.block_rows,
            trace_sink=sink)
        bug_jax.block_until_ready(e_diag)
        e_diag.delete()
        del e_diag

        itemsize = np.asarray(B_ov).dtype.itemsize
        panel_bytes = int(args.block_rows) * int(B_ov.shape[2]) * itemsize
        tags = ('matvec-pass1', 'matvec-pass2', 'energy')
        for tag in tags:
            ys = [y for t, _, y in sink if t == tag and y is not None]
            rng_b = (max(ys) - min(ys)) if ys else None
            step = (max((b - a for a, b in zip(ys, ys[1:])), default=0)
                    if ys else None)
            panel_trace[tag] = {
                'n_panels': sum(1 for t, _, _ in sink if t == tag),
                'series': ys, 'range_bytes': rng_b, 'max_positive_step': step,
                'panel_bytes': panel_bytes,
                'dtype': str(np.asarray(B_ov).dtype),
                # the gate is evaluated here, not left for a reader to compute
                'bounded': (None if not ys
                            else bool(rng_b <= panel_bytes
                                      and step <= panel_bytes)),
            }
        have_stats = any(panel_trace[t]['series'] for t in tags)
        if not have_stats:
            residency_status = 'no-allocator-statistics'
        elif not all(panel_trace[t]['series'] for t in tags):
            residency_status = 'fail-missing-series'
        elif all(panel_trace[t]['bounded'] for t in tags):
            residency_status = 'pass'
        else:
            residency_status = 'fail-unbounded'
        print(f"panel residency: {residency_status}  "
              f"{ {t: (panel_trace[t]['range_bytes'], panel_trace[t]['max_positive_step'], panel_trace[t]['bounded']) for t in tags} }",
              flush=True)

    t0 = time.perf_counter()
    r_fro = residual_fro(Vm, Uf, Sf, d_pair)
    b_fro = rhs_fro(Vm)
    resid_wall = time.perf_counter() - t0

    stages = tuple(getattr(diag, "stage_names", ()) or JAX_STAGES)
    buckets = np.asarray(diag.iter_times, dtype=float)
    per_phase = dict(zip(stages, buckets.sum(axis=0).tolist())) if buckets.size else {}

    def optional(name):
        """Absent on a7420aa / dd73eae.  Record as null, never as zero."""
        v = getattr(diag, name, None)
        return v if v else None

    # peak_bytes_in_use high-water across the recorded snapshots, alongside the
    # authoritative allocator peak.
    peak_in_use = None
    for entry in (diag.device_memstats or []):
        st = entry[2] if len(entry) > 2 else None
        if isinstance(st, dict) and st.get("peak_bytes_in_use") is not None:
            peak_in_use = max(peak_in_use or 0, int(st["peak_bytes_in_use"]))

    receipt = {
        "arm": args.arm, "repeat": args.repeat, "solver_pin": args.solver_pin,
        "source_archive_sha256": args.archive_sha,
        "driver_sha256": args.driver_sha, "card_sha256": args.card_sha,
        "fixture_validation_sha256": args.fixture_validation_sha,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "core_form_shipped_by_pin": core_form,
        "core_kernel_bound": bound_callable,
        "core_rebound_by_driver": rebound,
        "backend": "jax", "controls": controls,
        "fixture": {k: meta[k] for k in
                    ("tag", "basis", "geometry_certificate", "manifest_sha",
                     "nocc", "nmo", "nvir", "nov", "naux", "rhf_energy_ha",
                     "B_ov_sha256", "eia_sha256")},
        "bug_energy_ha": float(e_bug),
        "iterations": int(iterations),
        "rank": int(Sf.shape[0]),
        "rank_last_hist_entry": int(diag.rank_hist[-1]) if diag.rank_hist else None,
        "rank_history": [int(x) for x in diag.rank_hist],
        "converged": bool(diag.converged),
        "wall_solver_s_including_compile": wall,
        "stage_names": list(stages),
        "stage_names_source": ("diagnostics" if getattr(diag, "stage_names", ())
                               else "fallback:documented-jax-layout"),
        "per_phase_wall_s": per_phase,
        "iter_times": buckets.tolist(),
        # A residual that COMPLETES but is unacceptable is a numerical failure,
        # not a missing receipt: it lands atomically and says so.  There is no
        # accepted C70 reference energy, so the enforceable contract here is
        # convergence and a finite residual, not a dE bound.
        "numerical_status": (
            "ok" if (bool(getattr(diag, "converged", None))
                     and np.isfinite(r_fro) and np.isfinite(b_fro))
            else "numerical-failure"),
        "final_residual_fro": r_fro, "rhs_fro": b_fro,
        "final_relative_residual_common": r_fro / b_fro if b_fro else None,
        "orthonormality_error": float(
            np.linalg.norm(Uf.T @ Uf - np.eye(Uf.shape[1]))),
        "residual_eval_wall_s": resid_wall,
        "device_peak_bytes": getattr(diag, "device_peak_bytes", None),
        # The host-backed receipt fields.  Without these the solver computes a
        # transfer/compute split, a per-iteration ledger and TSQR diagnostics
        # and the driver throws them away -- the scaling result then cannot
        # separate compute from transfer, which is the whole point of it.
        "execution_mode_diag": getattr(diag, "execution_mode", None),
        "execution_mode_final": getattr(diag, "execution_mode_final", None),
        "execution_plan": getattr(diag, "execution_plan", None),
        "host_limit_bytes": getattr(diag, "host_limit_bytes", None),
        "panel_rows_final": getattr(diag, "panel_rows_final", None),
        "panel_shrinks": getattr(diag, "panel_shrinks", None),
        "mode_migrations": getattr(diag, "mode_migrations", None),
        "migration_transfers": getattr(diag, "migration_transfers", None),
        "transfer_hist": getattr(diag, "transfer_hist", None),
        "ledger_hist": getattr(diag, "ledger_hist", None),
        "tsqr_diags": getattr(diag, "tsqr_diags", None),
        # Bill's capacity-receipt spec: host RSS and device->host transfer are
        # separate quantities from device HBM and must not be inferred from it.
        "transfer_s": transfer_s,
        "execution_mode": args.execution_mode,
        # post-solver diagnostic; kept separate from the solver-stage peak
        "panel_residency": panel_trace,
        "panel_residency_status": residency_status,

        "block_rows_requested": args.block_rows,
        "peak_rss_mb": (__import__("resource").getrusage(
            __import__("resource").RUSAGE_SELF).ru_maxrss / 1024.0),
        "arena_bytes_limit": next(
            (int(e[2]["bytes_limit"]) for e in reversed(diag.device_memstats or [])
             if isinstance(e[2], dict) and e[2].get("bytes_limit")), None),
        "peak_bytes_in_use_snapshot_max": peak_in_use,
        # Full per-phase allocator snapshots.  Without these a peak difference
        # between two heads can only be bisected by reading code; with them it
        # is attributable to the phase whose high-water advance changed.
        "device_memstats": [
            [e[0], e[1], (e[2] if isinstance(e[2], dict) else None)]
            for e in (diag.device_memstats or []) if len(e) > 2],
        "memprof": [list(e) for e in (getattr(diag, "memprof", None) or [])],
        "nan_amplitude": bool(np.isnan(Uf).any() or np.isnan(Sf).any()),
        "nan_energy": bool(np.isnan(e_bug)),
        # isnan misses +/-Inf, which is just as fatal and just as silent.
        "finite_amplitudes": bool(np.isfinite(Uf).all() and np.isfinite(Sf).all()),
        "finite_energy": bool(np.isfinite(e_bug)),
        "finite_residual": bool(np.isfinite(r_fro)),
        "finite_rhs": bool(np.isfinite(b_fro)),
        "stop_reason": getattr(diag, "stop_reason", None) or None,
        "residual_relative_hist": optional("residual_relative_hist"),
        # Both trajectories: max_rank now caps temporary augmentation, so the
        # input and augmented ranks can diverge and each must be visible.
        "input_rank_hist": optional("input_rank_hist"),
        "aug_rank_hist": optional("aug_rank_hist"),
        "e_hist": [float(x) for x in diag.e_hist] if diag.e_hist else None,
        "device": str(jax.devices()[0]), "hostname": socket.gethostname(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        json.dump(receipt, fh, indent=2, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, args.output)
    # The receipt is durable before any nonzero exit, so a failed residency gate
    # is preserved evidence rather than a lost run.
    #
    # For a streamed arm this card IS the causal gate, so allocator statistics
    # are mandatory evidence: anything short of 'pass' -- unbounded series,
    # a missing tag, or no statistics at all -- exits nonzero.  Absent evidence
    # is not a pass.  Resident runs record no status and are unaffected.
    if args.execution_mode == 'input-streamed' and residency_status != 'pass':
        print(f"RESIDENCY GATE FAILED: {residency_status}", file=sys.stderr)
        sys.exit(4)
    print(f"[{args.arm}/rep{args.repeat}] core={bound_callable} E={e_bug:.12f} "
          f"rank={receipt['rank']} iters={iterations} wall={wall:.1f}s "
          f"core={per_phase.get('core', float('nan')):.1f}s "
          f"relresid={r_fro / b_fro:.3e} "
          f"devpeak={(receipt['device_peak_bytes'] or 0)/1e9:.2f}GB")


if __name__ == "__main__":
    main()
