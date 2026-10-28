#!/usr/bin/env python3
"""Fresh-process BUG-RPA benchmark on the validated all-trans alkane manifest."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import socket
import time
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from pytc.solver.low_scaling_ccsd import extract_df_factors
import pytc.solver.low_scaling_rpa as rpa


CC_EXPECTED = 1.53
C13_EXPECTED = 2.5368549
MIN_EXPECTED = 1.09


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def geometry_certificate(atom: str, tag: str) -> dict:
    parsed = []
    for token in atom.split(";"):
        parts = token.split()
        parsed.append((parts[0], np.array([float(x) for x in parts[1:4]])))
    carbons = [xyz for symbol, xyz in parsed if symbol == "C"]
    hydrogens = [xyz for symbol, xyz in parsed if symbol == "H"]
    expected_c = int(tag.split("_C", 1)[1].split("H", 1)[0])
    expected_h = 2 * expected_c + 2
    if len(carbons) != expected_c or len(hydrogens) != expected_h:
        raise ValueError(
            f"{tag}: atom-count failure C={len(carbons)} H={len(hydrogens)} "
            f"expected C={expected_c} H={expected_h}"
        )
    cc = [_distance(carbons[i], carbons[i + 1]) for i in range(len(carbons) - 1)]
    c13 = [_distance(carbons[i], carbons[i + 2]) for i in range(len(carbons) - 2)]
    all_distances = [
        _distance(parsed[i][1], parsed[j][1])
        for i in range(len(parsed))
        for j in range(i)
    ]
    certificate = {
        "n_carbon": len(carbons),
        "n_hydrogen": len(hydrogens),
        "cc_min_angstrom": min(cc),
        "cc_max_angstrom": max(cc),
        "c13_min_angstrom": min(c13),
        "c13_max_angstrom": max(c13),
        "minimum_pair_angstrom": min(all_distances),
    }
    checks = (
        abs(certificate["cc_min_angstrom"] - CC_EXPECTED) < 2e-4
        and abs(certificate["cc_max_angstrom"] - CC_EXPECTED) < 2e-4
        and abs(certificate["c13_min_angstrom"] - C13_EXPECTED) < 2e-4
        and abs(certificate["c13_max_angstrom"] - C13_EXPECTED) < 2e-4
        and certificate["minimum_pair_angstrom"] >= MIN_EXPECTED - 2e-4
    )
    if not checks:
        raise ValueError(f"{tag}: geometry certificate failed: {certificate}")
    return certificate


def linux_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss / 1024.0 if platform.system() == "Linux" else rss / 1024.0**2)


def load_system(manifest: Path, tag: str) -> dict:
    rows = json.loads(manifest.read_text())
    found = [row for row in rows if row["system"] == tag]
    if len(found) != 1:
        raise ValueError(f"{tag}: expected exactly one manifest row, found {len(found)}")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tau", type=float, default=1e-4)
    parser.add_argument("--aug-k", type=float, default=0.35)
    parser.add_argument("--aug-sel", default="residual")
    parser.add_argument("--memprof", action="store_true",
                        help="record live device bytes per iteration phase "
                             "(diag.memprof); adds a live_arrays() scan per checkpoint")
    parser.add_argument("--backend", default="numpy", choices=("numpy", "jax"),
                        help="solver backend; the CPU arm must stay the default")
    args = parser.parse_args()

    system = load_system(args.manifest, args.tag)
    certificate = geometry_certificate(system["atom"], args.tag)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    t0 = time.perf_counter()
    mol = gto.M(atom=system["atom"], basis=system["basis"], verbose=0)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-9
    mf.max_cycle = 200
    mf.run()
    t_hf = time.perf_counter() - t0
    if not mf.converged:
        raise RuntimeError(f"{args.tag}: RHF did not converge")

    nocc = mol.nelectron // 2
    nmo = mol.nao
    mo_e = np.asarray(mf.mo_energy)
    eia = mo_e[:nocc, None] - mo_e[None, nocc:]

    t0 = time.perf_counter()
    # ov only.  Building the vv block here and discarding it costs 47 GB of
    # host RAM at C50 and 129 GB at C70, and BUG-RPA never reads it.
    _, B_ov, _ = extract_df_factors(mf, nocc, blocks=("ov",))
    if getattr(mf, "with_df", None) is not None:
        mf.with_df._cderi = None
    t_df = time.perf_counter() - t0

    t0 = time.perf_counter()
    # DIIS stays False on both arms: the JAX path raises NotImplementedError on
    # it, so enabling it for the NumPy arm alone would silently unpair the gate.
    U, S, iterations, e_bug, diag = rpa.low_rank_rpa(
        B_ov, eia, tau=args.tau, aug_k=args.aug_k, aug_sel=args.aug_sel,
        backend=args.backend, memprof=args.memprof
    )
    t_bug_total = time.perf_counter() - t0
    nov_ = int(nocc * (nmo - nocc))
    device_peak, device_peak_label, device_peak_units = 0, None, None
    if diag.memprof:
        r_last = diag.rank_hist[-2] if len(diag.rank_hist) > 1 else diag.rank_hist[-1]
        for it_, label, tot, _narr, top in diag.memprof:
            if tot > device_peak:
                nov_bytes = sum(b for sh, (_n, b) in top
                                if len(sh) == 2 and sh[0] == nov_)
                device_peak, device_peak_label = tot, f"{it_}:{label}"
                device_peak_units = nov_bytes / (nov_ * r_last * 8.0) if r_last else None

    buckets = np.asarray(diag.iter_times, dtype=float)
    if buckets.size:
        bucket_sum = buckets.sum(axis=0)
        main_wall = float(bucket_sum.sum())
    else:
        bucket_sum = np.zeros(4)
        main_wall = 0.0
    if not diag.converged:
        raise RuntimeError(f"{args.tag}: BUG-RPA did not converge after {iterations} iterations")

    output = {
        "system": args.tag,
        "manifest_sha": os.environ["MANIFEST_SHA"],
        "source_sha": os.environ["SOURCE_SHA"],
        "basis": system["basis"],
        "tau": args.tau,
        "aug_k": args.aug_k,
        "aug_sel": args.aug_sel,
        "backend": args.backend,
        "warm": False,   # task #76 removed the warm starts; the solve is cold
        "float64": bool(__import__("numpy").zeros(1).dtype == __import__("numpy").float64),
        "geometry_certificate": certificate,
        "nmo": int(nmo),
        "nocc": int(nocc),
        "nvir": int(nmo - nocc),
        "nov": int(nocc * (nmo - nocc)),
        "naux": int(B_ov.shape[2]),
        "rhf_energy_ha": float(mf.e_tot),
        "bug_energy_ha": float(e_bug),
        "rank": int(S.shape[0]),
        "iterations": int(iterations),
        "converged": bool(diag.converged),
        "wall_hf_s": t_hf,
        "wall_df_factor_s": t_df,
        "wall_bug_total_s": t_bug_total,
        "wall_bug_main_s": main_wall,
        "wall_bug_main_per_iteration_s": main_wall / iterations if iterations else math.nan,
        # The JAX path splits project into qr and blocks; the NumPy path does not.
        "iter_bucket_keys": (["matvec_s", "qr_s", "blocks_s", "core_s", "residual_s"]
                             if buckets.size and buckets.shape[1] == 5 else
                             ["matvec_s", "project_s", "core_s", "residual_s"]),
        "iter_bucket_sum_s": [float(x) for x in bucket_sum],
        "iter_bucket_rows_s": [[float(x) for x in row] for row in buckets],
        "rank_history": [int(x) for x in diag.rank_hist],
        "selection_binding_history": [bool(x) for x in diag.binding_hist],
        "lambda_max_history": [float(x) for x in diag.lam_max_hist],
        "iteration_energy_history_ha": [float(x) for x in diag.e_hist],
        "wall_total_s": time.perf_counter() - t_all,
        "peak_rss_mb": linux_peak_rss_mb(),
        # Host RSS above; DEVICE peak below.  They are different resources and
        # the cluster caps the first: gpu_devel's 250G limit is host memory,
        # while the H200 carries ~141 GB of HBM.  Report both or the sizing is
        # guesswork.
        # AUTHORITATIVE: allocator high-water mark.
        "device_peak_bytes": getattr(diag, "device_peak_bytes", None),
        # SNAPSHOT ONLY -- taken between statements, so it misses temporaries
        # created inside an expression.  At C50 this read 4.00 nov*r while the
        # run died holding roughly fifteen.  Kept for the per-phase shape
        # breakdown; never size a job from it.
        "device_snapshot_bytes": device_peak,
        "device_snapshot_label": device_peak_label,
        "device_snapshot_nov_r_units": device_peak_units,
        # Full backend allocator state at each named checkpoint.  Unlike the
        # live-array snapshot, this retains pool growth and fragmentation
        # evidence (the exact available keys are backend-dependent).
        "device_memory_stats": [
            {"iteration": int(it_), "label": label, "stats": stats}
            for it_, label, stats in getattr(diag, "device_memstats", [])
        ],
        "device_allocator_env": {
            key: os.environ.get(key)
            for key in (
                "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_MEM_FRACTION",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "TF_GPU_ALLOCATOR",
            )
        },
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "slurm_mem_per_node": os.environ.get("SLURM_MEM_PER_NODE"),
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
