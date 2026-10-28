"""Task #168 fixture stage for water clusters.

Identical to ``rpa_cpu_arms_driver.py --stage`` (task #81, the alkane ladder)
except for the geometry gate, which there is hard-coded to alkanes: RHF with
bare ``density_fit()`` (default cc-pVDZ-JKFIT), conv_tol 1e-9, ov-only DF
extraction, and the same fixture.json keys, so validate_fixture.py and
rpa_jax_arms_driver.py consume the result unchanged.
"""
import argparse
import hashlib
import json
import socket
import time
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def water_certificate(atom: str, expected: dict) -> dict:
    """Re-derive the manifest's certificate from the atom string; fail closed."""
    parsed = [(t.split()[0], np.array([float(x) for x in t.split()[1:4]]))
              for t in atom.split(";")]
    o = np.array([x for s, x in parsed if s == "O"])
    h = np.array([x for s, x in parsed if s == "H"])
    n = expected["n_water"]
    if {s for s, _ in parsed} != {"O", "H"} or len(o) != n or len(h) != 2 * n:
        raise ValueError(f"atom-count failure O={len(o)} H={len(h)} expected {n}/{2 * n}")
    d = np.linalg.norm(o[:, None] - h[None], axis=2)
    owner = d.argmin(axis=0)
    if not np.all(np.bincount(owner, minlength=n) == 2):
        raise ValueError("every O must own exactly two H")
    oh = d[owner, np.arange(2 * n)]
    doo = np.linalg.norm(o[:, None] - o[None], axis=2)[np.triu_indices(n, 1)]
    got = {"n_water": n, "oh_min_angstrom": float(oh.min()),
           "oh_max_angstrom": float(oh.max()), "oo_min_angstrom": float(doo.min())}
    for key in ("oh_min_angstrom", "oh_max_angstrom", "oo_min_angstrom"):
        if abs(got[key] - expected[key]) > 1e-6:
            raise ValueError(f"certificate mismatch {key}: {got[key]} vs {expected[key]}")
    if oh.max() > 1.2 or doo.min() < 2.3:
        raise ValueError(f"implausible water geometry: {got}")
    return {**expected, **got}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--generator-pin", required=True)
    p.add_argument("--fixture", type=Path, required=True)
    args = p.parse_args()

    from pyscf import gto, scf
    from pytc.solver.low_scaling_ccsd import extract_df_factors

    rows = [r for r in json.loads(args.manifest.read_text()) if r["system"] == args.tag]
    if len(rows) != 1:
        raise ValueError(f"{args.tag}: expected one manifest row, found {len(rows)}")
    system = rows[0]
    certificate = water_certificate(system["atom"], system["geometry_certificate"])
    args.fixture.mkdir(parents=True, exist_ok=True)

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
    _, B_ov, _ = extract_df_factors(mf, nocc, blocks=("ov",))
    if getattr(mf, "with_df", None) is not None:
        mf.with_df._cderi = None
    t_df = time.perf_counter() - t0

    b_path = args.fixture / "B_ov.npy"
    e_path = args.fixture / "eia.npy"
    np.save(b_path, np.ascontiguousarray(B_ov, dtype=np.float64))
    np.save(e_path, np.ascontiguousarray(eia, dtype=np.float64))
    meta = {
        "tag": args.tag, "basis": system["basis"],
        "geometry_certificate": certificate,
        "manifest_sha": sha256_file(args.manifest),
        "nocc": int(nocc), "nmo": int(nmo), "nvir": int(nmo - nocc),
        "nov": int(nocc * (nmo - nocc)), "naux": int(B_ov.shape[2]),
        "auxbasis": str(getattr(mf.with_df, "auxbasis", None)),
        "rhf_energy_ha": float(mf.e_tot),
        "homo_lumo_gap_ha": float(-eia.max()),
        "scf_converged": bool(mf.converged),
        "scf_conv_tol": float(mf.conv_tol),
        "scf_cycles_max": int(mf.max_cycle),
        "generator_pin": args.generator_pin,
        "wall_hf_s": t_hf, "wall_df_factor_s": t_df,
        "B_ov_sha256": sha256_file(b_path), "eia_sha256": sha256_file(e_path),
        "B_ov_shape": list(B_ov.shape), "B_ov_bytes": int(B_ov.nbytes),
        "hostname": socket.gethostname(),
    }
    (args.fixture / "fixture.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
