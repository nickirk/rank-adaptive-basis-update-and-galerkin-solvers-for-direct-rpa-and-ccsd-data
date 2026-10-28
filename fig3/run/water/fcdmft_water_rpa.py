"""Task #168: fcdmft frequency-integration dRPA reference for one water cluster.

Same mean field as the BUG-RPA fixture (water_stage.py): RHF with bare
density_fit() (default cc-pVDZ-JKFIT), conv_tol 1e-9, all electrons.  fcdmft's
RPA reuses mf.with_df, so both methods see the same three-index factors.  The
RHF energy is checked against the BUG-RPA fixture before any RPA work.

Correlation energy on the default Gauss-Legendre imaginary-frequency grid
(40 points), plus a 60-point run on the same MO integrals as a grid check.
"""
import argparse
import json
import resource
import socket
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--manifest", type=Path, required=True)
p.add_argument("--tag", required=True)
p.add_argument("--fixture-json", type=Path, required=True,
               help="fixture.json of the BUG-RPA run for the same cluster")
p.add_argument("--fcdmft-pin", required=True)
p.add_argument("--nw", type=int, nargs="+", default=[40, 60])
p.add_argument("--outcore", action="store_true",
               help="fcdmft outcore response (no nmo^2 Lpq) and on-disk DF tensor")
p.add_argument("--max-memory-mb", type=int, default=None)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()

from pyscf import gto, scf  # noqa: E402
from fcdmft.rpa.mol.rpa import RPA  # noqa: E402

row = [r for r in json.loads(a.manifest.read_text()) if r["system"] == a.tag]
assert len(row) == 1, a.tag
row = row[0]
fixture = json.loads(a.fixture_json.read_text())
assert fixture["tag"] == a.tag, (fixture["tag"], a.tag)

t0 = time.perf_counter()
mol = gto.M(atom=row["atom"], basis=row["basis"], verbose=0)
mf = scf.RHF(mol).density_fit()
if a.max_memory_mb:
    mf.max_memory = a.max_memory_mb
mf.conv_tol = 1e-9
mf.max_cycle = 200
mf.run()
t_hf = time.perf_counter() - t0
assert mf.converged, "RHF did not converge"
d_rhf = abs(mf.e_tot - fixture["rhf_energy_ha"])
naux = mf.with_df.get_naoaux()
assert naux == fixture["naux"], (naux, fixture["naux"])
if d_rhf > 1e-7:
    raise SystemExit(f"RHF mismatch with BUG-RPA fixture: {d_rhf:.3e} Ha")

rpa = RPA(mf)
rpa.verbose = 0
rpa.outcore = a.outcore
t0 = time.perf_counter()
rpa.initialize_df()
Lpq = None if a.outcore else rpa.ao2mo(mf.mo_coeff)
t_ao2mo = time.perf_counter() - t0
energies, walls = {}, {}
for nw in a.nw:
    t0 = time.perf_counter()
    rpa.kernel(Lpq=Lpq, nw=nw)
    e_corr = rpa.e_corr
    walls[nw] = time.perf_counter() - t0
    energies[nw] = float(e_corr)

record = {
    "tag": a.tag, "n_water": row["geometry_certificate"]["n_water"],
    "fcdmft_pin": a.fcdmft_pin, "grids_alg": rpa.grids_alg, "outcore": bool(a.outcore),
    "e_corr_by_nw": {str(k): v for k, v in energies.items()},
    "wall_rpa_by_nw_s": {str(k): v for k, v in walls.items()},
    "rhf_energy_ha": float(mf.e_tot), "rhf_minus_fixture_ha": float(mf.e_tot - fixture["rhf_energy_ha"]),
    "naux": int(naux), "nmo": int(mol.nao), "nocc": int(mol.nelectron // 2),
    "auxbasis": str(mf.with_df.auxbasis), "wall_hf_s": t_hf, "wall_ao2mo_s": t_ao2mo,
    "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / (2**30 if __import__("sys").platform == "darwin" else 2**20),
    "hostname": socket.gethostname(),
    "mpi4py": __import__("mpi4py").__file__,
}
a.output.write_text(json.dumps(record, indent=1))
print(json.dumps(record))
