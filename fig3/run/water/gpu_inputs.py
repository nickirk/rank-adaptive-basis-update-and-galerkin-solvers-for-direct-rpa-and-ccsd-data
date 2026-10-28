"""dRPA solver inputs on the GPU (task #190): gpu4pyscf DF-RHF, then B_ov = (ia|P) from the GPU DF
tensor, streamed by auxiliary blocks, and the gaps eia = e_i - e_a; written in the format of
bug_rpa_water.py --save-inputs (B.npy (o, v, naux), eia.npy, inputs.json) for --load-inputs.
Same molecule, basis (cc-pVDZ) and default JKFIT auxiliary basis as bug_rpa_water.py; all electrons.
  python gpu_inputs.py water_N.xyz OUTDIR"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from pyscf import gto
from gpu4pyscf import scf as gscf
import gpu4pyscf.df.df as gdf
from gpu4pyscf.lib.cupy_helper import contract

xyz, outdir = sys.argv[1], Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
lines = Path(xyz).read_text().splitlines()
atom = "\n".join(lines[2:2 + int(lines[0])])
mol = gto.M(atom=atom, basis="cc-pvdz", verbose=4)
mf = gscf.RHF(mol).density_fit()
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-6                                       # default sqrt(conv_tol) leaves ~1e-5 orbital noise
t0 = time.perf_counter()
# gpu4pyscf 1.8.1 _cholesky_eri sizes its 3c2e pair batch as 0.2 * free HBM / naux and asserts that every
# (l_i, l_j) group of the decontracted cc-pVDZ fits in one batch; at (H2O)130 the largest group does not.
# Enlarge only that batch during the DF build (cderi kept on host), stepping up until the group fits.
mf.with_df.use_gpu_memory = False
_avail = gdf.get_avail_mem
for scale in (1.0, 1.5, 2.0, 2.5):
    gdf.get_avail_mem = lambda exclude_memory_pool=False, _s=scale: int(
        _avail(exclude_memory_pool) * (_s if exclude_memory_pool else 1.0))
    try:
        mf.with_df.build()
        print(f"DF built with pair-batch scale {scale}", flush=True)
        break
    except AssertionError:
        print(f"DF pair batch too small at scale {scale}", flush=True)
        mf.with_df.reset()
built = mf.with_df._cderi is not None
gdf.get_avail_mem = _avail
if not built:
    raise RuntimeError("DF build failed at every pair-batch scale")
chk = outdir / "scf_mo.npz"                                   # rerun after a failed B pass skips the SCF
if chk.exists():
    z = np.load(chk)
    mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.e_tot = z["mo_coeff"], z["mo_energy"], z["mo_occ"], float(z["e_tot"])
    t_scf = float(z["wall_scf_s"])
else:
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    t_scf = time.perf_counter() - t0
    np.savez(chk, mo_coeff=cp.asnumpy(mf.mo_coeff), mo_energy=cp.asnumpy(mf.mo_energy),
             mo_occ=cp.asnumpy(mf.mo_occ), e_tot=float(mf.e_tot), wall_scf_s=t_scf)
print(f"SCF {t_scf:.0f} s", flush=True)
nocc = mol.nelectron // 2
nao = mol.nao
C = cp.asarray(mf.mo_coeff)
Co, Cv = C[:, :nocc], C[:, nocc:]
nvir = nao - nocc
df = mf.with_df
naux = int(sum(c.shape[0] for c in df._cderi.values())) if isinstance(df._cderi, dict) else int(df._cderi[0].shape[0])
t1 = time.perf_counter()
B = np.lib.format.open_memmap(outdir / "B.npy", mode="w+", dtype=np.float64, shape=(nocc, nvir, naux))
# Occupied blocks: each block is built on the GPU over all aux batches and written as one contiguous slab.
# (Writing aux slices B[:, :, p0:p1] touches every page of a ~194 GB memmap on NFS per batch: 1 MB/s.)
nb = int(os.environ.get("GPU_INPUTS_NB", 64))                 # 8 in the (H2O)5 check: several blocks
for i0 in range(0, nocc, nb):
    i1 = min(i0 + nb, nocc)
    buf = cp.empty((i1 - i0, nvir, naux))
    p0 = 0
    for cderi, _ in df.loop(blksize=df.get_blksize(extra=nao * (i1 - i0) + (i1 - i0) * nvir)):
        nL = cderi.shape[0]
        Lpi = contract("Lpq,qi->Lpi", cderi, Co[:, i0:i1])      # (L, nao, nb)
        buf[:, :, p0:p0 + nL] = contract("Lpi,pa->Lia", Lpi, Cv).transpose(1, 2, 0)
        p0 += nL
        del Lpi
    assert p0 == naux, (p0, naux)
    B[i0:i1] = buf.get()
    del buf
    print(f"B rows {i1}/{nocc} {time.perf_counter() - t1:.0f} s", flush=True)
B.flush()
e = cp.asnumpy(mf.mo_energy)
eia = e[:nocc, None] - e[None, nocc:]
np.save(outdir / "eia.npy", eia)
rec = {"geometry": str(xyz), "geometry_sha256": hashlib.sha256(Path(xyz).read_bytes()).hexdigest(),
       "basis": "cc-pvdz", "n_water": mol.natm // 3, "nao": nao, "nocc": nocc, "nvir": nvir,
       "nov": nocc * nvir, "naux": naux, "auxbasis": str(df.auxbasis), "e_rhf": float(mf.e_tot),
       "wall_scf_s": t_scf, "wall_df_s": time.perf_counter() - t1, "scf_code": "gpu4pyscf 1.8.1"}
(outdir / "inputs.json").write_text(json.dumps(rec))
print(json.dumps(rec))
