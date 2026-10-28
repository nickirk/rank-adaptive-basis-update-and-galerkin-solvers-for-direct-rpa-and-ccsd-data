"""BUG-dRPA on a large water cluster: DF-RHF cc-pVDZ (cc-pVDZ-JKFIT), all electrons,
tau = 1e-4, aug_k = 0.35, residual selection -- the settings of the (H2O)5-50 series.

  python bug_rpa_water.py water_100.xyz OUT.json [--resident] [--block-rows 8192] [--scratch DIR] [--chk F]

--scratch DIR (node-local disk): the SCF keeps its AO DF tensor in DIR/cderi.h5 (PySCF outcore
DF) and pytc's host buffers (B_ov, U and the other pair-height arrays) become disk-backed
memmaps in DIR (PYTC_HOST_SCRATCH), so host RAM no longer scales with nov*naux or nov*r.  A
DIR/cderi.h5 left by a finished SCF (marked by cderi.h5.done) is reused.  --chk PATH restarts the
SCF from PATH when it exists (the (H2O)100 SCF alone is ~5.5 h).  --save-inputs DIR stops after writing
the DF factors B and eia; --load-inputs DIR solves from them without an SCF (two jobs under a time limit).

Writes the receipt after the SCF and again after the solve.
"""
import argparse
import hashlib
import os
import resource
import json
import time
from pathlib import Path

import jax
import numpy as np
from pyscf import gto, lib, scf

from pytc.solver.bug_rpa import kernel, rpa_inputs


def main(xyz, out, host_backed=True, block_rows=8192, memfrac=0.4, scratch=None, chk=None,
         save_inputs=None, load_inputs=None, host_scratch=None):
    out = Path(out)
    lines = Path(xyz).read_text().splitlines()
    atom = "\n".join(lines[2:2 + int(lines[0])])
    receipt = {"geometry": str(xyz), "geometry_sha256": hashlib.sha256(Path(xyz).read_bytes()).hexdigest(),
               "basis": "cc-pvdz", "tau": 1e-4, "aug_k": 0.35, "aug_sel": "residual",
               "host_backed": host_backed, "block_rows": block_rows, "scratch": scratch,
               "device": str(jax.devices()[0]), "threads": lib.num_threads()}
    t0 = time.perf_counter()
    if load_inputs:                                      # solver-only job: B and eia from an earlier job
        if scratch or host_scratch:
            os.environ["PYTC_HOST_SCRATCH"] = host_scratch or scratch
        d = Path(load_inputs)
        receipt.update(json.loads((d / "inputs.json").read_text()), inputs_from=str(d))
        B = np.load(d / "B.npy", mmap_mode="r")
        eia = np.load(d / "eia.npy")
        return solve(receipt, out, B, eia, host_backed, block_rows)
    mol = gto.M(atom=atom, basis="cc-pvdz", verbose=4,
                max_memory=int(memfrac * float(lib.param.MAX_MEMORY)))
    mf = scf.RHF(mol).density_fit()
    if scratch:
        os.environ["PYTC_HOST_SCRATCH"] = host_scratch or scratch
        cderi = os.path.join(scratch, "cderi.h5")
        if os.path.exists(cderi) and os.path.exists(cderi + ".done"):
            mf.with_df._cderi = cderi                    # a previous run's AO DF tensor
        else:
            mf.with_df._cderi_to_save = cderi
    dm0 = None
    if chk:
        if os.path.exists(chk):
            dm0 = mf.from_chk(chk)                       # restart from a previous run's SCF
        mf.chkfile = chk
    mf.kernel(dm0)
    if scratch and not os.path.exists(os.path.join(scratch, "cderi.h5.done")):
        Path(scratch, "cderi.h5.done").write_text(str(mf.with_df.get_naoaux()))
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    nocc = mol.nelectron // 2
    receipt.update(n_water=mol.natm // 3, nao=mol.nao, nocc=nocc, nvir=mol.nao - nocc,
                   nov=nocc * (mol.nao - nocc), naux=mf.with_df.get_naoaux(),
                   auxbasis=str(mf.with_df.auxbasis), e_rhf=float(mf.e_tot),
                   wall_scf_s=time.perf_counter() - t0)
    out.write_text(json.dumps(receipt, indent=1))
    t1 = time.perf_counter()
    B, eia = rpa_inputs(mf)
    mf.with_df = None                      # drop the AO DF tensor before the solve
    receipt["wall_df_s"] = time.perf_counter() - t1
    if save_inputs:                        # DF-only job: persist B and eia for a solver-only job
        d = Path(save_inputs)
        d.mkdir(parents=True, exist_ok=True)
        Bs = np.lib.format.open_memmap(d / "B.npy", mode="w+", dtype=B.dtype, shape=B.shape)
        for i in range(0, B.shape[0], 65536):
            Bs[i:i + 65536] = B[i:i + 65536]
        Bs.flush()
        np.save(d / "eia.npy", np.asarray(eia))
        (d / "inputs.json").write_text(json.dumps({k: v for k, v in receipt.items() if not isinstance(v, list)}))
        out.write_text(json.dumps(dict(receipt, saved_inputs=str(d)), indent=1))
        return
    return solve(receipt, out, B, eia, host_backed, block_rows)


def solve(receipt, out, B, eia, host_backed, block_rows):
    t2 = time.perf_counter()
    res = kernel(B, eia, tau=1e-4, aug_k=0.35, aug_sel="residual",
                 host_backed=host_backed, block_rows=block_rows)
    receipt.update(bug_e_corr=res.energy, rank=int(res.S.size), iterations=res.iterations,
                   converged=res.converged, stop_reason=res.stop_reason,
                   wall_solver_s=time.perf_counter() - t2, rank_hist=res.rank_hist,
                   e_hist=res.e_hist, aug_rank_hist=res.diagnostics["aug_rank_hist"],
                   iter_times_s=res.diagnostics["iter_times"],
                   device_peak_bytes=res.diagnostics["device_peak_bytes"],
                   max_abs_s=float(np.abs(res.S).max()),
                   peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    out.write_text(json.dumps(receipt, indent=1))
    print(json.dumps({k: v for k, v in receipt.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xyz")
    p.add_argument("out")
    p.add_argument("--resident", action="store_true")
    p.add_argument("--block-rows", type=int, default=8192)
    p.add_argument("--memfrac", type=float, default=0.4)
    p.add_argument("--scratch", help="node-local directory for outcore DF and disk-backed buffers")
    p.add_argument("--chk", help="SCF checkpoint: restart from it if present, write it otherwise")
    p.add_argument("--save-inputs", help="write B.npy / eia.npy / inputs.json here and stop (DF-only job)")
    p.add_argument("--load-inputs", help="skip the SCF: solve from a --save-inputs directory")
    p.add_argument("--host-scratch", help="directory for pytc's disk-backed host buffers (default: --scratch)")
    a = p.parse_args()
    main(a.xyz, a.out, not a.resident, a.block_rows, a.memfrac, a.scratch, a.chk, a.save_inputs, a.load_inputs,
         a.host_scratch)
