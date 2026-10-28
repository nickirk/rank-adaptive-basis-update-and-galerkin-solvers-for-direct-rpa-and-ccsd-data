"""Task #169: canonical PySCF DF-CCSD reference for one Martinez water cluster.

argv: manifest tag out [basis_file.nw [frozen]]; default cc-pVDZ, all electrons.
"""
import json, resource, sys, time
from pathlib import Path
from pyscf import cc, gto, scf, lib
manifest, tag, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
row = [r for r in json.loads(manifest.read_text()) if r["system"] == tag][0]
basis = row["basis"]
if len(sys.argv) > 4:
    text = Path(sys.argv[4]).read_text()
    basis = {e: gto.basis.parse(text, e) for e in ("H", "O")}
frozen = int(sys.argv[5]) if len(sys.argv) > 5 else 0
mol = gto.M(atom=row["atom"], basis=basis, verbose=4, max_memory=50000)
t0 = time.perf_counter(); mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-10; mf.run(); t_hf = time.perf_counter() - t0
t0 = time.perf_counter(); mycc = cc.CCSD(mf, frozen=frozen); mycc.conv_tol = 1e-9; mycc.kernel()
rec = {"tag": tag, "basis": str(sys.argv[4]) if len(sys.argv) > 4 else basis, "frozen": frozen, "nmo": mol.nao, "naux": mf.with_df.get_naoaux(), "rhf_energy": mf.e_tot, "pyscf_class": type(mycc).__module__ + "." + type(mycc).__name__,
       "e_corr": float(mycc.e_corr), "converged": bool(mycc.converged), "wall_hf_s": t_hf,
       "wall_ccsd_s": time.perf_counter() - t0, "threads": lib.num_threads(),
       "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
out.write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))
