"""Task #181: canonical PySCF DF-CCSD reference for one Martinez water cluster, with pytblis einsum.

argv: manifest tag out basis_file.nw frozen max_memory_mb.  Same setup as
water-tzvp-series/scripts/pyscf_ccsd_ref.py (conv_tol 1e-9) plus tblis_patch (PYSCF_TBLIS=1).
"""
import json, resource, sys, time
from pathlib import Path
import tblis_patch  # noqa: F401
from pyscf import cc, gto, scf, lib
from pyscf.lib import numpy_helper
manifest, tag, out, bfile, frozen, maxmem = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
row = [r for r in json.loads(manifest.read_text()) if r["system"] == tag][0]
text = Path(bfile).read_text()
basis = {e: gto.basis.parse(text, e) for e in ("H", "O")}
mol = gto.M(atom=row["atom"], basis=basis, verbose=4, max_memory=maxmem)
t0 = time.perf_counter(); mf = scf.RHF(mol).density_fit(); mf.conv_tol = 1e-10; mf.run(); t_hf = time.perf_counter() - t0
rec = {"tag": tag, "basis": bfile, "frozen": frozen, "nmo": mol.nao, "naux": mf.with_df.get_naoaux(),
       "rhf_energy": mf.e_tot, "max_memory_mb": maxmem, "tblis": bool(numpy_helper.FOUND_TBLIS),
       "threads": lib.num_threads(), "wall_hf_s": t_hf}
out.write_text(json.dumps(rec, indent=1))
t0 = time.perf_counter(); mycc = cc.CCSD(mf, frozen=frozen); mycc.conv_tol = 1e-9; mycc.kernel()
rec.update(pyscf_class=type(mycc).__module__ + "." + type(mycc).__name__, e_corr=float(mycc.e_corr),
           converged=bool(mycc.converged), wall_ccsd_s=time.perf_counter() - t0,
           peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
out.write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))
