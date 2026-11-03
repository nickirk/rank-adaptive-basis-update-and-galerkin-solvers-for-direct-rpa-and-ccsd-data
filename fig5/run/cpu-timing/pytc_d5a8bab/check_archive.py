"""Check the archived BUG-CCSD solver (pytc d5a8bab) on water / 6-31G.

Runs the archived solver twice in fresh processes, once on its NumPy/BLAS CPU
path (PYTC_BUG_HOST_BLAS=1, the path timed for Fig. 5(b)) and once on its JAX
path (=0), at a tight truncation, and compares both with PySCF DF-RCCSD:

    python check_archive.py

Needs PySCF, JAX (CPU) and NumPy.  Exits non-zero if a check fails.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATOM = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"

RUN = """
import json, sys
sys.path.insert(0, sys.argv[1])
import pytc
assert pytc.__file__.startswith(sys.argv[1]), pytc.__file__
from pyscf import gto, scf
from pytc.solver.bug_ccsd import low_rank_ccsd
from pytc.solver.bug_helper import host_blas
mf = scf.RHF(gto.M(atom=sys.argv[2], basis="6-31g", verbose=0)).density_fit().run()
out = low_rank_ccsd(mf, tau=1e-8, maxiter=80, energy_plateau_tolerance=1e-11, quadratic_block=2)
print(json.dumps(dict(energy=out.energy, host_blas=bool(host_blas()), converged=bool(out.converged))))
"""


def archived(flag):
    env = dict(os.environ, PYTC_BUG_HOST_BLAS=flag, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")
    out = subprocess.run([sys.executable, "-c", RUN, str(HERE), ATOM], env=env,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    from pyscf import cc, gto, scf
    mf = scf.RHF(gto.M(atom=ATOM, basis="6-31g", verbose=0)).density_fit().run()
    ref = cc.CCSD(mf)
    ref.conv_tol = 1e-10
    ref.kernel()
    blas, jax_path = archived("1"), archived("0")
    print(f"PySCF DF-RCCSD      {ref.e_corr:.10f}")
    print(f"archived, BLAS path {blas['energy']:.10f}  (host_blas={blas['host_blas']})")
    print(f"archived, JAX path  {jax_path['energy']:.10f}  (host_blas={jax_path['host_blas']})")
    ok = (blas["host_blas"] and not jax_path["host_blas"]
          and abs(blas["energy"] - ref.e_corr) < 5e-8
          and abs(blas["energy"] - jax_path["energy"]) < 1e-10)
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
