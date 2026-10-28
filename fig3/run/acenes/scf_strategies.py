"""Which SCF strategy converges Li40? A 40-atom Li cluster is near-degenerate at
the Fermi level, which is exactly why the paper's drCCD struggles on it -- but an
unconverged reference would invalidate the branch test, so this has to be settled
before any RPA number is quoted.

Reports what actually converged rather than picking one and hoping.
"""
import sys, time
import numpy as np
from pyscf import gto, dft, scf

xyz = sys.argv[1] if len(sys.argv) > 1 else "geom/Li_clusters/40.xyz"
lines = open(xyz).read().splitlines()
body = "\n".join(lines[2:2 + int(lines[0].split()[0])])
mol = gto.M(atom=body, basis="cc-pvdz", verbose=0, max_memory=16000)

def report(tag, mf, t0):
    mo = np.asarray(mf.mo_energy)
    no = mol.nelectron // 2
    gap = mo[no] - mo[no - 1]
    print(f"  {tag:34s} converged={str(mf.converged):5s} E={mf.e_tot:16.9f} "
          f"gap={gap:9.6f} Ha  {time.time()-t0:6.1f}s", flush=True)
    return mf.converged

def base():
    return dft.RKS(mol, xc="pbe").density_fit(auxbasis="def2-universal-jkfit")

t0=time.time(); mf=base(); mf.max_cycle=100; mf.kernel(); report("plain DIIS", mf, t0)

t0=time.time(); mf=base(); mf.max_cycle=200; mf.level_shift=0.5; mf.damp=0.3
mf.kernel(); ok=report("level_shift=0.5 damp=0.3", mf, t0)
if ok:  # re-converge without the shift, seeded from that density
    t0=time.time(); dm=mf.make_rdm1(); mf2=base(); mf2.max_cycle=100
    mf2.kernel(dm); report("  -> reconverged unshifted", mf2, t0)

t0=time.time(); mf=base(); mf=scf.addons.smearing_(mf, sigma=0.01, method="fermi")
mf.max_cycle=200; mf.kernel(); ok=report("fermi smearing sigma=0.01", mf, t0)
if ok:
    t0=time.time(); dm=mf.make_rdm1(); mf2=base(); mf2.max_cycle=100
    mf2.kernel(dm); report("  -> reconverged, integer occ", mf2, t0)
