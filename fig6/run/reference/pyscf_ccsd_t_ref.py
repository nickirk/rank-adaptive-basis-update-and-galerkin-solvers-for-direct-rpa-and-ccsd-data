"""Canonical PySCF DF-MP2 / DF-CCSD / (T) reference for one system (task #184).

  python pyscf_ccsd_t_ref.py SYSTEM OUT.json [--max-memory MB] [--stage all|ccsd|t --amps AMPS.npz]

Same molecule, frozen core and DF tensor as bug_ccsd_t.py.  The receipt is written after
CCSD and again after (T).  --stage ccsd saves t1, t2 and the orbitals to AMPS.npz; --stage t
rebuilds the DF integrals in those orbitals and times ao2mo + ccsd_t exactly as stage "all" does.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from pyscf import cc, lib, mp, scf

from systems import df_rhf, molecule


def t_only(system, out, max_memory, amps):
    """(T) in a separate job from saved canonical CCSD amplitudes (no SCF iterations)."""
    out = Path(out)
    mol, frozen, rec = molecule(system, max_memory=max_memory)
    z = np.load(amps)
    mf = df_rhf(mol, system)
    mf.mo_coeff, mf.mo_energy, mf.mo_occ = z["mo_coeff"], z["mo_energy"], z["mo_occ"]
    mf.e_tot, mf.converged = float(z["e_rhf"]), True
    mycc = cc.CCSD(mf, frozen=frozen)
    mycc.t1, mycc.t2, mycc.e_corr = z["t1"], z["t2"], float(z["e_ccsd"])
    rec.update(nao=mol.nao, auxbasis=str(mf.with_df.auxbasis), e_rhf=mf.e_tot, e_ccsd=mycc.e_corr,
               pyscf_class=type(mycc).__module__ + "." + type(mycc).__name__, amps=str(amps),
               threads=lib.num_threads(), stage="t")
    t0 = time.perf_counter()
    rec["e_t"] = float(mycc.ccsd_t())                         # ao2mo + (T), as in stage "all"
    rec["wall_t_s"] = time.perf_counter() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


def main(system, out, max_memory, mp2_only=False, stage="all", amps=None):
    out = Path(out)
    mol, frozen, rec = molecule(system, max_memory=max_memory)
    t0 = time.perf_counter()
    mf = df_rhf(mol, system)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    rec.update(nao=mol.nao, naux=mf.with_df.get_naoaux(), auxbasis=str(mf.with_df.auxbasis),
               e_rhf=float(mf.e_tot), wall_scf_s=time.perf_counter() - t0, threads=lib.num_threads())
    t0 = time.perf_counter()
    rec["e_mp2"] = float(mp.MP2(mf, frozen=frozen).run().e_corr)
    rec["wall_mp2_s"] = time.perf_counter() - t0
    if mp2_only:
        out.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec))
        return
    t0 = time.perf_counter()
    mycc = cc.CCSD(mf, frozen=frozen)
    mycc.conv_tol = 1e-9
    mycc.kernel()
    rec.update(pyscf_class=type(mycc).__module__ + "." + type(mycc).__name__, e_ccsd=float(mycc.e_corr),
               converged=bool(mycc.converged), wall_ccsd_s=time.perf_counter() - t0)
    out.write_text(json.dumps(rec, indent=1))
    if stage == "ccsd":
        if not mycc.converged:
            raise RuntimeError("CCSD did not converge")
        np.savez(amps, t1=mycc.t1, t2=mycc.t2, mo_coeff=mf.mo_coeff, mo_energy=mf.mo_energy,
                 mo_occ=mf.mo_occ, e_rhf=mf.e_tot, e_ccsd=mycc.e_corr)
        rec["amps"] = str(amps)
        out.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec))
        return
    t0 = time.perf_counter()
    rec["e_t"] = float(mycc.ccsd_t())
    rec["wall_t_s"] = time.perf_counter() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("system")
    p.add_argument("out")
    p.add_argument("--max-memory", type=int, default=None)
    p.add_argument("--mp2-only", action="store_true")
    p.add_argument("--stage", choices=["all", "ccsd", "t"], default="all")
    p.add_argument("--amps", default=None)
    a = p.parse_args()
    if a.stage != "all" and not a.amps:
        p.error("--stage ccsd/t needs --amps")
    if a.stage == "t":
        t_only(a.system, a.out, a.max_memory, a.amps)
    else:
        main(a.system, a.out, a.max_memory, a.mp2_only, a.stage, a.amps)
