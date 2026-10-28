"""Build a BUG-RPA fixture from a Song/Gong/Ye geometry.

Paper: Song, Gong & Ye, "Unphysical Solutions in Coupled-Cluster-Based RPA and
How to Avoid Them", arXiv:2508.11051 / J. Chem. Phys. 163, 161103 (2025).
Stated protocol: cc-pVDZ orbital basis, cc-pVDZ-JKFIT auxiliary, frozen core,
PBE reference for the acenes and Li clusters (HF only for H2).

Auxiliary-basis caveat, established against Basis Set Exchange (see README):
cc-pVDZ-JKFIT does not exist for Li -- BSE carries no cc-pVDZ-JKFIT at all, and
Weigend's JKFIT series starts at cc-pVTZ-JKFIT, which itself omits Li. So the
Li runs cannot use the stated auxiliary; they use def2-universal-JKFIT, which is
built for exactly this role and covers Li. The acenes ARE exact.
"""
import argparse, json, os, sys
import numpy as np
from pyscf import gto, scf, dft, lib
from pyscf.data.elements import chemcore

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../projects/pytc-ccsd-audit"))
from pytc.solver.low_scaling_ccsd import extract_df_factors

AUX_EXACT = "cc-pvdz-jkfit"          # what the paper states
AUX_LI = "def2-universal-jkfit"      # documented substitute; no cc-pVDZ-JKFIT for Li exists


def build(xyz, ref, out, max_memory=None, ncore_mode="chem"):
    atoms = open(xyz).read().splitlines()
    body = "\n".join(atoms[2:2 + int(atoms[0].split()[0])])
    els = {ln.split()[0] for ln in body.splitlines() if ln.strip()}
    aux = AUX_LI if "Li" in els else AUX_EXACT
    exact_aux = aux == AUX_EXACT

    mol = gto.M(atom=body, basis="cc-pvdz", verbose=4, max_memory=max_memory or 64000)
    mf = (dft.RKS(mol, xc="pbe") if ref == "pbe" else scf.RHF(mol)).density_fit(auxbasis=aux)
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        # Metallic clusters (Li30 gap = 0.0064 Ha) stall on the first-order DIIS
        # solve: the energy is already right to ~1e-10 but the final extra-cycle
        # gradient test fails. Fall back to a second-order (Newton) solve seeded
        # from that density rather than accepting an unconverged reference --
        # an unconverged SCF would silently contaminate every downstream branch
        # claim, and the whole point of these systems is the small gap.
        print(f"WARNING: first-order SCF stalled for {xyz}; retrying with newton()")
        mf = mf.newton()
        mf.max_cycle = 100
        mf.kernel(mf.make_rdm1())
    if not mf.converged:
        raise SystemExit(f"SCF did not converge for {xyz} ({ref}) even with newton()")

    nocc_all = mol.nelectron // 2
    # Frozen core needs saying out loud for Li: PySCF's chemcore() returns 0 for
    # lithium (it treats the 1s as valence), but "frozen core" in the paper's
    # sense freezes the 1s of every heavy atom, Li included. The two differ by 3x
    # in nov for Li30, so the choice is recorded per fixture rather than inherited.
    if ncore_mode == "chem":
        ncore = chemcore(mol)
    elif ncore_mode == "1s":
        ncore = sum(1 for z in mol.atom_charges() if z > 2)
    else:
        ncore = int(ncore_mode)
    mo_e = np.asarray(mf.mo_energy)
    # freeze core by slicing the occupied block; virtuals are untouched
    eia = (mo_e[ncore:nocc_all, None] - mo_e[None, nocc_all:])
    _, B_ov, _ = extract_df_factors(mf, nocc_all, blocks=("ov",))
    B_ov = np.ascontiguousarray(B_ov[ncore:])  # (o_act, v, naux)

    o, v, naux = B_ov.shape
    meta = dict(system=os.path.basename(xyz).rsplit(".", 1)[0], ref=ref,
                basis="cc-pvdz", auxbasis=aux, exact_auxbasis=exact_aux,
                natm=mol.natm, nao=mol.nao_nr(), naux=naux, ncore=ncore,
                nocc_all=nocc_all, nocc_act=o, nvir=v, nov=o * v,
                ncore_mode=ncore_mode,
                e_scf=float(mf.e_tot),
                gap=float(mo_e[nocc_all] - mo_e[nocc_all - 1]))
    np.savez(out, B_ov=B_ov, eia=eia, meta=json.dumps(meta))
    print("FIXTURE " + json.dumps(meta))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("xyz"); p.add_argument("--ref", default="pbe", choices=("pbe", "hf"))
    p.add_argument("--out", required=True); p.add_argument("--max-memory", type=int)
    p.add_argument("--ncore-mode", default="chem",
                   help="chem = PySCF chemcore(); 1s = freeze 1s of every Z>2 atom; or an integer")
    a = p.parse_args()
    build(a.xyz, a.ref, a.out, a.max_memory, a.ncore_mode)
