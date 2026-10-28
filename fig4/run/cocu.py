"""CO/Cu(111) at Gamma: Fermi-smeared PBE with GDF, saved for BUG-RPA and reference RPA.

Ye's MCAO-cc-pVDZ basis and fitted aux for GTH-PBE-q19 Cu (arXiv:2607.11711), gth-pbe C/O.
Counterpoise in one cell: ``cu`` ghosts CO, ``co`` ghosts Cu, ``co_cu`` is all real.  Ghosts keep every
basis and aux function, so the three systems share one set of 3-index integrals (built by the first
system, reused by the others) and their densities live in the same AO basis.

  python cocu.py scf SYSTEM GEOM_STEM [--fragments] [--diis-damp 0.7] [--diis-space 6] [--max-cycle 200]

writes SYSTEM_smeared.npz (B = (p q|P) for f_p > 1e-8, f_q < 2 - 1e-8; mo_energy, mo_occ, O, V, receipt)
and SYSTEM_smeared_dm.npy.  ``--fragments`` starts co_cu from cu_smeared_dm + co_smeared_dm.
"""
import argparse
import json
import os
import time

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BASIS = os.path.join(DATA, "gth-q19_cc-pvdz.dat")
AUX = os.path.join(DATA, "gth-q19_cc-pvdz-fit.dat")
PSEUDO = {"Cu": "gth-pbe-q19", "C": "gth-pbe", "O": "gth-pbe"}
GHOST = {"co_cu": set(), "cu": {"C", "O"}, "co": {"Cu"}}
SIGMA = 0.005


def read_geometry(stem):
    a = np.loadtxt(stem + ".alat")
    lines = open(stem + ".xyz").read().split("\n")
    n = int(lines[0])
    syms = [l.split()[0] for l in lines[2:2 + n]]
    xyz = np.array([[float(x) for x in l.split()[1:4]] for l in lines[2:2 + n]])
    return a, syms, xyz


def _parse(path, symb):
    from pyscf import gto
    return gto.basis.parse(open(path).read(), symb=symb)


def build_cell(system, stem):
    from pyscf.pbc import gto
    a, syms, xyz = read_geometry(stem)
    labels = [("X-" + s if s in GHOST[system] else s) for s in syms]
    cell = gto.Cell(atom=[(l, tuple(r)) for l, r in zip(labels, xyz)], a=a, unit="Angstrom",
                    basis={l: _parse(BASIS, l.replace("X-", "")) for l in set(labels)},
                    pseudo={s: PSEUDO[s] for s in set(syms) - GHOST[system]}, verbose=4)
    return cell.build()


def shared_auxbasis():
    aux = {s: _parse(AUX, s) for s in ("Cu", "C", "O")}
    return {**aux, **{"X-" + k: v for k, v in aux.items()}}


def gamma_B(with_df, Co, Cv):
    """Real Gamma-point DF factors (i a | P) for orbital blocks Co, Cv."""
    nao = Co.shape[0]
    blocks = []
    for LpqR, LpqI, sign in with_df.sr_loop(np.zeros((2, 3)), compact=False):
        assert sign == 1 and np.abs(LpqI).max() < 1e-10
        blocks.append(np.einsum("Lpq,pi,qa->iaL", LpqR.reshape(-1, nao, nao), Co, Cv, optimize=True))
    return np.concatenate(blocks, axis=2)


def run_scf(system, stem, fragments=False, diis_damp=0.7, diis_space=6, max_cycle=200):
    """Smeared PBE.  The four-layer q19 slab sloshes from minao under plain DIIS (|g| ~ 1e2 for the
    first ~10 cycles, then diverges); damping the extrapolated Fock (0.7, 6 vectors) converges it at
    2x2, 3x3 and 4x4.  Converged smeared states only: an integer-occupation Gamma state is ill-posed."""
    from pyscf.pbc import df, dft
    from pyscf.pbc.scf.addons import smearing_
    t0 = time.time()
    cell = build_cell(system, stem)
    cderi = f"cderi_{os.path.basename(stem)}.h5"
    gdf = df.GDF(cell)
    gdf.auxbasis = shared_auxbasis()
    rec = {"system": system, "geometry": stem, "nao": cell.nao, "nelectron": cell.nelectron,
           "cderi_reused": os.path.exists(cderi), "diis_damp": diis_damp, "diis_space": diis_space}
    if rec["cderi_reused"]:
        gdf._cderi = cderi
    else:
        gdf._cderi_to_save = cderi
    mf = dft.RKS(cell, xc="pbe").density_fit()
    mf.with_df = gdf
    mf = smearing_(mf, sigma=SIGMA, method="fermi")
    mf.diis_damp, mf.diis_space, mf.conv_tol, mf.max_cycle = diis_damp, diis_space, 1e-8, max_cycle
    if fragments:
        assert system == "co_cu"
        dm0 = np.load("cu_smeared_dm.npy") + np.load("co_smeared_dm.npy")
    else:
        # PySCF's minao guess tags the occupied orbitals only (nao x nocc), which the PBC get_jk then
        # reshapes to (nao, nao) and crashes: pass the bare density.
        dm0 = np.asarray(mf.get_init_guess(key="minao"))
    rec["dm0"] = "cu_smeared_dm + co_smeared_dm" if fragments else "minao"
    mf.kernel(dm0=dm0)
    occ = np.asarray(mf.mo_occ)
    rec["smeared"] = {"converged": bool(mf.converged), "e_tot": float(mf.e_tot),
                      "n_fractional": int(np.sum((occ > 1e-3) & (occ < 2 - 1e-3))),
                      "sigma": SIGMA, "method": "fermi"}
    O, V = np.where(occ > 1e-8)[0], np.where(occ < 2 - 1e-8)[0]
    C = np.asarray(mf.mo_coeff)
    np.savez(f"{system}_smeared.npz", B=gamma_B(gdf, C[:, O], C[:, V]), mo_energy=np.asarray(mf.mo_energy),
             mo_occ=occ, O=O, V=V, receipt=json.dumps(rec["smeared"]))
    np.save(f"{system}_smeared_dm.npy", mf.make_rdm1())
    rec["seconds"] = time.time() - t0
    print(json.dumps(rec, indent=1))


def load_pairs(npz):
    """(B_ov, eia, window, receipt) of a saved smeared state, cut to pytc's (and fcdmft's) 1e-6 window."""
    from pytc.solver.low_scaling_rpa import pair_window, weighted_pairs
    data = np.load(npz)
    f, e = data["mo_occ"], data["mo_energy"]
    O, V = pair_window(f)
    B = data["B"][np.isin(data["O"], O)][:, np.isin(data["V"], V)]
    B_ov, eia = weighted_pairs(B, e, f)
    window = {"n_O": len(O), "n_V": len(V), "n_frac": int(len(set(O) & set(V))),
              "n_pair": int(eia.size), "n_live": int(np.count_nonzero(B_ov.any(axis=2)))}
    return B_ov, eia, window, json.loads(str(data["receipt"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["scf"])
    p.add_argument("system", choices=sorted(GHOST))
    p.add_argument("geometry", help="stem of GEOM.xyz / GEOM.alat")
    p.add_argument("--fragments", action="store_true")
    p.add_argument("--diis-damp", type=float, default=0.7)
    p.add_argument("--diis-space", type=int, default=6)
    p.add_argument("--max-cycle", type=int, default=200)
    a = p.parse_args()
    run_scf(a.system, a.geometry, a.fragments, a.diis_damp, a.diis_space, a.max_cycle)
