"""Molecules for task #184 (BUG-CCSD(T) in the manuscript).

  water_N             Hohenstein-Martinez cluster, TZVP (jgauss-tzp1, spherical), O 1s frozen;
                      N not in that set (75, 100, 150): SPC water cut from spc216
                      (../water_large/water_N.xyz), same basis
  s22_11_{dimer,A,B}  S22 benzene dimer, parallel displaced; aug-cc-pVDZ, C 1s frozen;
  s22_20_{dimer,A,B}  S22 benzene dimer, T-shaped.  A and B carry the partner as ghost
                      atoms (counterpoise).
  NAME@BASIS          the S22 systems in another basis, e.g. s22_11_dimer@aug-cc-pvtz,
                      C 1s frozen, with BASIS-jkfit on real AND ghost atoms (strict counterpoise
                      in the fitting basis too; the aug-cc-pVDZ runs used PySCF's default, which
                      puts a smaller even-tempered set on ghost atoms).

Every molecule is density fitted through df_rhf(), so the canonical reference and BUG share
one DF tensor.
"""
import json
from pathlib import Path

from pyscf import gto, scf

HERE = Path(__file__).resolve().parent


def molecule(name, verbose=4, max_memory=None):
    """(mol, frozen, record) for a system name."""
    kw = {"verbose": verbose}
    if max_memory:
        kw["max_memory"] = max_memory
    if name.startswith("water_"):
        n = int(name.split("_")[1])
        rows = json.loads((HERE / "manifest_water_martinez.json").read_text())
        row = [r for r in rows if r["system"] == f"martinez_water_{n}"]
        text = (HERE / "jgauss-tzp1.nw").read_text()
        basis = {e: gto.basis.parse(text, e) for e in ("H", "O")}
        if row:
            atom, source = row[0]["atom"], row[0]["geometry_certificate"]["source"]
        else:
            xyz = HERE.parent / "water_large" / f"water_{n}.xyz"
            atom, source = "\n".join(xyz.read_text().splitlines()[2:]), xyz.read_text().splitlines()[1]
        mol = gto.M(atom=atom, basis=basis, **kw)
        return mol, n, {"system": name, "basis": "TZVP (jgauss-tzp1)", "frozen": n,
                        "geometry_source": source}
    name, _, bas = name.partition("@")
    bas = bas or "aug-cc-pvdz"
    tag, part = name.rsplit("_", 1)                    # s22_11, dimer|A|B
    geo = json.loads((HERE / "s22_benzene_dimers.json").read_text())["S22-" + tag.split("_")[1]]
    A, B = geo["monoA"], geo["monoB"]
    real, ghost = {"dimer": (A + B, []), "A": (A, B), "B": (B, A)}[part]
    atom = [(a[0], a[1:]) for a in real] + [("ghost-" + a[0], a[1:]) for a in ghost]
    basis = {e: bas for e in ("C", "H")}
    basis.update({"ghost-" + e: gto.basis.load(bas, e) for e in ("C", "H")})
    mol = gto.M(atom=atom, basis=basis, unit="Angstrom", **kw)
    frozen = sum(1 for a in real if a[0] == "C")
    return mol, frozen, {"system": name + ("" if bas == "aug-cc-pvdz" else "@" + bas),
                         "basis": f"{bas} (CP dimer basis)", "frozen": frozen,
                         "geometry_source": "S22 (psi4 databases/S22.py), Jurecka et al. PCCP 8, 1985 (2006)"}


def df_rhf(mol, name):
    """Density-fitted RHF for a system name (see module docstring for the auxiliary basis)."""
    mf = scf.RHF(mol).density_fit()
    if "@" in name:
        aux = name.partition("@")[2] + "-jkfit"
        mf.with_df.auxbasis = {e: gto.basis.load(aux, e.replace("ghost-", ""))
                               for e in ("C", "H", "ghost-C", "ghost-H")}
    return mf
