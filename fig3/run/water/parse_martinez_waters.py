"""Task #168 -- water clusters (H2O)_5..50 from the Hohenstein & Martinez SI.

Source: supplementary material of JCP 155, 184110 (2021), supplied by Ke as
notes/papers/rr-ccsd-184110-supp.pdf and converted with `pdftotext -layout`.
Each block is "<count>" / "(H2O)_n" / count atom lines; page footers
interleave.  Every block is checked: 3n atoms, n O, every O owns exactly two H
within 1.2 A, every H is owned once.  Output rows use the alkane manifest
format.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

text = Path(sys.argv[1]).read_text().splitlines()
out = Path(sys.argv[2])
atom_re = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
rows = []
i = 0
while i < len(text):
    m = re.match(r"^\s*\(H2O\)_(\d+)\s*$", text[i])
    if not m:
        i += 1
        continue
    n = int(m.group(1))
    count = int(text[i - 1].strip())
    atoms = []
    j = i + 1
    while len(atoms) < count:
        a = atom_re.match(text[j])
        if a:
            atoms.append((a.group(1), np.array([float(a.group(k)) for k in (2, 3, 4)])))
        elif re.match(r"^\s*\(|^\s*[A-Z]\.\s", text[j]):
            raise ValueError(f"(H2O)_{n}: next block reached after {len(atoms)} atoms")
        j += 1
    i = j
    o = np.array([x for s, x in atoms if s == "O"])
    h = np.array([x for s, x in atoms if s == "H"])
    assert count == 3 * n and len(o) == n and len(h) == 2 * n, (n, count, len(o), len(h))
    d = np.linalg.norm(o[:, None] - h[None], axis=2)
    owner = d.argmin(axis=0)
    assert np.all(np.bincount(owner, minlength=n) == 2), f"(H2O)_{n}: H ownership"
    oh = d[owner, np.arange(2 * n)]
    assert oh.max() < 1.2, f"(H2O)_{n}: O-H {oh.max()}"
    doo = np.linalg.norm(o[:, None] - o[None], axis=2)[np.triu_indices(n, 1)]
    centred = o - o.mean(axis=0)
    cert = {"n_water": n, "oh_min_angstrom": float(oh.min()), "oh_max_angstrom": float(oh.max()),
            "oo_min_angstrom": float(doo.min()),
            "radius_of_gyration_angstrom": float(np.sqrt((centred ** 2).sum(1).mean())),
            "source": "Hohenstein & Martinez, JCP 155, 184110 (2021), SI section A"}
    atom = "; ".join(f"{s} {x[0]:.8f} {x[1]:.8f} {x[2]:.8f}" for s, x in atoms)
    rows.append({"system": f"martinez_water_{n}", "atom": atom, "basis": "cc-pvdz",
                 "geometry_certificate": cert, "oxygens": o.tolist()})
    print(json.dumps(cert))
# Are the clusters nested (each a subset of the next)?
for small, big in zip(rows, rows[1:]):
    a, b = np.array(small["oxygens"]), np.array(big["oxygens"])
    shared = int((np.linalg.norm(a[:, None] - b[None], axis=2).min(axis=1) < 1e-3).sum())
    print(f"{small['system']} -> {big['system']}: {shared}/{len(a)} oxygens shared")
for r in rows:
    del r["oxygens"]
out.write_text(json.dumps(rows, indent=1))
