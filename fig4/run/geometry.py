"""(NxN) four-layer Cu(111) slab with one atop CO (1/N^2 ML), built from Ye's relaxed (2x2) atop cell.

Ye's 2x2 cell cannot be tiled to odd N, so every N uses the same construction: ideal fcc(111) lateral
registry per layer (taken from Ye's positions), Ye's mean layer heights, Ye's raised height for the Cu
under CO, Ye's C and O heights.  N=3 reproduces the 3x3 cell of the production runs byte for byte.

  python geometry.py N [data/atop_surf+mol]   ->  atopNxN_surf+mol.{xyz,alat} in the working directory
"""
import sys

import numpy as np


def read(stem):
    a = np.loadtxt(stem + ".alat")
    lines = open(stem + ".xyz").read().split("\n")
    n = int(lines[0])
    syms = [l.split()[0] for l in lines[2:2 + n]]
    xyz = np.array([[float(x) for x in l.split()[1:4]] for l in lines[2:2 + n]])
    return a, syms, xyz


def build(N, stem):
    a, syms, xyz = read(stem)
    a1, a2 = a[0] / 2, a[1] / 2                      # 1x1 primitive surface vectors
    M = np.linalg.inv(np.array([a1[:2], a2[:2]]).T)
    cu = [i for i, s in enumerate(syms) if s == "Cu"]
    order = np.argsort(xyz[cu, 2])
    layers = [sorted(order[k * 4:(k + 1) * 4]) for k in range(4)]
    co_cu = int(np.argmax(xyz[:, 2] * np.isin(np.arange(len(syms)), cu)))   # raised Cu under CO
    out = []
    for lay in layers:
        idx = [cu[i] for i in lay]
        off = (M @ xyz[idx[0], :2]) % 1.0            # registry of this layer in the 1x1 cell
        zm = float(np.mean([xyz[i, 2] for i in idx if i != co_cu]))
        first = len(out)
        out += [["Cu", *((off[0] + i) * a1 + (off[1] + j) * a2)[:2], zm] for i in range(N) for j in range(N)]
        if co_cu in idx:
            out[first][3] = xyz[co_cu, 2]
            top = out[first][1:3]
    out += [[s, *top, xyz[syms.index(s), 2]] for s in ("C", "O")]
    A = a.copy()
    A[0], A[1] = N * a1, N * a2
    return A, out


if __name__ == "__main__":
    N = int(sys.argv[1])
    A, atoms = build(N, sys.argv[2] if len(sys.argv) > 2 else "data/atop_surf+mol")
    np.savetxt(f"atop{N}x{N}_surf+mol.alat", A, fmt="%16.10f")
    with open(f"atop{N}x{N}_surf+mol.xyz", "w") as f:
        f.write(f"{len(atoms)}\n({N}x{N}) Cu(111) 4L + atop CO, built from Ye cu_4L_22 atop\n")
        for s, x, y, z in atoms:
            f.write(f"{s:3s} {x:16.10f} {y:16.10f} {z:16.10f}\n")
    print("natoms", len(atoms), "electrons q19", 4 * N * N * 19 + 10)
