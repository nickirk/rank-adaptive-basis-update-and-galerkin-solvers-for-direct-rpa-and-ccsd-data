"""(H2O)n clusters cut from the GROMACS spc216 box (216 SPC waters, 300 K, Berendsen et al.).

Molecules are made whole with the minimum image, the box is replicated 3x3x3, and the n
waters whose O atoms are nearest the centre of the middle replica are kept.  Coordinates in
Angstrom.  Usage: python make_water_clusters.py 75 100 150
"""
import sys
import numpy as np

lines = open("spc216.gro").read().splitlines()
nat = int(lines[1])
xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + nat]]) * 10.0
L = float(lines[2 + nat].split()[0]) * 10.0
mol = xyz.reshape(-1, 3, 3)                              # (216, O/H/H, xyz)
mol[:, 1:] -= L * np.round((mol[:, 1:] - mol[:, :1]) / L)  # whole molecules
shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) * L
allmol = (mol[None] + shifts[:, None, None, :]).reshape(-1, 3, 3)
centre = np.full(3, L / 2)
order = np.argsort(np.linalg.norm(allmol[:, 0] - centre, axis=1))
for n in map(int, sys.argv[1:]):
    sel = allmol[order[:n]]
    O = sel[:, 0]
    d = np.linalg.norm(O[:, None] - O[None], axis=-1) + np.eye(n) * 1e9
    with open(f"water_{n}.xyz", "w") as f:
        f.write(f"{3 * n}\n(H2O){n} cut from GROMACS spc216.gro (SPC, 300 K); min O-O {d.min():.3f} A\n")
        for m in sel:
            for s, r in zip("OHH", m):
                f.write(f"{s} {r[0]:12.6f} {r[1]:12.6f} {r[2]:12.6f}\n")
    rOH = np.linalg.norm(sel[:, 1:] - sel[:, :1], axis=-1)
    print(n, "radius %.2f A" % np.linalg.norm(O - centre, axis=1).max(), "min O-O %.3f" % d.min(),
          "O-H %.3f-%.3f" % (rOH.min(), rOH.max()))
