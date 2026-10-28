"""All-trans n-alkane geometries, built from local tetrahedral frames.

Replaces the banked manifests, whose zig-zag had the advance and alternation
TRANSPOSED (advance 0.5133 / alternation 1.4519 instead of 1.2684 / 0.8556).
That gave a correct 1.54 A bonded C-C -- which is why it passed inspection --
but a 38.9 deg backbone angle, 1,3 carbons at 1.027 A, and atoms 0.77 A apart.

Internal CH2: the two H lie in the plane bisecting C-C-C, perpendicular to it.
Terminal CH3: three H at 109.47 deg to the C-C axis, 120 deg apart about it.
"""
import json
import numpy as np

CC, CH = 1.53, 1.09
ANG_CCC = np.deg2rad(112.0)     # backbone
ANG_HCH = np.deg2rad(107.0)     # methylene
ANG_HCC = np.deg2rad(109.47)    # methyl, to the C-C axis


def _unit(v):
    return v / np.linalg.norm(v)


def carbons(nc):
    dx, dz = CC * np.sin(ANG_CCC / 2), CC * np.cos(ANG_CCC / 2)
    return np.array([[i * dx, 0.0, (i % 2) * dz] for i in range(nc)])


def alkane(nc):
    C = carbons(nc)
    atoms = [f"C {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" for c in C]
    for i in range(nc):
        nbr = [j for j in (i - 1, i + 1) if 0 <= j < nc]
        if len(nbr) == 2:                                  # internal CH2
            b1, b2 = _unit(C[nbr[0]] - C[i]), _unit(C[nbr[1]] - C[i])
            u, n = _unit(-(b1 + b2)), _unit(np.cross(b1, b2))
            for s in (+1, -1):
                h = C[i] + CH * (np.cos(ANG_HCH / 2) * u + s * np.sin(ANG_HCH / 2) * n)
                atoms.append(f"H {h[0]:.6f} {h[1]:.6f} {h[2]:.6f}")
        else:                                              # terminal CH3
            a = _unit(C[nbr[0]] - C[i])
            p = _unit(np.cross(a, [0.0, 1.0, 0.0]))
            q = np.cross(a, p)
            for k in range(3):
                phi = 2 * np.pi * k / 3
                d = np.cos(ANG_HCC) * a + np.sin(ANG_HCC) * (np.cos(phi) * p + np.sin(phi) * q)
                h = C[i] + CH * _unit(d)
                atoms.append(f"H {h[0]:.6f} {h[1]:.6f} {h[2]:.6f}")
    return "; ".join(atoms)


if __name__ == "__main__":
    import sys
    ns = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1
                           else "5,10,15,20,25,30,35,40,50,60,70".split(","))]
    out = [{"system": f"alkane_C{n}H{2*n+2}", "atom": alkane(n), "basis": "cc-pvdz"} for n in ns]
    json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "/dev/stdout", "w"), indent=1)
