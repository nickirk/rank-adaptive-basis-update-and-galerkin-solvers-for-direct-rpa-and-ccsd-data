"""Ball-and-stick side views of the S22 benzene dimers (PD #11, T-shaped #20) for Fig. 7.

``draw_dimer(ax, xyz_path, kind)`` draws one dimer into ``ax`` (equal aspect, axis off), in the style of
the CO/Cu cell of Fig. 5 (filled circles with an ink edge, drawn back to front).  View: the vertical is the
stacking direction (PD: normal of monomer A; T-shaped: centroid A -> centroid B); the horizontal is the
offset direction (PD) or lies in the plane of the upright ring (T-shaped), and the camera is tilted by
``tilt`` degrees so the rings read as ellipses.  Run as a script to write plots/benzene-geometry.{pdf,png}.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK = "#1a1a19"
C_FILL, H_FILL = "#3a3a37", "#f4f3ee"
RAD = {"C": 0.38, "H": 0.24}


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    el = [l.split()[0] for l in lines[2:2 + n]]
    X = np.array([l.split()[1:4] for l in lines[2:2 + n]], float)
    return np.array(el), X


def _normal(P):
    P = P - P.mean(0)
    return np.linalg.svd(P)[2][-1]


def frame(el, X, kind):
    A, B = X[:12], X[12:]
    cA, cB = A[el[:12] == "C"].mean(0), B[el[12:] == "C"].mean(0)
    if kind == "pd":
        up = _normal(A[el[:12] == "C"])
        up = up if up @ (cB - cA) > 0 else -up
        d = (cB - cA) - ((cB - cA) @ up) * up
        right = d / np.linalg.norm(d)
    else:
        up = (cB - cA) / np.linalg.norm(cB - cA)
        nB, nA = _normal(B[el[12:] == "C"]), _normal(A[el[:12] == "C"])
        upright = A if abs(nA @ up) < abs(nB @ up) else B                  # the ring standing on the other
        n_up = _normal(upright[el[:12] == "C"] if upright is A else upright[el[12:] == "C"])
        right = np.cross(n_up, up); right /= np.linalg.norm(right)
    view = np.cross(right, up)
    return up, right, view, (cA + cB) / 2


def draw_dimer(ax, xyz_path, kind, tilt=22.0, origin=(0.0, 0.0)):
    el, X = read_xyz(xyz_path)
    up, right, view, c = frame(el, X, kind)
    t = np.radians(tilt)
    up2 = np.cos(t) * up + np.sin(t) * view
    depth = -np.sin(t) * up + np.cos(t) * view
    P = X - c
    xy = np.c_[P @ right, P @ up2] + np.asarray(origin)
    z = P @ depth
    # bonds (C-C < 1.6 A, C-H < 1.2 A), drawn under the atoms
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            r = np.linalg.norm(X[i] - X[j])
            if (el[i] == el[j] == "C" and r < 1.6) or ({el[i], el[j]} == {"C", "H"} and r < 1.2):
                ax.plot(*zip(xy[i], xy[j]), color=INK, lw=0.9, zorder=1 + 0.01 * (z[i] + z[j]))
    for k in np.argsort(z):
        ax.add_patch(plt.Circle(xy[k], RAD[el[k]], fc=C_FILL if el[k] == "C" else H_FILL, ec=INK, lw=0.5,
                                zorder=2 + 0.01 * z[k] + 10))
    ax.set_aspect("equal")
    ax.axis("off")
    return xy
