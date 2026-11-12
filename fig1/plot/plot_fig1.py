"""Fig. 1: one BUG iteration; the augment step shows the residual geometry. No data.

Run: python fig1/plot/plot_fig1.py  ->  fig1/fig1.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


OURS = "#2a78d6"     # pair basis U, retained modes
LIGHT = "#a9c9ef"    # discarded / enlarged-space content
NEW = "#1baf7a"      # new directions W
STD = "#eb6834"      # residual / target equation
INK = "#1a1a19"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 8.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.dpi": 200,
})


def box(ax, x, y, w, h, fc, ec=INK, lw=0.8, **kw):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, **kw))


def arrow(ax, p, q, rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, color=INK,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def panel_geom(ax, x0, y0, sc):
    """Augment step (Ke via Tianyu, 2026-11-12): the residual action R(T_2)U splits into a
    part inside span(U), absorbed by the core Y, and the part W outside it, which augments
    the basis. Drawn in place, scaled by sc with its origin at (x0, y0); no span(U') plane."""
    P = lambda v: np.array([x0 + sc * (v[0] + 0.55 * v[1]), y0 + sc * (0.38 * v[1] + v[2])])
    ex, ey, ez = np.eye(3)
    c = [P(a * ex + b * ey) for a, b in ((-1.25, -1.0), (1.25, -1.0), (1.25, 1.0), (-1.25, 1.0))]
    ax.add_patch(plt.Polygon(c, closed=True, fc=OURS, alpha=0.13, ec=OURS, lw=0.8))
    ax.text(*P(-0.75 * ex - 1.0 * ey), r"span$(U)$", ha="center", va="top", fontsize=8.5)
    o = np.zeros(3)
    pin = 0.9 * ex + 0.55 * ey                                     # in-span part
    pw = 1.3 * ez                                                  # out-of-span part W
    tip = pin + pw                                                 # R(T_2)U
    for a, b in ((pin, tip), (pw, tip)):
        ax.plot(*zip(P(a), P(b)), color=INK, lw=0.7, ls=":")

    def vec(a, b, color, ls="-", lw=1.6):
        ax.add_patch(FancyArrowPatch(P(a), P(b), arrowstyle="-|>", mutation_scale=10, lw=lw,
                                     color=color, ls=ls, shrinkA=0, shrinkB=0, zorder=3))
    vec(o, tip, INK, ls="--", lw=1.1)
    vec(o, pw, NEW)
    vec(o, pin, OURS)
    ax.text(*(P(tip) + [0.05, 0.08]), r"$R(T_2)U$", ha="center", va="bottom", fontsize=9)
    ax.text(*(P(pw) + [-0.1, 0.0]), r"$W$", ha="right", va="center", fontsize=9)
    ax.text(*(P(pin) + [0.08, -0.06]), r"$\to Y$", ha="left", va="top", fontsize=9)


def panel_a(ax):
    """One BUG iteration as graphics with one-word steps; the equations live in Sec. II.
    The augment step is expanded in place to show how W is obtained."""
    D = 3.0                                          # width added by the expanded augment step
    ax.set_xlim(0, 15.6 + D)
    ax.set_ylim(-0.5, 4.9)
    ax.set_axis_off()
    H, y0, wr, ww = 2.7, 0.75, 0.75, 0.65          # pair height, baseline, rank width, new width
    ym = y0 + H / 2

    def ubox(x, w, top):
        box(ax, x, y0, w, H, OURS)
        ax.text(x + w / 2, ym, "$U$", ha="center", va="center", color="white", fontsize=10)
        ax.annotate("", (x, y0 + H + 0.12), (x + w, y0 + H + 0.12),
                    arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
        ax.text(x + w / 2, y0 + H + 0.2, top, ha="center", va="bottom", fontsize=8.5)

    def sbox(x, w):
        box(ax, x, y0 + H - w, w, w, "white")
        ax.plot([x, x + w], [y0 + H, y0 + H - w], color=OURS, lw=1.6)
        ax.text(x + w / 2, y0 + H - w - 0.2, "$S$", ha="center", va="top", fontsize=10)

    def step(x0, x1, word):
        arrow(ax, (x0, ym), (x1, ym))
        ax.text((x0 + x1) / 2, ym + 0.15, word, ha="center", va="bottom", fontsize=8)

    # current amplitude T = U S U^T
    ubox(0.2, wr, "$r$")
    sbox(1.05, wr)
    ax.text(0.95, y0 - 0.25, r"$T_2=USU^{\mathsf{T}}$", ha="center", va="top", fontsize=9.5)

    # augment, expanded: R(T_2)U = (part in span(U)) + W
    bx0, bx1 = 2.2, 2.2 + 3.85
    ax.add_patch(FancyBboxPatch((bx0, y0 - 0.1), bx1 - bx0, H + 0.2, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec="#8c8b84", lw=0.7, ls="--"))
    ax.text((bx0 + bx1) / 2, y0 + H + 0.2, "augment", ha="center", va="bottom", fontsize=8)
    arrow(ax, (2.0, ym), (bx0, ym))
    panel_geom(ax, (bx0 + bx1) / 2 - 0.15, y0 + 0.7, 0.95)
    arrow(ax, (bx1, ym), (3.6 + D, ym))

    x2 = 3.75 + D
    box(ax, x2, y0, wr, H, OURS)
    box(ax, x2 + wr, y0, ww, H, NEW)
    ax.text(x2 + wr / 2, ym, "$U$", ha="center", va="center", color="white", fontsize=10)
    ax.text(x2 + wr + ww / 2, ym, "$W$", ha="center", va="center", color="white", fontsize=10)
    ax.annotate("", (x2, y0 + H + 0.12), (x2 + wr + ww, y0 + H + 0.12),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
    ax.text(x2 + (wr + ww) / 2, y0 + H + 0.2, "$k$", ha="center", va="bottom", fontsize=8.5)

    # Galerkin core in the enlarged basis
    step(5.35 + D, 6.95 + D, "project")
    k = 0.75
    x3, yc = 7.15 + D, ym - k
    rng = np.random.default_rng(3)
    n = 7
    g = 2 * k / n
    for i in range(n):
        for j in range(i, n):
            a = 0.2 + 0.8 * np.exp(-0.45 * (i + j)) * rng.uniform(0.6, 1.0)
            for (p, q) in {(i, j), (j, i)}:
                box(ax, x3 + p * g, yc + 2 * k - (q + 1) * g, g, g, OURS, ec="none", lw=0, alpha=a)
    box(ax, x3, yc, 2 * k, 2 * k, "none")
    ax.text(x3 + k, yc + 2 * k + 0.12, "$Y$", ha="center", va="bottom", fontsize=10)
    ax.text(x3 + k, y0 - 0.25, "MP2, dRPA, CCSD", ha="center", va="top", fontsize=8)

    # eigen-truncation of the core
    step(8.85 + D, 10.45 + D, "truncate")
    s = np.array([1.0, 0.62, 0.35, 0.21, 0.12, 0.05, 0.022, 0.009])
    x4, w4, tau, hb = 10.6 + D, 0.3, 0.1, 2.3
    hgt = lambda v: hb * (np.log10(v) + 2.3) / 2.3
    for i, v in enumerate(s):
        box(ax, x4 + i * w4, y0, w4 * 0.8, hgt(v), OURS if v > tau else LIGHT, ec="none", lw=0)
    xe = x4 + len(s) * w4
    ax.plot([x4 - 0.1, xe], [y0] * 2, color=INK, lw=0.8)
    ax.plot([x4 - 0.1, xe], [y0 + hgt(tau)] * 2, color=INK, lw=0.8, ls="--")
    ax.text(xe + 0.05, y0 + hgt(tau), r"$\tau$", ha="left", va="center", fontsize=9)
    ax.text(x4 + len(s) * w4 / 2, y0 + hb + 0.15, r"$|s_x|$", ha="center", va="bottom", fontsize=10)

    # next amplitude
    step(13.45 + D, 14.0 + D, "")
    x5 = 14.05 + D
    ubox(x5, wr * 0.85, "$r'$")
    sbox(x5 + 0.8, wr * 0.85)

    # loop back
    yl = y0 + H + 0.8
    xa, xb = 1.05 + wr / 2, x5 + 0.8 + wr * 0.85 / 2
    ax.plot([xb, xb, xa], [y0 + H + 0.08, yl, yl], color=INK, lw=1.0)
    arrow(ax, (xa, yl + 0.02), (xa, y0 + H + 0.06))
    ax.text((xa + xb) / 2, yl + 0.08, "repeat until stationary", ha="center", va="bottom", fontsize=8.5)


def main():
    # One full-width figure; the augment step carries the residual geometry (Tianyu, 2026-11-12).
    schematic = plt.figure(figsize=(7.0, 2.1))
    ax_a = schematic.add_axes([0.0, 0.0, 1.0, 1.0])
    panel_a(ax_a)
    schematic.savefig(ROOT / "fig1.pdf")


if __name__ == "__main__":
    main()
