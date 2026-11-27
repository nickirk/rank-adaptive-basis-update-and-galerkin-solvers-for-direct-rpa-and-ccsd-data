"""Fig. 4: BUG-dRPA for CO atop Cu(111), MCAO-cc-pVDZ / GTH-PBE, (2x2), (3x3), (4x4) slabs.
(a) the (3x3) cell; (b) retained rank against Cu atoms; (c) interaction and total
correlation-energy errors against tau; (d) relative vs absolute truncation at (3x3);
(e) interaction correlation energy against slab size.

Run: python fig4/plot/plot_fig4.py  ->  fig4/fig4.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "rpa-cocu-mcao.json"
GEOM = ROOT / "data" / "atop3x3_surf+mol.xyz"
CELL = ROOT / "data" / "atop3x3_surf+mol.alat"

HA_MEV = 27211.386245988
CHEM_ACC_MEV = 43.364         # 1 kcal/mol
INK = "#1a1a19"
GREY = "#6b6a63"
SHADE = {"2x2": "#8fb8ea", "3x3": "#2a78d6", "4x4": "#1b4f8f"}   # blue ramp by size
MARKER = {"2x2": "o", "3x3": "s", "4x4": "^"}  # cell size stays distinct without colour
CU_FILL, C_FILL, O_FILL = "#d9cbb8", "#3a3a37", "#eb6834"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK,
    "axes.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "grid.color": "#e4e3dd",
    "grid.linewidth": 0.5, "legend.frameon": False, "figure.dpi": 200,
})

D = json.loads(DATA.read_text())["sizes"]
SIZES = list(D)                               # "2x2", "3x3", "4x4"
NCU = {s: D[s]["n_cu"] for s in SIZES}
LABEL = {s: s.replace("x", r"$\times$") for s in SIZES}


TAU_MAX = 0.05        # tau = 0.5 keeps a handful of vectors; it is a smoke test, not a data point


def runs(size, system, rule):
    rs = [r for r in D[size]["systems"][system]["runs"] if r["rule"] == rule and r["tau"] <= TAU_MAX]
    return {r["tau"]: r for r in rs}


def eint_err(size, rule):
    """BUG minus reference, interaction correlation energy, meV, per tau."""
    S = D[size]["systems"]
    rc, ru, ro = (runs(size, k, rule) for k in ("CO/Cu", "Cu", "CO"))
    taus = sorted(set(rc) & set(ru) & set(ro), reverse=True)
    err = [((rc[t]["e_c"] - S["CO/Cu"]["reference"]) - (ru[t]["e_c"] - S["Cu"]["reference"])
            - (ro[t]["e_c"] - S["CO"]["reference"])) * HA_MEV for t in taus]
    return np.array(taus), np.array(err), np.array([rc[t]["rank"] for t in taus])


def ref_eint(size):
    S = D[size]["systems"]
    return (S["CO/Cu"]["reference"] - S["Cu"]["reference"] - S["CO"]["reference"]) * HA_MEV


# Shorter (Ke 10-28: squarer panels, less height): unrotated tick labels and a shorter
# structure row make every data panel close to square.
# Manual layout (Ke 11-19): the first row starts on the left spine of (c), so the
# letters (a) and (c) share one vertical line, and the right-axis label of (b) ends on
# the right spine of (e).  (b) is moved onto that line after a first draw (see below).
FIG_W, FIG_H = 7.0, 4.0
LEFT, RIGHT, GAP = 0.092, 0.988, 0.107        # figure fractions; GAP holds a y label
ROW1, ROW2 = (0.630, 0.975), (0.118, 0.505)
BOX_W = (RIGHT - LEFT - 2 * GAP) / 3
COL = [LEFT + i * (BOX_W + GAP) for i in range(3)]
B_X0 = COL[2] - 0.070                         # first guess; corrected after the first draw
A_X1 = B_X0 - 0.105                           # leaves room for the y label of (b)
fig = plt.figure(figsize=(FIG_W, FIG_H))
ax_a = fig.add_axes([COL[0], ROW1[0], A_X1 - COL[0], ROW1[1] - ROW1[0]])
ax_b = fig.add_axes([B_X0, ROW1[0], BOX_W, ROW1[1] - ROW1[0]])
ax_c, ax_d, ax_e = (fig.add_axes([x, ROW2[0], BOX_W, ROW2[1] - ROW2[0]]) for x in COL)
LETTER_X, LETTER_Y = 0.02, 0.97               # axes fractions of a data panel


def letter(ax, s):
    ax.text(LETTER_X, LETTER_Y, s, transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold", color=INK)


# ---- (a) the (3x3) cell -------------------------------------------------
lines = GEOM.read_text().splitlines()
atoms = [(l.split()[0], np.array(l.split()[1:4], float)) for l in lines[2:2 + int(lines[0])]]
A = np.array([l.split() for l in CELL.read_text().split("\n") if l.strip()], float)
el = np.array([a for a, _ in atoms]); X = np.array([p for _, p in atoms])
cu = el == "Cu"
# Cu layers, bottom to top: cluster heights (the atom under CO is relaxed out of plane)
zs = np.sort(X[cu, 2]); breaks = np.where(np.diff(zs) > 1.0)[0]
layer_of = lambda z: int(np.searchsorted(zs[breaks], z, side="left"))
lay = np.array([layer_of(z) if c else -1 for z, c in zip(X[:, 2], cu)])
nlay = lay.max() + 1
fill = {"Cu": CU_FILL, "C": C_FILL, "O": O_FILL}
rad = {"Cu": 1.28, "C": 0.62, "O": 0.62}
ax_a.set_aspect("equal"); ax_a.set_anchor("W"); ax_a.axis("off")
# side view: x against z of the one cell (no periodic images, Ke round 2), atoms drawn
# back to front so the nearer rows overlap the farther ones
ox = 0.0
for e_, p in sorted(zip(el, X), key=lambda t: -t[1][1]):
    ax_a.add_patch(plt.Circle((ox + p[0], p[2]), rad[e_] * 0.82, fc=fill[e_], ec=INK, lw=0.4,
                              zorder=3 if e_ != "Cu" else 2))
# top view: x-y of the top Cu layer and the CO, cell outlined, beside the side view
# The x range is the y range times the box aspect, so the equal-aspect drawing fills the
# box: the side view starts at its left edge.  The top view and the atom legend sit
# TOP_SHIFT short of the right edge, clear of the y label of (b) (Ke 11-19).
YLIM_A = (-1.8, 12.5)
box_a = ax_a.get_position(original=True)   # the active box follows the aspect
x_left = ox + X[:, 0].min() - rad["Cu"] * 0.82 - 0.3
x_right = x_left + (YLIM_A[1] - YLIM_A[0]) * (box_a.width * FIG_W) / (box_a.height * FIG_H)
TOP_SHIFT = 3.5
tx0, ty0 = x_right - 1.5 - TOP_SHIFT - (A[0, 0] + A[1, 0]), 0.0
top = lay == nlay - 1
sub = lay == nlay - 2
for mask, alpha in ((sub, 0.35), (top, 1.0)):
    for p in X[mask]:
        ax_a.add_patch(plt.Circle((tx0 + p[0], ty0 + p[1]), 1.15, fc=CU_FILL, ec=INK, lw=0.4,
                                  alpha=alpha, zorder=2))
for e_ in ("C", "O"):
    p = X[el == e_][0]
    ax_a.add_patch(plt.Circle((tx0 + p[0], ty0 + p[1]), 0.75 if e_ == "O" else 0.55,
                              fc=fill[e_], ec=INK, lw=0.4, zorder=4 if e_ == "O" else 3))
corner = np.array([[0, 0], A[0, :2], A[0, :2] + A[1, :2], A[1, :2], [0, 0]])
ax_a.plot(tx0 + corner[:, 0], ty0 + corner[:, 1], color=INK, lw=0.8, zorder=5)
ax_a.set_xlim(x_left, x_right)
ax_a.set_ylim(*YLIM_A)
ax_a.legend(handles=[Line2D([], [], lw=0, marker="o", ms=7, mfc=c, mec=INK, mew=0.4, label=l)
                     for c, l in ((CU_FILL, "Cu"), (C_FILL, "C"), (O_FILL, "O"))],
            loc="upper center", bbox_to_anchor=(tx0 + (A[0, 0] + A[1, 0]) / 2, YLIM_A[1] + 0.3),
            bbox_transform=ax_a.transData, ncol=3, columnspacing=0.6, handletextpad=0.2)
# (a) sits at the x of (c) and the y of (b), in figure coordinates
fig.text(COL[0] + LETTER_X * BOX_W, ROW1[0] + LETTER_Y * (ROW1[1] - ROW1[0]), "(a)",
         ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK)

# ---- (b) rank against slab size at fixed tau -----------------------------
# right axis: the same ranks as a percentage of the (live) pair dimension, in grey
ax_b2 = ax_b.twinx()
for tau, mfc in ((0.01, "white"), (0.003, GREY)):
    ss = [s for s in SIZES if tau in runs(s, "Cu", "relative")]
    pct = [100 * runs(s, "Cu", "relative")[tau]["rank"] / D[s]["systems"]["Cu"]["window"]["n_live"]
           for s in ss]
    ax_b2.plot([NCU[s] for s in ss], pct, color=GREY, ls=":", lw=1.0, marker="s", ms=4.5,
               mfc=mfc, mec=GREY, mew=1.1, zorder=2)
ax_b2.set_ylim(0, 12)  # keeps the % points below the legend
ax_b2.set_yticks([0, 4, 8, 12])
ax_b2.set_ylabel("% of pair dimension")
ax_b2.spines["right"].set_color(INK)
for tau, mfc in ((0.01, "white"), (0.003, SHADE["3x3"])):
    n = np.array([NCU[s] for s in SIZES if tau in runs(s, "Cu", "relative")], float)
    r = np.array([runs(s, "Cu", "relative")[tau]["rank"] for s in SIZES
                  if tau in runs(s, "Cu", "relative")], float)
    k = (n @ r) / (n @ n)                       # line through the origin
    xs = np.array([0, 70])
    ax_b.plot(xs, k * xs, color=SHADE["3x3"], ls="--", lw=1.0, zorder=1)
    ax_b.plot(n, r, lw=0, marker="o", ms=5, mfc=mfc, mec=SHADE["3x3"], mew=1.2, zorder=3,
              label=rf"$\tau={tau:g}$")
ax_b.set_xlim(0, 70); ax_b.set_ylim(0, 7500)
ax_b.set_xticks([NCU[s] for s in SIZES])
ax_b.set_xlabel("Cu atoms")
ax_b.set_ylabel("retained rank $r$")
ax_b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, _: f"{v/1000:g}k" if v else "0"))
ax_b.grid(True); ax_b.set_axisbelow(True)
ax_b.legend(handles=[
    Line2D([], [], lw=0, marker="o", ms=5, mfc="white", mec=INK, mew=1.1, label=r"$\tau=0.01$"),
    Line2D([], [], lw=0, marker="o", ms=5, mfc=INK, mec=INK, label=r"$\tau=0.003$"),
    Line2D([], [], color=SHADE["3x3"], ls="--", lw=1.0, label="rank"),
    Line2D([], [], color=GREY, ls=":", lw=1.0, marker="s", ms=4, label="%")],
    loc="upper left", bbox_to_anchor=(0.0, 0.88), handlelength=1.4, labelspacing=0.3)
ax_b.set_zorder(ax_b2.get_zorder() + 1); ax_b.patch.set_visible(False)
letter(ax_b, "(b)")

# ---- (c) interaction and total errors against tau -----------------------
for s in SIZES:
    t, e, _ = eint_err(s, "relative")
    ax_c.loglog(t, np.abs(e), color=SHADE[s], marker=MARKER[s], ms=4, lw=1.4, zorder=3, label=LABEL[s])
    rc = runs(s, "CO/Cu", "relative")
    tt = np.array(sorted(rc, reverse=True))
    et = np.array([abs(rc[x]["e_c"] - D[s]["systems"]["CO/Cu"]["reference"]) * HA_MEV for x in tt])
    ax_c.loglog(tt, et, color=SHADE[s], ls="--", marker=MARKER[s], ms=4,
                mfc="white", mew=0.9, lw=1.0, zorder=2)
ax_c.invert_xaxis()
ax_c.set_xlim(0.08, 6e-5)
# Decade labels only, unrotated, so the row stays short.
ax_c.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-1, 1e-2, 1e-3, 1e-4]))
ax_c.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
ax_c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_c.set_ylim(5e-4, 3e6)
ax_c.set_yticks([10.0 ** k for k in range(-3, 6, 2)])
ax_c.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([10.0 ** k for k in range(-2, 6, 2)]))
ax_c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_c.axhline(CHEM_ACC_MEV, color=INK, lw=0.9, ls=":", zorder=1)
ax_c.text(7e-5, CHEM_ACC_MEV * 2.2, "1 kcal/mol", ha="right", va="bottom", fontsize=8, color=INK)
# the two line families are labelled on the plot: dashed = E_c^{CO/Cu}, solid = E_int^corr
ax_c.text(0.0028, 4e3, r"$E_c^{\rm CO/Cu}$", ha="left", va="bottom", fontsize=9, color=INK)
ax_c.text(0.0026, 0.02, r"$E_{\rm int}^{\rm corr}$", ha="left", va="center", fontsize=9, color=INK)
ax_c.set_xlabel(r"threshold $\tau$")
ax_c.set_ylabel("|error| (meV)")
ax_c.grid(True, which="major"); ax_c.set_axisbelow(True)
ax_c.legend(loc="lower left", handlelength=1.2, handletextpad=0.4, labelspacing=0.25)
letter(ax_c, "(c)")

# ---- (d) relative against absolute truncation at (3x3) -------------------
NLIVE_D = D["3x3"]["systems"]["CO/Cu"]["window"]["n_live"]
for rule, color, ls, mk in (("relative", SHADE["3x3"], "-", "o"), ("absolute", GREY, "--", "s")):
    t, e, r = eint_err("3x3", rule)
    ax_d.semilogy(100 * r / NLIVE_D, np.abs(e), color=color, ls=ls, marker=mk, ms=4, lw=1.3, label=rule)
ax_d.set_xlabel(r"rank (% of pair dimension)")
ax_d.set_ylabel(r"|error in $E_{\rm int}^{\rm corr}$| (meV)")
ax_d.set_xlim(0, None)
ax_d.set_ylim(None, 3e4)
ax_d.grid(True, which="major"); ax_d.set_axisbelow(True)
ax_d.legend(loc="upper right")
letter(ax_d, "(d)")

# ---- (e) interaction energy against slab size ---------------------------
xi = np.arange(len(SIZES))
ref = np.array([ref_eint(s) for s in SIZES])
ax_e.plot(xi, ref / 1000, color=INK, marker="s", ms=5, lw=1.2, zorder=2, label="reference")
for tau, mk in ((0.003, "o"),):
    pts = [(i, ref_eint(s) + eint_err(s, "relative")[1][list(eint_err(s, "relative")[0]).index(tau)])
           for i, s in enumerate(SIZES) if tau in list(eint_err(s, "relative")[0])]
    ax_e.plot([p[0] for p in pts], [p[1] / 1000 for p in pts], lw=0, marker=mk, ms=7, mfc="none",
              mec=SHADE["3x3"], mew=1.4, zorder=3, label="BUG")
ax_e.set_xticks(xi); ax_e.set_xticklabels([LABEL[s] for s in SIZES])
ax_e.set_xlim(-0.4, len(SIZES) - 0.6)
ax_e.set_xlabel("surface cell")
ax_e.set_ylabel(r"$E_{\rm int}^{\rm corr}$ (eV)")
ax_e.grid(True); ax_e.set_axisbelow(True)
ax_e.legend(loc="lower right")
letter(ax_e, "(e)")


# ---- every on-plot label and legend of (c), (d), (e) stays inside its panel ----
fig.canvas.draw()
for _ax in (ax_c, ax_d, ax_e):
    _box = _ax.get_window_extent()
    for _art in list(_ax.texts) + [_ax.get_legend()]:
        _b = _art.get_window_extent()
        assert (_b.x0 >= _box.x0 and _b.x1 <= _box.x1 and _b.y0 >= _box.y0 and _b.y1 <= _box.y1), \
            ("label leaves its panel", getattr(_art, "get_text", lambda: "legend")())

# ---- (b) onto the right spine of (e) --------------------------------------
# Shift (b) and its twin so the right-axis label ends exactly at RIGHT.
fig.canvas.draw()
shift = RIGHT - ax_b2.yaxis.label.get_window_extent().x1 / fig.bbox.width
q = ax_b.get_position()
ax_b.set_position([q.x0 + shift, q.y0, q.width, q.height])   # the twin axis follows
fig.savefig(ROOT / "fig4.pdf")

for s in SIZES:
    t, e, r = eint_err(s, "relative")
    print(s, "ref Eint %.0f meV" % ref_eint(s), dict(zip(t, np.round(e, 3))))
for tau in (0.01, 0.003):
    print("rank/Cu at tau", tau, {s: round(runs(s, "Cu", "relative")[tau]["rank"] / NCU[s], 1)
                                  for s in SIZES if tau in runs(s, "Cu", "relative")})
