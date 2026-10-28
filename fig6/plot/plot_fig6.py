"""Fig. 6: benzene dimers (S22 PD and T-shaped).

(a) CCSD IE error; (b) (T) IE error;
(c) projected (T) IE error; (d) separate CPU CCSD timings at tau=.003.
All three convergence panels use the same BUG amplitudes at five thresholds,
from .03 through .0003. Conventional (T) uses canonical denominators without
projection. Symbols are computed values; lines only connect them. Existing
conventional 1e-4 results remain in the raw data and SI tables.

Run: python fig6/plot/plot_fig6.py  ->  fig6/fig6.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draw_benzene_geometry import draw_dimer     # geometry renderer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from benzene_errors import (DATA, UNPROJECTED, ccsd_series, unprojected_series,
                            projected_rows, projected_series)

STEM = "bug-benzene-dimer-main"
MIN_TAU = 3e-4

PD, TS, INK = "#2a78d6", "#eb6834", "#1a1a19"
BAND = "#e4e3dd"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK,
    "axes.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "grid.color": "#e4e3dd",
    "grid.linewidth": 0.5, "legend.frameon": False, "figure.dpi": 200,
})

# One row (Ke 10-28: squarer panels, less height): a narrow geometry column, then the three
# convergence panels and the CPU cost as near-square panels.
fig = plt.figure(figsize=(7.0, 2.45), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.04, wspace=0.03)
geom_fig, data_fig = fig.subfigures(1, 2, width_ratios=[0.11, 0.89], wspace=0)
ax_pd, ax_ts = geom_fig.subplots(2, 1)
ax_c, ax_dt, ax_t, ax_cpu = data_fig.subplots(1, 4)
GEOM = ROOT / "data"
drawn = [(ax, draw_dimer(ax, GEOM / name, kind), lab, col) for ax, name, kind, lab, col in
         ((ax_pd, "pd.xyz", "pd", "PD", PD), (ax_ts, "tshaped.xyz", "t", "T-shaped", TS))]
# one length scale for both dimers, so their sizes compare directly
hw = max((xy[:, 0].max() - xy[:, 0].min()) / 2 for _, xy, _, _ in drawn) + 0.6
hh = max((xy[:, 1].max() - xy[:, 1].min()) / 2 for _, xy, _, _ in drawn) + 0.6
for ax, xy, lab, col in drawn:
    cx, cy = xy[:, 0].mean(), (xy[:, 1].max() + xy[:, 1].min()) / 2
    ax.set_xlim(cx - hw, cx + hw)
    ax.set_ylim(cy - hh - 1.0, cy + hh)
    ax.text(cx, cy - hh - 0.45, lab, ha="center", va="center", fontsize=8.5, color=INK)
TAU = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4]
TAU_LABELS = [r"$3\!\times\!10^{-2}$", r"$10^{-2}$", r"$3\!\times\!10^{-3}$",
              r"$10^{-3}$", r"$3\!\times\!10^{-4}$"]
pct_range = {}
complete_thresholds = {}
energy_values = {}
panel_c_values = {}
amplitude_matching = {}
for conf, col in (("PD", PD), ("T-shaped", TS)):
    for basis, ls, mfc in (("aug-cc-pVTZ", "-", col), ("aug-cc-pVDZ", "--", "white")):
        tau, dc, pct = ccsd_series(conf, basis)
        tau_t, dc_t, dt, _ = unprojected_series(conf, basis)
        keep = tau >= MIN_TAU
        tau, dc, pct = tau[keep], dc[keep], pct[keep]
        keep = tau_t >= MIN_TAU
        tau_t, dc_t, dt = tau_t[keep], dc_t[keep], dt[keep]
        tau_p, _, dt_p, _ = projected_series(conf, basis)
        keep = tau_p >= MIN_TAU
        tau_p, dt_p = tau_p[keep], dt_p[keep]
        for grid in (tau, tau_t, tau_p):
            np.testing.assert_allclose(grid, TAU, rtol=1e-12, atol=0)
        complete_thresholds[f"{conf} {basis}"] = tau_t.tolist()
        pct_range[basis] = (min(pct_range.get(basis, (99, 0))[0], pct.min()),
                            max(pct_range.get(basis, (0, 0))[1], pct.max()))
        kw = dict(color=col, ls=ls, marker="o" if conf == "PD" else "s", ms=4.5, mfc=mfc, mew=1.1, lw=1.3)
        ax_c.plot(tau, dc, **kw)
        ax_dt.plot(tau_t, dt, **kw)
        rows = [(p, matched) for p, matched in projected_rows(conf, basis) if p["tau"] >= MIN_TAU]
        assert all(matched for _, matched in rows), "Unmatched projected amplitudes"
        amplitude_matching[f"{conf} {basis}"] = [p["tau"] for p, _ in rows]
        ax_t.plot(tau_p, dt_p, **kw)
        panel_c_values[f"{conf} {basis}"] = {"tau": tau_p.tolist(), "error": dt_p.tolist()}
        energy_values[f"{conf} {basis}"] = {"tau": tau_t.tolist(), "CCSD": dc_t.tolist(),
                                            "T": dt.tolist(), "CCSDT": (dc_t + dt).tolist()}

triples_label = r"$\Delta\mathrm{IE}_{\mathrm{conventional}\,(\mathrm{T})}$"
panel_c_label = r"$\Delta\mathrm{IE}_{\mathrm{projected}\,(\mathrm{T})}$"
# Short y labels; the panel titles name the error (one row leaves no room for long labels).
for ax, lab, title in ((ax_c, r"$\Delta\mathrm{IE}$ (kcal/mol)", "CCSD"),
                       (ax_dt, None, "conventional (T)"),
                       (ax_t, None, "projected (T)")):
    ax.set_title(title, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.045, 2.2e-4)                  # tighter threshold to the right
    # Decade labels only, unrotated, so the single row stays short.
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-2, 1e-3]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if ax is ax_c:
        ax.axhspan(-0.1, 0.1, color=BAND, zorder=0)
    ax.axhline(0, color=INK, lw=0.7, zorder=1)
    ax.set_xlabel(r"threshold $\tau$")
    if lab:
        ax.set_ylabel(lab)
    ax.grid(True, which="major", axis="y"); ax.set_axisbelow(True)
ax_c.set_ylim(-0.33, 0.08)
ax_c.set_yticks([-0.3, -0.2, -0.1, 0.0])
ax_dt.set_ylim(-0.074, 0.018)
ax_dt.set_yticks([-0.06, -0.04, -0.02, 0.0])
ax_t.set_ylim(-0.025, 1.0)
ax_t.set_yticks([0, .2, .4, .6, .8, 1.0])

CPU = ROOT / "data/timing-matched-stop.json"
cpu_data = json.loads(CPU.read_text())
cpu_rows = [next(row for row in cpu_data["rows"] if row["basis"] == basis and row["tau"] == .003)
            for basis in ("aug-cc-pVDZ", "aug-cc-pVTZ", "aug-cc-pVQZ")]
cpu_values = {"canonical_h": [row["canonical_matched_s"] / 3600 for row in cpu_rows],
              "BUG_h": [row["bug_s"] / 3600 for row in cpu_rows],
              "BUG_IE_error_kcal_mol": [row["bug_ie_err_kcal"] for row in cpu_rows]}
for key, color, marker, face, ls, label in (
    ("canonical_h", INK, "s", "white", "--", "canonical DF-CCSD"),
    ("BUG_h", PD, "o", PD, "-", "BUG-CCSD"),
):
    ax_cpu.plot([0, 1, 2], cpu_values[key], color=color, ls=ls, lw=1.3,
                marker=marker, mfc=face, mew=1, ms=4.5, label=label)
ax_cpu.set_yscale("log")
ax_cpu.set_xlim(-.30, 2.30); ax_cpu.set_ylim(.23, 230)
ax_cpu.set_xticks([0, 1, 2], ["DZ", "TZ", "QZ"])
ax_cpu.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
ax_cpu.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax_cpu.set_ylabel("wall time (h)")
ax_cpu.set_title("CCSD cost", fontsize=9)
ax_cpu.set_xlabel("aug-cc-pV$X$Z")
ax_cpu.grid(axis="y", which="major"); ax_cpu.set_axisbelow(True)
data_fig.legend(handles=[
    Line2D([], [], color=INK, ls="--", marker="s", mfc="white", mew=1, ms=4.5, lw=1.3, label="canonical (d)"),
    Line2D([], [], color=PD, marker="o", ms=4.5, lw=1.3, label="BUG (d)"),
    Line2D([], [], color=PD, marker="o", ms=4.5, lw=1.3, label="PD, aVTZ"),
    Line2D([], [], color=PD, marker="o", ms=4.5, mfc="white", mew=1.1, lw=1.3, ls="--", label="PD, aVDZ"),
    Line2D([], [], color=TS, marker="s", ms=4.5, lw=1.3, label="T-shaped, aVTZ"),
    Line2D([], [], color=TS, marker="s", ms=4.5, mfc="white", mew=1.1, lw=1.3, ls="--",
           label="T-shaped, aVDZ")], loc="outside lower center", ncols=3,
           handlelength=1.5, handletextpad=0.5, columnspacing=1.2)

fig.canvas.draw()
# panel letters inside the axes at (0.02, 0.97), as in every other figure (Ke)
for ax, lab in ((ax_c, "(a)"), (ax_dt, "(b)"), (ax_t, "(c)"), (ax_cpu, "(d)")):
    ax.text(0.02, 0.97, lab, transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold", color=INK)
fig.canvas.draw()


fig.savefig(ROOT / "fig6.pdf")
print("rank as % of pair dimension:", {k: (round(a, 1), round(b, 1)) for k, (a, b) in pct_range.items()})
