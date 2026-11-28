"""Fig. 7: solver cost.

(a) t_can/t_BUG for the water clusters (TZVP, tau = 3e-3) under a shared stopping rule: the total solve and one
    iteration at the final rank.
(b) Peak memory of the same runs (peak resident set of each process), in decimal GB.  Open squares are canonical
    runs with a lower memory limit; the cross marks the canonical 35-water run that exceeded the job limit
    (dotted line; the scheduler request of 480G is 480 GiB = 515 GB).
(c) t_can/t_BUG for the PD benzene dimer interaction energy against the basis, at two thresholds.
(d) BUG-dRPA solver wall time on one H200 GPU, with power-law fits.

Data: fig5/data/cpu-timing-matched-stop.json, fig7/data/water_cpu_per_iteration.json,
fig6/data/timing-matched-stop.json, fig3/data/alkane-ladder.json, fig3/data/water-clusters.json.
The script also prints the log-log fits of the CPU CCSD times quoted in the Supplementary Material.

Run: python fig7/plot/plot_fig7.py  ->  fig7/fig7.pdf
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
REPO = ROOT.parent
WATER_CPU = REPO / "fig5/data/cpu-timing-matched-stop.json"
PER_IT = ROOT / "data/water_cpu_per_iteration.json"
BENZ = REPO / "fig6/data/timing-matched-stop.json"
ALK = REPO / "fig3/data/alkane-ladder.json"
WAT = REPO / "fig3/data/water-clusters.json"

GIB_TO_GB = 2 ** 30 / 1e9                     # the records hold GiB; panel (b) is in decimal GB
PAD = 2.0                                     # y-axis title to its own tick labels (pt)
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#1a1a19"
ALKANE, WATER = "#006600", "#882299"      # (d): the family colors of the molecular dRPA figure
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK,
    "axes.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "grid.color": "#e4e3dd",
    "grid.linewidth": 0.5, "legend.frameon": False, "figure.dpi": 200,
})


def letter(ax, s):
    ax.text(0.02, 0.97, s, transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold", color=INK)


fig, (ax_r, ax_m, ax_b, ax_d) = plt.subplots(1, 4, figsize=(7.0, 2.25), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.03, wspace=0.055)

# ---- (a) water clusters: canonical over BUG, total and one iteration at the final rank
cpu = json.loads(WATER_CPU.read_text())
rows = sorted(cpu["rows"], key=lambda r: r["n_water"])
per = {r["n_water"]: r for r in json.loads(PER_IT.read_text())["rows"]}
n = np.array([r["n_water"] for r in rows], float)
total = np.array([r["canonical_matched_s"] / r["bug_s"] for r in rows])
final = np.array([per[r["n_water"]]["ratio_per_iteration_at_final_rank"] for r in rows])
assert np.allclose(total, [per[r["n_water"]]["ratio_total"] for r in rows], rtol=1e-12)
ax_r.axhline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax_r.plot(n, total, color=BLUE, marker="o", ms=4.2, lw=1.5, zorder=3, label="total solve")
ax_r.plot(n, final, color=BLUE, marker="s", ms=4.2, lw=1.5, ls="--", mfc="white", mew=1.1, zorder=3,
          label="final iter.")
ax_r.set_xlim(2, 33); ax_r.set_ylim(0, 2.0)
ax_r.set_xticks([5, 10, 15, 20, 25, 30], ["5", "", "15", "", "25", ""])
ax_r.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
ax_r.set_xlabel("H$_2$O molecules $N$")
ax_r.set_ylabel(r"$t_\mathrm{can}/t_\mathrm{BUG}$", labelpad=PAD)
ax_r.legend(loc="upper left", bbox_to_anchor=(0.0, 0.89), handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)

# ---- (b) peak memory of the same runs: peak resident set recorded by each process
low = {r["n_water"]: r["canonical_process_peak_gib"] for r in cpu["canonical_low_limit_runs"]}
mem_c = GIB_TO_GB * np.array([min(r["canonical_process_peak_gib"], low.get(r["n_water"], np.inf)) for r in rows])
limited = np.array([r["n_water"] in low for r in rows])      # value depends on the PySCF memory limit (lowest run shown)
extra = cpu["bug_only_rows"]
n_b = np.r_[n, [r["n_water"] for r in extra]]
mem_b = GIB_TO_GB * np.r_[[r["bug_process_peak_gib"] for r in rows], [r["bug_process_peak_gib"] for r in extra]]
assert n[-1] == 30 and round(mem_b[len(n) - 1]) == 171 and round(mem_c[-1]) == 321 and limited[-1]
ALLOC = 480.0 * GIB_TO_GB                     # job limit: Slurm --mem=480G is 480 GiB = 515 GB
ax_m.axhline(ALLOC, color=INK, lw=0.9, ls=":", zorder=1)
ax_m.text(31.5, ALLOC * 1.15, "job limit", fontsize=8.5, ha="right", va="bottom")
ax_m.plot(n, mem_c, color=INK, lw=1.3, ls="--", zorder=2)
ax_m.plot(n[~limited], mem_c[~limited], color=INK, marker="s", ms=4.2, lw=0, zorder=3)
ax_m.plot(n[limited], mem_c[limited], color=INK, marker="s", ms=4.2, lw=0, mfc="white", mew=1.0, zorder=3)
ax_m.plot([35], [ALLOC], color=INK, marker="x", ms=5.5, mew=1.4, lw=0, zorder=4)   # canonical 35 waters: killed above the job limit
ax_m.plot([], [], color=INK, marker="s", ms=4.2, lw=1.3, ls="--", label="canonical")
ax_m.plot(n_b, mem_b, color=BLUE, marker="o", ms=4.2, lw=1.5, zorder=3, label="BUG")
ax_m.set_yscale("log"); ax_m.set_ylim(0.25, 2500); ax_m.set_xlim(2, 38)
ax_m.set_xticks([5, 15, 25, 35])
ax_m.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([10, 20, 30]))
ax_m.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax_m.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_m.set_xlabel("H$_2$O molecules $N$")
ax_m.set_ylabel("Peak memory (GB)", labelpad=PAD)
ax_m.legend(loc="lower right", handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)

# ---- (c) benzene dimer: canonical over BUG against the basis
bz = json.loads(BENZ.read_text())["rows"]
BASES = ("aug-cc-pVDZ", "aug-cc-pVTZ", "aug-cc-pVQZ")
benz = {}
for tau, color, mfc, ls, lab in ((1e-2, ORANGE, "white", "--", r"$\tau=10^{-2}$"),
                                 (3e-3, BLUE, BLUE, "-", r"$\tau=3\!\times\!10^{-3}$")):
    y = [next(r for r in bz if r["basis"] == b and r["tau"] == tau) for b in BASES]
    y = np.array([r["canonical_matched_s"] / r["bug_s"] for r in y])
    benz[str(tau)] = y.tolist()
    ax_b.plot([0, 1, 2], y, color=color, marker="o", ms=4.2, lw=1.5, ls=ls, mfc=mfc, mew=1.1, zorder=3, label=lab)
ax_b.axhline(1.0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax_b.set_yscale("log"); ax_b.set_ylim(0.5, 200); ax_b.set_xlim(-0.3, 2.3)
ax_b.set_xticks([0, 1, 2], ["DZ", "TZ", "QZ"])
ax_b.set_yticks([1, 10, 100], ["1", "10", "100"])
ax_b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_b.set_xlabel("aug-cc-pV$X$Z")
ax_b.set_ylabel(r"$t_\mathrm{can}/t_\mathrm{BUG}$", labelpad=PAD)
ax_b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.89), handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)

# ---- (d) BUG-dRPA wall time on one H200: alkanes and water clusters
a = json.loads(ALK.read_text())["host_backed"]
hN, hw = np.array(a["carbons"], float), np.array(a["wall_s"], float)
wt = sorted(json.loads(WAT.read_text())["h200_host_backed_timing"]["rows"], key=lambda r: r["n_water"])
wN, ws = np.array([r["n_water"] for r in wt], float), np.array([r["solver_wall_s"] for r in wt], float)
K = 4                                           # alkane fit over the last four rungs, of the host-backed series
ea, ba = np.polyfit(np.log(hN[-K:]), np.log(hw[-K:]), 1)
ew, bw = np.polyfit(np.log(wN), np.log(ws), 1)
xf = np.linspace(hN[-K:].min() * 0.94, hN.max() * 1.05, 50)
ax_d.plot(xf, np.exp(ba) * xf ** ea / 3600, color=ALKANE, ls="--", lw=1.1, zorder=2)
xw = np.geomspace(wN.min(), wN.max(), 50)
ax_d.plot(xw, np.exp(bw) * xw ** ew / 3600, color=WATER, ls="--", lw=1.1, zorder=2)
ax_d.plot(hN, hw / 3600, color=ALKANE, marker="o", ms=3.8, lw=0, zorder=3)
ax_d.plot(wN, ws / 3600, color=WATER, marker="D", ms=3.8, lw=0, zorder=4)
# fitted exponents beside the fits
assert f"{ew:.2f}" == "2.74" and f"{ea:.2f}" == "2.93", (ew, ea)
ax_d.text(63, 1.75, rf"$N^{{{ew:.2f}}}$", color=WATER, fontsize=9, ha="center", va="center")
ax_d.text(132, 0.72, rf"$N^{{{ea:.2f}}}$", color=ALKANE, fontsize=9, ha="right", va="center")
ax_d.set_xscale("log"); ax_d.set_yscale("log")
ax_d.set_xlim(46, 138); ax_d.set_ylim(0.3, 100)
ax_d.set_xticks([50, 75, 100, 130], ["50", "75", "100", "130"])
ax_d.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([60, 70, 80, 90, 110, 120]))
ax_d.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_d.set_yticks([1, 10, 100], ["1", "10", "100"])
ax_d.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_d.set_xlabel("units $N$")
ax_d.set_ylabel("dRPA wall time (h)", labelpad=PAD)
ax_d.legend(handles=[Line2D([], [], color=WATER, ls="--", marker="D", ms=3.8, label="water"),
                     Line2D([], [], color=ALKANE, ls="--", marker="o", ms=3.8, label="alkanes")],
            loc="upper left", bbox_to_anchor=(0.0, 0.89), handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)

for ax, tag in ((ax_r, "(a)"), (ax_m, "(b)"), (ax_b, "(c)"), (ax_d, "(d)")):
    letter(ax, tag)
    ax.grid(True, which="major"); ax.set_axisbelow(True)

# no legend or label may leave its panel
fig.canvas.draw()
rd = fig.canvas.get_renderer()
for ax in (ax_r, ax_m, ax_b, ax_d):
    box = ax.get_window_extent(rd)
    for art in [ax.get_legend()] + list(ax.texts):
        e = art.get_window_extent(rd)
        assert box.x0 <= e.x0 and e.x1 <= box.x1 and box.y0 <= e.y0 and e.y1 <= box.y1, (art, e, box)
    lg = ax.get_legend().get_window_extent(rd)
    for t in ax.texts:
        assert not lg.overlaps(t.get_window_extent(rd)), t
# each y-axis title sits close to its own tick labels, and in (b)-(d) at least 2 pt nearer to them than to the
# right edge of the panel on its left
PT = 72.0 / fig.dpi
axes = (ax_r, ax_m, ax_b, ax_d)
for prev, ax in zip((None,) + axes[:-1], axes):
    yl = ax.yaxis.label.get_window_extent(rd)
    tl = [t.label1.get_window_extent(rd) for t in ax.yaxis.get_major_ticks()
          if t.label1.get_visible() and t.label1.get_text()]
    own = (min(b.x0 for b in tl) - yl.x1) * PT
    assert 0 < own <= 4.0, own
    if prev is not None:
        assert (yl.x0 - prev.get_window_extent(rd).x1) * PT - own >= 2.0, ax.get_ylabel()
fb = fig.bbox
for ax in (ax_r, ax_m, ax_b, ax_d):
    tb = ax.get_tightbbox(rd)
    assert fb.x0 <= tb.x0 and tb.x1 <= fb.x1 and fb.y0 <= tb.y0 and tb.y1 <= fb.y1, tb

fig.savefig(ROOT / "fig7.pdf")

# Log-log fits of the CPU CCSD times (Supplementary Material): 15-35 waters for BUG, 15-30 for canonical.
cpu_fits = {}
for key in ("canonical_matched_s", "bug_s"):
    fit_n, fit_s = n, np.array([r[key] for r in rows], float)
    if key == "bug_s":
        fit_n, fit_s = np.r_[fit_n, [r["n_water"] for r in extra]], np.r_[fit_s, [r["bug_s"] for r in extra]]
    keep = fit_n >= 15
    coef, cov = np.polyfit(np.log(fit_n[keep]), np.log(fit_s[keep]), 1, cov=True)
    if key == "canonical_matched_s":
        archived = cpu["loglog_fits"]["N_15_30"][key]
        assert np.isclose(coef[0], archived["exponent"], rtol=1e-12)
        assert np.isclose(np.exp(coef[1]), archived["prefactor_s"], rtol=1e-12)
    cpu_fits[key] = {"n_water": fit_n[keep].astype(int).tolist(), "exponent": float(coef[0]),
                     "prefactor_s": float(np.exp(coef[1])), "OLS_standard_error": float(np.sqrt(cov[0, 0]))}
canonical_35 = cpu_fits["canonical_matched_s"]["prefactor_s"] * 35.0 ** cpu_fits["canonical_matched_s"]["exponent"]
assert np.allclose(canonical_35, [r["canonical_matched_s_extrapolated"] for r in extra], rtol=1e-12)
print(json.dumps({"ratio_total": total.round(3).tolist(), "ratio_one_iteration_final_rank": final.round(3).tolist(),
                  "benzene_ratio": benz, "dRPA_alkane_exponent_last4": round(float(ea), 2),
                  "dRPA_water_exponent": round(float(ew), 2), "CPU_fits": cpu_fits}, indent=2))
