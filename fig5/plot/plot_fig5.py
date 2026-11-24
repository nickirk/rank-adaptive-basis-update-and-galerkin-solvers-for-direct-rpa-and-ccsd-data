"""Fig. 5: water-cluster BUG-CCSD in the RR-CCSD reference setup.

(a) Retained rank against the number of molecules, with the RR-CCSD projector
    ranks of Ref. hohenstein_gpu (MP2 and MP3 cutoffs).
(b) Relative error of the correlation energy against canonical CCSD.
RR-CCSD ranks and errors are digitized from Figs. 3, 5 and 8 of
Ref. hohenstein_gpu. Digitization uncertainties are recorded in the raw data.
Data: data/ccsd-water-clusters.json.  The CPU timings of these clusters are in Fig. 7.

Run: python fig5/plot/plot_fig5.py  ->  fig5/fig5.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "ccsd-water-clusters.json"
BLUE, INK = "#2a78d6", "#1a1a19"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK,
    "axes.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "grid.color": "#e4e3dd",
    "grid.linewidth": 0.5, "legend.frameon": False, "figure.dpi": 200,
})
RR_STYLE = {"MP3 1e-3": ("#8f8d84", "-", "s"), "MP3 1e-4": ("#1a1a19", "-", "s"),
            "MP2 1e-4": ("#c9c7bf", "--", "^"), "MP2 1e-5": ("#a3a199", "--", "^"),
            "MP2 1e-6": ("#5b5a54", "--", "^")}
RR_LABEL = {k: k.split()[0] + r" $10^{" + k.split()[1][2:] + "}$" for k in RR_STYLE}

data = json.loads(DATA.read_text())
clusters, rr = data["clusters"], data["rr_ccsd_digitized"]
n = np.array([c["n_water"] for c in clusters], float)
rank = np.array([c["rank"] for c in clusters], float)
ref = [c for c in clusters if "pyscf_df_ccsd_e_corr" in c]
ref_n = np.array([c["n_water"] for c in ref], float)
ref_err = np.array([100 * abs(c["e_corr"] - c["pyscf_df_ccsd_e_corr"]) / abs(c["pyscf_df_ccsd_e_corr"]) for c in ref])

# two panels side by side at full text width
fig, (ax_r, ax_e) = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)
for name, (c, ls, mk) in RR_STYLE.items():
    kw = dict(color=c, ls=ls, marker=mk, ms=3.2, lw=1.0, zorder=2)
    ax_r.plot(rr["n_water"], rr["rank"][name], label="RR " + RR_LABEL[name], **kw)
    ax_e.semilogy(rr["n_water"], rr["percent_error"][name], **kw)
blue = dict(color=BLUE, marker="o", ms=4.2, lw=1.5, zorder=3)
ax_r.plot(n, rank, label="BUG-CCSD", **blue)
ax_e.semilogy(ref_n, ref_err, **blue)
ax_r.set_ylabel("retained rank")
ax_r.set_xlim(0, 38); ax_r.set_ylim(0, 8500)
ax_r.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k" if v else "0"))
ax_r.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), ncols=2, handlelength=1.5, labelspacing=0.15,
            columnspacing=0.8, borderaxespad=0.3)
ax_r.set_xticks(np.arange(0, 36, 5)); ax_r.set_xlabel("H$_2$O molecules $N$")
ax_e.set_xlim(0, 38)
ax_e.set_ylabel(r"$|\Delta E_c|/|E_c|$ (%)")
ax_e.set_ylim(4e-3, 1.0)
ax_e.set_xticks(np.arange(0, 36, 5))
ax_e.set_xlabel("H$_2$O molecules $N$")
for ax, tag in ((ax_r, "(a)"), (ax_e, "(b)")):
    ax.text(0.02, 0.97, tag, transform=ax.transAxes, ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK)
    ax.grid(True, which="major"); ax.set_axisbelow(True)

fig.canvas.draw(); rd = fig.canvas.get_renderer()          # the legend may not leave its panel or cover a data point
box, lg = ax_r.get_window_extent(rd), ax_r.get_legend().get_window_extent(rd)
assert box.x0 <= lg.x0 and lg.x1 <= box.x1 and box.y0 <= lg.y0 and lg.y1 <= box.y1, (lg, box)
for line in ax_r.lines:
    pts = ax_r.transData.transform(np.column_stack(line.get_data()))
    assert not any(lg.contains(x, y) for x, y in pts), line.get_label()
fig.savefig(ROOT / "fig5.pdf")
