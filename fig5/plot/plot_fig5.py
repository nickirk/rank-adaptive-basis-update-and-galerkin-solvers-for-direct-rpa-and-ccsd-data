"""Fig. 5: water-cluster BUG-CCSD in the RR-CCSD reference setup.

(a) Retained rank against the number of molecules, with the RR-CCSD projector
    ranks of Ref. hohenstein_gpu (MP2 and MP3 cutoffs).
(b) Total CPU solver time at a shared stopping rule, BUG vs canonical.
(c) Relative error of the correlation energy against canonical CCSD.
RR-CCSD ranks and errors are digitized from Figs. 3, 5 and 8 of
Ref. hohenstein_gpu. Digitization uncertainties are recorded in the raw data.
Data: data/ccsd-water-clusters.json; data/cpu-timing-matched-stop.json.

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
CPU = ROOT / "data" / "cpu-timing-matched-stop.json"

BLUE = "#2a78d6"
INK = "#1a1a19"
GREY = "#6b6a63"

# approved figure style (true print width, all text in ink, panel letters only)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": INK,
    "axes.linewidth": 0.7, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "grid.color": "#e4e3dd",
    "grid.linewidth": 0.5, "legend.frameon": False, "figure.dpi": 200,
})
# RR-CCSD projectors: grey ramp, MP3 solid squares, MP2 dashed triangles
RR_STYLE = {"MP3 1e-3": ("#8f8d84", "-", "s"), "MP3 1e-4": ("#1a1a19", "-", "s"),
            "MP2 1e-4": ("#c9c7bf", "--", "^"), "MP2 1e-5": ("#a3a199", "--", "^"),
            "MP2 1e-6": ("#5b5a54", "--", "^")}
RR_LABEL = {k: k.split()[0] + r" $10^{" + k.split()[1][2:] + "}$" for k in RR_STYLE}

data = json.loads(DATA.read_text())
clusters, rr = data["clusters"], data["rr_ccsd_digitized"]
n = np.array([c["n_water"] for c in clusters], float)
rank = np.array([c["rank"] for c in clusters], float)
per_it = np.array([c["time_per_iteration_s"] for c in clusters])
ref = [c for c in clusters if "pyscf_df_ccsd_e_corr" in c]
ref_n = np.array([c["n_water"] for c in ref], float)
ref_err = np.array([100 * abs(c["e_corr"] - c["pyscf_df_ccsd_e_corr"]) / abs(c["pyscf_df_ccsd_e_corr"])
                    for c in ref])

# CPU timing is a separate trajectory at the same tau and geometry/basis.
# No runtime comparison with the published RR-CCSD implementation is made.
# near-square panels (Ke 10-28 afaa53e5: Fig 5 too rectangular)
fig, (ax_r, ax_t, ax_e) = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)


def letter(ax, s):
    ax.text(0.02, 0.97, s, transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, fontweight="bold", color=INK)


for name, (c, ls, mk) in RR_STYLE.items():
    kw = dict(color=c, ls=ls, marker=mk, ms=3.2, lw=1.0, zorder=2)
    ax_r.plot(rr["n_water"], rr["rank"][name], label="RR " + RR_LABEL[name], **kw)
    ax_e.semilogy(rr["n_water"], rr["percent_error"][name], **kw)
blue = dict(color=BLUE, marker="o", ms=4.2, lw=1.5, zorder=3)
ax_r.plot(n, rank, label="BUG-CCSD", **blue)
fit = n >= 20
fit_codes = {c["code"] for c, keep in zip(clusters, fit) if keep}
assert fit.sum() == 4 and len(fit_codes) == 1
cpu_data = json.loads(CPU.read_text())
cpu_rows = sorted(cpu_data["rows"], key=lambda row: row["n_water"])
assert cpu_data["tau"] == 3e-3
cpu_n = np.array([row["n_water"] for row in cpu_rows], float)
assert cpu_n.tolist() == [5, 10, 15, 20, 25, 30]
bug_only = sorted(cpu_data.get("bug_only_rows", []), key=lambda row: row["n_water"])
assert [row["n_water"] for row in bug_only] == [35]
assert all(row["canonical_measured"] is False and row["bug_tol"] == cpu_data["tau"]
           for row in bug_only)
extra_n = np.array([row["n_water"] for row in bug_only], float)
extra_bug = np.array([row["bug_s"] for row in bug_only], float)
assert np.all(extra_n > cpu_n.max())
cpu_fits, cpu_times = {}, {}
for key, color, marker, face, label in (
    ("canonical_matched_s", INK, "s", INK, "canonical"),
    ("bug_s", BLUE, "o", BLUE, "BUG"),
):
    seconds = np.array([row[key] for row in cpu_rows], float)
    cpu_times[key] = seconds.tolist()
    points_n = np.r_[cpu_n, extra_n] if key == "bug_s" else cpu_n
    points_s = np.r_[seconds, extra_bug] if key == "bug_s" else seconds
    selected = points_n >= 15
    coef, cov = np.polyfit(np.log(points_n[selected]), np.log(points_s[selected]), 1, cov=True)
    exponent, intercept = coef
    if key == "canonical_matched_s":
        archived = cpu_data["loglog_fits"]["N_15_30"][key]
        assert np.isclose(exponent, archived["exponent"], rtol=1e-12)
        assert np.isclose(np.exp(intercept), archived["prefactor_s"], rtol=1e-12)
    cpu_fits[key] = {"n_water": points_n[selected].astype(int).tolist(),
                     "exponent": float(exponent), "prefactor_s": float(np.exp(intercept)),
                     "OLS_standard_error": float(np.sqrt(cov[0, 0]))}
    ax_t.loglog(points_n, points_s / 3600, lw=0, color=color, marker=marker,
                mfc=face, mew=1.0, ms=4.2, zorder=3,
                label=label + rf", $N^{{{exponent:.2f}}}$")
    cpu_xf = np.geomspace(points_n[selected].min(), points_n[selected].max(), 100)
    ax_t.loglog(cpu_xf, np.exp(intercept) * cpu_xf ** exponent / 3600,
                color=color, ls="--", lw=1.0, zorder=2)
canonical_fit = cpu_fits["canonical_matched_s"]
canonical_extra = canonical_fit["prefactor_s"] * extra_n ** canonical_fit["exponent"]
assert np.allclose(canonical_extra,
                   [row["canonical_matched_s_extrapolated"] for row in bug_only], rtol=1e-12)
assert np.allclose(extra_bug / canonical_extra,
                   [row["ratio_bug_over_canonical_extrapolated"] for row in bug_only], rtol=1e-12)
extrap_limit = 45
extrap_n = np.geomspace(cpu_n.max(), extrap_limit, 100)
ax_t.loglog(extrap_n, canonical_fit["prefactor_s"] * extrap_n ** canonical_fit["exponent"] / 3600,
            color=INK, ls=":", lw=1.1, zorder=2, label="extrapolations")
bug_fit = cpu_fits["bug_s"]
bug_extrap_n = np.geomspace(extra_n.max(), extrap_limit, 100)
ax_t.loglog(bug_extrap_n, bug_fit["prefactor_s"] * bug_extrap_n ** bug_fit["exponent"] / 3600,
            color=BLUE, ls=":", lw=1.1, zorder=2)
prediction_n = np.array([35, 40, 45], float)
ax_e.semilogy(ref_n, ref_err, **blue)

ax_r.set_ylabel("retained rank")
ax_r.set_xlim(0, 38); ax_r.set_ylim(0, 8500)
ax_r.set_xticks(np.arange(0, 36, 5))
ax_r.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, _: f"{v/1000:g}k" if v else "0"))
ax_r.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=8, handlelength=1.5,
            labelspacing=0.1)
ax_t.set_ylabel("solver wall time (h)")
ax_t.set_xlim(4.3, 48); ax_t.set_ylim(.008, 500)
ticks = [5, 10, 20, 35, 45]
ax_t.set_xticks(ticks); ax_t.set_xticklabels([str(t) for t in ticks])
ax_t.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([15, 25, 30, 40]))
ax_t.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax_t.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([.01, .1, 1, 10, 100, 400]))
ax_t.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax_t.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=8, handlelength=1.1, handletextpad=.4,
            borderaxespad=.25, labelspacing=.15)
ax_e.set_ylabel(r"$|\Delta E_c|/|E_c|$ (%)")
ax_e.set_xlim(0, 38); ax_e.set_ylim(4e-3, 1.0)
ax_e.set_xticks(np.arange(0, 36, 5))
for ax, tag in ((ax_r, "(a)"), (ax_t, "(b)"), (ax_e, "(c)")):
    ax.set_xlabel("H$_2$O molecules $N$")
    letter(ax, tag)
    ax.grid(True, which="major"); ax.set_axisbelow(True)

fig.savefig(ROOT / "fig5.pdf")
print(json.dumps({"CPU_fits": cpu_fits}, indent=2))
