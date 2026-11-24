"""Fig. 2: (a) exact dRPA and CCSD amplitude spectra of (H2O)5 with the BUG core values; (b) BUG (crosses) and
rank-matched exact spectral-truncation (open circles) energy errors for dRPA and CCSD.
Also writes figS1.pdf (Supplementary Fig. S1): panel (b) for direct MP2, dRPA, full MP2 and CCSD.

Run: python fig2/plot/plot_fig2.py  ->  fig2/fig2.pdf, fig2/figS1.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "bug_schematic_water5.json"
BASIS_DATA = ROOT / "data" / "bug_vs_eigenbasis.json"
FULL_DATA = ROOT / "data" / "full_mp2_ccsd.json"
CCSD_DATA = ROOT / "data" / "ccsd_vs_eigenbasis.json"
RPA_C, CCSD_C = "#d6772a", "#8a4fbf"      # method colours shared with panel_energy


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



def panel_b(ax, d, c):
    """Exact amplitude spectra (lines) and BUG core values at the same tau (dots), dRPA and CCSD
    (Ke 229c2417, 2026-11-20).  The first 1000 of the 2375 modes are shown so the dots stay readable."""
    ex = np.asarray(d["dense"]["eig_T_sorted_abs_desc"])
    bug = np.asarray(d["bug"]["s_abs_sorted_desc"])
    tau, r = d["bug"]["tau"], d["bug"]["rank"]
    row = [x for x in c["ccsd"] if x["tau"] == tau][0]
    exc = np.abs(np.asarray(c["s_exact"]))
    bugc = np.abs(np.asarray(row["per_direction"]["s_bug"]))
    rc = row["rank"]
    assert exc.size == ex.size and bugc.size == rc and np.all(np.diff(exc) <= 0)
    x = np.arange(1, ex.size + 1)
    for e, b, rr, col, lab in ((ex, bug, r, RPA_C, "dRPA"), (exc, bugc, rc, CCSD_C, "CCSD")):
        ax.plot(x, e / e[0], color=INK, lw=0.9, label="exact" if lab == "dRPA" else None)
        ax.plot(np.arange(1, b.size + 1), b / b[0], ls="none", marker="o", ms=1.7, color=col,
                label=f"BUG-{lab}")
        ax.axvline(rr, color=col, lw=0.8)
    ax.axhline(tau, color=INK, lw=0.8, ls="--")
    ax.text(40, tau * 0.55, r"$\tau$", ha="left", va="top", fontsize=9)
    ax.text(r * 0.97, 1e-7, f"$r={r}$", ha="right", va="center", fontsize=8.5, color=INK)
    ax.text(rc * 1.04, 1e-7, f"$r={rc}$", ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=20))
    ax.set_ylim(1e-8, 3)
    ax.set_xlim(0, 1000)
    ax.set_xlabel(r"mode $x$")
    ax.set_ylabel(r"$|s_x|/\max|s|$")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, markerscale=2)


ALL_SERIES = ("direct MP2", "dRPA", "full MP2", "CCSD")
MAIN_SERIES = ("dRPA", "CCSD")       # main text discusses dRPA and CCSD only (Ke, 2026-11-12)


def panel_energy(ax, benchmark, full, series=ALL_SERIES):
    ratios = []
    for rows, color, marker, label, bug_key, eig_key in (
        (benchmark["mp2"], OURS, "o", "direct MP2", "dE_bug", "dE_eig"),
        (benchmark["rpa"], "#d6772a", "s", "dRPA", "dE_bug", "dE_eig"),
        (full["mp2_full"], "#3a9a5b", "^", "full MP2", "dE_full_bug", "dE_full_eig"),
        (full["ccsd"], "#8a4fbf", "D", "CCSD", "dE_bug", "dE_eig"),
    ):
        if label not in series:
            continue
        tau = np.array([row["tau"] for row in rows])
        exact = np.abs([row[eig_key] for row in rows])
        bug = np.abs([row[bug_key] for row in rows])
        assert np.all(np.isfinite(exact)) and np.all(exact > 0)
        assert np.all(np.isfinite(bug)) and np.all(bug > 0)
        ax.loglog(tau, exact, color=color, lw=1.1)
        ax.loglog(tau, bug, marker, color=color, ms=4, label=label)
        if label != "full MP2":                      # the series that follow tau^2 (main text)
            ratios.extend(np.log(bug / tau ** 2))
    # Guide to the eye (Ke, Overleaf 10-28): tau^2 through 3x the median |dE|/tau^2 of the plotted
    # series that follow tau^2 (direct MP2, dRPA, CCSD; full MP2 excluded).
    grid = np.geomspace(5e-2, 6e-5, 50)
    ax.loglog(grid, 3 * np.exp(np.median(ratios)) * grid ** 2, color="#8c8b84", lw=0.9, ls=":",
                       label=r"$\propto\tau^2$")
    methods = ax.legend(frameon=False, loc="lower left", handlelength=1.2)
    ax.add_artist(methods)
    spectral, = ax.plot([], [], color=INK, lw=1.1, label="spectral ref.")
    adaptive, = ax.plot([], [], "o", color=INK, ms=4, label="BUG")
    ax.legend(handles=[spectral, adaptive], frameon=False, loc="upper right", handlelength=1.2)
    ax.set_xlim(5e-2, 6e-5)
    ax.set_ylim(5e-9, 2.5e-2)
    ax.set_xlabel(r"threshold $\tau$")
    ax.set_ylabel(r"$|\Delta E|$ (E$_h$)")
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    ax.grid(True, which="major", color="#e4e3dd", lw=0.5)


def panel_energy_main(ax, benchmark, full):
    """Main-text panel (b): open circles for the rank-matched spectral reference, crosses for BUG, one colour per
    method, no connecting lines, one legend."""
    ratios = []
    for rows, color, label in ((benchmark["rpa"], RPA_C, "dRPA"), (full["ccsd"], CCSD_C, "CCSD")):
        tau = np.array([r["tau"] for r in rows])
        ref, bug = np.array([r["dE_eig"] for r in rows]), np.array([r["dE_bug"] for r in rows])
        ax.loglog(tau, np.abs(ref), ls="none", marker="o", ms=6.5, mfc="none", mec=color, mew=1.1, zorder=3,
                  label=f"{label}, spectral ref.")
        ax.loglog(tau, np.abs(bug), ls="none", marker="x", ms=4.6, color=color, mew=1.4, zorder=4, label=f"{label}, BUG")
        ratios.extend(np.log(np.abs(bug) / tau ** 2))
    grid = np.geomspace(5e-2, 6e-5, 50)
    ax.loglog(grid, 3 * np.exp(np.median(ratios)) * grid ** 2, color="#8c8b84", lw=0.9, ls=":", zorder=1,
              label=r"$\propto\tau^2$")
    ax.legend(frameon=False, loc="lower left", handlelength=1.2, labelspacing=0.15, borderaxespad=0.2, fontsize=8.5)
    ax.set_xlim(7e-2, 6e-5); ax.set_ylim(5e-9, 2.5e-2)
    ax.set_xlabel(r"threshold $\tau$"); ax.set_ylabel(r"$|\Delta E|$ (E$_h$)")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
    ax.grid(True, which="major", color="#e4e3dd", lw=0.5); ax.set_axisbelow(True)


def main():
    data = DATA
    d = json.loads(data.read_text())
    benchmark = json.loads(BASIS_DATA.read_text())
    full = json.loads(FULL_DATA.read_text())
    assert d["system"] == benchmark["system"] == full["system"]
    assert d["nov"] == benchmark["nov"] == full["nov"]
    assert d["basis"].lower() == full["basis"].lower() and full["electrons"] == "all"
    assert benchmark["taus"] == full["taus"]
    assert all(row["converged"] for row in full["ccsd"])
    ccsd = json.loads(CCSD_DATA.read_text())
    assert ccsd["system"] == d["system"] and ccsd["nov"] == d["nov"] and ccsd["taus"] == full["taus"]
    for new, old in zip(ccsd["ccsd"], full["ccsd"], strict=True):      # the rerun that kept S and U is the same series
        assert new["rank"] == old["rank"] and np.isclose(new["dE_bug"], old["dE_bug"], rtol=0, atol=1e-12)
    for direct, exchange in zip(benchmark["mp2"], full["mp2_full"], strict=True):
        assert (direct["tau"], direct["rank"]) == (exchange["tau"], exchange["rank"])
        assert np.isclose(direct["dE_bug"], exchange["dE_direct_bug"], rtol=0, atol=1e-12)
        assert np.isclose(direct["dE_eig"], exchange["dE_direct_eig"], rtol=0, atol=1e-12)
    assert np.isclose(d["dense"]["e_corr_trVT"], benchmark["rpa_exact"]["E"], rtol=0, atol=1e-12)

    # Full width, two near-square panels side by side (Ke 10-28: squarer figures, less height).
    comparison = plt.figure(figsize=(7.0, 2.2), constrained_layout=True)
    comparison.get_layout_engine().set(w_pad=0.06, wspace=0.08)
    bottom = comparison.add_gridspec(1, 2)
    ax_spectrum = comparison.add_subplot(bottom[0, 0])
    ax_energy = comparison.add_subplot(bottom[0, 1])
    panel_b(ax_spectrum, d, ccsd)
    panel_energy_main(ax_energy, benchmark, full)
    # Decade labels only, unrotated, so the side-by-side row stays short.
    ax_energy.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-2, 1e-3, 1e-4]))
    ax_energy.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax_energy.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_spectrum.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-8, 1, 2)))
    ax_spectrum.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-7, 1, 2)))
    ax_spectrum.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    comparison.canvas.draw()
    renderer = comparison.canvas.get_renderer()
    for ax, label in ((ax_spectrum, "(a)"), (ax_energy, "(b)")):
        left = ax.get_tightbbox(renderer).x0 / comparison.bbox.width
        comparison.text(left, 0.99, label, fontweight="bold", fontsize=10, va="top", ha="left")

    comparison.savefig(ROOT / "fig2.pdf")

    # Supplementary Fig. S1: the four-method comparison shown in Fig. 2(b) before 2026-11-12.
    allfig = plt.figure(figsize=(3.4, 2.6), constrained_layout=True)
    ax_all = allfig.add_subplot(1, 1, 1)
    panel_energy(ax_all, benchmark, full, ALL_SERIES)
    ax_all.set_xlim(7e-2, 6e-5)
    ax_all.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e-2, 1e-3, 1e-4]))
    ax_all.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax_all.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    allfig.savefig(ROOT / "figS1.pdf")


if __name__ == "__main__":
    main()
