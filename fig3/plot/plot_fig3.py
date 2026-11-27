"""Fig. 3: molecular dRPA. (a) lambda_max against the number of rings for the acenes; (b) energy
error of the same runs; (c) lambda_max against the mean-field gap; (d) retained rank for alkanes
and water clusters; (e) relative energy error of the same runs. The solver wall times are in
Fig. 7(d).

Run: python fig3/plot/plot_fig3.py  ->  fig3/fig3.pdf
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BR=ROOT/"data/branch-acenes.json"
GP=ROOT/"data/lambda-vs-gap.json"
ALK=ROOT/"data/alkane-ladder.json"
WAT=ROOT/"data/water-clusters.json"
AREF=ROOT/"data/alkane-fcdmft-reference.json"
# One color per series. Orange is kept for the standard drCCD iteration alone; the five colors pass an
# all-pairs color-vision check (worst simulated-deficiency separation 9.2, normal vision 22.2, OKLab x100).
OURS="#2a78d6"      # BUG-dRPA in (a,b), acenes in (c)
STD="#eb6834"       # standard drCCD, (a,b) only
LI="#1baf7a"        # lithium clusters, (c)
ALKANE="#006600"    # alkanes, (d,e)
WATER="#882299"     # water clusters, (d,e)
WIDEN_C = 1.10      # width of (c) relative to the equal-cell layout; (a) and (b) give up the difference
INK="#1a1a19"

plt.rcParams.update({
    "font.family":"serif", "font.serif":["DejaVu Serif"],
    "font.size":10, "axes.labelsize":10, "legend.fontsize":8.5,
    "xtick.labelsize":9, "ytick.labelsize":9,
    "axes.edgecolor":INK, "axes.linewidth":0.7,
    "xtick.color":INK, "ytick.color":INK, "text.color":INK,
    "axes.labelcolor":INK, "grid.color":"#e4e3dd", "grid.linewidth":0.5,
    "legend.frameon":False, "figure.dpi":200,
})

def letter(ax, value):
    ax.text(0.02,0.97,value,transform=ax.transAxes,ha="left",va="top",
            fontsize=10.5,fontweight="bold",color=INK)

def plot_branch(axes):
    ax1,ax2,ax3=axes
    S = json.loads(BR.read_text())["systems"]
    x = np.array([s["rings"] for s in S])
    lam_std = np.array([s["drccd_lam_max"] for s in S])
    lam_our = np.array([s["ours_lam_max"] for s in S])
    err_std = np.array([abs(s["drccd_Ec"] - s["exact_Ec"]) for s in S])
    err_our = np.array([abs(s["ours_Ec"] - s["exact_Ec"]) for s in S])
    omega = np.array([s["omega_min"] for s in S])
    diverged = np.array([s["drccd_status"] == "diverged" for s in S])
    one_mode = np.abs(err_std - omega) < 0.02 * omega
    CLIP_LAM, CLIP_ERR = 3e2, 3e0

    G = json.loads(GP.read_text())["systems"]
    gap = np.array([s["gap"] for s in G]); glam = np.array([s["lam_max"] for s in G])
    is_li = np.array([s["family"] == "Li" for s in G])

    def logfit(g, l):
        b, a = np.polyfit(np.log(g), np.log(l), 1)
        p = a + b * np.log(g)
        r2 = 1 - np.sum((np.log(l) - p) ** 2) / np.sum((np.log(l) - np.log(l).mean()) ** 2)
        return b, a, r2

    # acenes only: the lithium clusters drop R^2 from 0.99 to 0.64 (see text)
    b, a, r2 = logfit(gap[~is_li], glam[~is_li])
    _, _, r2_all = logfit(gap, glam)

    BOUND = dict(color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    std_style = dict(color=STD, lw=1.5, ls="--", marker="o", ms=4.6, mfc="white", mew=1.3)
    our_style = dict(color=OURS, lw=1.5, marker="o", ms=4.6)

    # ---- (a) branch diagnostic --------------------------------------------------
    ax1.axhline(1.0, **BOUND)
    ax1.plot(x, np.minimum(lam_std, CLIP_LAM), zorder=3, **std_style)
    ax1.lines[-1].set_markevery(np.flatnonzero(~diverged).tolist())
    ax1.scatter(x[diverged], np.full(diverged.sum(), CLIP_LAM), marker="^",
                s=6.2**2, color=STD, zorder=6)
    ax1.plot(x, lam_our, zorder=4, **our_style)
    ax1.set_yscale("log"); ax1.set_ylim(0.06, 1e3)
    ax1.set_xticks(x); ax1.set_xlabel("number of rings")
    ax1.set_ylabel(r"$\lambda_{\max}$")
    ax1.grid(True, axis="y"); ax1.set_axisbelow(True)
    ax1.legend(handles=[Line2D([], [], label="standard drCCD", **std_style),
                        Line2D([], [], label="BUG-dRPA", **our_style)],
               ncols=2, loc="lower left", bbox_to_anchor=(0, 1.01),
               borderaxespad=0, handlelength=1.5, columnspacing=1.0)
    letter(ax1, "(a)")

    # ---- (a, lower) error against the frequency-form energy ---------------------------
    ax2.plot(x, np.minimum(err_std, CLIP_ERR), zorder=3, **std_style)
    ax2.lines[-1].set_markevery(np.flatnonzero(~diverged).tolist())
    ax2.scatter(x[diverged], np.full(diverged.sum(), CLIP_ERR), marker="^",
                s=6.2**2, color=STD, zorder=6)
    ax2.plot(x, err_our, zorder=4, **our_style)
    ax2.set_yscale("log"); ax2.set_ylim(6e-10, 10.)
    ax2.set_xticks(x); ax2.set_xlabel("number of rings")
    ax2.set_ylabel("$|\\Delta E_c|$\n($E_h$)")
    ax2.grid(True, axis="y"); ax2.set_axisbelow(True)

    # ---- (b) diagnostic against the mean-field gap -----------------------------
    ax3.axhline(1.0, **BOUND)
    xa = np.logspace(np.log10(gap[~is_li].min() * 0.7), np.log10(gap[~is_li].max() * 1.4), 60)
    ax3.plot(xa, np.exp(a) * xa ** b, color=OURS, lw=1.0, ls="--", zorder=2)
    ax3.plot(gap[~is_li], glam[~is_li], color=OURS, lw=0, marker="o", ms=5.0, zorder=4)
    li = np.argsort([s["nov"] for s in G if s["family"] == "Li"])
    gl, ll = gap[is_li][li], glam[is_li][li]
    nl = [n for n in (s["name"] for s in G if s["family"] == "Li")]
    nl = [nl[i] for i in li]
    ax3.plot(gl, ll, color=LI, lw=0, marker="D", ms=5.0, zorder=5)
    # Li30 and Li50 sit close together: label Li30 below its point so the two clear
    below = {"Li30"}
    for gx, ly, nm in zip(gl, ll, nl):
        dy, va = (-9, "top") if nm in below else (7, "bottom")
        ax3.annotate(nm.replace("Li", "Li$_{") + "}$", (gx, ly), textcoords="offset points",
                     xytext=(0, dy), ha="center", va=va, fontsize=8.5, color=INK)
    ax3.set_xscale("log"); ax3.set_yscale("log"); ax3.set_ylim(0.05, 20.0)
    ax3.set_xlabel(r"mean-field gap ($E_h$)")
    ax3.set_ylabel(r"$\lambda_{\max}$")
    ax3.grid(True, which="major"); ax3.set_axisbelow(True)
    ax3.legend(handles=[Line2D([], [], color=OURS, lw=0, marker="o", ms=5.0, label="acenes"),
                        Line2D([], [], color=OURS, lw=1.0, ls="--",
                               label=rf"$\propto\Delta^{{{b:.2f}}}$"),
                        Line2D([], [], color=LI, lw=0, marker="D", ms=5.0,
                               label="Li clusters")],
               loc="upper right", handlelength=1.8, labelspacing=0.3)
    letter(ax3, "(b)")


    # Error strip spans ten decades. Keep a tick at each decade and label
    # three anchors so the shared-axis group remains legible at print size.
    ax1.set_yticks(10.0**np.arange(-1,4))
    ax2.set_yticks([1e-9, 1e-4, 1e1])
    ax2.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator(
        [10.**i for i in range(-8,1) if i != -4]))
    ax2.tick_params(axis="y", which="minor", length=2)
    ax3.set_yticks([0.1,1.0,10.0])
    ax3.set_xticks([0.003,0.01,0.03],labels=["0.003","0.01","0.03"])
    ax3.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for ax in axes:
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    return {"acene_fit_exponent":float(b),"acene_fit_r2":float(r2),
            "all_systems_r2":float(r2_all),
            "acene_ring_sizes":x.tolist(),
            "gap_ticks":[0.003,0.01,0.03],
            "diverged_ring_sizes":x[diverged].tolist(),
            "clipping":{"lambda":CLIP_LAM,"energy_error":CLIP_ERR},
            "divergence_marker":"upward triangle"}

def plot_scaling(axes):
    ax_r,ax_t,ax_e=axes
    a = json.loads(ALK.read_text())
    aN = np.array(a["resident"]["carbons"] + a["host_backed"]["carbons"], float)
    ar = np.array(a["resident"]["rank"] + a["host_backed"]["rank"], float)
    hN = np.array(a["host_backed"]["carbons"], float)
    hw = np.array(a["host_backed"]["wall_s"], float)

    wd = json.loads(WAT.read_text())
    w = wd["clusters"]
    # Larger spheres join the same water series and rank fit.
    spc = wd.get("spc_clusters", [])
    sn = np.array([c["n_water"] for c in spc], float)
    sr = np.array([c["rank"] for c in spc], float)
    spc_ref = [c for c in spc if c.get("fcdmft_e_corr_nw40") is not None]
    s_rel = np.array([abs(c["bug_e_corr"] - c["fcdmft_e_corr_nw40"]) / abs(c["fcdmft_e_corr_nw40"])
                      for c in spc_ref])
    wn = np.array([c["n_water"] for c in w], float)
    wr = np.array([c["rank"] for c in w], float)
    ref = [c for c in w if c.get("fcdmft_e_corr_nw40") is not None]
    w_n = np.array([c["n_water"] for c in ref + spc_ref], float)
    w_rel = np.array([abs(c["bug_e_corr"] - c["fcdmft_e_corr_nw40"])
                      / abs(c["fcdmft_e_corr_nw40"]) for c in ref])

    # alkanes against fcdmft frequency-form dRPA (Flinn, 2026-10-06); the BUG
    # ranks in the reference file must match the ladder used in (a)
    aref = next(v for v in json.loads(AREF.read_text()).values() if isinstance(v, list))
    # Unavailable BUG energies are null; use only complete comparisons.
    aref = [r for r in aref if r["e_bug_ha"] is not None]
    rank_of = dict(zip(aN.astype(int), ar.astype(int)))
    for row in aref:
        assert rank_of[row["carbons"]] == row["bug_rank"], row["carbons"]
    a_n = np.array([r["carbons"] for r in aref], float)
    a_nov = np.array([r["nocc"] * r["nvir"] for r in aref], float)
    a_rel = np.array([abs(r["e_bug_ha"] - r["e_ref_ha"]) / abs(r["e_ref_ha"]) for r in aref])
    assert np.allclose(a_rel, [abs(r["relative_error"]) for r in aref], rtol=1e-12, atol=0)
    w_nov = np.array([c["nov"] for c in ref + spc_ref], float)

    # Use only complete comparisons, retaining the same error bound in plot and text.
    REL_BOUND = 2e-7
    water_errors = np.concatenate([w_rel, s_rel])
    # Check the same bound against the finer frequency grids where available.
    water_grid_checks = [c for c in ref + spc_ref if c.get("fcdmft_e_corr_nw60") is not None]
    water_errors_60 = np.array([abs(c["bug_e_corr"] - c["fcdmft_e_corr_nw60"])
                                / abs(c["fcdmft_e_corr_nw60"]) for c in water_grid_checks])
    assert max(a_rel.max(), water_errors.max(initial=0), water_errors_60.max(initial=0)) < REL_BOUND, (
        a_rel.max(), water_errors.max(initial=0), water_errors_60.max(initial=0))

    sa, ia = np.polyfit(aN, ar, 1)
    # Ke (2026-10-14): one water series, no distinction for the SPC spheres; they join the fit
    wn_all, wr_all = np.concatenate([wn, sn]), np.concatenate([wr, sr])
    sw, iw = np.polyfit(wn_all, wr_all, 1)
    xa = np.linspace(0, 135, 2); xw = np.linspace(0, max(55, sn.max(initial=0) + 5), 2)
    ax_r.plot(xa, sa * xa + ia, color=ALKANE, ls="--", lw=1.0, zorder=1)
    ax_r.plot(xw, sw * xw + iw, color=WATER, ls="--", lw=1.0, zorder=1)
    ax_r.plot(aN, ar, color=ALKANE, marker="o", ms=3.8, lw=0, zorder=3,
              label="C$_N$H$_{2N+2}$")
    ax_r.plot(wn_all, wr_all, color=WATER, marker="D", ms=3.6, lw=0, zorder=3,
              label="(H$_2$O)$_N$")
    ax_r.set_xlabel("units $N$")
    ax_r.set_ylabel("rank $r$")
    ax_r.set_xlim(0, 135); ax_r.set_ylim(0, None)
    ax_r.set_yticks([0, 5000, 10000, 15000])
    size_ticks = np.arange(0, 126, 25)
    ax_r.set_xticks(size_ticks)
    ax_r.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(5))
    ax_r.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v/1000:g}k" if v else "0"))
    ax_r.grid(True); ax_r.set_axisbelow(True)
    # inside the empty lower right (Ke 10-28: less figure height)
    ax_r.legend(loc="lower right", handlelength=1.1, labelspacing=0.3)
    letter(ax_r, "(c)")

    # ---- (d) measured host-backed timings, with separate hardware markers ----
    K = 4
    e, b = np.polyfit(np.log(hN[-K:]), np.log(hw[-K:]), 1)
    xf = np.linspace(hN[-K:].min() * 0.94, hN.max() * 1.05, 50)
    ax_t.plot(hN, hw, color=ALKANE, marker="o", ms=3.8, lw=0, zorder=3,
              label="alkanes (H200)")
    ax_t.plot(xf, np.exp(b) * xf ** e, color=ALKANE, ls="--", lw=1.1, zorder=2)

    wt = sorted(wd["h200_host_backed_timing"]["rows"], key=lambda row: row["n_water"])
    wt_n = np.array([row["n_water"] for row in wt], float)
    wt_s = np.array([row["solver_wall_s"] for row in wt], float)
    assert len(wt_n) >= 3 and len(set(wt_n)) == len(wt_n)
    assert np.all(wt_n > 0) and np.all(wt_s > 0)
    wt_power, wt_intercept = np.polyfit(np.log(wt_n), np.log(wt_s), 1)
    wt_fit_n = np.geomspace(wt_n.min(), wt_n.max(), 50)
    ax_t.plot(wt_n, wt_s, color=WATER, marker="D", ms=3.8, lw=0, zorder=4,
              label="water (H200)")
    ax_t.plot(wt_fit_n, np.exp(wt_intercept) * wt_fit_n ** wt_power,
              color=WATER, ls="--", lw=1.1, zorder=2)

    # A B200 result is shown, without a hardware-conversion factor, only while
    # no H200 row exists at its size; the H200 row for 130 waters replaced it.
    b200 = [row for row in spc if row["n_water"] == 130
            and "B200" in row.get("device", "") and row["n_water"] not in wt_n]
    b200_n = np.array([row["n_water"] for row in b200], float)
    b200_s = np.array([row["solver_wall_s"] for row in b200], float)
    if len(b200):
        ax_t.plot(b200_n, b200_s, color=WATER, marker="D", ms=4.8, lw=0,
                  mfc="white", mew=1.2, zorder=5, label="water (B200)")
    ax_t.set_xscale("log"); ax_t.set_yscale("log")
    timing_ticks = np.unique(np.concatenate([hN, wt_n, b200_n])).astype(int)
    # Label the three water sizes and useful scale anchors; minor ticks retain
    # the other measured alkane sizes without crowding 70, 75 and 80 together.
    timing_labels = np.array([50, 60, 75, 100, 130])
    ax_t.set_xticks(timing_labels)
    ax_t.set_xticklabels([str(t) for t in timing_labels])
    ax_t.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator(
        [t for t in timing_ticks if t not in timing_labels]))
    ax_t.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_t.set_xlim(46, 138); ax_t.set_ylim(1100, 22000)
    ax_t.set_yticks([2000, 5000, 10000, 20000])
    ax_t.set_yticklabels(["2000", "5000", "10000", "20000"])
    ax_t.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_t.set_xlabel("units $N$")
    ax_t.set_ylabel("wall time (s)")
    ax_t.grid(True, which="major"); ax_t.set_axisbelow(True)
    handles = [Line2D([], [], color=ALKANE, ls="--", marker="o", ms=3.8,
                       label=fr"alkanes, $N^{{{e:.2f}}}$"),
               Line2D([], [], color=WATER, ls="--", marker="D", ms=3.8,
                       label=fr"water, $N^{{{wt_power:.2f}}}$")]
    if len(b200):
        handles.append(Line2D([], [], color=WATER, ls="", marker="D", ms=4.8,
                              mfc="white", mew=1.2, label="water (B200)"))
    ax_t.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 0.84), handlelength=1.5,
                labelspacing=0.25, borderaxespad=0.35)
    letter(ax_t, "(d)")

    # ---- (c, lower) relative error against the number of units ---------------------
    ax_e.semilogy(a_n, a_rel, color=ALKANE, marker="o", ms=3.8, lw=1.0,
                label="C$_N$H$_{2N+2}$")
    ax_e.semilogy(w_n, water_errors, color=WATER, marker="D", ms=3.6, lw=1.0,
                label="(H$_2$O)$_N$")
    ax_e.set_xlim(ax_r.get_xlim())
    ax_e.set_xticks(size_ticks)
    ax_e.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(5))
    ax_e.set_ylim(5e-8, REL_BOUND)
    ax_e.set_yticks([5e-8, 1e-7, 2e-7])
    ax_e.set_yticklabels([r"$5\times10^{-8}$", r"$10^{-7}$", r"$2\times10^{-7}$"])
    ax_e.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_e.set_xlabel("units $N$")
    ax_e.set_ylabel(r"$|\Delta E_c|/|E_c|$")
    ax_e.grid(True, which="major"); ax_e.set_axisbelow(True)
    # Family colors and symbols share the rank-panel legend above this strip.


    return {"alkane_rank_fit":{"slope":float(sa),"intercept":float(ia)},
            "water_rank_fit":{"slope":float(sw),"intercept":float(iw)},
            "timing_power":float(e),"timing_fit_last_rungs":K,
            "timing_sizes":hN.tolist(),"timing_tick_rotation_deg":0,
            "water_h200_timing_sizes":wt_n.tolist(),
            "water_h200_timing_wall_s":wt_s.tolist(),
            "water_h200_timing_power":float(wt_power),
            "water_h200_timing_fit_intercept":float(wt_intercept),
            "water_h200_timing_fit_count":len(wt),
            "water_b200_timing_sizes":b200_n.tolist(),
            "water_b200_timing_wall_s":b200_s.tolist(),
            "water_b200_excluded_from_fit":bool(len(b200)),
            "timing_ticks":timing_ticks.tolist(),
            "timing_label_sizes":timing_labels.tolist(),
            "water_rank_sizes":wn_all.tolist(),"water_accuracy_sizes":w_n.tolist(),
            "alkane_accuracy_sizes":a_n.tolist(),
            "water_max_relative_error_40":float(water_errors.max(initial=0)),
            "water_max_relative_error_60":float(water_errors_60.max(initial=0)),
            "alkane_max_relative_error":float(a_rel.max()),
            "relative_error_bound":REL_BOUND}

LEGEND_GAP_PT = 9.6      # legend text to the top of (a,b); the earlier layout had 19.2 pt


def make_figure():
    plt.rcParams.update({"mathtext.fontset": "dejavuserif"})      # math in the serif face, as in the other figures
    fig = plt.figure(figsize=(7.0, 4.3), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.03, hspace=0.04)
    gs = fig.add_gridspec(2, 6)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i:i + 2]) for i in (0, 2, 4))
    ax_d, ax_e = fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])
    # plot_scaling also draws the wall times; that panel is now Fig. 7(d), so it goes to a discarded axis
    hidden = fig.add_axes([0, 0, 0.1, 0.1]); hidden.set_in_layout(False)

    metrics = {"branch": plot_branch((ax_a, ax_b, ax_c)), "scaling": plot_scaling((ax_d, hidden, ax_e))}
    hidden.remove()

    # full-height panels: a tick every third decade and a one-line label for the energy error
    ax_b.set_ylabel(r"$|\Delta E_c|$ ($E_h$)")
    ax_b.set_yticks([1e-9, 1e-6, 1e-3, 1e0])
    ax_b.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([10.0 ** i for i in range(-8, 2) if i % 3]))
    ax_b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_a.get_legend().remove()
    ax_c.get_legend().remove()
    ax_c.legend(handles=[Line2D([], [], color=OURS, lw=0, marker="o", ms=5.0, label="acenes"),
                         Line2D([], [], color=LI, lw=0, marker="D", ms=5.0, label="Li clusters"),
                         Line2D([], [], color=OURS, lw=1.0, ls="--",
                                label=rf"$\propto\Delta^{{{metrics['branch']['acene_fit_exponent']:.2f}}}$")],
                loc="upper right", handlelength=1.6, labelspacing=0.25, borderaxespad=0.3)
    ax_c.set_ylim(0.05, 10.0)
    for t in ax_c.texts:                            # Li30 up and to the left of its diamond, clear of the acene line
        if "30" in t.get_text():
            t.set_position((-2, 6)); t.set_ha("right"); t.set_va("bottom")
        elif "50" in t.get_text():
            t.set_position((4, 7))
    ax_d.legend(loc="lower right", handlelength=1.1, labelspacing=0.3)
    ax_e.set_ylim(5e-8, 2.6e-7)

    # panel letters: one per panel, same position, font and size as in the other figures
    axes = (ax_a, ax_b, ax_c, ax_d, ax_e)
    for ax in axes:
        for t in list(ax.texts):
            if t.get_text() in ("(a)", "(b)", "(c)", "(d)"):
                t.remove()
    for ax, tag in zip(axes, ("(a)", "(b)", "(c)", "(d)", "(e)")):
        letter(ax, tag)

    # The layout is solved with three equal cells in the top row and then frozen. (c) is widened at the
    # expense of (a) and (b), keeping the outer edges and the spaces between panels. The shared legend of
    # (a,b) is centered over those two panels with its top on the top edge of (c), and (a,b) end below it.
    fig.canvas.draw()
    frozen = [ax.get_position() for ax in axes]
    fig.set_layout_engine("none")
    for ax, pos in zip(axes, frozen):
        ax.set_position(pos)
    pa, pb, pc = frozen[:3]
    wc = WIDEN_C * pc.width
    w = 0.5 * (pa.width + pb.width + pc.width - wc)
    xb = pa.x0 + w + (pb.x0 - pa.x1)
    xc = xb + w + (pc.x0 - pb.x1)
    from matplotlib.transforms import Bbox
    pa = Bbox.from_bounds(pa.x0, pa.y0, w, pa.height)
    pb = Bbox.from_bounds(xb, pb.y0, w, pb.height)
    pc = Bbox.from_bounds(xc, pc.y0, wc, pc.height)
    for ax, pos in zip(axes[:3], (pa, pb, pc)):
        ax.set_position(pos)
    leg = fig.legend(handles=[Line2D([], [], label="standard drCCD", color=STD, lw=1.5, ls="--", marker="o",
                                     ms=4.6, mfc="white", mew=1.3),
                              Line2D([], [], label="BUG-dRPA", color=OURS, lw=1.5, marker="o", ms=4.6)],
                     loc="upper center", bbox_to_anchor=(0.5 * (pa.x0 + pb.x1), pc.y1), bbox_transform=fig.transFigure,
                     ncols=2, handlelength=1.6, columnspacing=1.2, borderaxespad=0.0, borderpad=0.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_bottom = min(t.get_window_extent(renderer).y0 for t in leg.get_texts())
    top_ab = (text_bottom - LEGEND_GAP_PT * fig.dpi / 72.0) / fig.bbox.height
    for ax, pos in ((ax_a, pa), (ax_b, pb)):
        ax.set_position([pos.x0, pos.y0, pos.width, top_ab - pos.y0])
    metrics["layout_check"] = check_layout(fig, axes, leg)
    return fig, axes, metrics


def check_layout(fig, axes, shared):
    """Stop if a legend or label leaves its panel, covers data, or the shared legend is off its marks."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = 72.0 / fig.dpi
    ax_a, ax_b, ax_c, ax_d, ax_e = axes
    box = {ax: ax.get_window_extent() for ax in axes}

    def inside(inner, outer, tol=0.5):
        return (inner.x0 >= outer.x0 - tol and inner.x1 <= outer.x1 + tol
                and inner.y0 >= outer.y0 - tol and inner.y1 <= outer.y1 + tol)

    def data_points(ax):
        pts = []
        for line in ax.lines:
            xy = line.get_xydata()
            if len(xy) and line.get_transform() == ax.transData:
                # dense samples along straight segments, so a line crossing a legend is caught too
                seg = [xy[:1]] + [np.linspace(p, q, 40)[1:] for p, q in zip(xy[:-1], xy[1:])]
                pts.append(ax.transData.transform(np.concatenate(seg)) if ax.get_xscale() == "linear"
                           and ax.get_yscale() == "linear" else _log_samples(ax, xy))
        for coll in ax.collections:
            pts.append(ax.transData.transform(coll.get_offsets()))
        return np.concatenate(pts)

    for ax, tag in zip(axes, "abcde"):
        texts = [t for t in ax.texts if t.get_text()]
        for t in texts:
            assert inside(t.get_window_extent(r), box[ax]), (tag, t.get_text(), "label leaves its panel")
        p = data_points(ax)
        m = 2.5 / pt                                  # marker radius
        for t in texts:
            e = t.get_window_extent(r)
            hit = (p[:, 0] > e.x0 - m) & (p[:, 0] < e.x1 + m) & (p[:, 1] > e.y0 - m) & (p[:, 1] < e.y1 + m)
            assert not hit.any(), (tag, t.get_text(), "label covers data")
        leg = ax.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent(r)
        assert inside(lb, box[ax]), (tag, "legend leaves its panel")
        hit = (p[:, 0] > lb.x0) & (p[:, 0] < lb.x1) & (p[:, 1] > lb.y0) & (p[:, 1] < lb.y1)
        assert not hit.any(), (tag, "legend covers data", int(hit.sum()))
        for t in texts:
            assert not lb.overlaps(t.get_window_extent(r)), (tag, t.get_text(), "legend covers a label")
    # labels of (c) clear each other and the markers of the other points
    lab = [t.get_window_extent(r) for t in ax_c.texts]
    for i in range(len(lab)):
        for j in range(i):
            assert not lab[i].overlaps(lab[j]), ("c", ax_c.texts[i].get_text(), ax_c.texts[j].get_text())
    # the legend of (c) stays above the lambda_max = 1 line
    assert ax_c.get_legend().get_window_extent(r).y0 > ax_c.transData.transform((1e-2, 1.0))[1] + 1.0

    sb = shared.get_window_extent(r)
    assert inside(sb, fig.bbox), "shared legend leaves the figure"
    centre_off = (0.5 * (sb.x0 + sb.x1) - 0.5 * (box[ax_a].x0 + box[ax_b].x1)) * pt
    top_off = (sb.y1 - box[ax_c].y1) * pt
    gap = (min(t.get_window_extent(r).y0 for t in shared.get_texts()) - box[ax_a].y1) * pt
    assert abs(centre_off) < 0.5 and abs(top_off) < 0.5 and abs(gap - LEGEND_GAP_PT) < 0.3, (centre_off, top_off, gap)
    assert abs(box[ax_a].y1 - box[ax_b].y1) < 0.1 and abs(box[ax_a].y0 - box[ax_c].y0) < 0.1
    assert abs(box[ax_a].x0 - box[ax_d].x0) * pt < 0.5 and abs(box[ax_c].x1 - box[ax_e].x1) * pt < 0.5
    return {"legend_gap_pt": round(float(gap), 2), "legend_centre_offset_pt": round(float(centre_off), 2),
            "legend_top_minus_c_top_pt": round(float(top_off), 2),
            "panel_width_pt": {t: round(float(box[ax].width * pt), 1) for ax, t in zip(axes, "abcde")},
            "panel_height_pt": {t: round(float(box[ax].height * pt), 1) for ax, t in zip(axes, "abcde")}}


def _log_samples(ax, xy):
    """Display coordinates of samples along the segments of a line on log or mixed axes."""
    fx = np.log10 if ax.get_xscale() == "log" else (lambda v: v)
    fy = np.log10 if ax.get_yscale() == "log" else (lambda v: v)
    gx = (lambda v: 10.0 ** v) if ax.get_xscale() == "log" else (lambda v: v)
    gy = (lambda v: 10.0 ** v) if ax.get_yscale() == "log" else (lambda v: v)
    u = np.column_stack([fx(xy[:, 0]), fy(xy[:, 1])])
    seg = [u[:1]] + [np.linspace(p, q, 40)[1:] for p, q in zip(u[:-1], u[1:])]
    u = np.concatenate(seg)
    return ax.transData.transform(np.column_stack([gx(u[:, 0]), gy(u[:, 1])]))


def main():
    fig, axes, metrics = make_figure()
    fig.savefig(ROOT/"fig3.pdf")


if __name__=="__main__":
    main()
