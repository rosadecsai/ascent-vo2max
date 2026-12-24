"""Figures of the article, drawn from the result files of s3_field.py, s4_controls.py, s7_checks.py and lab_*.py.

    TERRAIN_OUT=/path/to/out python s5_figures.py          # writes <TERRAIN_OUT>/figures/fig*.pdf

Run on its own, the script uses plain matplotlib settings (plain_style); the figures of the article
were drawn with the same functions under a house style, so fonts and spacing differ slightly.

Each function returns a matplotlib figure sized for a full page width (183 mm).
"""
import os

import matplotlib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain"))
F = os.path.join(OUT, "field")
LABO = os.path.join(OUT, "lab")
FIG = os.path.join(OUT, "figures")
BINS = ["8-15", "15-25", "25-40", ">40"]
BINLAB = ["8–15", "15–25", "25–40", "≥40"]
EST = ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap"]
NAME = {"G_flat": "Classic", "G_trail": "Trail", "G_trail_nodesc": "No-descent", "G_trail_hrgap": "HR-GAP"}
COL = {"G_flat": "#1F3A93", "G_trail": "#C4571B", "G_trail_nodesc": "#6B6B6B", "G_trail_hrgap": "#12806A"}
MRK = {"G_flat": "o", "G_trail": "s", "G_trail_nodesc": "^", "G_trail_hrgap": "D"}
UNIT = "ml kg$^{-1}$ min$^{-1}$"
GREY = "#6B6B6B"


def plain_style():
    """Settings used when the script runs on its own (no helper library)."""
    matplotlib.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                                "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                                "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
                                "axes.titlelocation": "left", "xtick.direction": "out", "ytick.direction": "out"})


def letter(ax, s, dx=-0.03, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="right")


def gaps():
    g = pd.read_csv(os.path.join(F, "gaps.csv"))
    g[["analysis", "estimator"]] = g.label.str.split("|", expand=True)
    return g


def fig_main():
    """Terrain-associated difference by climbing class; the classic reconstruction in three sets of
    runs; within-runner slope."""
    import matplotlib.pyplot as plt
    g = gaps()
    low = pd.read_csv(os.path.join(F, "checks_flat_low.csv"))      # flat runs climbing 4-8 against flat runs climbing < 4
    sl = pd.read_csv(os.path.join(F, "slopes.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.8), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.8]))
    x = np.arange(len(BINS) + 1, dtype=float)
    off = np.linspace(-0.24, 0.24, 4)
    ax = axs[0]
    ax.axhline(0, color=GREY, lw=0.6, zorder=0)
    hs = []
    for k, e in enumerate(EST):
        c = low[(low.label == "all") & (low.estimator == e)].iloc[0]
        d = g[(g.analysis == "all") & (g.estimator == e)].set_index("bin").loc[BINS]
        y = np.r_[c.trim, d.trim.values]
        lo = np.r_[c.lo, d.lo.values]
        hi = np.r_[c.hi, d.hi.values]
        h = ax.errorbar(x + off[k], y, yerr=[y - lo, hi - y], fmt=MRK[e], color=COL[e], ms=4, lw=0.9, capsize=1.6, label=NAME[e],
                        mfc=COL[e] if e != "G_trail_nodesc" else "white")
        hs.append(h)
    ax.axvline(0.5, color=GREY, lw=0.5, ls=(0, (2, 2)))
    ax.set_xticks(x, ["4–8\n(flat)"] + BINLAB)
    ax.set_xlabel("Climbing of the run (m km$^{-1}$)")
    ax.set_ylabel(f"Difference from the runner's\nflat runs ({UNIT})")
    ax.set_ylim(-8.4, 3.6)
    ax.set_yticks(np.arange(-8, 4, 2))
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    letter(ax, "a")

    ax = axs[1]
    ax.axhline(0, color=GREY, lw=0.6, zorder=0)
    sets = [("all", "All valid runs", "o", "-"), ("design", "Original subset", "s", "--"), ("others", "Other runners", "^", ":")]
    xb = np.arange(len(BINS), dtype=float)
    o2 = np.linspace(-0.2, 0.2, 3)
    h2 = []
    for k, (s, lab, mk, ls) in enumerate(sets):
        d = g[(g.analysis == s) & (g.estimator == "G_flat")].set_index("bin").loc[BINS]
        h = ax.errorbar(xb + o2[k], d.trim, yerr=[d.trim - d.lo, d.hi - d.trim], fmt=mk, ls=ls, color=COL["G_flat"], ms=4, lw=0.9, capsize=1.6,
                        label=lab, mfc=COL["G_flat"] if k == 0 else "white")
        h2.append(h)
    ax.set_xticks(xb, BINLAB)
    ax.set_xlabel("Climbing of the run (m km$^{-1}$)")
    ax.set_ylabel(f"Classic: difference ({UNIT})")
    ax.set_ylim(-10.4, 1.6)
    ax.set_yticks(np.arange(-10, 2, 2))
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=h2, loc="lower left", handlelength=2.2, borderaxespad=0.2)
    letter(ax, "b")

    ax = axs[2]
    ax.axvline(0, color=GREY, lw=0.6, zorder=0)
    yy = np.arange(len(EST))[::-1].astype(float)
    for k, e in enumerate(EST):
        for j, (s, mk) in enumerate((("all", "o"), ("design", "s"), ("others", "^"))):
            r = sl[(sl.label == s) & (sl.estimator == e) & (sl.quantity == "slope")].iloc[0]
            ax.errorbar(r["mean"], yy[k] + (0.22 - 0.22 * j), xerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt=mk, color=COL[e], ms=3.6,
                        lw=0.9, capsize=1.4, mfc=COL[e] if j == 0 else "white")
    ax.set_yticks(yy, [NAME[e] for e in EST])
    ax.set_ylim(-0.6, len(EST) - 0.4)
    ax.set_xlabel(f"Within-runner slope\n({UNIT} per 10 m km$^{{-1}}$)")
    ax.set_xlim(-2.0, 1.2)
    ax.set_xticks([-2, -1.5, -1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−2", "", "−1", "", "0", "", "1"])
    ax.grid(axis="x", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    letter(ax, "c")
    fig.legend(handles=hs, loc="outside lower left", ncols=4, handletextpad=0.3, columnspacing=1.2)
    return fig


def fig_individual():
    """Runner-level differences by climbing class (all valid runs): classic and HR-GAP."""
    import matplotlib.pyplot as plt
    pr = pd.read_csv(os.path.join(F, "runner_level.csv"))
    pr = pr[pr.label == "all"]
    ind = pd.read_csv(os.path.join(F, "individual.csv"))
    ind = ind[ind.label == "all"]
    fig, axs = plt.subplots(1, 2, figsize=(7.08, 3.0), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    for ax, e, let in zip(axs, ("G_flat", "G_trail_hrgap"), "ab"):
        ax.axhline(0, color=GREY, lw=0.6, zorder=0)
        for yv in (-3.5, 3.5):
            ax.axhline(yv, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=0)
        for k, b in enumerate(BINS):
            v = pr[(pr.estimator == e) & (pr.bin == b)]["mean"].values
            xj = k + rng.uniform(-0.3, 0.3, v.size)
            ax.scatter(xj, np.clip(v, -22, 22), s=3, color=COL[e], alpha=0.28, lw=0, zorder=1)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            p2, p97 = np.percentile(v, [2.5, 97.5])
            ax.plot([k, k], [p2, p97], color="black", lw=0.8, zorder=3)
            ax.add_patch(plt.Rectangle((k - 0.16, q1), 0.32, q3 - q1, fc="white", ec="black", lw=0.8, zorder=4, alpha=0.9))
            ax.plot([k - 0.16, k + 0.16], [med, med], color="black", lw=1.6, zorder=5)
            row = ind[(ind.estimator == e) & (ind.bin == b)].iloc[0]
            ax.text(k, 26.6, f"{row.frac_neg:.0f} %", ha="center", va="top", fontsize=8, color="black")
        ax.set_xticks(range(len(BINS)), [f"{bl}\n(n = {int(ind[(ind.estimator == e) & (ind.bin == b)].iloc[0].n_runners)})" for b, bl in zip(BINS, BINLAB)])
        ax.set_xlabel("Climbing of the run (m km$^{-1}$); n: runners")
        ax.set_ylim(-24, 27.5)
        ax.set_yticks(np.arange(-20, 21, 10))
        ax.set_title(NAME[e])
        ax.text(-0.5, 26.6, "below zero:", ha="right", va="top", fontsize=8, color="black")
        ax.set_xlim(-1.75, 3.6)
        letter(ax, let)
    axs[0].set_ylabel(f"Runner's mean difference from\nown flat runs ({UNIT})")
    return fig


def fig_grade():
    """Where in a run the difference arises: estimates from the windows of each grade bin."""
    import matplotlib.pyplot as plt
    B = pd.read_csv(os.path.join(F, "grade_bins.csv"))
    B = B[(B.label == "all") & (B.windows == "after 60 s in the bin")]
    order = ["steep_down", "down", "level", "up", "steep_up"]
    lab = ["< −8", "−8 to −3", "−3 to 3", "3 to 8", "> 8"]
    fig, axs = plt.subplots(1, 2, figsize=(7.08, 2.8), layout="constrained", sharey=True)
    x = np.arange(5, dtype=float)
    off = {"G_flat": -0.16, "G_trail": 0.0, "G_trail_hrgap": 0.16}
    hs = []
    for ax, cls, ttl, let in zip(axs, ("8-25", ">=25"), ("Runs climbing 8–25 m km$^{-1}$", "Runs climbing 25 m km$^{-1}$ or more"), "ab"):
        ax.axhline(0, color=GREY, lw=0.6, zorder=0)
        for e in ("G_flat", "G_trail", "G_trail_hrgap"):
            d = B[(B.climbing == cls) & (B.estimator == e)].set_index("grade").loc[order]
            h = ax.errorbar(x + off[e], d.trim, yerr=[d.trim - d.lo, d.hi - d.trim], fmt=MRK[e] + "-", color=COL[e], ms=4, lw=0.9, capsize=1.6,
                            label=NAME[e])
            if cls == "8-25":
                hs.append(h)
        ax.set_xticks(x, lab)
        ax.set_xlabel("Mean grade of the 30-s window (%)")
        ax.set_title(ttl)
        ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        letter(ax, let)
    axs[0].set_ylabel(f"Window estimate minus the\nrunner's flat runs ({UNIT})")
    axs[0].set_ylim(-25, 25)
    axs[0].set_yticks(np.arange(-20, 21, 10))
    fig.legend(handles=hs, loc="outside lower center", ncols=3)
    return fig


def fig_lab():
    """Laboratory checks: the classic estimate against measured VO2max and against the speed at
    VO2max (level treadmill, Dublin), and the cost models against measured uphill cost (Brill and Kram)."""
    import matplotlib.pyplot as plt
    T = pd.read_csv(os.path.join(LABO, "dublin_tests.csv")).dropna(subset=["yhat", "vvo2max"])
    S = pd.read_csv(os.path.join(LABO, "brillkram_subjects.csv"))
    R = pd.read_csv(os.path.join(LABO, "brillkram_summary.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.08, 2.75), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    norm = matplotlib.colors.Normalize(vmin=0.15, vmax=0.22)
    cm = matplotlib.colormaps["viridis_r"]
    ax = axs[0]
    sc = ax.scatter(T.vo2max, T.yhat, c=T.cost, cmap=cm, norm=norm, s=9, lw=0.2, ec="white")
    lim = [5 * np.floor(min(T.vo2max.min(), T.yhat.min()) / 5) - 2, 5 * np.ceil(max(T.vo2max.max(), T.yhat.max()) / 5) + 2]
    ax.plot(lim, lim, color=GREY, lw=0.7)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xticks([40, 50, 60, 70, 80, 90])
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_xlabel(f"Measured $\\dot{{V}}$O$_{{2\\mathrm{{max}}}}$\n({UNIT})")
    ax.set_ylabel(f"Classic estimate\n({UNIT})")
    ax.text(0.04, 0.96, f"r = {np.corrcoef(T.vo2max, T.yhat)[0, 1]:.2f}", transform=ax.transAxes, va="top", fontsize=8)
    letter(ax, "a")
    ax = axs[1]
    ax.scatter(T.vvo2max, T.yhat, c=T.cost, cmap=cm, norm=norm, s=9, lw=0.2, ec="white")
    vv = np.array([np.floor(T.vvo2max.min()) - 0.5, np.ceil(T.vvo2max.max()) + 0.5])
    ax.plot(vv, 3.5 + 0.2 * vv * 1000 / 60, color=GREY, lw=0.7)
    ax.set_xlim(vv)
    ax.set_ylim(lim)
    ax.set_xticks([t for t in (10, 15, 20, 25, 30) if vv[0] <= t <= vv[1]])
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.set_yticklabels([])
    ax.set_xlabel("Speed at $\\dot{V}$O$_{2\\mathrm{max}}$\n(km h$^{-1}$)")
    ax.text(0.04, 0.96, f"r = {np.corrcoef(T.vvo2max, T.yhat)[0, 1]:.2f}", transform=ax.transAxes, va="top", fontsize=8)
    cb = fig.colorbar(sc, ax=axs[:2], location="bottom", shrink=0.55, aspect=30, pad=0.03)
    cb.set_label("Net cost of level running (ml kg$^{-1}$ m$^{-1}$)", fontsize=8)
    cb.set_ticks([0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21, 0.22])
    letter(ax, "b")
    ax = axs[2]
    ax.axhline(0, color=GREY, lw=0.6, zorder=0)
    rng = np.random.default_rng(1)
    hs = []
    for m, e, dx in (("classic", "G_flat", -0.15), ("trail", "G_trail", 0.15)):
        s = S[(S.gait == "R") & (S.model == m)]
        degs = [5, 10, 15]
        for k, deg in enumerate(degs):
            v = s[s.deg == deg].cost_pct.values
            ax.scatter(k + dx + rng.uniform(-0.05, 0.05, v.size), v, s=7, color=COL[e], alpha=0.45, lw=0, zorder=2)
        r = R[(R.gait == "R") & (R.quantity == f"cost part, {m}")].set_index("deg").loc[degs]
        h = ax.errorbar(np.arange(3) + dx + 0.13, r.pct, yerr=[r.pct - r.lo, r.hi - r.pct], fmt=MRK[e], color="black", mfc=COL[e], ms=4.5, lw=0.9,
                        capsize=1.6, zorder=4, label="Level cost on GPS speed (classic)" if m == "classic" else "Minetti grade factor (trail, HR-GAP)")
        hs.append(h)
    ax.set_xticks(range(3), ["8.7", "17.6", "26.8"])
    ax.set_xlabel("Treadmill grade (%)")
    ax.set_ylabel("Modelled cost relative to measured,\nuphill minus level (%)")
    ax.set_ylim(-80, 10)
    ax.set_yticks([-80, -60, -40, -20, 0])
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(-0.05, -0.3), fontsize=7, handletextpad=0.3, borderaxespad=0)
    letter(ax, "c")
    return fig


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from lab_ceiling_report import fig_trained
    plain_style()
    os.makedirs(FIG, exist_ok=True)
    for name, f in (("fig2_difference", fig_main), ("fig3_runners", fig_individual), ("fig4_grade", fig_grade), ("fig5_laboratory", fig_lab),
                    ("fig6_trained", lambda: fig_trained(LABO))):
        fig = f()
        fig.savefig(os.path.join(FIG, name + ".pdf"))
        plt.close(fig)
        print("written", name)
