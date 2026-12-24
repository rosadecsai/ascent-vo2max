"""Numbers, tables and figure of the trained estimators, from the result files of lab_ceiling.py.

Called by s6_tables.py (macros and tables) and by s5_figures.py (fig_trained).  Nothing is computed
here beyond rounding and formatting.
"""
import json
import os

import pandas as pd

DATA = (("dublin", "Dub", "Dublin, steady stages"), ("malaga", "Mal", "M\\'alaga, ramp"))
# information set as named in the result file, model, code of the macro, label in the tables
INFO = (("no information (spread of VO2max)", "no training", "Spread", "Nothing: spread of the measured \\VOmax"),
        ("classic estimate, as it is", "no training", "Cla", "Classic estimate"),
        ("classic, runner's cost known", "no training", "Known", "Classic estimate, each runner's cost of running known"),
        ("classic, reserve relation exact", "no training", "Exact", "Classic estimate, reserve relation exact"),
        ("classic estimate, recalibrated", "stack", "Rec", "Classic estimate, recalibrated"),
        ("demographics", "stack", "Demo", "Sex, age and body size"),
        ("HR and speed", "stack", "Hrs", "Heart rate and speed"),
        ("HR, speed and demographics", "stack", "Full", "Heart rate, speed, sex, age and body size"),
        ("+ pre-test heart rate", "stack", "Pre", "\\quad and the heart rate before the test"),
        ("+ peak speed (maximal effort)", "stack", "Peak", "\\quad and the peak speed of the test"),
        ("+ measured cost (economy known)", "stack", "Cost", "\\quad and the measured cost of running"))
SUB = (("classic estimate, up to 85 % of HRmax", "no training", "SubCla", "Classic estimate, no training"),
       ("HR and speed, up to 85 % of HRmax", "stack", "SubHrs", "Heart rate and speed, trained"),
       ("HR, speed and demographics, up to 85 % of HRmax", "stack", "SubFull", "Heart rate, speed, sex, age and body size, trained"))
MODELS = (("ridge", "Ridge"), ("forest", "Random forest"), ("boosting", "Boosting"), ("svr", "Support vectors"), ("stack", "Mean of the four"))
FIGROWS = (("no information (spread of VO2max)", "no training", "Nothing (spread of $\\dot{V}$O$_{2\\mathrm{max}}$)", "ref"),
           ("demographics", "stack", "Sex, age, body size", "watch"),
           ("classic estimate, as it is", "no training", "Classic estimate", "ref"),
           ("HR and speed", "stack", "Heart rate and speed", "watch"),
           ("HR, speed and demographics", "stack", "Heart rate, speed, sex, age, body size", "watch"),
           ("+ peak speed (maximal effort)", "stack", "\u2026 and the peak speed of the test", "max"),
           ("+ measured cost (economy known)", "stack", "\u2026 and the measured cost of running", "gas"))
STYLE = {"ref": ("s", "#6B6B6B", "white"), "watch": ("o", "#1F3A93", "#1F3A93"), "max": ("^", "#12806A", "#12806A"),
         "gas": ("D", "#C4571B", "#C4571B")}


def load(labo):
    R = pd.read_csv(os.path.join(labo, "ceiling_results.csv"))
    C = pd.read_csv(os.path.join(labo, "ceiling_learning_curve.csv"))
    X = pd.read_csv(os.path.join(labo, "ceiling_transfer.csv"))
    with open(os.path.join(labo, "ceiling_repeat_tests.json")) as f:
        J = json.load(f)
    return R, C, X, J


def pick(R, data, info, model):
    r = R[(R.data == data) & (R.information == info) & (R.model == model)]
    return None if r.empty else r.iloc[0]


def has(r, col):
    return col in r.index and pd.notna(r[col])


def macros(M, num, integer, interval, labo):
    """One macro per number quoted in the text: Ce + dataset + information + quantity.
    'gain' is the SD of the error of the classic estimate minus that of the trained estimator."""
    R, C, X, J = load(labo)
    for data, pre, _ in DATA:
        for info, model, code, _lab in INFO + SUB:
            r = pick(R, data, info, model)
            if r is None:
                continue
            k = "Ce" + pre + code
            M(k + "sd", f"{r['sd']:.1f}")
            M(k + "ci", f"{r['sd_lo']:.1f} to {r['sd_hi']:.1f}")
            if has(r, "r"):
                M(k + "r", f"{r['r']:.2f}")
            if has(r, "diff_classic"):
                M(k + "gain", num(-r["diff_classic"]))
                M(k + "gainci", interval(-r["diff_hi"], -r["diff_lo"]))
        r = pick(R, data, SUB[0][0], SUB[0][1])
        M("Ce" + pre + "SubTests", integer(r["n_tests"]))
        M("Ce" + pre + "SubAthletes", integer(r["n_athletes"]))
        c = C[(C.data == data) & (C.model == "stack")].sort_values("athletes_in_training")
        M("Ce" + pre + "CurveAllN", integer(c.athletes_in_training.iloc[-1]))
        M("Ce" + pre + "CurveAllSd", f"{c.sd.iloc[-1]:.2f}")
        M("Ce" + pre + "CurvePrevN", integer(c.athletes_in_training.iloc[-2]))
        M("Ce" + pre + "CurvePrevSd", f"{c.sd.iloc[-2]:.2f}")
        j = J[data]["icc_error"]
        M("Ce" + pre + "Icc", f"{j['icc']:.2f}")
        M("Ce" + pre + "IccAthletes", integer(j["athletes"]))
        M("Ce" + pre + "IccTests", integer(j["tests"]))
    for a, b, code in (("dublin", "malaga", "DubMal"), ("malaga", "dublin", "MalDub")):
        x = X[(X.train == a) & (X.test == b) & (X.information == "HR, speed and demographics") & (X.model == "stack")].iloc[0]
        M("CeTr" + code + "sd", f"{x['sd']:.1f}")
        M("CeTr" + code + "bias", num(x["bias"]))
        M("CeTr" + code + "gain", num(-x["diff_classic"]))
        M("CeTr" + code + "gainci", interval(-x["diff_hi"], -x["diff_lo"]))


def tables(write, num, integer, labo):
    R, C, X, J = load(labo)

    def cells(data, info, model):
        r = pick(R, data, info, model)
        if r is None:
            return ["--", "--", "--"]
        gain = f"{num(-r['diff_classic'])} [{num(-r['diff_hi'])}, {num(-r['diff_lo'])}]" if has(r, "diff_classic") else "--"
        return [f"{r['sd']:.1f} [{r['sd_lo']:.1f}, {r['sd_hi']:.1f}]", f"{r['r']:.2f}" if has(r, "r") else "--", gain]

    def rows(block):
        return [lab + " & " + " & ".join(cells("dublin", info, model) + cells("malaga", info, model)) + " \\\\" for info, model, _code, lab in block]

    # SD of the error by information given (mean of the four models)
    n = [pick(R, d, SUB[0][0], SUB[0][1]) for d in ("dublin", "malaga")]
    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{" + DATA[0][2] + "} & \\multicolumn{3}{c}{" + DATA[1][2] + "} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
         "Given to the estimator & SD of the error & $r$ & Gain over classic & SD of the error & $r$ & Gain over classic \\\\", "\\midrule",
         "\\multicolumn{7}{@{}l}{\\emph{No training}} \\\\"]
    L += rows([i for i in INFO if i[1] == "no training"])
    L += ["\\addlinespace", "\\multicolumn{7}{@{}l}{\\emph{Trained on other athletes of the same dataset}} \\\\"]
    L += rows([i for i in INFO if i[1] == "stack"])
    L += ["\\addlinespace", "\\multicolumn{7}{@{}l}{\\emph{With the stages or windows up to 85\\,\\% of \\HRmax{} only (" + integer(n[0]["n_tests"])
          + " and " + integer(n[1]["n_tests"]) + " tests)}} \\\\"]
    L += rows(SUB)
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_trained", L)

    # the same by regression method
    L = ["\\begin{tabular}{@{}ll" + "c" * len(MODELS) + "@{}}", "\\toprule",
         "Dataset & Given to the estimator & " + " & ".join(m[1] for m in MODELS) + " \\\\", "\\midrule"]
    for data, _pre, dn in DATA:
        first = True
        for info, _model, _code, lab in [i for i in INFO if i[1] == "stack"]:
            found = [pick(R, data, info, m) for m, _ in MODELS]
            if found[0] is None:
                continue
            L.append((dn if first else "") + " & " + lab + " & " + " & ".join(f"{r['sd']:.1f}" for r in found) + " \\\\")
            first = False
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_trained_models", L)

    # error against the number of athletes in training
    L = ["\\begin{tabular}{@{}lr" + "c" * len(MODELS) + "@{}}", "\\toprule",
         "Dataset & Athletes in training & " + " & ".join(m[1] for m in MODELS) + " \\\\", "\\midrule"]
    for data, _pre, dn in DATA:
        c = C[C.data == data].pivot(index="athletes_in_training", columns="model", values="sd").sort_index()
        for k, (n_train, row) in enumerate(c.iterrows()):
            L.append((dn if k == 0 else "") + f" & {integer(n_train)} & " + " & ".join(f"{row[m]:.2f}" for m, _ in MODELS) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_trained_curve", L)

    # transfer between the two laboratories
    names = {d[0]: d[2].split(",")[0] for d in DATA}
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
         "Trained in & Tested in; given to the estimator & SD of the error & Mean error & $r$ & Gain over classic \\\\", "\\midrule"]
    for a, b in (("dublin", "malaga"), ("malaga", "dublin")):
        x = X[(X.test == b) & (X.model == "no training")].iloc[0]
        L.append(f"-- & {names[b]}; classic estimate, no training & {x['sd']:.1f} & {num(x['bias'])} & {x['r']:.2f} & -- \\\\")
        for info, lab in (("HR and speed", "heart rate and speed"), ("HR, speed and demographics", "heart rate, speed, sex, age and body mass")):
            x = X[(X.train == a) & (X.test == b) & (X.information == info) & (X.model == "stack")].iloc[0]
            L.append(f"{names[a]} & {names[b]}; {lab} & {x['sd']:.1f} & {num(x['bias'])} & {x['r']:.2f} & "
                     f"{num(-x['diff_classic'])} [{num(-x['diff_hi'])}, {num(-x['diff_lo'])}] \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_trained_transfer", L)


def fig_trained(labo):
    """SD of the out-of-sample error of the trained estimators, by the information they are given."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = pd.read_csv(os.path.join(labo, "ceiling_results.csv"))
    grey = "#6B6B6B"
    fig, axs = plt.subplots(1, 2, figsize=(7.08, 2.9), sharey=True, layout="constrained")
    for ax, (data, _pre, title), s in zip(axs, DATA, "ab"):
        ax.axvline(pick(R, data, "classic estimate, as it is", "no training")["sd"], color=grey, lw=0.7, ls=(0, (4, 3)), zorder=1)
        for i, (info, model, _lab, kind) in enumerate(FIGROWS):
            r = pick(R, data, info, model)
            mk, col, face = STYLE[kind]
            ax.errorbar(r["sd"], i, xerr=[[r["sd"] - r["sd_lo"]], [r["sd_hi"] - r["sd"]]], fmt=mk, ms=5, mfc=face, mec=col, mew=1.0, ecolor=col,
                        elinewidth=1.0, capsize=2, zorder=3)
        ax.set_title(title.replace("\\'a", "\u00e1"))
        ax.set_xlim(2, 10)
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.grid(axis="x", color="#E6E6E6", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("SD of the error (ml kg$^{-1}$ min$^{-1}$)")
        ax.text(-0.03, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="right")
    axs[0].set_yticks(range(len(FIGROWS)), [r[2] for r in FIGROWS])
    axs[0].set_ylim(len(FIGROWS) - 0.4, -0.6)
    handles = [Line2D([], [], marker="s", ls="none", mfc="white", mec=grey, mew=1.0, ms=5, label="No training"),
               Line2D([], [], marker="o", ls="none", color=STYLE["watch"][1], ms=5, label="Trained, with what a watch has"),
               Line2D([], [], marker="^", ls="none", color=STYLE["max"][1], ms=5, label="Trained, needs an all-out test"),
               Line2D([], [], marker="D", ls="none", color=STYLE["gas"][1], ms=5, label="Trained, needs gas analysis"),
               Line2D([], [], ls=(0, (4, 3)), color=grey, lw=0.7, label="Level of the classic estimate"),
               Line2D([], [], marker="|", ls="-", color=grey, ms=6, lw=1.0, label="95 % interval, athletes resampled")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=7, handletextpad=0.4, columnspacing=1.6)
    return fig
