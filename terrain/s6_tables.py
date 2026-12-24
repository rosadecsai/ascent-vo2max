"""Numbers and tables of the article, written as LaTeX from the result files.

    TERRAIN_OUT=/path/to/out TERRAIN_TEX=/path/to/paper python s6_tables.py

Writes <TERRAIN_TEX>/numbers.tex (one macro per number quoted in the text) and
<TERRAIN_TEX>/tables/*.tex.  Nothing is computed here beyond rounding and formatting.
"""
import json
import os

import numpy as np
import pandas as pd

import lab_ceiling_report as trained

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain"))
TEX = os.environ.get("TERRAIN_TEX", os.path.join(ROOT, "report", "terrain"))
F, LABO = os.path.join(OUT, "field"), os.path.join(OUT, "lab")
BINS = ["8-15", "15-25", "25-40", ">40"]
BINTEX = ["8--15", "15--25", "25--40", "$\\geq$40"]
BC = dict(zip(BINS, "ABCD"))
EST = ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap"]
EC = {"G_flat": "Cla", "G_trail": "Tra", "G_trail_nodesc": "Nod", "G_trail_hrgap": "Hrg"}
NAME = {"G_flat": "Classic", "G_trail": "Trail", "G_trail_nodesc": "No-descent", "G_trail_hrgap": "HR-GAP"}
SC = {"all": "All", "design": "Des", "nocap": "Noc", "others": "Oth"}
ROB = {"common": "Com", "similar": "Sim", "nolabels": "Nol", "nodup": "Nod", "win15": "Wa", "win60": "Wb", "win90": "Wc",
       "spacing_fine": "Fin", "spacing_coarse": "Coa", "rest45": "Ra", "rest65": "Rb", "maxm10": "Ma", "maxp10": "Mb",
       "maxm10r": "Mar", "maxp10r": "Mbr", "male": "Men", "female": "Wom"}
MACROS = {}


def setcode(label):
    if label in SC:
        return SC[label]
    base, rest = label.split("_", 1)
    return SC[base] + ROB[rest]


def num(x, d=1):
    """Signed number with a typographic minus; -0.0 is written 0.0."""
    s = f"{abs(x):.{d}f}"
    return ("$-$" if (x < 0 and float(s) != 0) else "") + s


def integer(n):
    n = int(round(n))
    s = f"{n:,}".replace(",", "\\,")
    return s if n >= 10000 else str(n)


def M(name, value):
    assert name.isalpha(), name
    assert name not in MACROS or MACROS[name] == str(value), (name, MACROS.get(name), value)
    MACROS[name] = str(value)


def interval(lo, hi, d=1):
    return f"{num(lo, d)} to {num(hi, d)}"


def interval_abs(lo, hi, d=1):
    """Interval of the size of a negative difference: |hi| to |lo| (only when both are negative)."""
    if lo < 0 and hi < 0:
        return f"{abs(hi):.{d}f} to {abs(lo):.{d}f}"
    return interval(lo, hi, d)


def cell(r, d=1):
    return f"{num(r.trim, d)} [{num(r.lo, d)}, {num(r.hi, d)}]"


def write(name, lines):
    os.makedirs(os.path.join(TEX, "tables"), exist_ok=True)
    with open(os.path.join(TEX, "tables", name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    g = pd.read_csv(os.path.join(F, "gaps.csv"))
    g[["analysis", "estimator"]] = g.label.str.split("|", expand=True)
    sets = pd.read_csv(os.path.join(F, "sets.csv"))
    J = json.load(open(os.path.join(F, "summary.json")))
    sl = pd.read_csv(os.path.join(F, "slopes.csv"))
    ind = pd.read_csv(os.path.join(F, "individual.csv"))
    pa = pd.read_csv(os.path.join(F, "paired.csv"))
    det = pd.read_csv(os.path.join(F, "detrended.csv"))
    gb = pd.read_csv(os.path.join(F, "grade_bins.csv"))
    ctl = pd.read_csv(os.path.join(F, "control_flat.csv"))
    dec = pd.read_csv(os.path.join(F, "decimation.csv"))
    decj = json.load(open(os.path.join(F, "decimation.json")))
    cov = pd.read_csv(os.path.join(F, "coverage.csv"))
    cr = pd.read_csv(os.path.join(F, "compare_runs.csv"))
    cu = pd.read_csv(os.path.join(F, "compare_runners.csv"))
    flow = pd.read_csv(os.path.join(F, "flow.csv"))
    bd = pd.read_csv(os.path.join(F, "bins_descriptive.csv"))

    # ---- differences by class ----------------------------------------------------------------
    for r in g.itertuples():
        k = "G" + setcode(r.analysis) + EC[r.estimator] + BC[r.bin]
        M(k, num(r.trim))
        M(k + "abs", f"{abs(r.trim):.1f}")
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "ciabs", interval_abs(r.lo, r.hi))
        M(k + "n", integer(r.n_runners))
        M(k + "r", integer(r.n_runs))
    for an in ("all", "design"):
        for e in ("G_flat", "G_trail_hrgap"):
            for b in ("25-40", ">40"):
                x = g[g.analysis.str.startswith(an) & ~g.analysis.str.contains("male") & (g.estimator == e) & (g.bin == b)]
                vals, count = x.trim.values, x.analysis.nunique()
                if an == "all":                      # the row with the altitude correction swapped
                    gx_ = pd.read_csv(os.path.join(F, "gaps_extra.csv"))
                    vals = np.r_[vals, gx_[(gx_.estimator == {"G_flat": "G_flat_alt", "G_trail_hrgap": "G_trail_hrgap_noalt"}[e]) & (gx_.bin == b)].trim.values]
                    count += 1
                M(f"Rob{SC[an]}{EC[e]}{BC[b]}min", num(vals.min()))
                M(f"Rob{SC[an]}{EC[e]}{BC[b]}max", num(vals.max()))
                M(f"Rob{SC[an]}{EC[e]}{BC[b]}minabs", f"{abs(vals.max()):.1f}" if vals.max() < 0 else num(vals.max()))
                M(f"Rob{SC[an]}{EC[e]}{BC[b]}maxabs", f"{abs(vals.min()):.1f}")
                M(f"Rob{SC[an]}count", integer(count))

    # ---- sets, participants, flow -------------------------------------------------------------
    for r in sets[sets.estimator == "G_flat"].itertuples():
        s = SC[r.label]
        for nm, v in (("Runs", r.runs_total), ("Runners", r.runners_total), ("Flat", r.flat_runs), ("FlatEst", r.flat_with_estimate),
                      ("Non", r.nonflat_runs), ("NonEst", r.nonflat_with_estimate), ("NonEstRunners", r.runners_with_nonflat_estimate),
                      ("Paired", r.paired_runs), ("PairedRunners", r.paired_runners), ("CompUsed", r.flat_comparators_used),
                      ("InComparison", r.paired_runs + r.flat_comparators_used)):
            M("N" + s + nm, integer(v))
        M("N" + s + "PairedPct", f"{r.paired_pct:.0f}")
        M("N" + s + "UnpairedPct", f"{100 - r.paired_pct:.0f}")
        M("N" + s + "Unpaired", integer(r.nonflat_with_estimate - r.paired_runs))
        M("N" + s + "NonEstPct", f"{r.nonflat_with_estimate / r.nonflat_runs * 100:.0f}")
        M("N" + s + "NcompMed", f"{r.ncomp_med:.0f}")
        M("N" + s + "NcompQa", f"{r.ncomp_q1:.0f}")
        M("N" + s + "NcompQb", f"{r.ncomp_q3:.0f}")
        M("N" + s + "DtMed", f"{r.dt_med:.0f}")
        M("N" + s + "OneCompPct", f"{r.one_comp_pct:.0f}")
    for fr, p in J["participants"].items():
        s = SC[fr]
        for nm, v in (("Men", p["male"]), ("Women", p["female"]), ("SexUnknown", p["unknown"]), ("FlatRuns", p["flat"]), ("MidRuns", p["mid"]),
                      ("HillyRuns", p["hilly"]), ("SteepRuns", p["steep"]), ("YearMin", p["year_min"]), ("YearMax", p["year_max"]),
                      ("HrCap", p["hrmax_at_cap"]), ("HrFloor", p["hrmax_at_floor"]), ("Orienteering", p["orienteering"])):
            M("Q" + s + nm, integer(v))
        for nm, v, d in (("RunsMed", p["runs_med"], 0), ("RunsQa", p["runs_q1"], 0), ("RunsQb", p["runs_q3"], 0), ("SpanMed", p["span_med_days"], 0),
                         ("DurMed", p["dur_med"], 0), ("DurQa", p["dur_q1"], 0), ("DurQb", p["dur_q3"], 0), ("DistMed", p["dist_med"], 1),
                         ("SpeedMed", p["v_med"], 2), ("HrMed", p["hrmax_med"], 0), ("HrQa", p["hrmax_q1"], 0), ("HrQb", p["hrmax_q3"], 0),
                         ("SpacingMed", p["spacing_med"], 1), ("YearsShare", p["share_2013_2015"], 0)):
            M("Q" + s + nm, f"{v:.{d}f}")
        M("Q" + s + "MenPct", f"{p['male'] / p['n'] * 100:.0f}")
    rg = J["runner_groups"]
    for nm, v in (("InAll", rg["in_all"]), ("NotInAll", rg["not_in_all"]), ("WomenInAll", rg["female_in_all"]), ("MenInAll", rg["male_in_all"]),
                  ("OthersInAll", rg["others_in_all"]), ("WomenDesign", rg["female_design"]), ("WomenOthers", rg["female_others"])):
        M("Rg" + nm, integer(v))
    for fr in ("design", "all"):
        d = J["duplicates"][fr]
        M("Dup" + SC[fr] + "Repeats", integer(d["records"] - d["distinct"]))
        M("Dup" + SC[fr] + "Pct", f"{(d['records'] - d['distinct']) / d['records'] * 100:.1f}")
    names = "ABCDEFGHIJK"
    for k, r in enumerate(flow.itertuples()):
        M("Flow" + names[k] + "runs", integer(r.runs))
        M("Flow" + names[k] + "runners", integer(r.runners))
        if k and k < 9:
            M("Flow" + names[k] + "removed", integer(r.removed))
    M("FlowQualityRemoved", integer(flow.runs[0] - flow.runs[8]))
    M("FlowQualityKeptPct", f"{flow.runs[8] / flow.runs[0] * 100:.0f}")
    M("FlowAltRemoved", integer(flow.runs[4] - flow.runs[8]))
    for an in ("all", "design"):
        c = cov[(cov.label == an) & (cov.estimator == "G_flat")].set_index("bin")
        for b in ["flat"] + BINS:
            M("Cov" + SC[an] + ("Flat" if b == "flat" else BC[b]), f"{c.loc[b, 'valid_pct']:.0f}")
            M("Cov" + SC[an] + ("Flat" if b == "flat" else BC[b]) + "runs", integer(c.loc[b, "runs"]))
            M("Cov" + SC[an] + ("Flat" if b == "flat" else BC[b]) + "runners", integer(c.loc[b, "runners"]))
        cn = cov[(cov.label == an) & (cov.estimator == "G_trail_nodesc")].set_index("bin")
        M("Cov" + SC[an] + "NodD", f"{cn.loc['>40', 'valid_pct']:.0f}")
    for an in ("all", "design"):
        x = bd[bd.label == an].set_index("bin")
        for b in ["flat"] + BINS:
            k = "Bd" + SC[an] + ("Flat" if b == "flat" else BC[b])
            M(k + "dur", f"{x.loc[b, 'dur_med']:.0f}")
            M(k + "speed", f"{x.loc[b, 'v_med']:.2f}")
            M(k + "int", f"{x.loc[b, 'int_med']:.2f}")
            M(k + "spacing", f"{x.loc[b, 'spacing_med']:.1f}")
            M(k + "climb", f"{x.loc[b, 'c_med']:.0f}")
    for fr in ("all", "design", "others"):
        for e in EST:
            M("Noise" + SC[fr] + EC[e], f"{J['noise'][fr][e]['session_sd']:.1f}")

    # ---- slopes, paired, individual, detrended, grade bins, controls ----------------------------
    for r in sl.itertuples():
        k = {"slope": "S", "slope_int": "Si", "per_hour": "Sh"}[r.quantity] + SC[r.label] + EC[r.estimator]
        M(k, num(r.mean, 2))
        M(k + "abs", f"{abs(r.mean):.2f}")
        M(k + "ci", interval(r.lo, r.hi, 2))
        M(k + "ciabs", interval_abs(r.lo, r.hi, 2))
        M(k + "n", integer(r.n))
        M(k + "neg", f"{r.frac_neg:.0f}")
    for r in pa.itertuples():
        k = "P" + SC[r.frame] + EC[r.a] + EC[r.b] + BC[r.bin]
        M(k, num(r.trim))
        M(k + "abs", f"{abs(r.trim):.1f}")
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "ciabs", interval_abs(r.lo, r.hi))
        M(k + "frac", f"{r.frac_a_lower:.0f}")
        M(k + "n", integer(r.n_runners))
    for r in ind.itertuples():
        k = "I" + SC[r.label] + EC[r.estimator] + BC[r.bin]
        for nm, v, d in (("neg", r.frac_neg, 0), ("low", r.frac_below_1met, 0), ("high", r.frac_above_1met, 0), ("tau", r.tau, 1),
                         ("sdw", r.sd_within, 1), ("sdobs", r.sd_observed, 1), ("signeg", r.frac_sig_neg, 0), ("sigpos", r.frac_sig_pos, 0)):
            M(k + nm, f"{v:.{d}f}")
        for nm, v in (("med", r.median), ("qa", r.q25), ("qb", r.q75), ("pilo", r.pi_lo), ("pihi", r.pi_hi), ("pa", r.p2_5), ("pb", r.p97_5),
                      ("runlo", r.run_pi_lo), ("runhi", r.run_pi_hi)):
            M(k + nm, num(v))
        M(k + "n", integer(r.n_runners))
        M(k + "nfive", integer(r.n_runners_5runs))
    for r in det.itertuples():
        k = "D" + SC[r.label] + EC[r.estimator] + {"paired": "P", "unpaired": "U", "both": "B"}[r.subset] + BC[r.bin]
        M(k, num(r.trim))
        M(k + "abs", f"{abs(r.trim):.1f}")
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "ciabs", interval_abs(r.lo, r.hi))
        M(k + "n", integer(r.n_runners))
        M(k + "r", integer(r.n_runs))
    GC = {"steep_down": "Sd", "down": "Dn", "level": "Lv", "up": "Up", "steep_up": "Su"}
    for r in gb.itertuples():
        if r.climbing == ">8":
            continue
        k = ("B" if r.windows.startswith("after") else "Bw") + SC[r.label] + EC[r.estimator] + ("Hi" if r.climbing == ">=25" else "Lo") + GC[r.grade]
        M(k, num(r.trim))
        M(k + "abs", f"{abs(r.trim):.1f}")
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "n", integer(r.n_runners))
    for r in ctl.itertuples():
        k = "Cf" + SC[r.label] + EC[r.estimator] + {"0-8": "All", "0-4": "Lo", "4-8": "Hi"}[r.climbing]
        M(k, num(r.trim, 2))
        M(k + "ci", interval(r.lo, r.hi, 2))
        M(k + "n", integer(r.n_runners))
        M(k + "r", integer(r.n_runs))
    low = dec[dec.bin != ">40"]
    M("DecRuns", integer(decj["runs_fine"]))
    M("DecRunners", integer(decj["runners_fine"]))
    M("DecMaxChange", f"{np.abs(low[['change_2', 'change_3']].values).max():.2f}")
    M("DecDurMax", f"{decj['dur_max_min']:.0f}")
    for k in ("1", "2", "3"):
        M("DecSpacing" + "ABC"[int(k) - 1], f"{decj['spacing_med'][k]:.0f}")
    top = dec[dec.bin == ">40"].iloc[0]
    M("DecTopRunners", integer(top.n_runners))
    M("DecTopRuns", integer(top.n_runs))

    # ---- included against excluded ---------------------------------------------------------------
    def cmp(frame, comparison, variable, binv="any"):
        x = frame[(frame.comparison == comparison) & (frame.variable == variable)]
        if "bin" in frame:
            x = x[x.bin == binv]
        return x.iloc[0]
    for an in ("all", "design"):
        c1 = f"{an}: runs with climbing and an estimate"
        for b in ["any"] + BINS:
            for var, code, d in (("duration (min)", "Dur", 0), ("climbing (m/km)", "Climb", 1), ("mean speed (m/s)", "Speed", 2),
                                 ("classic estimate", "Est", 1), ("median HR as fraction of HR reserve", "Int", 2), ("year", "Year", 1)):
                r = cmp(cr, c1, var, b)
                k = "Cr" + SC[an] + ("Any" if b == "any" else BC[b]) + code
                M(k + "with", f"{r.med_a:.{d}f}")
                M(k + "without", f"{r.med_b:.{d}f}")
                M(k + "smd", num(r.smd, 2))
        c2 = f"{an}: runs with climbing"
        for var, code, d in (("duration (min)", "Dur", 0), ("climbing (m/km)", "Climb", 1), ("mean speed (m/s)", "Speed", 2),
                             ("median HR as fraction of HR reserve", "Int", 2)):
            r = cmp(cr, c2, var)
            k = "Ce" + SC[an] + code
            M(k + "with", f"{r.med_a:.{d}f}")
            M(k + "without", f"{r.med_b:.{d}f}")
            if code == "Int":
                M(k + "withpct", f"{r.med_a * 100:.0f}")
                M(k + "withoutpct", f"{r.med_b * 100:.0f}")
            M(k + "smd", num(r.smd, 2))
            M("Ce" + SC[an] + "nwith", integer(r.n_a))
            M("Ce" + SC[an] + "nwithout", integer(r.n_b))
    half = len(cu) // 2
    for part, code in ((cu.iloc[:half], "Cd"), (cu.iloc[half:], "Ca")):
        for var, vc, d in (("valid runs per runner", "Runs", 0), ("flat runs (%)", "FlatPct", 0), ("hilly runs (%)", "HillyPct", 0),
                           ("median duration (min)", "Dur", 0), ("median speed (m/s)", "Speed", 2), ("HRmax anchor (bpm)", "Hr", 0),
                           ("days between first and last run", "Span", 0), ("classic estimate on flat runs", "Est", 1)):
            r = part[part.variable == vc if False else part.variable == var].iloc[0]
            M(code + vc + "in", f"{r.med_a:.{d}f}")
            M(code + vc + "out", f"{r.med_b:.{d}f}")
            M(code + vc + "smd", num(r.smd, 2))

    # ---- laboratory --------------------------------------------------------------------------------
    for tag, pre in (("dublin", "Dub"), ("malaga", "Mal")):
        js = json.load(open(os.path.join(LABO, tag + "_summary.json")))
        ag = pd.read_csv(os.path.join(LABO, tag + "_agreement.csv"))
        fa = pd.read_csv(os.path.join(LABO, tag + "_factors.csv"))
        M(pre + "Tests", integer(js["tests_used"]))
        M(pre + "TestsAll", integer(js.get("tests_running", js.get("tests"))))
        M(pre + "Athletes", integer(js["athletes"]))
        M(pre + "Men", integer(js["men"]))
        M(pre + "Women", integer(js["women"]))
        M(pre + "AgeMed", f"{js['age_med']:.0f}")
        M(pre + "AgeQa", f"{js['age_q1']:.0f}")
        M(pre + "AgeQb", f"{js['age_q3']:.0f}")
        M(pre + "VoMean", f"{js['vo2max_mean']:.1f}")
        M(pre + "VoSd", f"{js['vo2max_sd']:.1f}")
        M(pre + "VoMin", f"{js['vo2max_min']:.0f}")
        M(pre + "VoMax", f"{js['vo2max_max']:.0f}")
        M(pre + "HrMean", f"{js['hrmax_mean']:.0f}")
        for nm, key in (("Kmed", "K_med"), ("Kqa", "K_q1"), ("Kqb", "K_q3"), ("Emed", "E_med"), ("Eqa", "E_q1"), ("Eqb", "E_q3"),
                        ("Kpa", "K_p2_5"), ("Kpb", "K_p97_5"), ("Epa", "E_p2_5"), ("Epb", "E_p97_5")):
            M(pre + nm, f"{js['hrr'][key]:.2f}")
        M(pre + "KwithinFive", f"{js['hrr']['share_K_within_5']:.0f}")
        M(pre + "KwithinTen", f"{js['hrr']['share_K_within_10']:.0f}")
        M(pre + "EwithinTen", f"{js['hrr']['share_E_within_10']:.0f}")
        M(pre + "PointsDiff", f"{abs(js['hrr']['points_diff_mean']):.1f}")
        M(pre + "PointsSd", f"{js['hrr']['points_diff_sd']:.1f}")
        M(pre + "SdError", f"{js['what_if']['sd_error']:.1f}")
        M(pre + "SdCostKnown", f"{js['what_if']['sd_if_cost_known']:.1f}")
        M(pre + "SdReserveExact", f"{js['what_if']['sd_if_reserve_exact']:.1f}")
        for r in ag.itertuples():
            lab = {"all": "All", "men": "Men", "women": "Wom", "one test per athlete": "One", "age 18-39": "Young", "age 40 or more": "Old",
                   "peak RER 1.10 or more": "Rer"}[r.label]
            est = {"yhat": "", "yhat_lag": "Lag", "yhat_rest45": "Ra", "yhat_rest65": "Rb", "yhat_restpre": "Rp", "yhat_first": "First",
                   "yhat_last": "Last"}[r.estimate]
            k = pre + "Ag" + lab + est
            M(k + "bias", num(r.bias))
            M(k + "biasci", interval(r.bias_lo, r.bias_hi))
            M(k + "sd", f"{r.sd:.1f}")
            M(k + "loa", interval(r.loa_lo, r.loa_hi))
            M(k + "mae", f"{r.mae:.1f}")
            M(k + "mape", f"{r.mape:.0f}")
            M(k + "r", f"{r.r:.2f}")
            M(k + "within", f"{r.within_3_5:.0f}")
            M(k + "slope", num(r.prop_slope, 2))
            M(k + "n", integer(r.n_tests))
            M(k + "athletes", integer(r.n_athletes))
        for r in fa.itertuples():
            lab = {"all": "All", "men": "Men", "women": "Wom", "one test per athlete": "One"}[r.label]
            k = pre + "Fa" + lab
            M(k + "sdE", f"{r.sd_logE * 100:.0f}")
            M(k + "sdK", f"{r.sd_logK * 100:.0f}")
            M(k + "sdT", f"{r.sd_total * 100:.0f}")
            M(k + "sdEci", f"{r.sd_logE_lo * 100:.0f} to {r.sd_logE_hi * 100:.0f}")
            M(k + "sdKci", f"{r.sd_logK_lo * 100:.0f} to {r.sd_logK_hi * 100:.0f}")
            M(k + "gE", f"{r.gmean_E:.2f}")
            M(k + "gK", f"{r.gmean_K:.2f}")
            M(k + "gEpct", f"{(r.gmean_E - 1) * 100:.0f}")
            M(k + "gKpct", f"{(1 - r.gmean_K) * 100:.0f}")
            M(k + "shareE", f"{r.var_share_E * 100:.0f}")
            M(k + "shareK", f"{r.var_share_K * 100:.0f}")
            M(k + "bvo", f"{r.b_vo2max:.2f}")
            M(k + "bvoci", f"{r.b_vo2max_lo:.2f} to {r.b_vo2max_hi:.2f}")
            M(k + "bcost", num(r.b_cost, 2))
            M(k + "bcostci", interval(r.b_cost_lo, r.b_cost_hi, 2))
            M(k + "rsq", f"{r.r2:.2f}")
            M(k + "rvo", f"{r.r_est_vo2max:.2f}")
            M(k + "rvvo", f"{r.r_est_vvo2max:.2f}")
            M(k + "rvpeak", f"{r.r_est_vpeak:.2f}")
            M(k + "rdiffci", f"{r.r_diff_lo:.2f} to {r.r_diff_hi:.2f}")
            M(k + "rvocost", f"{r.r_vo2max_cost:.2f}")
            M(k + "cost", f"{r.cost_mean:.3f}")
            M(k + "costcv", f"{r.cost_cv:.0f}")
        if tag == "dublin":
            M("DubStagesMed", f"{js['stages_valid_med']:.0f}")
            M("DubStagesTotal", integer(js["stages_valid_total"]))
            M("DubSpeedMin", f"{js['speed_min']:.0f}")
            M("DubSpeedMax", f"{js['speed_max']:.0f}")
            M("DubExcluded", integer(js["tests_running"] - js["tests_used"]))
            M("DubTestsMax", integer(js["tests_per_athlete_max"]))
            M("DubSlopeMed", f"{js['hrr']['slope_med']:.2f}")
        else:
            M("MalWindowsMed", f"{js['windows_valid_med']:.0f}")
            M("MalRamp", f"{js['ramp_med']:.1f}")
            M("MalDuration", f"{js['duration_med']:.0f}")
            M("MalRerShare", f"{js['share_rer_1_10']:.0f}")
            M("MalAgeMax", f"{js['age_max']:.0f}")
            for key, nm in (("younger than 18", "ExYoung"), ("fewer than 6 valid windows", "ExWindows"), ("no gas exchange or heart rate", "ExGas")):
                M("Mal" + nm, integer(js["excluded"].get(key, 0)))
            M("MalExOther", integer(sum(v for k2, v in js["excluded"].items()
                                        if k2 not in ("younger than 18", "fewer than 6 valid windows", "no gas exchange or heart rate"))))
    bk = pd.read_csv(os.path.join(LABO, "brillkram_summary.csv"))
    bj = json.load(open(os.path.join(LABO, "brillkram_summary.json")))
    DG = {0: "Z", 5: "A", 10: "B", 15: "C"}
    for r in bk.itertuples():
        q = r.quantity
        if q.endswith("(absolute)"):
            k = "BkAbs" + {"E_classic": "Cla", "E_trail": "Tra", "E_acsm": "Acsm", "E_walk": "Walk"}[q.split()[0]]
        elif q.startswith("cost part"):
            k = "BkCost" + {"classic": "Cla", "trail": "Tra", "acsm": "Acsm", "walk": "Walk"}[q.split(", ")[1]]
        elif q.startswith("estimate"):
            p = q.split(", ")
            k = "BkEst" + {"classic": "Cla", "trail": "Tra", "acsm": "Acsm", "walk": "Walk"}[p[1]] + {"45": "Ra", "55": "", "65": "Rb"}[p[2].split()[1]]
        else:
            k = "BkRes" + {"45": "Ra", "55": "", "65": "Rb"}[q.split()[-1]]
        k += r.gait + DG[int(r.deg)]
        M(k, num(r.pct, 0))
        M(k + "abs", f"{abs(r.pct):.0f}")
        M(k + "ci", interval(r.lo, r.hi, 0))
        M(k + "ciabs", interval_abs(r.lo, r.hi, 0))
    M("BkTrials", integer(bj["trials"]))
    M("BkSubjects", integer(bj["subjects"]))
    for deg in ("0", "5", "10", "15"):
        M("BkGrade" + DG[int(deg)], f"{bj['grades_pct'][deg]:.1f}")
        M("BkVo" + DG[int(deg)], f"{bj['vo2_by_incline_run'][deg][0]:.0f}")
        M("BkHr" + DG[int(deg)], f"{bj['hr_by_incline_run'][deg][0]:.0f}")
        M("BkSpeedLo" + DG[int(deg)], f"{bj['speed_by_incline'][deg][0]:.1f}")
        M("BkSpeedHi" + DG[int(deg)], f"{bj['speed_by_incline'][deg][1]:.1f}")
        h = bj["hr_at_equal_vo2"]["resid_" + deg]
        M("BkResid" + DG[int(deg)], num(h["mean"]))
        M("BkResid" + DG[int(deg)] + "ci", interval(h["lo"], h["hi"]))
    M("BkLineRsq", f"{bj['hr_at_equal_vo2']['r2_line_run']['mean']:.2f}")
    wr = pd.read_csv(os.path.join(LABO, "brillkram_walk_run.csv"))
    for r in wr.itertuples():
        k = "BkWr" + DG[int(r.deg)]
        M(k, num(r.walk_over_run_pct))
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "model", num(r.minetti_walk_over_run_pct, 0))
        M(k + "hr", num(r.d_hr))
    M("BkWrMaxAbs", f"{wr.walk_over_run_pct.abs().max():.1f}")

    # ---- a few derived numbers quoted in the text ------------------------------------------------
    dj = json.load(open(os.path.join(LABO, "dublin_summary.json")))
    mj = json.load(open(os.path.join(LABO, "malaga_summary.json")))
    M("LabLevelTests", integer(dj["tests_used"] + mj["tests_used"]))
    M("LabLevelAthletes", integer(dj["athletes"] + mj["athletes"]))
    ga = g[g.analysis == "all"].set_index(["estimator", "bin"]).trim
    for b_ in ("25-40", ">40"):
        for e in ("G_trail", "G_trail_hrgap"):
            M("Red" + EC[e] + BC[b_], f"{(1 - ga[(e, b_)] / ga[('G_flat', b_)]) * 100:.0f}")
    rl = pd.read_csv(os.path.join(F, "runner_level.csv"))
    x = rl[(rl.label == "all") & (rl.estimator == "G_flat")]
    M("RunnerLevelOneRunPct", f"{(x.n == 1).mean() * 100:.0f}")
    M("FlatControlMaxAbs", f"{ctl[(ctl.label == 'all') & (ctl.climbing == '4-8')].trim.abs().max():.2f}")

    # ---- checks of s7_checks.py ---------------------------------------------------------------------
    ck = lambda n: pd.read_csv(os.path.join(F, n))
    tau = ck("checks_tau.csv")
    for r in tau.itertuples():
        k = "T" + SC[r.label] + EC[r.estimator] + BC[r.bin] + ("five" if r.min_runs == 5 else "any")
        M(k + "n", integer(r.n_runners))
        M(k + "tau", f"{r.tau:.1f}")
        M(k + "sdobs", f"{r.sd_observed:.1f}")
        M(k + "se", f"{r.se_mean:.1f}")
        M(k + "onepct", f"{r.one_run_pct:.0f}")
        M(k + "low", f"{r.frac_below_1met:.0f}")
        M(k + "high", f"{r.frac_above_1met:.0f}")
    pl = ck("checks_placebo.csv")
    for r in pl.itertuples():
        k = "Pl" + EC[r.estimator] + BC[r.bin]
        M(k, num(r.trim, 2))
        M(k + "tau", f"{r.tau:.1f}")
        M(k + "taumax", f"{r.tau_p97_5:.1f}")
        M(k + "sdobs", f"{r.sd_observed:.1f}")
        M(k + "low", f"{r.frac_below_1met:.0f}")
        M(k + "high", f"{r.frac_above_1met:.0f}")
        M(k + "neg", f"{r.frac_neg:.0f}")
        M(k + "n", integer(r.n_runners))
    M("PlDraws", integer(pl.draws.max()))
    M("PlMaxAbs", f"{pl.trim.abs().max():.2f}")
    rb = ck("checks_runner_boot.csv")
    for r in rb.itertuples():
        k = "Rb" + SC[r.label] + EC[r.estimator] + BC[r.bin]
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "ciabs", interval_abs(r.lo, r.hi))
    fl = ck("checks_flat_low.csv")
    for r in fl.itertuples():
        k = "Fl" + SC[r.label] + EC[r.estimator]
        M(k, num(r.trim, 2))
        M(k + "abs", f"{abs(r.trim):.2f}")
        M(k + "ci", interval(r.lo, r.hi, 2))
        M(k + "ciabs", interval_abs(r.lo, r.hi, 2))
        M(k + "n", integer(r.n_runners))
        M(k + "r", integer(r.n_runs))
        M(k + "ctar", f"{r.climbing_target:.1f}")
        M(k + "ccomp", f"{r.climbing_comparators:.1f}")
    al = ck("checks_altitude.csv").set_index("bin")
    for b in ["flat"] + BINS:
        k = "Alt" + ("Flat" if b == "flat" else BC[b])
        M(k + "med", integer(al.loc[b, "alt_med"]))
        M(k + "qa", integer(al.loc[b, "alt_q1"]))
        M(k + "qb", integer(al.loc[b, "alt_q3"]))
        M(k + "high", f"{al.loc[b, 'above_1000_pct']:.0f}")
        if b != "flat":
            d_ = al.loc[b + " minus comparators"]
            M(k + "diff", num(d_.alt_med, 0))
            M(k + "diffqa", num(d_.alt_q1, 0))
            M(k + "diffqb", num(d_.alt_q3, 0))
    gx = ck("gaps_extra.csv")
    for r in gx.itertuples():
        k = "Gx" + {"G_flat_alt": "ClaAlt", "G_trail_hrgap_noalt": "HrgNoalt"}[r.estimator] + BC[r.bin]
        M(k, num(r.trim))
        M(k + "abs", f"{abs(r.trim):.1f}")
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "ciabs", interval_abs(r.lo, r.hi))
        M(k + "n", integer(r.n_runners))
    wn = ck("checks_windows.csv")
    GC2 = {"steep_down": "Sd", "down": "Dn", "level": "Lv", "up": "Up", "steep_up": "Su"}
    for r in wn.itertuples():
        k = "Wn" + {"flat": "Flat", "8-25": "Lo", ">=25": "Hi"}[r.climbing] + GC2[r.grade]
        M(k + "n", integer(r.windows))
        for nm, v in (("valid", r.valid_pct), ("lowhr", r.low_hr_pct), ("slow", r.slow_pct), ("walk", r.walking_label_pct), ("unsteady", r.not_steady_pct),
                      ("hrvalid", r.hr_frac_valid), ("hrall", r.hr_frac_all)):
            M(k + nm, f"{v:.0f}")
        M(k + "speedvalid", f"{r.speed_valid:.2f}")
        M(k + "speedall", f"{r.speed_all:.2f}")
    cg = ck("checks_grade.csv")
    VC = {"hr60": "Hra", "hr80": "Hrb", "stay120": "Sta", "stay180": "Stb", "smooth": "Smo", "rough": "Rou"}
    for r in cg.itertuples():
        k = "Bv" + VC[r.variant] + EC[r.estimator] + ("Hi" if r.climbing == ">=25" else "Lo") + GC2[r.grade]
        M(k, num(r.trim))
        M(k + "abs", f"{abs(r.trim):.1f}")
        M(k + "ci", interval(r.lo, r.hi))
        M(k + "n", integer(r.n_runners))
    M("RoughQa", f"{cg.roughness_q1.iloc[0]:.2f}")
    M("RoughQb", f"{cg.roughness_q2.iloc[0]:.2f}")
    sm = pd.read_csv(os.path.join(F, "slopes.csv"))
    for r in sm.itertuples():
        k = {"slope": "S", "slope_int": "Si", "per_hour": "Sh"}[r.quantity] + SC[r.label] + EC[r.estimator]
        M(k + "med", num(r.median, 2))
        M(k + "medabs", f"{abs(r.median):.2f}")
    # ---- further numbers from the main result files ------------------------------------------------
    gall = g[g.analysis == "all"].set_index(["estimator", "bin"])
    goth = g[g.analysis == "others"].set_index(["estimator", "bin"])
    M("TopRunsOriginalRunners", integer(gall.loc[("G_flat", ">40"), "n_runs"] - goth.loc[("G_flat", ">40"), "n_runs"]))
    du = det[(det.label == "all") & (det.estimator == "G_flat") & (det.subset == "unpaired")]
    M("DetUnpairedCovered", integer(du.n_runs.sum()))
    M("DetUnpairedCoveredPct", f"{du.n_runs.sum() / (sets[(sets.estimator == 'G_flat') & (sets.label == 'all')].iloc[0].nonflat_with_estimate - sets[(sets.estimator == 'G_flat') & (sets.label == 'all')].iloc[0].paired_runs) * 100:.0f}")
    M("OriginalRunnersOtherRuns", integer(flow.runs[9] - flow.runs[10]))
    M("FlowImbalanceRemoved", integer(flow.removed[7]))
    M("FlowAltOtherRemoved", integer(flow.removed[5] + flow.removed[6] + flow.removed[8]))
    for nm, key in (("A", "70-80"), ("B", "80-90"), ("C", "90-100")):
        M("DubBand" + nm + "E", f"{dj['hrr']['by_band'][key]['E_mean']:.2f}")
        M("DubBand" + nm + "K", f"{dj['hrr']['by_band'][key]['K_mean']:.2f}")
    pdg = bj["hr_at_equal_vo2"]["per_degree_run"]
    M("BkPerDegRun", f"{pdg['mean']:.1f}")
    M("BkPerDegRunci", f"{pdg['lo']:.1f} to {pdg['hi']:.1f}")

    def minetti(i):                # cost of running of Minetti et al. (2002), J/kg/m
        return 155.4 * i**5 - 30.4 * i**4 - 43.3 * i**3 + 46.3 * i**2 + 19.5 * i + 3.6
    M("MinettiDownA", f"{minetti(-0.09) / minetti(0.0):.2f}")
    M("MinettiDownB", f"{minetti(-0.18) / minetti(0.0):.2f}")

    # ---- trained estimators (lab_ceiling.py) --------------------------------------------------------
    trained.macros(M, num, integer, interval, LABO)

    os.makedirs(TEX, exist_ok=True)
    with open(os.path.join(TEX, "numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% generated by terrain/s6_tables.py from the result files; do not edit\n")
        for k in sorted(MACROS):
            f.write(f"\\newcommand{{\\{k}}}{{{MACROS[k]}}}\n")
    print(len(MACROS), "macros")

    # =============================== tables ====================================================
    gi = g.set_index(["analysis", "estimator", "bin"])

    def row(an, e, d=1):
        return [cell(gi.loc[(an, e, b)], d) if (an, e, b) in gi.index else "--" for b in BINS]

    def nrow(an, e):
        return [f"{integer(gi.loc[(an, e, b)].n_runners)} ({integer(gi.loc[(an, e, b)].n_runs)})" if (an, e, b) in gi.index else "--" for b in BINS]

    def slope_cell(an, e):
        r = sl[(sl.label == an) & (sl.estimator == e) & (sl.quantity == "slope")]
        if not len(r):
            return "--"
        r = r.iloc[0]
        return f"{num(r['mean'], 2)} [{num(r.lo, 2)}, {num(r.hi, 2)}]"

    head = " & ".join(BINTEX)
    # Table: main result, all valid runs + the two other sets
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
         f"Runs & Reconstruction & {head} \\\\", "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("design", "Original subset"), ("others", "Other runners")):
        for k, e in enumerate(EST):
            L.append(f"{lab if k == 0 else ''} & {NAME[e]} & " + " & ".join(row(an, e)) + " \\\\")
        L.append(f" & \\emph{{runners (runs)}} & " + " & ".join(nrow(an, 'G_flat')) + " \\\\")
        if an != "others":
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_main", L)

    # Table: sets of runs
    si = sets[sets.estimator == "G_flat"].set_index("label")
    L = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", " & All valid runs & Original subset & Other runners \\\\", "\\midrule"]

    def srow(lab, f):
        L.append(lab + " & " + " & ".join(f(s) for s in ("all", "design", "others")) + " \\\\")
    P = J["participants"]
    srow("Runners", lambda s: integer(si.loc[s].runners_total))
    srow("\\quad men / women / not stated", lambda s: f"{P[s]['male']} / {P[s]['female']} / {P[s]['unknown']}")
    srow("Valid runs", lambda s: integer(si.loc[s].runs_total))
    srow("\\quad flat ($\\leq$8 m\\,km$^{-1}$)", lambda s: integer(si.loc[s].flat_runs))
    srow("\\quad with climbing ($>$8 m\\,km$^{-1}$)", lambda s: integer(si.loc[s].nonflat_runs))
    srow("Runs with climbing and an estimate", lambda s: integer(si.loc[s].nonflat_with_estimate))
    srow("\\quad with a flat comparator within $\\pm$30 days", lambda s: f"{integer(si.loc[s].paired_runs)} ({si.loc[s].paired_pct:.0f}\\,\\%)")
    srow("Runners in the comparison", lambda s: integer(si.loc[s].paired_runners))
    srow("Flat runs used as comparators", lambda s: integer(si.loc[s].flat_comparators_used))
    srow("Comparators per run, median [quartiles]", lambda s: f"{si.loc[s].ncomp_med:.0f} [{si.loc[s].ncomp_q1:.0f}, {si.loc[s].ncomp_q3:.0f}]")
    srow("Runs per runner, median [quartiles]", lambda s: f"{P[s]['runs_med']:.0f} [{P[s]['runs_q1']:.0f}, {P[s]['runs_q3']:.0f}]")
    srow("Run duration (min), median [quartiles]", lambda s: f"{P[s]['dur_med']:.0f} [{P[s]['dur_q1']:.0f}, {P[s]['dur_q3']:.0f}]")
    srow("\\HRmax{} anchor (bpm), median [quartiles]", lambda s: f"{P[s]['hrmax_med']:.0f} [{P[s]['hrmax_q1']:.0f}, {P[s]['hrmax_q3']:.0f}]")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_sets", L)

    # Table: runner level (all valid runs), with the runners with >= 5 runs and the placebo
    ii = ind[ind.label == "all"].set_index(["estimator", "bin"])
    ti_ = tau.set_index(["label", "estimator", "bin", "min_runs"])
    pli_ = pl.set_index(["estimator", "bin"])
    L = ["\\begin{tabular}{@{}llccccccc@{}}", "\\toprule",
         " & & & & & & & \\multicolumn{2}{c}{Placebo} \\\\", "\\cmidrule(l){8-9}",
         "Reconstruction & Climbing & Runners & Median [quartiles] & Below zero & Below $-$3.5 / above $+$3.5 & $\\tau$; with $\\geq$5 runs (runners) & "
         "Below / above & $\\tau$ \\\\", "\\midrule"]
    for e in ("G_flat", "G_trail", "G_trail_hrgap"):
        for k, (b, bt) in enumerate(zip(BINS, BINTEX)):
            r, t5 = ii.loc[(e, b)], ti_.loc[("all", e, b, 5)]
            pc = (f"{pli_.loc[(e, b)].frac_below_1met:.0f}\\,\\% / {pli_.loc[(e, b)].frac_above_1met:.0f}\\,\\% & {pli_.loc[(e, b)].tau:.1f}"
                  if (e, b) in pli_.index else "-- & --")
            L.append(f"{NAME[e] if k == 0 else ''} & {bt} & {integer(r.n_runners)} & {num(r['median'])} [{num(r.q25)}, {num(r.q75)}] & "
                     f"{r.frac_neg:.0f}\\,\\% & {r.frac_below_1met:.0f}\\,\\% / {r.frac_above_1met:.0f}\\,\\% & {r.tau:.1f}; {t5.tau:.1f} ({integer(t5.n_runners)}) & {pc} \\\\")
        if e != "G_trail_hrgap":
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_runner", L)

    # Table: robustness (two upper classes, classic and HR-GAP)
    def rob_table(an, name):
        rows = [("Main analysis", an), ("Runs valid for the four reconstructions", an + "_common"),
                ("Comparators of similar duration and intensity", an + "_similar"), ("Comparators within $\\pm$15 days", an + "_win15"),
                ("Comparators within $\\pm$60 days", an + "_win60"), ("Comparators within $\\pm$90 days", an + "_win90"),
                ("\\HRrest{} 45 bpm", an + "_rest45"), ("\\HRrest{} 65 bpm", an + "_rest65"),
                ("\\HRmax{} $-$10 bpm, same windows", an + "_maxm10r"), ("\\HRmax{} $-$10 bpm, windows re-evaluated", an + "_maxm10"),
                ("\\HRmax{} $+$10 bpm, same windows", an + "_maxp10r"), ("\\HRmax{} $+$10 bpm, windows re-evaluated", an + "_maxp10"),
                ("Without the walking labels", an + "_nolabels"), ("Without repeated records", an + "_nodup"),
                ("Sample spacing up to 7 s", an + "_spacing_fine"), ("Sample spacing above 7 s", an + "_spacing_coarse")]
        if an == "all":
            rows += [("Altitude correction swapped (classic with it, HR-GAP without)", "SWAP"), ("Men", "all_male"), ("Women", "all_female")]
            gxi = pd.read_csv(os.path.join(F, "gaps_extra.csv")).set_index(["estimator", "bin"])
        Lr = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
              " & \\multicolumn{2}{c}{Classic} & \\multicolumn{2}{c}{HR-GAP} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
              "Analysis & 25--40 & $\\geq$40 & 25--40 & $\\geq$40 \\\\", "\\midrule"]
        for lab, a in rows:
            cells = []
            for e in ("G_flat", "G_trail_hrgap"):
                for b in ("25-40", ">40"):
                    if a == "SWAP":
                        r = gxi.loc[({"G_flat": "G_flat_alt", "G_trail_hrgap": "G_trail_hrgap_noalt"}[e], b)]
                        cells.append(f"{cell(r)} ({integer(r.n_runners)})")
                    elif (a, e, b) in gi.index:
                        r = gi.loc[(a, e, b)]
                        cells.append(f"{cell(r)} ({integer(r.n_runners)})")
                    else:
                        cells.append("--")
            Lr.append(lab + " & " + " & ".join(cells) + " \\\\")
        Lr += ["\\bottomrule", "\\end{tabular}"]
        write(name, Lr)
    rob_table("all", "tab_robust")
    rob_table("design", "tab_s_robust_design")

    # Table: laboratory, level ground
    da = pd.read_csv(os.path.join(LABO, "dublin_agreement.csv"))
    ma = pd.read_csv(os.path.join(LABO, "malaga_agreement.csv"))
    df_ = pd.read_csv(os.path.join(LABO, "dublin_factors.csv")).set_index("label")
    mf = pd.read_csv(os.path.join(LABO, "malaga_factors.csv")).set_index("label")

    def ag(t, label, est="yhat"):
        return t[(t.label == label) & (t.estimate == est)].iloc[0]
    cols = [("Dublin, steady stages", ag(da, "all"), df_.loc["all"]), ("M\\'alaga, ramp", ag(ma, "all"), mf.loc["all"]),
            ("M\\'alaga, speed of 60 s earlier", ag(ma, "all", "yhat_lag"), None)]
    L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & " + " & ".join(c[0] for c in cols) + " \\\\", "\\midrule"]

    def lrow(lab, f):
        L.append(lab + " & " + " & ".join(f(a, fa_) for _, a, fa_ in cols) + " \\\\")
    lrow("Tests (athletes)", lambda a, f_: f"{integer(a.n_tests)} ({integer(a.n_athletes)})")
    lrow("Measured \\VOmax, mean (SD)", lambda a, f_: f"{a.ref_mean:.1f} ({a.ref_sd:.1f})")
    lrow("Estimate minus measured: mean [95\\,\\% interval]", lambda a, f_: f"{num(a.bias)} [{num(a.bias_lo)}, {num(a.bias_hi)}]")
    lrow("\\quad SD", lambda a, f_: f"{a.sd:.1f}")
    lrow("\\quad 95\\,\\% limits of agreement", lambda a, f_: f"{num(a.loa_lo)} to {num(a.loa_hi)}")
    lrow("\\quad tests within $\\pm$3.5", lambda a, f_: f"{a.within_3_5:.0f}\\,\\%")
    lrow("Correlation with measured \\VOmax", lambda a, f_: f"{a.r:.2f}")
    lrow("Correlation with the speed at \\VOmax", lambda a, f_: "--" if f_ is None else f"{f_.r_est_vvo2max:.2f}")
    lrow("Cost factor $E$: geometric mean; SD across tests", lambda a, f_: "--" if f_ is None else f"{f_.gmean_E:.2f}; {f_.sd_logE * 100:.0f}\\,\\%")
    lrow("Reserve factor $K$: geometric mean; SD across tests", lambda a, f_: "--" if f_ is None else f"{f_.gmean_K:.2f}; {f_.sd_logK * 100:.0f}\\,\\%")
    lrow("Exponent of \\VOmax{} [95\\,\\% interval]", lambda a, f_: "--" if f_ is None else f"{f_.b_vo2max:.2f} [{f_.b_vo2max_lo:.2f}, {f_.b_vo2max_hi:.2f}]")
    lrow("Exponent of the cost of running [95\\,\\% interval]",
         lambda a, f_: "--" if f_ is None else f"{num(f_.b_cost, 2)} [{num(f_.b_cost_lo, 2)}, {num(f_.b_cost_hi, 2)}]")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_lab", L)

    # ------------------------------- supplementary tables -----------------------------------------
    L = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Step & Runs left & Runners left & Runs removed \\\\", "\\midrule"]
    texstep = {"running workouts with HR, GPS and altitude": "Running workouts with HR, GPS and altitude",
               "duration >= 25 min": "Duration of at least 25 min", "moving > 80 % of the time": "Moving more than 80\\,\\% of the time",
               "median HR > 100 bpm": "Median HR above 100 bpm", "mean sample spacing <= 30 s": "Mean sample spacing of at most 30 s",
               "mean altitude -100 to 3500 m": "Mean altitude between $-$100 and 3500 m", "climbing <= 150 m/km": "Climbing of at most 150 m\\,km$^{-1}$",
               "gain/loss imbalance <= 0.5": "Gain--loss imbalance of at most 0.5", "altitude roughness <= 5 m": "Altitude roughness of at most 5 m"}
    for k, r in enumerate(flow.itertuples()):
        if k < 9:
            L.append(f"{texstep[r.step]} & {integer(r.runs)} & {integer(r.runners)} & {'' if k == 0 else integer(r.removed)} \\\\")
    L.append("\\midrule")
    L.append(f"All valid runs & {integer(flow.runs[8])} & {integer(flow.runners[8])} & \\\\")
    L.append(f"Runners with $\\geq$5 flat and $\\geq$5 hilly valid runs: all their valid runs & {integer(flow.runs[9])} & {integer(flow.runners[9])} & \\\\")
    L.append(f"Original subset: their most recent 30 flat, 60 hilly and 20 intermediate runs & {integer(flow.runs[10])} & {integer(flow.runners[10])} & \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_flow", L)

    # all sets, four reconstructions
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", f"Runs & Reconstruction & {head} \\\\", "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("nocap", "Runners of the original subset, all their valid runs"), ("design", "Original subset"),
                    ("others", "Other runners")):
        L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
        for e in EST:
            L.append(f" & {NAME[e]} & " + " & ".join(row(an, e)) + " \\\\")
            L.append(" & \\quad\\footnotesize runners (runs) & " + " & ".join("\\footnotesize " + c for c in nrow(an, e)) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_sets_all", L)

    # sex
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", f"Sex & Reconstruction & {head} \\\\", "\\midrule"]
    for an, lab in (("all_male", "Men"), ("all_female", "Women")):
        for k, e in enumerate(("G_flat", "G_trail", "G_trail_hrgap")):
            L.append(f"{lab if k == 0 else ''} & {NAME[e]} & " + " & ".join(row(an, e)) + " \\\\")
        L.append(" & \\emph{runners (runs)} & " + " & ".join(nrow(an, "G_flat")) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_sex", L)

    # slopes
    L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         "Runs & Reconstruction & Runners & Slope, mean & Median & Slope, intensity held fixed & Runners with a negative slope \\\\", "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("design", "Original subset"), ("others", "Other runners")):
        for k, e in enumerate(EST):
            a = sl[(sl.label == an) & (sl.estimator == e) & (sl.quantity == "slope")].iloc[0]
            b = sl[(sl.label == an) & (sl.estimator == e) & (sl.quantity == "slope_int")].iloc[0]
            L.append(f"{lab if k == 0 else ''} & {NAME[e]} & {integer(a.n)} & {num(a['mean'], 2)} [{num(a.lo, 2)}, {num(a.hi, 2)}] & {num(a['median'], 2)} & "
                     f"{num(b['mean'], 2)} [{num(b.lo, 2)}, {num(b.hi, 2)}] & {a.frac_neg:.0f}\\,\\% \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_slopes", L)

    # paired comparisons between reconstructions
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule", f"Runs & Pair & {head} \\\\", "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("design", "Original subset")):
        for k, (a, b) in enumerate((("G_flat", "G_trail_hrgap"), ("G_trail", "G_trail_hrgap"), ("G_flat", "G_trail"), ("G_trail_nodesc", "G_trail_hrgap"))):
            x = pa[(pa.frame == an) & (pa.a == a) & (pa.b == b)].set_index("bin")
            cells = [f"{num(x.loc[bn].trim)} [{num(x.loc[bn].lo)}, {num(x.loc[bn].hi)}]" if bn in x.index else "--" for bn in BINS]
            L.append(f"{lab if k == 0 else ''} & {NAME[a]} minus {NAME[b]} & " + " & ".join(cells) + " \\\\")
            cells = [f"{x.loc[bn].frac_a_lower:.0f}\\,\\% of {integer(x.loc[bn].n_runners)}" if bn in x.index else "--" for bn in BINS]
            L.append(" & \\quad\\footnotesize runners with a negative difference & " + " & ".join("\\footnotesize " + c for c in cells) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_paired", L)

    # runner level, all sets
    L = ["\\begin{tabular}{@{}lllccccccc@{}}", "\\toprule",
         "Runs & Reconstruction & Climbing & Runners & Median [quartiles] & Below zero & $\\tau$ & Within-runner SD & 95\\,\\% range of runners & "
         "Own interval below zero \\\\", "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("design", "Original subset"), ("others", "Other runners")):
        x = ind[ind.label == an].set_index(["estimator", "bin"])
        for e in ("G_flat", "G_trail", "G_trail_hrgap"):
            for k, (b, bt) in enumerate(zip(BINS, BINTEX)):
                if (e, b) not in x.index:
                    continue
                r = x.loc[(e, b)]
                L.append(f"{lab if (k == 0 and e == 'G_flat') else ''} & {NAME[e] if k == 0 else ''} & {bt} & {integer(r.n_runners)} & "
                         f"{num(r['median'])} [{num(r.q25)}, {num(r.q75)}] & {r.frac_neg:.0f}\\,\\% & {r.tau:.1f} & {r.sd_within:.1f} & "
                         f"{num(r.pi_lo)} to {num(r.pi_hi)} & {r.frac_sig_neg:.0f}\\,\\% of {integer(r.n_runners_5runs)} \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_runner", L)

    # detrended reference
    L = ["\\begin{tabular}{@{}lllcccc@{}}", "\\toprule", f"Runs & Reconstruction & Runs with climbing & {head} \\\\", "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("design", "Original subset")):
        for e in ("G_flat", "G_trail", "G_trail_hrgap"):
            for k, (sub, sl_) in enumerate((("paired", "with a comparator"), ("unpaired", "without a comparator"))):
                x = det[(det.label == an) & (det.estimator == e) & (det.subset == sub)].set_index("bin")
                cells = [f"{num(x.loc[b].trim)} [{num(x.loc[b].lo)}, {num(x.loc[b].hi)}]" for b in BINS]
                L.append(f"{lab if (k == 0 and e == 'G_flat') else ''} & {NAME[e] if k == 0 else ''} & {sl_} & " + " & ".join(cells) + " \\\\")
                cells = [f"\\footnotesize {integer(x.loc[b].n_runners)} ({integer(x.loc[b].n_runs)})" for b in BINS]
                L.append(" & & \\quad\\footnotesize runners (runs) & " + " & ".join(cells) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_detrended", L)

    # grade bins
    GL = ["steep_down", "down", "level", "up", "steep_up"]
    L = ["\\begin{tabular}{@{}lllccccc@{}}", "\\toprule",
         "Runs climbing & Windows & Reconstruction & $<-8$ & $-8$ to $-3$ & $-3$ to 3 & 3 to 8 & $>8$ \\\\", "\\midrule"]
    for cls, cl in (("8-25", "8--25"), (">=25", "$\\geq$25")):
        for wk, wl in (("after 60 s in the bin", "after 60 s in the bin"), ("all windows", "all")):
            for k, e in enumerate(("G_flat", "G_trail", "G_trail_hrgap")):
                x = gb[(gb.label == "all") & (gb.climbing == cls) & (gb.windows == wk) & (gb.estimator == e)].set_index("grade")
                cells = [f"{num(x.loc[q].trim)} [{num(x.loc[q].lo)}, {num(x.loc[q].hi)}]" for q in GL]
                L.append(f"{cl if (k == 0 and wk.startswith('after')) else ''} & {wl if k == 0 else ''} & {NAME[e]} & " + " & ".join(cells) + " \\\\")
            x = gb[(gb.label == "all") & (gb.climbing == cls) & (gb.windows == wk) & (gb.estimator == "G_flat")].set_index("grade")
            L.append(" & & \\footnotesize runners (runs) & " + " & ".join(f"\\footnotesize {integer(x.loc[q].n_runners)} ({integer(x.loc[q].n_runs)})" for q in GL) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_grade", L)

    # controls
    L = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule", "Runs & Reconstruction & Flat runs climbing 0--4 & Flat runs climbing 4--8 & Runners (runs), 4--8 \\\\",
         "\\midrule"]
    for an, lab in (("all", "All valid runs"), ("design", "Original subset")):
        for k, e in enumerate(EST):
            x = ctl[(ctl.label == an) & (ctl.estimator == e)].set_index("climbing")
            L.append(f"{lab if k == 0 else ''} & {NAME[e]} & {num(x.loc['0-4'].trim, 2)} [{num(x.loc['0-4'].lo, 2)}, {num(x.loc['0-4'].hi, 2)}] & "
                     f"{num(x.loc['4-8'].trim, 2)} [{num(x.loc['4-8'].lo, 2)}, {num(x.loc['4-8'].hi, 2)}] & "
                     f"{integer(x.loc['4-8'].n_runners)} ({integer(x.loc['4-8'].n_runs)}) \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_control", L)

    L = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
         "Reconstruction & Climbing & Runners (runs) & As recorded & Every 2nd point & Change & Every 3rd point & Change \\\\", "\\midrule"]
    for e in ("G_flat", "G_trail", "G_trail_hrgap"):
        x = dec[dec.estimator == e].set_index("bin")
        for k, (b, bt) in enumerate(zip(BINS, BINTEX)):
            if b not in x.index:
                continue
            r = x.loc[b]
            L.append(f"{NAME[e] if k == 0 else ''} & {bt} & {integer(r.n_runners)} ({integer(r.n_runs)}) & {num(r.trim_1, 2)} & {num(r.trim_2, 2)} & "
                     f"{num(r.change_2, 2)} [{num(r.change_2_lo, 2)}, {num(r.change_2_hi, 2)}] & {num(r.trim_3, 2)} & "
                     f"{num(r.change_3, 2)} [{num(r.change_3_lo, 2)}, {num(r.change_3_hi, 2)}] \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_decimation", L)

    # included versus excluded: runs
    L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
         "Climbing & Variable & With a comparator & Without & SMD \\\\", "\\midrule"]
    for b, bt in zip(["any"] + BINS, ["All classes"] + BINTEX):
        first = True
        for var, vt, d in (("duration (min)", "Duration (min)", 0), ("climbing (m/km)", "Climbing (m\\,km$^{-1}$)", 1), ("mean speed (m/s)", "Mean speed (m\\,s$^{-1}$)", 2),
                           ("median HR as fraction of HR reserve", "Median HR, fraction of the reserve", 2), ("year", "Date (year)", 1),
                           ("classic estimate", "Classic estimate", 1)):
            r = cmp(cr, "all: runs with climbing and an estimate", var, b)
            lab = f"{bt} ({integer(r.n_a)} / {integer(r.n_b)})" if first else ""
            L.append(f"{lab} & {vt} & {r.med_a:.{d}f} [{r.q1_a:.{d}f}, {r.q3_a:.{d}f}] & {r.med_b:.{d}f} [{r.q1_b:.{d}f}, {r.q3_b:.{d}f}] & {num(r.smd, 2)} \\\\")
            first = False
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_compare_runs", L)

    L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{In the comparison of all valid runs} & \\multicolumn{3}{c}{In the original subset} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}", "Runner-level variable & Yes & No & SMD & Yes & No & SMD \\\\", "\\midrule"]
    ca, cd = cu.iloc[half:].set_index("variable"), cu.iloc[:half].set_index("variable")
    L.append(f"Runners & {integer(ca.n_a.iloc[0])} & {integer(ca.n_b.iloc[0])} & & {integer(cd.n_a.iloc[0])} & {integer(cd.n_b.iloc[0])} & \\\\")
    for var, vt, d in (("valid runs per runner", "Valid runs", 0), ("flat runs (%)", "Flat runs (\\%)", 0), ("hilly runs (%)", "Hilly runs (\\%)", 0),
                       ("median duration (min)", "Median duration (min)", 0), ("median speed (m/s)", "Median speed (m\\,s$^{-1}$)", 2),
                       ("median HR (bpm)", "Median HR (bpm)", 0), ("HRmax anchor (bpm)", "\\HRmax{} anchor (bpm)", 0),
                       ("days between first and last run", "Days between first and last run", 0),
                       ("classic estimate on flat runs", "Classic estimate on flat runs", 1)):
        a, dd = ca.loc[var], cd.loc[var]
        L.append(f"{vt} & {a.med_a:.{d}f} [{a.q1_a:.{d}f}, {a.q3_a:.{d}f}] & {a.med_b:.{d}f} [{a.q1_b:.{d}f}, {a.q3_b:.{d}f}] & {num(a.smd, 2)} & "
                 f"{dd.med_a:.{d}f} [{dd.q1_a:.{d}f}, {dd.q3_a:.{d}f}] & {dd.med_b:.{d}f} [{dd.q1_b:.{d}f}, {dd.q3_b:.{d}f}] & {num(dd.smd, 2)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_compare_runners", L)

    # classes described
    L = ["\\begin{tabular}{@{}lrrcccc@{}}", "\\toprule",
         "Climbing class & Runs & Runners & With an estimate & Duration (min) & Speed (m\\,s$^{-1}$) & Sample spacing (s) \\\\", "\\midrule"]
    x = bd[bd.label == "all"].set_index("bin")
    c = cov[(cov.label == "all") & (cov.estimator == "G_flat")].set_index("bin")
    for b, bt in zip(["flat"] + BINS, ["Flat ($\\leq$8)"] + BINTEX):
        L.append(f"{bt} & {integer(x.loc[b].runs)} & {integer(x.loc[b].runners)} & {c.loc[b].valid_pct:.0f}\\,\\% & {x.loc[b].dur_med:.0f} & "
                 f"{x.loc[b].v_med:.2f} & {x.loc[b].spacing_med:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_classes", L)

    # spread between runners: all runners, runners with >= 5 runs, placebo
    ti = tau.set_index(["label", "estimator", "bin", "min_runs"])
    pli = pl.set_index(["estimator", "bin"])
    L = ["\\begin{tabular}{@{}llcccccccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{All runners} & \\multicolumn{3}{c}{Runners with $\\geq$5 runs} & \\multicolumn{2}{c}{Placebo} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-10}",
         "Reconstruction & Climbing & Runners (one run) & $\\tau$ & Beyond $\\pm$3.5 & Runners & $\\tau$ & SE of a runner's mean & $\\tau$ & Beyond $\\pm$3.5 \\\\", "\\midrule"]
    for e in ("G_flat", "G_trail", "G_trail_hrgap"):
        for k, (b, bt) in enumerate(zip(BINS, BINTEX)):
            a1, a5 = ti.loc[("all", e, b, 1)], ti.loc[("all", e, b, 5)]
            pc = (f"{pli.loc[(e, b)].tau:.1f} & {pli.loc[(e, b)].frac_below_1met:.0f}\\,\\% / {pli.loc[(e, b)].frac_above_1met:.0f}\\,\\%"
                  if (e, b) in pli.index else "-- & --")
            L.append(f"{NAME[e] if k == 0 else ''} & {bt} & {integer(a1.n_runners)} ({a1.one_run_pct:.0f}\\,\\%) & {a1.tau:.1f} & "
                     f"{a1.frac_below_1met:.0f}\\,\\% / {a1.frac_above_1met:.0f}\\,\\% & {integer(a5.n_runners)} & {a5.tau:.1f} & {a5.se_mean:.1f} & {pc} \\\\")
        if e != "G_trail_hrgap":
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_spread", L)

    # windows by grade group: what the validity rules remove
    wi = wn.set_index(["climbing", "grade"])
    GT = ["$<-8$", "$-8$ to $-3$", "$-3$ to 3", "3 to 8", "$>8$"]
    L = ["\\begin{tabular}{@{}llrcccccc@{}}", "\\toprule",
         "Runs climbing & Grade (\\%) & Windows & Valid & HR below 70\\,\\% & Slower than 1.8 m\\,s$^{-1}$ & Walking label & Not steady & "
         "HR of valid windows (\\% of \\HRmax) \\\\", "\\midrule"]
    for cls, ct in (("flat", "$\\leq$8 (flat)"), ("8-25", "8--25"), (">=25", "$\\geq$25")):
        for k, (q_, gt) in enumerate(zip(GL, GT)):
            r = wi.loc[(cls, q_)]
            L.append(f"{ct if k == 0 else ''} & {gt} & {integer(r.windows)} & {r.valid_pct:.0f}\\,\\% & {r.low_hr_pct:.0f}\\,\\% & {r.slow_pct:.0f}\\,\\% & "
                     f"{r.walking_label_pct:.0f}\\,\\% & {r.not_steady_pct:.0f}\\,\\% & {r.hr_frac_valid:.0f} \\\\")
        if cls != ">=25":
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_windows", L)

    # the grade-group analysis under other settings (runs climbing >= 25 m/km)
    base = gb[(gb.label == "all") & (gb.climbing == ">=25") & (gb.windows == "after 60 s in the bin")]
    L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         "Setting & Reconstruction & $<-8$ & $-8$ to $-3$ & $-3$ to 3 & 3 to 8 & $>8$ \\\\", "\\midrule"]
    blocks = [("Main analysis (HR $\\geq$ 70\\,\\% of \\HRmax, 60 s in the group)", base.assign(variant="main"), "main"),
              ("HR $\\geq$ 60\\,\\% of \\HRmax", cg, "hr60"), ("HR $\\geq$ 80\\,\\% of \\HRmax", cg, "hr80"),
              ("120 s in the group", cg, "stay120"), ("180 s in the group", cg, "stay180"),
              ("Smoothest third of the altitude traces", cg, "smooth"), ("Roughest third of the altitude traces", cg, "rough")]
    for title, tab, var in blocks:
        t = tab[(tab.variant == var) & (tab.climbing == ">=25")]
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for e in ("G_flat", "G_trail", "G_trail_hrgap"):
            x = t[t.estimator == e].set_index("grade")
            L.append(f" & {NAME[e]} & " + " & ".join(f"{num(x.loc[q_].trim)} [{num(x.loc[q_].lo)}, {num(x.loc[q_].hi)}]" for q_ in GL) + " \\\\")
        x = t[t.estimator == "G_flat"].set_index("grade")
        L.append(" & \\footnotesize runners & " + " & ".join(f"\\footnotesize {integer(x.loc[q_].n_runners)}" for q_ in GL) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_gradevar", L)

    # altitude by climbing class
    L = ["\\begin{tabular}{@{}lrccc@{}}", "\\toprule",
         "Climbing class & Runs & Altitude (m), median [quartiles] & Above 1000 m & Run minus its flat comparators (m), median [quartiles] \\\\", "\\midrule"]
    for b, bt in zip(["flat"] + BINS, ["Flat ($\\leq$8)"] + BINTEX):
        r = al.loc[b]
        dd = "--" if b == "flat" else (f"{num(al.loc[b + ' minus comparators'].alt_med, 0)} [{num(al.loc[b + ' minus comparators'].alt_q1, 0)}, "
                                       f"{num(al.loc[b + ' minus comparators'].alt_q3, 0)}]")
        L.append(f"{bt} & {integer(r.runs)} & {r.alt_med:.0f} [{r.alt_q1:.0f}, {r.alt_q3:.0f}] & {r.above_1000_pct:.0f}\\,\\% & {dd} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_altitude", L)

    # laboratory: subgroup agreement
    L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         "Dataset & Tests & Tests (athletes) & Mean difference [95\\,\\% interval] & SD & Limits of agreement & $r$ \\\\", "\\midrule"]
    for t, dn, labels in ((da, "Dublin", (("all", "yhat", "All"), ("men", "yhat", "Men"), ("women", "yhat", "Women"),
                                          ("one test per athlete", "yhat", "One test per athlete"), ("all", "yhat_rest45", "\\HRrest{} 45 bpm"),
                                          ("all", "yhat_rest65", "\\HRrest{} 65 bpm"), ("all", "yhat_restpre", "\\HRrest{} = HR before the test"),
                                          ("all", "yhat_first", "First valid stage only"), ("all", "yhat_last", "Last valid stage only"))),
                          (ma, "M\\'alaga", (("all", "yhat", "All"), ("men", "yhat", "Men"), ("women", "yhat", "Women"),
                                             ("one test per athlete", "yhat", "One test per athlete"), ("age 18-39", "yhat", "Age 18--39"),
                                             ("age 40 or more", "yhat", "Age 40 or more"), ("peak RER 1.10 or more", "yhat", "Peak RER of 1.10 or more"),
                                             ("all", "yhat_lag", "All, speed of 60 s earlier"), ("men", "yhat_lag", "Men, speed of 60 s earlier"),
                                             ("women", "yhat_lag", "Women, speed of 60 s earlier")))):
        for k, (lab, est, tl) in enumerate(labels):
            r = ag(t, lab, est)
            L.append(f"{dn if k == 0 else ''} & {tl} & {integer(r.n_tests)} ({integer(r.n_athletes)}) & {num(r.bias)} [{num(r.bias_lo)}, {num(r.bias_hi)}] & "
                     f"{r.sd:.1f} & {num(r.loa_lo)} to {num(r.loa_hi)} & {r.r:.2f} \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_lab_agreement", L)

    # laboratory: uphill
    bi = bk.set_index(["gait", "deg", "quantity"])

    def bc(gait, deg, q):
        r = bi.loc[(gait, deg, q)]
        return f"{num(r.pct, 0)} [{num(r.lo, 0)}, {num(r.hi, 0)}]"
    L = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule", "Gait & Quantity (\\%, incline relative to level) & 8.7\\,\\% & 17.6\\,\\% & 26.8\\,\\% \\\\", "\\midrule"]
    for gait, gl, models in (("R", "Running", (("classic", "level cost on horizontal speed (classic)"), ("trail", "Minetti running cost on path speed (trail, HR-GAP)"),
                                               ("acsm", "ACSM running equation with its grade term"))),
                             ("W", "Walking", (("classic", "level cost on horizontal speed (classic)"), ("trail", "Minetti running cost on path speed"),
                                               ("walk", "Minetti walking cost on path speed")))):
        first = True
        for m, ml in models:
            L.append(f"{gl if first else ''} & Cost part: {ml} & " + " & ".join(bc(gait, d, f"cost part, {m}") for d in (5, 10, 15)) + " \\\\")
            first = False
        for rest in (45, 55, 65):
            L.append(f" & Reserve part, \\HRrest{{}} {rest} bpm & " + " & ".join(bc(gait, d, f"reserve part, HRrest {rest}") for d in (5, 10, 15)) + " \\\\")
        L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_s_uphill", L)
    trained.tables(write, num, integer, LABO)
    print("tables written to", os.path.join(TEX, "tables"))


if __name__ == "__main__":
    main()
