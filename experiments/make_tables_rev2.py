"""Tables and number macros added in the second revision (Sports Engineering).

Reads results/revision2/gaps.csv and summary.json (fitrec_revision2_analysis.py) and
results/revision/gaps.csv; writes report/tables/tab_r2_*.tex and report/numbers_rev2.tex.
"""
import json
import os

import numpy as np
import pandas as pd

import make_tables_rev as M

RES2 = os.path.join(M.RES, "revision2")
NUM = {}
LABELS = M.LABELS
RELEASE_R1 = "v1.1.0"


def num(name, val):
    assert name.isalpha() and name not in NUM, name
    NUM[name] = str(val)


def thousands(n):
    return f"{int(n):,}".replace(",", r"\,")


def cell(T, label, b, n=True):
    r = T[(T.label == label) & (T.bin == b)].iloc[0]
    out = f"{M.f(r.trim)} {M.ci(r.lo, r.hi)}"
    return out + (f" ({int(r.n_runners)})" if n else "")


def tab_hrmax(T2):
    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Climbing class (\mkm)} \\ \cmidrule(lr){2-5}",
         r"Maximal heart rate used & 8--15 & 15--25 & 25--40 & $\geq$40 \\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Classic reconstruction, every run with an estimate}} \\"]
    rows = [("as derived from the data", "hr_base|G_flat"),
            (r"lowered by 10 bpm: original estimates rescaled with Eq.~(1)", "hr_maxm10_rescaled|G_flat"),
            (r"lowered by 10 bpm: every run estimated again", "hr_maxm10_actual|G_flat"),
            (r"raised by 10 bpm: original estimates rescaled with Eq.~(1)", "hr_maxp10_rescaled|G_flat"),
            (r"raised by 10 bpm: every run estimated again", "hr_maxp10_actual|G_flat")]
    for nm, lab in rows:
        L.append(r"\quad " + nm + " & " + " & ".join(cell(T2, lab, b) for b in LABELS) + r" \\")
    L += [r"\addlinespace[2pt]", r"\multicolumn{5}{@{}l}{\emph{Classic reconstruction, only the runs with an estimate under the three settings}} \\"]
    for nm, lab in [("as derived from the data", "hr_base_common|G_flat"),
                    ("lowered by 10 bpm: original estimates rescaled with Eq.~(1)", "hr_maxm10_rescaled_common|G_flat"),
                    ("lowered by 10 bpm: every run estimated again", "hr_maxm10_common|G_flat"),
                    ("raised by 10 bpm: original estimates rescaled with Eq.~(1)", "hr_maxp10_rescaled_common|G_flat"),
                    ("raised by 10 bpm: every run estimated again", "hr_maxp10_common|G_flat")]:
        L.append(r"\quad " + nm + " & " + " & ".join(cell(T2, lab, b) for b in LABELS) + r" \\")
    L += [r"\addlinespace[2pt]", r"\multicolumn{5}{@{}l}{\emph{HR-GAP reconstruction, only the runs with an estimate under the three settings}} \\"]
    for nm, lab in [("as derived from the data", "hr_base_common|G_trail_hrgap"), ("lowered by 10 bpm", "hr_maxm10_common|G_trail_hrgap"),
                    ("raised by 10 bpm", "hr_maxp10_common|G_trail_hrgap")]:
        L.append(r"\quad " + nm + " & " + " & ".join(cell(T2, lab, b) for b in LABELS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    M.write("tab_r2_hrmax", L)


CONF = [("ASCENT", r"\ascent{} v1 (no walking labels)"), ("T_road", r"\quad HR lag fixed at 55 s only"),
        ("D_road", r"\quad tighter drift prior only"), ("v2_road", r"\quad both: v2 with a constant road prior"),
        ("v2_trail", r"\quad both, with a constant trail prior"), ("v2", r"\ascent{} v2 (both + climbing prior)"),
        ("G_trail_hrgap", "HR-GAP reconstruction"), ("G_trail_nodesc", "No-descent reconstruction")]


def tab_decomp_counts(T):
    L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{Climbing class (\mkm)} \\ \cmidrule(lr){3-6}",
         r"Runners & Estimator & 8--15 & 15--25 & 25--40 & $\geq$40 \\", r"\midrule"]
    for s, nm in (("test", "Test half"), ("dev", "Development half"), ("allr", "All runners")):
        for k, (e, lab) in enumerate(CONF):
            cells = []
            for b in LABELS:
                r = T[(T.label == f"{s}|{e}") & (T.bin == b)].iloc[0]
                cells.append(f"{int(r.n_runners)} ({thousands(r.n_runs)})")
            L.append((nm if k == 0 else "") + " & " + lab + " & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace[2pt]")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}"]
    M.write("tab_r2_decomp_counts", L)
    # ranges quoted in the caption of the table of the main text (test half)
    x = T[T.label.isin([f"test|{e}" for e, _ in CONF])]
    lo3, top = x[x.bin != ">40"], x[x.bin == ">40"]
    num("rwDecRunnersLow", f"{int(lo3.n_runners.min())}--{int(lo3.n_runners.max())}")
    num("rwDecRunsLow", f"{int(lo3.n_runs.min())}--{int(lo3.n_runs.max())}")
    num("rwDecRunnersTop", f"{int(top.n_runners.min())}--{int(top.n_runners.max())}")
    num("rwDecRunsTop", f"{int(top.n_runs.min())}--{int(top.n_runs.max())}")


def tab_v2(T, J, J1):
    """Table of the main text: proof-of-concept estimator on the test half, with the within-runner slope."""
    sp = J["spread"]["test"]
    val = J1["valid_hilly"]["test"]
    sl = {x["estimator"]: x for x in J["slopes"] if x["set"] == "test"}
    L = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Climbing class (\mkm)} & & & \\ \cmidrule(lr){2-5}",
         r"Estimator & 8--15 & 15--25 & 25--40 & $\geq$40 & Slope per 10 \mkm & Session SD & Valid (\%) \\", r"\midrule"]
    for e, lab in CONF:
        if e == "G_trail_hrgap":
            L.append(r"\addlinespace[2pt]")
        cells = [M.cell(T, "test", e, b) for b in LABELS]
        x = sl[e]
        L.append(f"{lab} & " + " & ".join(cells) + f" & {M.f(x['slope'], 2)} {M.ci(x['lo'], x['hi'], 2)} & {sp['sd'][e]:.2f} & {val[e]:.0f} \\\\")
    ns = [str(int(T[(T.set == "test") & (T.est == "v2") & (T.bin == b)].iloc[0].n_runners)) for b in LABELS]
    L += [r"\addlinespace[2pt]", r"Runners contributing (v2) & " + " & ".join(ns) + f" & {sl['v2']['n']} & {sp['n']} & \\\\"]
    L += [r"\bottomrule", r"\end{tabular}"]
    M.write("tab_r2_v2", L)
    for e, tag in (("ASCENT", "VOne"), ("v2_road", "VTwoRoad"), ("v2", "VTwo"), ("G_trail_hrgap", "Ghrgap"), ("G_trail_nodesc", "Gnodesc")):
        num(f"rwSlopeTest{tag}", M.f(sl[e]["slope"], 2)); num(f"rwSlopeTest{tag}Ci", f"{M.f(sl[e]['lo'], 2)} to {M.f(sl[e]['hi'], 2)}")
    sa = {x["estimator"]: x for x in J["slopes"] if x["set"] == "allr"}
    num("rwSlopeAllVTwo", M.f(sa["v2"]["slope"], 2)); num("rwSlopeAllVTwoCi", f"{M.f(sa['v2']['lo'], 2)} to {M.f(sa['v2']['hi'], 2)}")
    sd = {x["estimator"]: x for x in J["slopes"] if x["set"] == "dev"}
    num("rwSlopeDevVTwo", M.f(sd["v2"]["slope"], 2)); num("rwSlopeDevVTwoCi", f"{M.f(sd['v2']['lo'], 2)} to {M.f(sd['v2']['hi'], 2)}")
    num("rwSlopeTestN", sl["v2"]["n"])
    # session-to-session spread on the same flat runs
    pv = lambda p_: f"= {p_:.3f}" if p_ >= 0.001 else "$<$ 0.001"
    num("rwSdVTwo", f"{sp['sd']['v2']:.2f}"); num("rwSdGhrgap", f"{sp['sd']['G_trail_hrgap']:.2f}"); num("rwSdVOne", f"{sp['sd']['ASCENT']:.2f}")
    num("rwSdN", sp["n"]); num("rwSdFlatRuns", thousands(sp["flat_runs"]))
    num("rwSdDiffMed", f"{sp['diff_med']:.2f}"); num("rwSdDiffCi", f"{sp['lo']:.2f} to {sp['hi']:.2f}")
    num("rwSdDiffP", pv(sp["p"])); num("rwSdDiffFrac", f"{sp['frac_a_larger']:.0f}")
    al = J["spread"]["allr"]
    num("rwSdAllVTwo", f"{al['sd']['v2']:.2f}"); num("rwSdAllGhrgap", f"{al['sd']['G_trail_hrgap']:.2f}"); num("rwSdAllN", al["n"])
    num("rwSdAllDiffMed", f"{al['diff_med']:.2f}"); num("rwSdAllDiffCi", f"{al['lo']:.2f} to {al['hi']:.2f}"); num("rwSdAllDiffP", pv(al["p"]))


def tab_slopes(J):
    """Supplement: within-runner slope of every configuration, on the two halves and on all runners."""
    L = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         r"Estimator & Development half & Test half & All runners \\", r"\midrule"]
    for e, lab in CONF:
        if e == "G_trail_hrgap":
            L.append(r"\addlinespace[2pt]")
        cells = []
        for s in ("dev", "test", "allr"):
            x = next(y for y in J["slopes"] if y["set"] == s and y["estimator"] == e)
            cells.append(f"{M.f(x['slope'], 2)} {M.ci(x['lo'], x['hi'], 2)} ({x['n']})")
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    M.write("tab_r2_slopes", L)


def tab_windows(T, J1):
    """Supplement: the test with comparators within 15, 30, 60 and 90 days."""
    L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Climbing class (\mkm)} \\ \cmidrule(lr){4-7}",
         r"Estimator & Comparators within & Runs compared (\%)$^{a}$ & 8--15 & 15--25 & 25--40 & $\geq$40 \\", r"\midrule"]
    for e, nm in (("G_flat", "Classic"), ("G_trail_hrgap", "HR-GAP")):
        for k, (s, d) in enumerate((("win15", "15"), ("all", "30"), ("win60", "60"), ("win90", "90"))):
            w = J1["windows"][d]
            cells = []
            for b in LABELS:
                r = T[(T.set == s) & (T.est == e) & (T.bin == b)].iloc[0]
                cells.append(f"{M.f(r.trim)} {M.ci(r.lo, r.hi)} ({int(r.n_runners)}; {thousands(r.n_runs)})")
            share = f"{thousands(w['paired'])} ({w['pct_paired']:.0f})" if e == "G_flat" else ""
            L.append(f"{nm if k == 0 else ''} & $\\pm${d} days & {share} & " + " & ".join(cells) + r" \\")
        L.append(r"\addlinespace[2pt]")
    L = L[:-1] + [r"\bottomrule",
                  r"\multicolumn{7}{@{}l}{\footnotesize $^{a}$ Runs with climbing and an estimate of the classic reconstruction that have a flat comparator; the HR-GAP reconstruction has an estimate for the same runs.}",
                  r"\end{tabular}"]
    M.write("tab_r2_windows", L)


MECH = [("ecc", "Heart-rate excess on descents (M4)"), ("drift", "Cardiac drift (M7)"), ("terrain", "Terrain roughness (M5)"),
        ("gps_bias", "GPS path shortening (M5)"), ("altitude", "Altitude (M6)"), ("kinetics", "Heart-rate kinetics (M3)"),
        ("walk", "Power-hiking (M2)"), ("econ_mismatch", "Individual economy"), ("curvature", r"Curved HR--\VO{} relation"),
        ("stops", "Stops"), ("obstacles", "Obstacles")]


def tab_mech(J):
    """Supplement: contribution of each simulated mechanism on mountain trails, on flat roads and to their difference."""
    m = {(x["estimator"], x["mechanism"]): x for x in J["mechanisms"]}
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Trail reconstruction} & \multicolumn{3}{c}{Classic reconstruction} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Mechanism switched off & Mountain trail & Flat road & Difference & Mountain trail & Flat road & Difference \\", r"\midrule"]
    for k, lab in MECH:
        L.append(lab + " & " + " & ".join(M.f(m[(e, k)][c]) for e in ("G_trail", "G_flat") for c in ("mountain", "flat", "difference")) + r" \\")
    L.append(r"\addlinespace[2pt]")
    k = "(error with all mechanisms)"
    L.append("Error with all mechanisms on & " + " & ".join(M.f(m[(e, k)][c]) for e in ("G_trail", "G_flat") for c in ("mountain", "flat", "difference")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    M.write("tab_r2_mech", L)
    for e, et in (("G_trail", ""), ("G_flat", "Classic")):
        for k, tag in (("ecc", "Ecc"), ("drift", "Drift"), ("terrain", "Terrain"), ("gps_bias", "Gps"), ("altitude", "Alt")):
            assert m[(e, k)]["difference"] < 0 or k == "altitude"
            num(f"rwMechDiff{et}{tag}", f"{-m[(e, k)]['difference']:.1f}")
        num(f"rwMechDiff{et}All", f"{-m[(e, '(error with all mechanisms)')]['difference']:.1f}")
    num("rwMechFlatDrift", f"{-m[('G_trail', 'drift')]['flat']:.1f}")


def duplicates():
    """Repeated records of the dataset and the test without them (fitrec_duplicates.py)."""
    D = json.load(open(os.path.join(RES2, "duplicates.json")))
    num("rwDupSameStartExtra", D["same_start_extra"]); num("rwDupSameStartSessions", D["same_start_sessions"])
    num("rwDupSameStartRunners", D["same_start_runners"]); num("rwDupOverlapOnly", D["overlap_only"])
    num("rwDupRepeats", D["repeats"]); num("rwDupDistinct", thousands(D["distinct_sessions"])); num("rwDupMaxCopies", D["max_copies"])
    num("rwDupMaxChange", f"{np.ceil(D['max_change_trim'] * 100) / 100:.2f}"); num("rwDupCells", D["cells"])
    assert D["runner_counts_changed"] == 0
    w = D["sets_without"]
    num("rwDupPairedRuns", thousands(w["paired_runs"])); num("rwDupPairedPct", f"{w['paired_pct']:.0f}")
    num("rwDupFlatUsed", thousands(w["flat_comparators_used"])); num("rwDupPairedRunners", w["paired_runners"])
    num("rwDupFlatAndClimbing", D["flat_and_climbing"])
    c = {(x["set"], x["estimator"], x["bin"]): x for x in D["cells_detail"]}
    for est, tag in (("G_flat", "Gflat"), ("G_trail_hrgap", "Ghrgap")):
        for b, bt in (("25-40", "C"), (">40", "D")):
            num(f"rwDup{tag}{bt}", M.f(c[("all", est, b)]["trim_without"]))
    num("rwDupSlopeVTwo", M.f(D["slope_v2_test_without"], 2))


def replay_vs_field(T):
    """Simulated replay of the field conditions (no cadence, 500 samples) against the field, top class."""
    df = pd.read_pickle(os.path.join(M.RES, "sim_sampling.pkl"))
    est = ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap"]
    w = df[df.cond == "n500"].pivot_table(index="seed", columns="kind", values=est)
    for e, tag in zip(est, ("Gflat", "Gtrail", "Gnodesc", "Ghrgap")):
        d = (w[(e, "mountain")] - w[(e, "road_flat")]).dropna()
        num(f"rwReplay{tag}", M.f(float(d.mean())))


def tab_sets(J):
    names = {"G_flat": "Classic reconstruction", "G_trail": "Trail reconstruction", "G_trail_nodesc": "No-descent reconstruction",
             "G_trail_hrgap": "HR-GAP reconstruction", "ASCENT_gh": r"\ascent{} v1, walking labels", "ASCENT": r"\ascent{} v1, no walking labels",
             "v2": r"\ascent{} v2"}
    L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{Runs with climbing ($>$8 \mkm)} & & \\ \cmidrule(lr){3-5}",
         r"Runners & Estimator & all & with an estimate & with a flat comparator (\%) & Runners & Flat runs used \\", r"\midrule"]
    order = [("all", e) for e in ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap", "ASCENT_gh", "ASCENT", "v2"]] + \
            [("test", e) for e in ["ASCENT", "v2", "G_trail_hrgap", "G_trail_nodesc"]]
    last = None
    for fr, e in order:
        r = next(x for x in J["sets"] if x["frame"] == fr and x["estimator"] == e)
        head = {"all": "All (158)", "test": "Test half (83)"}[fr] if fr != last else ""
        last = fr
        L.append(f"{head} & {names[e]} & {thousands(r['nonflat_runs'])} & {thousands(r['nonflat_with_estimate'])} & "
                 f"{thousands(r['paired_runs'])} ({r['paired_pct']:.0f}) & {r['paired_runners']} & {thousands(r['flat_comparators_used'])} \\\\")
        if fr == "all" and e == "v2":
            L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]
    M.write("tab_r2_sets", L)
    r = next(x for x in J["sets"] if x["frame"] == "all" and x["estimator"] == "G_flat")
    num("rwNonflatRuns", thousands(r["nonflat_runs"])); num("rwNonflatEst", thousands(r["nonflat_with_estimate"]))
    num("rwPairedRuns", thousands(r["paired_runs"])); num("rwPairedPct", f"{r['paired_pct']:.0f}")
    num("rwPairedRunners", r["paired_runners"]); num("rwFlatUsed", thousands(r["flat_comparators_used"]))
    num("rwRunsInComparison", thousands(r["runs_in_comparison"]))
    t = next(x for x in J["sets"] if x["frame"] == "test" and x["estimator"] == "v2")
    num("rwTestPairedRuns", thousands(t["paired_runs"])); num("rwTestPairedRunners", t["paired_runners"])
    num("rwTestPairedPct", f"{t['paired_pct']:.0f}"); num("rwTestFlatUsed", thousands(t["flat_comparators_used"]))


def misc(T, T2, J):
    g = lambda lab, b: float(T2[(T2.label == lab) & (T2.bin == b)].trim.iloc[0])
    for tag, b in (("C", "25-40"), ("D", ">40")):
        num(f"rwHrLoRescaled{tag}", M.f(g("hr_maxm10_rescaled|G_flat", b)))
        num(f"rwHrHiRescaled{tag}", M.f(g("hr_maxp10_rescaled|G_flat", b)))
        num(f"rwHrBaseCommon{tag}", M.f(g("hr_base_common|G_flat", b)))
        num(f"rwHrLoCommon{tag}", M.f(g("hr_maxm10_common|G_flat", b)))
        num(f"rwHrHiCommon{tag}", M.f(g("hr_maxp10_common|G_flat", b)))
        num(f"rwHrLoRescaledCommon{tag}", M.f(g("hr_maxm10_rescaled_common|G_flat", b)))
        num(f"rwHrHiRescaledCommon{tag}", M.f(g("hr_maxp10_rescaled_common|G_flat", b)))
    E = J["hr_eligibility"]
    num("rwHrLoGained", E["maxm10_climbing"]["gained"]); num("rwHrLoLost", E["maxm10_climbing"]["lost"])
    num("rwHrHiGained", E["maxp10_climbing"]["gained"]); num("rwHrHiLost", E["maxp10_climbing"]["lost"])
    num("rwHrLoGainedInt", f"{E['maxm10_intensity']['gained'] * 100:.0f}"); num("rwHrLoLostInt", f"{E['maxm10_intensity']['lost'] * 100:.0f}")
    num("rwHrHiLostInt", f"{E['maxp10_intensity']['lost'] * 100:.0f}"); num("rwHrHiKeptInt", f"{E['maxp10_intensity']['kept'] * 100:.0f}")
    num("rwHrLoKeptInt", f"{E['maxm10_intensity']['kept'] * 100:.0f}")
    num("rwHrCapRunners", E["runners_at_upper_limit"]); assert E["runners_at_lower_limit"] == 0
    cp = J["hr_cap"]
    num("rwCapRunners", cp["runners"])
    for est, tag in (("G_flat", "Gflat"), ("G_trail_hrgap", "Ghrgap")):
        for b, bt in (("25-40", "C"), (">40", "D")):
            num(f"rwCap{tag}{bt}", M.f(cp[f"{est}|{b}"]["trim"])); num(f"rwCap{tag}{bt}n", cp[f"{est}|{b}"]["n"])
    num("rwHrCommonRuns", thousands(E["common_runs"]))
    num("rwHrRatioLo", f"{E['ratio_m10']:.2f}"); num("rwHrRatioHi", f"{E['ratio_p10']:.2f}")
    # range of the robustness table of the main text (all analyses, class >=40 and 25-40)
    sets = ["all", "common", "matched", "win15", "win60", "win90", "anchor_rest45", "anchor_rest65", "anchor_maxm10", "anchor_maxp10",
            "spacing_fine", "spacing_coarse", "nodup"]
    for e, tag in (("G_flat", "Gflat"), ("G_trail_hrgap", "Ghrgap")):
        for b, bt in (("25-40", "C"), (">40", "D")):
            v = [float(T[(T.label == f"{s}|{e}") & (T.bin == b)].trim.iloc[0]) for s in sets]
            num(f"rwRob{tag}{bt}Min", M.f(max(v))); num(f"rwRob{tag}{bt}Max", M.f(min(v)))   # Min = smallest in size
    # resting heart rate: largest change of a trimmed mean in any class, classic and HR-GAP
    d = []
    for e in ("G_flat", "G_trail_hrgap"):
        for b in LABELS:
            base = float(T[(T.label == f"anchor_base|{e}") & (T.bin == b)].trim.iloc[0])
            d += [abs(float(T[(T.label == f"anchor_{a}|{e}") & (T.bin == b)].trim.iloc[0]) - base) for a in ("rest45", "rest65")]
    num("rwRestMaxShift", f"{max(d):.1f}")
    # mechanisms: sizes (the estimate is lowered by ...)
    a = pd.read_pickle(os.path.join(M.RES, "attribution.pkl"))
    a["e"] = a["G_trail"] - a["target"]
    x = a[a.kind == "mountain"]
    base = x[x.cond == "all"].set_index("seed")["e"]
    ideal = x[x.cond == "ideal"].set_index("seed")["e"]
    marg = {}
    for c in sorted(set(x.cond) - {"all", "ideal"}):
        dd = x[x.cond == c].set_index("seed")["e"]
        marg[c.replace("no_", "")] = float(np.nanmean(base.loc[dd.index].values - dd.values))
    for k, tag in (("ecc", "Ecc"), ("drift", "Drift"), ("terrain", "Terrain"), ("gps_bias", "Gps"), ("altitude", "Alt")):
        assert marg[k] < 0
        num(f"rwMech{tag}", f"{-marg[k]:.1f}")
    small = [v for k, v in marg.items() if k not in ("ecc", "drift", "terrain", "gps_bias", "altitude")]
    assert min(small) > -0.05
    num("rwMechSmallMax", f"{max(small):.1f}")
    num("rwMechSum", f"{-sum(marg.values()):.1f}")
    num("rwMechTotal", f"{-(float(np.nanmean(base)) - float(np.nanmean(ideal))):.1f}")
    num("rwMechAll", M.f(float(np.nanmean(base)))); num("rwMechNone", M.f(float(np.nanmean(ideal))))
    s = J["sample_size"]
    num("rwSsSd", f"{s['sd']:.1f}"); num("rwSsNLarge", s["n_3p5"]); num("rwSsNSmall", s["n_2p0"])
    bw = J["boot_width"]
    num("rwBootRatioMin", f"{bw['ratio_min']:.1f}"); num("rwBootRatioMax", f"{bw['ratio_max']:.1f}"); num("rwBootCells", bw["cells"])
    num("rwBootFlips", bw["includes_zero_only_two_level"]); num("rwBootTopMean", M.f(bw["classic_top_mean_of_replicates"]))
    num("rwRelease", M.RELEASE); num("rwReleaseFirstRevision", RELEASE_R1); num("rwReleaseSubmitted", M.RELEASE_SUBMITTED)


if __name__ == "__main__":
    T, J1 = M.load()
    T2 = pd.read_csv(os.path.join(RES2, "gaps.csv"))
    J = json.load(open(os.path.join(RES2, "summary.json")))
    tab_hrmax(T2)
    tab_decomp_counts(T)
    tab_v2(T, J, J1)
    tab_slopes(J)
    tab_windows(T, J1)
    tab_mech(J)
    replay_vs_field(T)
    duplicates()
    tab_sets(J)
    misc(T, T2, J)
    out = os.path.join(M.ROOT, "report", "numbers_rev2.tex")
    with open(out, "w") as fh:
        fh.write("% generated by experiments/make_tables_rev2.py (second revision)\n")
        for k in sorted(NUM):
            fh.write(f"\\newcommand{{\\{k}}}{{{NUM[k]}}}\n")
    print(len(NUM), "numbers written")
    for k in sorted(NUM):
        print(k, "=", NUM[k])
