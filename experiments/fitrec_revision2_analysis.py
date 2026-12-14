"""Analyses added in the second revision (Sports Engineering).

1. Which runs enter the matched comparison: runs with climbing that have an estimate, those that
   also have a flat comparator within +-30 days, the runners they come from and the number of
   distinct flat runs that serve as comparators.
2. Heart-rate anchors: why the number of runners changes when HRmax is modified, and how much of
   the change of the difference is arithmetic (Eq. 1 rescales every estimate) and how much comes
   from windows and runs that gain or lose validity.  Versions of the classic reconstruction:
   'actual'   every run is re-estimated with the modified HRmax (windows and runs may change);
   'rescaled' the original estimates are rescaled with Eq. 1, so runs and windows are the same;
   'common'   restricted to the runs that have an estimate with every HRmax (both versions).
3. Within-runner slope of every configuration of the proof-of-concept estimator.
4. Session-to-session spread of two estimators on the same flat runs.
5. Width of the two-level bootstrap interval against resampling runners only.
6. Simulated mechanisms: contribution to the error on mountain trails and to the difference
   between mountain trails and flat roads.
7. Indicative sample size of a study with measured oxygen uptake.

Reads results/fitrec_estimates.pkl, fitrec_revision.pkl, revision/gaps.csv and attribution.pkl;
writes results/revision2/*.csv and summary.json (used by make_tables_rev2.py).
Run after fitrec_revision_analysis.py.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import fitrec_revision_analysis as A

RES = A.RES
OUT = os.path.join(RES, "revision2")
os.makedirs(OUT, exist_ok=True)
HR_REST = 55.0
LABELS = A.LABELS
CONF = ["ASCENT", "T_road", "D_road", "v2_road", "v2_trail", "v2", "G_trail_hrgap", "G_trail_nodesc"]
EST = ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap", "ASCENT", "ASCENT_gh"]


def sets(df, e, frame_name):
    """Runs and runners that enter the matched comparison of estimator e."""
    S = A.build(df, e)
    nonflat = df[(df.c > 8)]
    with_est = nonflat[nonflat[e].notna()]
    paired = int(sum(s["y"].size for s in S.values()))
    used_flat = int(sum((s["M"].sum(0) > 0).sum() for s in S.values()))
    flat = df[df.cls == "flat"]
    o = dict(estimator=e, frame=frame_name, runs_total=int(len(df)), runners_total=int(df.userId.nunique()),
             flat_runs=int(len(flat)), flat_with_estimate=int(flat[e].notna().sum()),
             nonflat_runs=int(len(nonflat)), nonflat_with_estimate=int(len(with_est)),
             paired_runs=paired, paired_pct=float(paired / len(with_est) * 100),
             paired_runners=int(len(S)), flat_comparators_used=used_flat,
             runs_in_comparison=paired + used_flat)
    for b in LABELS:
        o[f"runs_{b}"] = int(sum((s["b"] == b).sum() for s in S.values()))
        o[f"runners_{b}"] = int(sum(1 for s in S.values() if (s["b"] == b).any()))
    return o


def within_slope(fr, e):
    """Per-runner regression of the estimate on climbing (per 10 m/km), time and duration; mean of the
    runners' slopes with a t interval.  Same model as fitrec_analysis.py and fitrec_revision_analysis.py."""
    rows = []
    for _, g in fr.groupby("userId"):
        g = g.dropna(subset=[e])
        if len(g) < 12 or g.c.std() < 3:
            continue
        X = np.column_stack([np.ones(len(g)), g.c / 10.0, (g.start_ts - g.start_ts.mean()) / (365 * 86400),
                             (g.dur - g.dur.mean()) / 3600.0])
        rows.append(np.linalg.lstsq(X, g[e].values, rcond=None)[0][1])
    x = np.array(rows)
    h = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return dict(estimator=e, n=int(x.size), slope=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h))


def spread_same_runs(fr, ests, a, b, seed=5):
    """SD of the estimates of a runner's flat runs, computed for every estimator of `ests` on the same
    flat runs (those with an estimate by all of them); medians over runners and paired comparison a - b."""
    f = fr[(fr.cls == "flat") & fr[ests].notna().all(axis=1)]
    g = f.groupby("userId")
    s = g[ests].std()
    s = s[g.size() >= 2].dropna()
    d = s[a] - s[b]
    rng = np.random.default_rng(seed)
    bs = [np.median(rng.choice(d.values, d.size)) for _ in range(5000)]
    return dict(a=a, b=b, n=int(len(s)), flat_runs=int(f.userId.isin(s.index).sum()), sd={e: float(s[e].median()) for e in ests},
                diff_med=float(d.median()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p=float(stats.wilcoxon(d).pvalue), frac_a_larger=float((d > 0).mean() * 100))


def runner_only_interval(S, seed=1, nb=5000):
    """Percentile interval of the trimmed mean when only the runners are resampled."""
    rows = A.runner_means(S)
    rng = np.random.default_rng(seed)
    out = {}
    for b in LABELS:
        x = np.array([rows[u][b] for u in rows if b in rows[u]])
        if x.size < 5:
            continue
        bs = [A.tmean(rng.choice(x, x.size)) for _ in range(nb)]
        out[b] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return out


def mechanisms():
    """Contribution of each simulated mechanism (error with all mechanisms minus error without it) to the
    error on mountain trails, on flat roads, and to their difference; same simulated runners on both."""
    a = pd.read_pickle(os.path.join(RES, "attribution.pkl"))
    rows = []
    for e in ("G_trail", "G_flat"):
        a["e"] = a[e] - a["target"]
        w = a.pivot_table(index=["seed", "cond"], columns="kind", values="e")
        base = w.xs("all", level="cond")
        for c in sorted(set(a.cond) - {"all"}):
            d = base - w.xs(c, level="cond")
            both = d[["mountain", "road_flat"]].dropna()
            rows.append(dict(estimator=e, mechanism=c.replace("no_", ""), mountain=float(d["mountain"].mean()),
                             flat=float(d["road_flat"].mean()), difference=float((both["mountain"] - both["road_flat"]).mean()),
                             n=int(len(both))))
        both = base[["mountain", "road_flat"]].dropna()
        rows.append(dict(estimator=e, mechanism="(error with all mechanisms)", mountain=float(base["mountain"].mean()),
                         flat=float(base["road_flat"].mean()), difference=float((both["mountain"] - both["road_flat"]).mean()),
                         n=int(len(both))))
    return rows


def n_ttest(d, power=0.80, alpha=0.05):
    """Smallest n of a two-sided one-sample t test with standardised effect d."""
    for n in range(3, 2000):
        tc = stats.t.ppf(1 - alpha / 2, n - 1)
        nc = d * np.sqrt(n)
        if 1 - stats.nct.cdf(tc, n - 1, nc) + stats.nct.cdf(-tc, n - 1, nc) >= power:
            return n


def main():
    df = pd.read_pickle(os.path.join(RES, "fitrec_estimates.pkl"))
    rev = pd.read_pickle(os.path.join(RES, "fitrec_revision.pkl"))
    df = df.merge(rev.drop(columns=["userId"]), on="id", how="left")
    df["bin"] = np.where(df.c <= 8, "flat", [A.bin_of(c) for c in df.c])
    test = df[df.userId % 2 == 1]
    dev = df[df.userId % 2 == 0]
    T1 = pd.read_csv(os.path.join(RES, "revision", "gaps.csv"))
    J, tabs = {}, []

    # ---- 1. runs that enter the matched comparison -------------------------------------------
    rows = [sets(df, e, "all") for e in ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap", "ASCENT", "ASCENT_gh", "v2"]]
    rows += [sets(test, e, "test") for e in CONF]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    J["sets"] = rows

    # ---- 2. heart-rate anchors: arithmetic and eligibility -----------------------------------
    e = "G_flat"
    k = {"maxm10": -10.0, "maxp10": +10.0}
    for a, d in k.items():
        ratio = (df.hr_max_u + d - HR_REST) / (df.hr_max_u - HR_REST)
        df[f"{e}_{a}_rescaled"] = 3.5 + (df[e] - 3.5) * ratio
    common = df[[e, f"{e}_maxm10", f"{e}_maxp10"]].notna().all(axis=1)
    sd0 = A.SEED_ALL[e]
    tabs += A.summarise(A.build(df, e), f"hr_base|{e}", seed=sd0)
    tabs += A.summarise(A.build(df, e, valid=common), f"hr_base_common|{e}", seed=70)
    for a in k:
        tabs += A.summarise(A.build(df, f"{e}_{a}"), f"hr_{a}_actual|{e}", seed=70)
        tabs += A.summarise(A.build(df, f"{e}_{a}_rescaled"), f"hr_{a}_rescaled|{e}", seed=sd0)
        tabs += A.summarise(A.build(df, f"{e}_{a}", valid=common), f"hr_{a}_common|{e}", seed=70)
        tabs += A.summarise(A.build(df, f"{e}_{a}_rescaled", valid=common), f"hr_{a}_rescaled_common|{e}", seed=70)
    g = "G_trail_hrgap"
    common_g = df[[g, f"{g}_maxm10", f"{g}_maxp10"]].notna().all(axis=1)
    tabs += A.summarise(A.build(df, g, valid=common_g), f"hr_base_common|{g}", seed=70)
    for a in k:
        tabs += A.summarise(A.build(df, f"{g}_{a}", valid=common_g), f"hr_{a}_common|{g}", seed=70)
    elig = {}
    nonflat = df.c > 8
    frac = lambda fr: float(((fr.hr_med - HR_REST) / (fr.hr_max_u - HR_REST)).median()) if len(fr) else float("nan")
    for a in k:
        col = f"{e}_{a}"
        for cls, m in (("flat", df.cls == "flat"), ("climbing", nonflat), ("hilly", df.c >= 25)):
            x = df[m]
            elig[f"{a}_{cls}"] = dict(base=int(x[e].notna().sum()), modified=int(x[col].notna().sum()),
                                      gained=int((x[e].isna() & x[col].notna()).sum()),
                                      lost=int((x[e].notna() & x[col].isna()).sum()))
        x = df[nonflat]
        gained, lost, kept = x[x[e].isna() & x[col].notna()], x[x[e].notna() & x[col].isna()], x[x[e].notna() & x[col].notna()]
        elig[f"{a}_intensity"] = dict(gained=frac(gained), lost=frac(lost), kept=frac(kept))
    elig["common_runs"] = int(common.sum())
    elig["ratio_m10"] = float(((df.hr_max_u - 10 - HR_REST) / (df.hr_max_u - HR_REST)).median())
    elig["ratio_p10"] = float(((df.hr_max_u + 10 - HR_REST) / (df.hr_max_u - HR_REST)).median())
    u = df.groupby("userId").hr_max_u.first()
    elig["runners_at_upper_limit"] = int((u >= 210).sum())
    elig["runners_at_lower_limit"] = int((u <= 150).sum())
    J["hr_eligibility"] = elig
    # runners whose data-derived HRmax is at the upper limit: the test without them (point estimates)
    capped = u[u >= 210].index
    nc = df[~df.userId.isin(capped)]
    cap = dict(runners=int(nc.userId.nunique()))
    for est in ("G_flat", "G_trail_hrgap"):
        rows = A.runner_means(A.build(nc, est))
        for b in ("25-40", ">40"):
            x = np.array([rows[r][b] for r in rows if b in rows[r]])
            cap[f"{est}|{b}"] = dict(trim=float(A.tmean(x)), n=int(x.size))
    J["hr_cap"] = cap

    # ---- 3. within-runner slopes of every configuration --------------------------------------
    sl = []
    for nm, fr in (("test", test), ("dev", dev), ("allr", df)):
        for est in CONF + ["G_flat", "G_trail"]:
            sl.append(dict(set=nm, **within_slope(fr, est)))
    pd.DataFrame(sl).to_csv(os.path.join(OUT, "slopes.csv"), index=False)
    J["slopes"] = sl

    # ---- 4. session-to-session spread on the same flat runs ----------------------------------
    J["spread"] = {nm: spread_same_runs(fr, CONF, "v2", "G_trail_hrgap") for nm, fr in (("test", test), ("allr", df))}

    # ---- 5. two-level bootstrap against resampling runners only ------------------------------
    ratios, flips = [], 0
    for nm, fr, ests in (("all", df, EST), ("test", test, CONF)):
        for est in ests:
            ro = runner_only_interval(A.build(fr, est))
            for b, (lo, hi) in ro.items():
                r = T1[(T1.label == f"{nm}|{est}") & (T1.bin == b)].iloc[0]
                ratios.append((r.hi - r.lo) / (hi - lo))
                flips += int((r.lo <= 0 <= r.hi) and not (lo <= 0 <= hi))
    reps = A.boot(A.build(df, "G_flat"), seed=A.SEED_ALL["G_flat"])
    J["boot_width"] = dict(cells=len(ratios), ratio_min=float(min(ratios)), ratio_max=float(max(ratios)),
                           includes_zero_only_two_level=flips, classic_top_mean_of_replicates=float(reps[">40"].mean()))

    # ---- 6. simulated mechanisms: error and difference between terrains -----------------------
    mech = mechanisms()
    pd.DataFrame(mech).to_csv(os.path.join(OUT, "mechanisms.csv"), index=False)
    J["mechanisms"] = mech

    # ---- 7. indicative sample size ------------------------------------------------------------
    sd = float(T1[(T1.label == "all|G_flat") & T1.bin.isin(["25-40", ">40"])].sd_runners.mean())
    J["sample_size"] = dict(sd=sd, n_3p5=n_ttest(3.5 / sd), n_2p0=n_ttest(2.0 / sd))

    pd.DataFrame(tabs).to_csv(os.path.join(OUT, "gaps.csv"), index=False)
    json.dump(J, open(os.path.join(OUT, "summary.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(tabs)[["label", "bin", "trim", "lo", "hi", "n_runners", "n_runs"]].round(2).to_string())
    print(pd.DataFrame(sl).round(2).to_string())
    print(pd.DataFrame(mech).round(2).to_string())
    print(json.dumps({k_: v for k_, v in J.items() if k_ in ("spread", "boot_width", "sample_size", "hr_eligibility")}, indent=1))


if __name__ == "__main__":
    main()
