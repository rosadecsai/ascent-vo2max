"""Step 3 of the terrain test: every analysis of the field data.

Reads runs.pkl (s2_estimates.py) and writes, in <TERRAIN_OUT>/field/:

    gaps.csv            terrain-associated difference by climbing class for every analysis
                        (label = <analysis>|<estimator>), with two-level bootstrap intervals
    paired.csv          paired differences between reconstructions on the same runs
    slopes.csv          within-runner slope of the estimate on climbing
    individual.csv      distribution of the runner-level differences (heterogeneity)
    runner_level.csv    one row per runner, class and reconstruction
    grade_bins.csv      differences computed from the windows of each grade bin of a run
    detrended.csv       differences against the trend of all the runner's flat runs,
                        for runs with and without a flat comparator within 30 days
    flow.csv, sets.csv, coverage.csv, matching.csv, compare_*.csv, summary.json
    analysis_runs.csv   one row per valid run: the traceable analytical dataset

Sets of runs
    design   runners with >= 5 flat and >= 5 hilly valid runs; their most recent 30 flat,
             60 hilly and 20 intermediate runs (the design of releases v1.0.0 to v1.2.0)
    nocap    every valid run of those runners
    all      every valid run of every runner
    others   every valid run of the runners who are not in the design set

    TERRAIN_OUT=/path/to/out python s3_field.py [n_workers]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

import core as K

OUT = os.path.join(K.OUT, "field")
DAY = 86400
NB = 2000
TRIM = 0.1
EST = ["G_flat", "G_trail", "G_trail_nodesc", "G_trail_hrgap"]
MAIN3 = ["G_flat", "G_trail", "G_trail_hrgap"]
SEED = {"G_flat": 10, "G_trail": 11, "G_trail_nodesc": 12, "G_trail_hrgap": 13}
LABELS = K.LABELS
_R = {}


def tmean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(stats.trim_mean(x, TRIM)) if x.size else np.nan


def runs():
    if "r" not in _R:
        r = pd.read_pickle(os.path.join(K.OUT, "runs.pkl"))
        r = r[r.quality].sort_values(["userId", "start_ts", "id"]).reset_index(drop=True)
        r["first"] = first_records(r)
        _R["r"] = r
    return _R["r"]


def first_records(d):
    """Index of the first record of each group of overlapping records of a runner (the dataset
    stores some sessions more than once)."""
    first = np.empty(len(d), dtype=np.int64)
    for _, g in d.groupby("userId", sort=False):
        end, head = -np.inf, None
        for i, s, e in zip(g.index, g.start_ts.values, (g.start_ts + g.dur).values):
            if s < end:
                first[i] = head
                end = max(end, e)
            else:
                head, end = i, e
                first[i] = i
    return first


def frame(name):
    r = runs()
    if name == "design":
        return r[r.design]
    if name == "nocap":
        return r[r.design_runner]
    if name == "all":
        return r
    if name == "others":
        return r[~r.design_runner]
    if name == "design_nodup":
        d = r[r.design]
        return d[first_records(d.reset_index(drop=True)) == np.arange(len(d))]
    if name == "all_nodup":
        return r[r["first"] == r.index]
    if name.startswith("design_spacing_"):
        d = r[r.design]
        return d[d.spacing <= 7] if name.endswith("fine") else d[d.spacing > 7]
    if name.startswith("all_spacing_"):
        return r[r.spacing <= 7] if name.endswith("fine") else r[r.spacing > 7]
    if name in ("all_male", "all_female"):
        return r[r.gender == name.split("_")[1]]
    raise KeyError(name)


# ------------------------------------------------------------------------------------------
# per-runner structures, differences and bootstrap
# ------------------------------------------------------------------------------------------
def comp_similar(tar, flat):
    """Comparators of similar duration (ratio 0.75 to 1.33) and intensity (within 0.05 of the HR reserve)."""
    r = tar.dur.values[:, None] / flat.dur.values[None, :]
    di = np.abs(tar["int"].values[:, None] - flat["int"].values[None, :])
    return (r >= 0.75) & (r <= 1 / 0.75) & (di <= 0.05)


def build(df, e, window=30, comp_filter=None, ref=None, valid=None):
    """Per runner: the non-flat runs with an estimate and their flat comparators (flat runs of the
    same runner that started within +-window days and have an estimate by the reference method)."""
    ref = ref or e
    W = window * DAY
    out = {}
    use = df if valid is None else df[valid]
    for uid, g in use.groupby("userId"):
        flat = g[(g.cls == "flat") & g[ref].notna()]
        tar = g[(g.c > 8) & g[e].notna()]
        if len(flat) == 0 or len(tar) == 0:
            continue
        ft, tt = flat.start_ts.values, tar.start_ts.values
        lo = np.searchsorted(ft, tt - W, side="left")
        hi = np.searchsorted(ft, tt + W, side="right")
        M = None
        if comp_filter is not None:
            M = (np.abs(tt[:, None] - ft[None, :]) <= W) & comp_filter(tar, flat)
            keep = M.any(1)
        else:
            keep = hi > lo
        if not keep.any():
            continue
        tar, lo, hi, tt = tar[keep], lo[keep], hi[keep], tt[keep]
        s = dict(y=tar[e].values, b=np.array([K.bin_of(c) for c in tar.c.values]), f=flat[ref].values, lo=lo, hi=hi,
                 ids=tar.id.values, fids=flat.id.values, c=tar.c.values)
        if M is not None:
            s["M"] = M[keep].astype(float)
            s["ncomp"] = s["M"].sum(1)
            dt = np.abs(tt[:, None] - ft[None, :]) / DAY
            s["dt"] = (dt * s["M"]).sum(1) / s["ncomp"]
        else:
            s["ncomp"] = (hi - lo).astype(float)
            cs = np.concatenate([[0.0], np.cumsum(ft.astype(float))])
            # mean absolute time distance to the comparators
            mid = np.searchsorted(ft, tt, side="right")
            mid = np.clip(mid, lo, hi)
            s["dt"] = ((tt * (mid - lo) - (cs[mid] - cs[lo])) + ((cs[hi] - cs[mid]) - tt * (hi - mid))) / s["ncomp"] / DAY
        out[uid] = s
    return out


def run_gaps(s, w_f=None):
    """Difference of every run of a runner: estimate minus the (weighted) mean of its comparators."""
    f = s["f"]
    w = np.ones(f.size) if w_f is None else w_f
    if "M" in s:
        den = s["M"] @ w
        num = s["M"] @ (w * f)
    else:
        cw = np.concatenate([[0.0], np.cumsum(w)])
        cf = np.concatenate([[0.0], np.cumsum(w * f)])
        den = cw[s["hi"]] - cw[s["lo"]]
        num = cf[s["hi"]] - cf[s["lo"]]
    ok = den > 0
    gap = np.full(s["y"].size, np.nan)
    gap[ok] = s["y"][ok] - num[ok] / den[ok]
    return gap, ok


def runner_means(S, wr=None, wf=None):
    """Per-runner mean difference by class (optionally with bootstrap weights)."""
    rows = {}
    for uid, s in S.items():
        gap, ok = run_gaps(s, None if wf is None else wf[uid])
        w_r = np.ones(s["y"].size) if wr is None else wr[uid]
        o = {}
        for b in LABELS:
            m = (s["b"] == b) & ok & (w_r > 0)
            if m.any():
                o[b] = np.average(gap[m], weights=w_r[m])
        rows[uid] = o
    return rows


def boot(S, seed=0, nb=NB, paired_with=None):
    """Two-level bootstrap of the trimmed mean by class: runners are resampled with replacement and,
    within each resampled runner, the flat runs and the other runs are resampled as well; a flat run
    keeps one weight for all the runs it is compared with."""
    rng = np.random.default_rng(seed)
    uids = np.array(sorted(S))
    reps = {b: [] for b in LABELS}
    for _ in range(nb):
        samp = rng.choice(uids, uids.size, replace=True)
        wr, wf = {}, {}
        for u in set(samp.tolist()):
            wr[u] = rng.multinomial(S[u]["y"].size, np.full(S[u]["y"].size, 1.0 / S[u]["y"].size)).astype(float)
            wf[u] = rng.multinomial(S[u]["f"].size, np.full(S[u]["f"].size, 1.0 / S[u]["f"].size)).astype(float)
        rows = runner_means({u: S[u] for u in wr}, wr, wf)
        if paired_with is not None:
            rows2 = runner_means({u: paired_with[u] for u in wr if u in paired_with}, wr, wf)
        for b in LABELS:
            if paired_with is None:
                x = [rows[u][b] for u in samp if b in rows[u]]
            else:
                x = [rows[u][b] - rows2[u][b] for u in samp if u in rows2 and b in rows[u] and b in rows2[u]]
            if len(x) >= 5:
                reps[b].append(tmean(x))
    return {b: np.asarray(v) for b, v in reps.items()}


def summarise(S, label, seed=0, nb=NB):
    rows = runner_means(S)
    reps = boot(S, seed, nb)
    out = []
    for b in LABELS:
        x = np.array([rows[u][b] for u in rows if b in rows[u]])
        n_runs = int(sum((s["b"] == b).sum() for s in S.values()))
        if x.size < 5:
            continue
        lo, hi = np.percentile(reps[b], [2.5, 97.5])
        h = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
        out.append(dict(label=label, bin=b, trim=tmean(x), lo=lo, hi=hi, median=np.median(x), mean=x.mean(),
                        mean_lo=x.mean() - h, mean_hi=x.mean() + h, n_runners=int(x.size), n_runs=n_runs,
                        sd_runners=x.std(ddof=1), frac_neg=float((x < 0).mean() * 100), nb=nb))
    return out


def same_runs(Sa, Sb):
    A, B = {}, {}
    for u in set(Sa) & set(Sb):
        common = np.intersect1d(Sa[u]["ids"], Sb[u]["ids"])
        if common.size == 0:
            continue
        for src, dst in ((Sa, A), (Sb, B)):
            s = src[u]
            k = np.isin(s["ids"], common)
            dst[u] = {key: (val[k] if key in ("y", "b", "lo", "hi", "ids", "ncomp", "dt", "c", "M") else val) for key, val in s.items()}
    return A, B


# ------------------------------------------------------------------------------------------
# tasks run in parallel (each returns rows for gaps.csv or paired.csv)
# ------------------------------------------------------------------------------------------
def task_gap(args):
    label, fr, e, kw, seed, nb = args
    df = frame(fr)
    kw = dict(kw)
    if kw.pop("similar", False):
        kw["comp_filter"] = comp_similar
    if kw.pop("common", False):
        kw["valid"] = df[EST].notna().all(axis=1)
    col = kw.pop("col", e)
    S = build(df, col, **kw)
    return "gap", summarise(S, f"{label}|{e}", seed=seed, nb=nb)


def task_paired(args):
    label, fr, e1, e2, seed, nb = args
    df = frame(fr)
    v = df[e1].notna() & df[e2].notna()
    S1, S2 = build(df, e1, valid=v), build(df, e2, valid=v)
    r1, r2 = runner_means(S1), runner_means(S2)
    reps = boot(S1, seed, nb, paired_with=S2)
    out = []
    for b in LABELS:
        x = np.array([r1[u][b] - r2[u][b] for u in r1 if u in r2 and b in r1[u] and b in r2[u]])
        if x.size < 5:
            continue
        lo, hi = np.percentile(reps[b], [2.5, 97.5])
        out.append(dict(label=label, frame=fr, a=e1, b=e2, bin=b, trim=tmean(x), lo=lo, hi=hi, median=float(np.median(x)),
                        n_runners=int(x.size), frac_a_lower=float((x < 0).mean() * 100),
                        p_wilcoxon=float(stats.wilcoxon(x).pvalue) if x.size >= 6 else np.nan))
    return "paired", out


def run_task(t):
    return (task_gap if t[0] == "gap" else task_paired)(t[1])


def tasks():
    T = []
    for fr in ("design", "nocap", "all", "others"):
        for e in EST:
            T.append(("gap", (fr, fr, e, {}, SEED[e], NB)))
    for fr in ("design", "all"):
        for e in EST:
            T.append(("gap", (f"{fr}_common", fr, e, dict(common=True), 30 + EST.index(e), NB)))
            T.append(("gap", (f"{fr}_similar", fr, e, dict(similar=True), 50 + EST.index(e), NB)))
            T.append(("gap", (f"{fr}_nolabels", fr, e, dict(col=e + "_nl"), 60 + EST.index(e), NB)))
            T.append(("gap", (f"{fr}_nodup", fr + "_nodup", e, {}, SEED[e], NB)))
            for days in (15, 60, 90):
                T.append(("gap", (f"{fr}_win{days}", fr, e, dict(window=days), 160, NB)))
            for sp in ("fine", "coarse"):
                T.append(("gap", (f"{fr}_spacing_{sp}", f"{fr}_spacing_{sp}", e, {}, 140, NB)))
        for e in MAIN3:
            for a in ("rest45", "rest65", "maxm10", "maxp10", "maxm10r", "maxp10r"):
                T.append(("gap", (f"{fr}_{a}", fr, e, dict(col=f"{e}_{a}"), 70, NB)))
        for a, b in (("G_flat", "G_trail_hrgap"), ("G_trail", "G_trail_hrgap"), ("G_flat", "G_trail"), ("G_trail_nodesc", "G_trail_hrgap")):
            T.append(("paired", (f"{fr}|{a}-{b}", fr, a, b, 120, NB)))
    for sx in ("all_male", "all_female"):
        for e in MAIN3:
            T.append(("gap", (sx, sx, e, {}, 180, NB)))
    return T


# ------------------------------------------------------------------------------------------
# analyses without the bootstrap of comparators
# ------------------------------------------------------------------------------------------
def within_slopes(df, e, min_runs=12):
    rows = []
    for uid, g in df.groupby("userId"):
        g = g.dropna(subset=[e])
        if len(g) < min_runs or g.c.std() < 3:
            continue
        base = [np.ones(len(g)), g.c.values / 10.0, (g.start_ts.values - g.start_ts.values.mean()) / (365 * DAY),
                (g.dur.values - g.dur.values.mean()) / 3600.0]
        b1 = np.linalg.lstsq(np.column_stack(base), g[e].values, rcond=None)[0]
        b2 = np.linalg.lstsq(np.column_stack(base + [(g["int"].values - g["int"].values.mean()) * 10]), g[e].values, rcond=None)[0]
        rows.append(dict(userId=uid, slope=b1[1], per_hour=b1[3], slope_int=b2[1], n=len(g)))
    return pd.DataFrame(rows)


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    h = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def noise_floor(df, ests, seed=0, n_splits=50):
    """Flat-versus-flat control: each runner's flat runs are split at random into two halves; the SD
    across runners of the difference between the two half means, averaged over 50 splits."""
    rng = np.random.default_rng(seed)
    flats = {uid: g[g.cls == "flat"][ests].values for uid, g in df.groupby("userId")}
    sds = []
    for _ in range(n_splits):
        rows = []
        for uid, a in flats.items():
            if len(a) < 4:
                continue
            idx = rng.permutation(len(a))
            h = len(idx) // 2
            rows.append(np.nanmean(a[idx[:h]], axis=0) - np.nanmean(a[idx[h:]], axis=0))
        sds.append(np.nanstd(np.array(rows), axis=0, ddof=1))
    c_sd = np.mean(sds, axis=0)
    sess = df[df.cls == "flat"].groupby("userId")[ests].std().median()
    return {e: dict(control_sd=float(c_sd[i]), session_sd=float(sess[e])) for i, e in enumerate(ests)}


def individual(df, e, label):
    """Runner-level differences by class: distribution and between-runner heterogeneity.

    tau2 (variance of the runners' true mean differences) = variance of the runner means minus the
    mean of their sampling variances (method of moments); runners with one run get the pooled
    within-runner variance."""
    S = build(df, e)
    per_run, per_runner = [], []
    for uid, s in S.items():
        gap, ok = run_gaps(s)
        for b in LABELS:
            m = (s["b"] == b) & ok
            if m.any():
                x = gap[m]
                per_runner.append(dict(userId=uid, bin=b, mean=x.mean(), n=int(x.size), sd=x.std(ddof=1) if x.size > 1 else np.nan))
        per_run.append(pd.DataFrame(dict(userId=uid, id=s["ids"], bin=s["b"], c=s["c"], d=gap, ncomp=s["ncomp"], dt=s["dt"])))
    pr = pd.DataFrame(per_runner)
    out = []
    for b in LABELS:
        x = pr[pr.bin == b]
        if len(x) < 5:
            continue
        sw2 = np.nansum((x.n - 1) * x.sd ** 2) / max(np.nansum(x.n[x.n > 1] - 1), 1)       # pooled within-runner variance
        v = np.where(x.n > 1, x.sd ** 2 / x.n, sw2 / x.n)
        tau2 = max(x["mean"].var(ddof=1) - v.mean(), 0.0)
        t = np.where(x.n >= 5, x["mean"] / np.sqrt(x.sd ** 2 / x.n), np.nan)
        crit = stats.t.ppf(0.975, np.maximum(x.n - 1, 1))
        n5 = int((x.n >= 5).sum())
        m = x["mean"].values
        out.append(dict(label=label, estimator=e, bin=b, n_runners=len(x), n_runs=int(x.n.sum()), mean=m.mean(), median=np.median(m),
                        q25=np.percentile(m, 25), q75=np.percentile(m, 75), p2_5=np.percentile(m, 2.5), p97_5=np.percentile(m, 97.5),
                        min=m.min(), max=m.max(), frac_neg=(m < 0).mean() * 100, frac_below_1met=(m < -3.5).mean() * 100,
                        frac_above_1met=(m > 3.5).mean() * 100, sd_observed=m.std(ddof=1), sd_within=np.sqrt(sw2), tau=np.sqrt(tau2),
                        pi_lo=m.mean() - 1.96 * np.sqrt(tau2), pi_hi=m.mean() + 1.96 * np.sqrt(tau2),
                        run_pi_lo=m.mean() - 1.96 * np.sqrt(tau2 + sw2), run_pi_hi=m.mean() + 1.96 * np.sqrt(tau2 + sw2),
                        n_runners_5runs=n5, frac_sig_neg=float(np.nansum(t < -crit) / max(n5, 1) * 100),
                        frac_sig_pos=float(np.nansum(t > crit) / max(n5, 1) * 100)))
    pr["label"], pr["estimator"] = label, e
    runs_ = pd.concat(per_run, ignore_index=True)
    runs_["estimator"] = e
    return out, pr, runs_


def detrended(df, e, label):
    """Differences that need no comparator close in time: each run minus the linear trend, over
    time, of all the flat runs of the runner with an estimate (runners with >= 5 such runs).
    Reported for the runs with and without a flat comparator within +-30 days."""
    S = build(df, e)
    paired_ids = set(np.concatenate([s["ids"] for s in S.values()]).tolist()) if S else set()
    rows = []
    for uid, g in df.groupby("userId"):
        flat = g[(g.cls == "flat") & g[e].notna()]
        tar = g[(g.c > 8) & g[e].notna()]
        if len(flat) < 5 or len(tar) == 0:
            continue
        t0 = flat.start_ts.values.mean()
        x = (flat.start_ts.values - t0) / (365 * DAY)
        if np.ptp(x) > 0:
            b = np.polyfit(x, flat[e].values, 1)
        else:
            b = np.array([0.0, flat[e].values.mean()])
        ref = np.polyval(b, (tar.start_ts.values - t0) / (365 * DAY))
        # do not extrapolate the trend beyond the dates of the flat runs
        inside = (tar.start_ts.values >= flat.start_ts.values.min()) & (tar.start_ts.values <= flat.start_ts.values.max())
        ref = np.where(inside, ref, np.where(tar.start_ts.values < flat.start_ts.values.min(), np.polyval(b, x.min()), np.polyval(b, x.max())))
        rows.append(pd.DataFrame(dict(userId=uid, id=tar.id.values, bin=[K.bin_of(c) for c in tar.c.values], d=tar[e].values - ref,
                                      paired=[i in paired_ids for i in tar.id.values])))
    if not rows:
        return []
    R = pd.concat(rows, ignore_index=True)
    out = []
    rng = np.random.default_rng(7)
    for sub, name in ((R[R.paired], "paired"), (R[~R.paired], "unpaired"), (R, "both")):
        for b in LABELS:
            u = sub[sub.bin == b].groupby("userId").d.mean().values
            if u.size < 5:
                continue
            bs = [tmean(rng.choice(u, u.size)) for _ in range(2000)]
            out.append(dict(label=label, estimator=e, subset=name, bin=b, trim=tmean(u), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                            median=float(np.median(u)), n_runners=int(u.size), n_runs=int((sub.bin == b).sum())))
    return out


def grade_bins(df, label):
    """Where in a run the difference arises: the estimate computed from the valid windows of one
    grade bin of a run, minus the run-level estimates of the same flat comparators.  Runner means,
    then the 10 % trimmed mean over runners with a runner-level bootstrap interval."""
    out = []
    rng = np.random.default_rng(11)
    for e in MAIN3:
        v = e[2:]
        S = build(df, e)
        for kind, pre in (("all windows", "gb"), ("after 60 s in the bin", "gs")):
            rows = []
            look = df.set_index("id")
            for uid, s in S.items():
                gap, ok = run_gaps(s)
                comp = s["y"] - gap                                   # mean of the comparators of each run
                for lab in K.GRADE_LABELS:
                    val = look.loc[s["ids"], f"{pre}_{v}_{lab}"].values
                    nwin = look.loc[s["ids"], ("gbn_" if pre == "gb" else "gsn_") + lab].values
                    rows.append(pd.DataFrame(dict(userId=uid, grade=lab, c=s["c"], d=val - comp, nwin=nwin)))
            R = pd.concat(rows, ignore_index=True).dropna(subset=["d"])
            for cls, sub in (("8-25", R[R.c < 25]), (">=25", R[R.c >= 25]), (">8", R)):
                for lab in K.GRADE_LABELS:
                    x = sub[sub.grade == lab]
                    u = x.groupby("userId").d.mean().values
                    if u.size < 5:
                        continue
                    bs = [tmean(rng.choice(u, u.size)) for _ in range(2000)]
                    out.append(dict(label=label, estimator=e, windows=kind, climbing=cls, grade=lab, trim=tmean(u), lo=np.percentile(bs, 2.5),
                                    hi=np.percentile(bs, 97.5), median=float(np.median(u)), n_runners=int(u.size), n_runs=int(len(x)),
                                    windows_per_run=float(x.nwin.median())))
    return out


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else np.nan


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))) if x.size else (np.nan, np.nan, np.nan)


def compare(a, b, cols, name_a, name_b, what):
    rows = []
    for col, lab in cols:
        ma, mb = q(a[col]), q(b[col])
        rows.append(dict(comparison=what, variable=lab, group_a=name_a, n_a=int(a[col].notna().sum()), med_a=ma[0], q1_a=ma[1], q3_a=ma[2],
                         group_b=name_b, n_b=int(b[col].notna().sum()), med_b=mb[0], q1_b=mb[1], q3_b=mb[2], smd=smd(a[col], b[col])))
    return rows


def sets(df, e, label):
    S = build(df, e)
    flat = df[df.cls == "flat"]
    non = df[df.c > 8]
    ne = non[non[e].notna()]
    used = set()
    for s in S.values():
        for lo, hi in zip(s["lo"], s["hi"]):
            used.update(s["fids"][lo:hi].tolist())
    o = dict(label=label, estimator=e, runs_total=len(df), runners_total=df.userId.nunique(), flat_runs=len(flat),
             flat_with_estimate=int(flat[e].notna().sum()), nonflat_runs=len(non), nonflat_with_estimate=len(ne),
             runners_with_nonflat_estimate=int(ne.userId.nunique()),
             paired_runs=int(sum(s["y"].size for s in S.values())), paired_runners=len(S), flat_comparators_used=len(used))
    o["paired_pct"] = o["paired_runs"] / max(o["nonflat_with_estimate"], 1) * 100
    for b in LABELS:
        o[f"runs_{b}"] = int(sum((s["b"] == b).sum() for s in S.values()))
        o[f"runners_{b}"] = int(sum(1 for s in S.values() if (s["b"] == b).any()))
    nc = np.concatenate([s["ncomp"] for s in S.values()])
    dt = np.concatenate([s["dt"] for s in S.values()])
    o.update(ncomp_med=float(np.median(nc)), ncomp_q1=float(np.percentile(nc, 25)), ncomp_q3=float(np.percentile(nc, 75)),
             one_comp_pct=float((nc == 1).mean() * 100), dt_med=float(np.median(dt)))
    return o


def participants(df):
    g = df.groupby("userId")
    yrs = pd.to_datetime(df.start_ts, unit="s").dt.year
    sex = g.gender.first()
    span = (g.start_ts.max() - g.start_ts.min()) / DAY
    return dict(n=int(df.userId.nunique()), n_runs=int(len(df)), male=int((sex == "male").sum()), female=int((sex == "female").sum()),
                unknown=int((~sex.isin(["male", "female"])).sum()), runs_med=float(g.size().median()), runs_q1=float(g.size().quantile(.25)),
                runs_q3=float(g.size().quantile(.75)), span_med_days=float(span.median()), year_min=int(yrs.min()), year_max=int(yrs.max()),
                share_2013_2015=float(yrs.between(2013, 2015).mean() * 100), dur_med=float(df.dur.median() / 60),
                dur_q1=float(df.dur.quantile(.25) / 60), dur_q3=float(df.dur.quantile(.75) / 60), dist_med=float(df.dist_s.median() / 1000),
                v_med=float(df.v_mean.median()), hrmax_med=float(g.hr_max_u.first().median()), hrmax_q1=float(g.hr_max_u.first().quantile(.25)),
                hrmax_q3=float(g.hr_max_u.first().quantile(.75)), hrmax_at_cap=int((g.hr_max_u.first() >= 210).sum()),
                hrmax_at_floor=int((g.hr_max_u.first() <= 150).sum()), spacing_med=float(df.spacing.median()),
                flat=int((df.cls == "flat").sum()), mid=int((df.cls == "mid").sum()), hilly=int((df.cls == "hilly").sum()),
                steep=int((df.c >= 40).sum()), orienteering=int((df.sport == "orienteering").sum()))


def main(n_workers=12):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    full = pd.read_pickle(os.path.join(K.OUT, "runs.pkl"))
    r = runs()
    J = {}

    # ---- selection flow ---------------------------------------------------------------------
    m = pd.Series(True, index=full.index)
    flow = []
    for name, f in K.FLOW:
        before = int(m.sum())
        m &= f(full).fillna(False)
        flow.append(dict(step=name, runs=int(m.sum()), runners=int(full[m].userId.nunique()), removed=before - int(m.sum())))
    for fr, name in (("nocap", "runners with >= 5 flat and >= 5 hilly valid runs (all their valid runs)"),
                     ("design", "design set: their most recent 30 flat, 60 hilly and 20 intermediate runs")):
        d = frame(fr)
        flow.append(dict(step=name, runs=len(d), runners=d.userId.nunique(), removed=np.nan))
    pd.DataFrame(flow).to_csv(os.path.join(OUT, "flow.csv"), index=False)
    J["flow"] = flow
    J["workouts_all_sports_note"] = "the FitRec release has 253020 workouts of 1104 users; the extract keeps running workouts with HR, GPS and altitude"
    J["participants"] = {fr: participants(frame(fr)) for fr in ("design", "nocap", "all", "others")}
    J["duplicates"] = {fr: dict(records=len(frame(fr)), distinct=len(frame(fr + "_nodup"))) for fr in ("design", "all")}

    # ---- sets, coverage -----------------------------------------------------------------------
    st = [sets(frame(fr), e, fr) for fr in ("design", "nocap", "all", "others") for e in EST]
    pd.DataFrame(st).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    cov = []
    for fr in ("design", "all"):
        d = frame(fr)
        for e in EST:
            for b in ["flat"] + LABELS:
                x = d[d.bin == b]
                cov.append(dict(label=fr, estimator=e, bin=b, runs=len(x), runners=x.userId.nunique(), valid=int(x[e].notna().sum()),
                                valid_pct=float(x[e].notna().mean() * 100)))
    pd.DataFrame(cov).to_csv(os.path.join(OUT, "coverage.csv"), index=False)
    desc = []
    for fr in ("design", "all"):
        d = frame(fr)
        c = d.groupby("bin").agg(runs=("id", "size"), runners=("userId", "nunique"), dur_med=("dur", lambda x: x.median() / 60),
                                 int_med=("int", "median"), v_med=("v_mean", "median"), spacing_med=("spacing", "median"),
                                 c_med=("c", "median")).loc[["flat"] + LABELS].reset_index()
        c.insert(0, "label", fr)
        desc.append(c)
    pd.concat(desc).to_csv(os.path.join(OUT, "bins_descriptive.csv"), index=False)
    print("sets", f"{time.time() - t0:.0f} s", flush=True)

    # ---- included versus excluded -------------------------------------------------------------
    rc = [("dur_min", "duration (min)"), ("dist_km", "distance (km)"), ("c", "climbing (m/km)"), ("v_mean", "mean speed (m/s)"),
          ("hr_med", "median HR (bpm)"), ("int", "median HR as fraction of HR reserve"), ("spacing", "sample spacing (s)"),
          ("year", "year"), ("G_flat", "classic estimate"), ("G_trail_hrgap", "HR-GAP estimate")]
    rr = r.copy()
    rr["dur_min"], rr["dist_km"] = rr.dur / 60, rr.dist_s / 1000
    rr["year"] = pd.to_datetime(rr.start_ts, unit="s").dt.year + (pd.to_datetime(rr.start_ts, unit="s").dt.day_of_year - 1) / 365.0
    comp = []
    for fr in ("design", "all"):
        d = rr[rr.design] if fr == "design" else rr
        S = build(d, "G_flat")
        pid = set(np.concatenate([s["ids"] for s in S.values()]).tolist())
        ne = d[(d.c > 8) & d.G_flat.notna()]
        for b in ["any"] + LABELS:
            x = ne if b == "any" else ne[ne.bin == b]
            comp += [dict(o, bin=b) for o in compare(x[x.id.isin(pid)], x[~x.id.isin(pid)], rc, "with a flat comparator", "without",
                                                      f"{fr}: runs with climbing and an estimate")]
        non = d[d.c > 8]
        comp += [dict(o, bin="any") for o in compare(non[non.G_flat.notna()], non[non.G_flat.isna()], rc[:8], "with an estimate", "without",
                                                      f"{fr}: runs with climbing")]
    dq = rr[rr.design_runner]
    comp += [dict(o, bin="any") for o in compare(dq[dq.design], dq[~dq.design], rc, "kept (most recent)", "left out by the caps",
                                                  "valid runs of the runners of the design set")]
    pd.DataFrame(comp).to_csv(os.path.join(OUT, "compare_runs.csv"), index=False)
    # runner level: runners of the design set versus the other runners with valid runs
    g = rr.groupby("userId")
    ru = pd.DataFrame(dict(design=g.design_runner.first(), n_runs=g.size(), share_flat=g.apply(lambda x: (x.cls == "flat").mean() * 100),
                           share_hilly=g.apply(lambda x: (x.cls == "hilly").mean() * 100), dur_min=g.dur_min.median(), v_mean=g.v_mean.median(),
                           hr_med=g.hr_med.median(), hr_max_u=g.hr_max_u.first(), year=g.year.median(), span_days=(g.start_ts.max() - g.start_ts.min()) / DAY,
                           flat_classic=g.apply(lambda x: x[x.cls == "flat"].G_flat.mean()), male=(g.gender.first() == "male") * 100.0,
                           female=(g.gender.first() == "female") * 100.0))
    uc = [("n_runs", "valid runs per runner"), ("share_flat", "flat runs (%)"), ("share_hilly", "hilly runs (%)"), ("dur_min", "median duration (min)"),
          ("v_mean", "median speed (m/s)"), ("hr_med", "median HR (bpm)"), ("hr_max_u", "HRmax anchor (bpm)"), ("year", "median year"),
          ("span_days", "days between first and last run"), ("flat_classic", "classic estimate on flat runs")]
    cu = compare(ru[ru.design], ru[~ru.design], uc, "runners of the design set", "other runners", "runners with valid runs")
    S_all = build(rr, "G_flat")
    ru["in_all"] = ru.index.isin(list(S_all))
    cu += compare(ru[ru.in_all], ru[~ru.in_all], uc, "runners in the all-runs comparison", "runners not in it", "runners with valid runs")
    pd.DataFrame(cu).to_csv(os.path.join(OUT, "compare_runners.csv"), index=False)
    J["runner_groups"] = dict(design=int(ru.design.sum()), others=int((~ru.design).sum()), in_all=int(ru.in_all.sum()), not_in_all=int((~ru.in_all).sum()),
                              male_design=float(ru[ru.design].male.mean()), male_others=float(ru[~ru.design].male.mean()),
                              female_design=int((ru[ru.design].female > 0).sum()), female_others=int((ru[~ru.design].female > 0).sum()),
                              female_in_all=int((ru[ru.in_all].female > 0).sum()), male_in_all=int((ru[ru.in_all].male > 0).sum()),
                              others_in_all=int((ru.in_all & ~ru.design).sum()))
    print("comparisons", f"{time.time() - t0:.0f} s", flush=True)

    # ---- slopes, control, individual level, detrended, grade bins ------------------------------
    sl, ind, prs, det, gb = [], [], [], [], []
    J["noise"], J["slopes_individual"] = {}, {}
    per_run_all = None
    for fr in ("design", "all", "others"):
        d = frame(fr)
        J["noise"][fr] = noise_floor(d, EST)
        for e in EST:
            s = within_slopes(d, e)
            for col in ("slope", "slope_int", "per_hour"):
                mm, lo, hi = mean_ci(s[col])
                sl.append(dict(label=fr, estimator=e, quantity=col, mean=mm, lo=lo, hi=hi, n=len(s), median=float(s[col].median()),
                               frac_neg=float((s[col] < 0).mean() * 100), sd=float(s[col].std())))
            o, pr, pru = individual(d, e, fr)
            ind += o
            prs.append(pr)
            det += detrended(d, e, fr)
            if fr == "all":
                pru = pru.rename(columns={"d": "d_" + e, "ncomp": "ncomp_" + e})[["id", "d_" + e, "ncomp_" + e]]
                per_run_all = pru if per_run_all is None else per_run_all.merge(pru, on="id", how="outer")
        if fr != "others":
            gb += grade_bins(d, fr)
        print(fr, "done", f"{time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(sl).to_csv(os.path.join(OUT, "slopes.csv"), index=False)
    pd.DataFrame(ind).to_csv(os.path.join(OUT, "individual.csv"), index=False)
    pd.concat(prs).to_csv(os.path.join(OUT, "runner_level.csv"), index=False)
    pd.DataFrame(det).to_csv(os.path.join(OUT, "detrended.csv"), index=False)
    pd.DataFrame(gb).to_csv(os.path.join(OUT, "grade_bins.csv"), index=False)

    # ---- the traceable analytical dataset: one row per valid run ---------------------------------
    a = r[["id", "userId", "gender", "sport", "cls", "bin", "design", "design_runner", "hr_max_u"] + EST + [e + "_n" for e in EST]].copy()
    a.insert(4, "duration_min", (r.dur / 60).round(2))
    a.insert(5, "distance_km", (r.dist_s / 1000).round(3))
    a.insert(6, "climbing_m_per_km", r.c.round(2))
    a.insert(7, "sample_spacing_s", r.spacing.round(2))
    a.insert(8, "repeated_record", r["first"] != r.index)
    a = a.merge(per_run_all, on="id", how="left")
    for e in EST:
        a[e] = a[e].round(3)
        a["d_" + e] = a["d_" + e].round(3)
    a = a.rename(columns={"cls": "terrain", "bin": "climbing_class", "design": "in_design_set", "design_runner": "runner_in_design_set",
                          "hr_max_u": "hr_max_anchor", **{e: "estimate_" + K.NAMES[e] for e in EST},
                          **{e + "_n": "valid_windows_" + K.NAMES[e] for e in EST}, **{"d_" + e: "difference_" + K.NAMES[e] for e in EST},
                          **{"ncomp_" + e: "comparators_" + K.NAMES[e] for e in EST}})
    a.to_csv(os.path.join(OUT, "analysis_runs.csv"), index=False)
    J["analysis_runs"] = dict(rows=len(a), columns=list(a.columns))
    json.dump(J, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("tables without bootstrap done", f"{time.time() - t0:.0f} s", flush=True)

    # ---- bootstrap tasks in parallel -----------------------------------------------------------
    T = tasks()
    gaps, paired = [], []
    with ProcessPoolExecutor(n_workers) as ex:
        for k, (kind, rows) in enumerate(ex.map(run_task, T)):
            (gaps if kind == "gap" else paired).extend(rows)
            if k % 10 == 0:
                print(f"task {k + 1}/{len(T)}", f"{time.time() - t0:.0f} s", flush=True)
                pd.DataFrame(gaps).to_csv(os.path.join(OUT, "gaps.csv"), index=False)
    pd.DataFrame(gaps).to_csv(os.path.join(OUT, "gaps.csv"), index=False)
    pd.DataFrame(paired).to_csv(os.path.join(OUT, "paired.csv"), index=False)
    print("done", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
