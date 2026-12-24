"""Step 7 of the terrain test: checks on how far the results can be read.

Reads runs.pkl, desc.pkl and windows.npz and writes, in <TERRAIN_OUT>/field/:

  checks_placebo.csv      the same statistics computed with flat runs in the place of the runs with
                          climbing (as many per runner and class, drawn at random): what the mean, the
                          spread between runners and the shares beyond +-3.5 look like when the terrain
                          is the same
  checks_tau.csv          spread between runners for all runners and for those with >= 5 runs in a class
  checks_runner_boot.csv  intervals of the main differences resampling runners only
  checks_flat_low.csv     flat runs climbing 4-8 m/km against the same runner's flat runs climbing < 4
  checks_altitude.csv     altitude of the runs by climbing class
  gaps_extra.csv          terrain-associated difference with the altitude correction swapped
                          (classic with it, HR-GAP without it)
  checks_windows.csv      windows by grade group: how many each validity rule removes
  checks_grade.csv        the grade-group analysis with other heart-rate thresholds, longer stays in
                          the group, and smooth or rough altitude traces
  checks_slopes.csv       within-runner slopes: mean, median and the coefficient of duration

    TERRAIN_OUT=/path/to/out python s7_checks.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import core as K
import s3_field as A

ph = K.ph
OUT = A.OUT
DAY = A.DAY
LABELS = K.LABELS
NAMES = K.NAMES
MAIN3 = A.MAIN3


def tau_stats(m, n, sd):
    """Spread between runners from runner means m over n runs with SD sd (as s3_field.individual)."""
    m, n, sd = np.asarray(m, float), np.asarray(n, float), np.asarray(sd, float)
    sw2 = np.nansum((n - 1) * sd ** 2) / max(np.nansum(n[n > 1] - 1), 1)
    v = np.where(n > 1, sd ** 2 / n, sw2 / n)
    tau2 = max(m.var(ddof=1) - v.mean(), 0.0)
    return dict(n_runners=int(m.size), trim=A.tmean(m), sd_observed=float(m.std(ddof=1)), se_mean=float(np.sqrt(v.mean())), tau=float(np.sqrt(tau2)),
                frac_neg=float((m < 0).mean() * 100), frac_below_1met=float((m < -3.5).mean() * 100), frac_above_1met=float((m > 3.5).mean() * 100),
                one_run_pct=float((n == 1).mean() * 100))


def per_runner(S):
    rows = []
    for uid, s in S.items():
        gap, ok = A.run_gaps(s)
        for b in LABELS:
            x = gap[(s["b"] == b) & ok]
            if x.size:
                rows.append((uid, b, x.mean(), x.size, x.std(ddof=1) if x.size > 1 else np.nan))
    return pd.DataFrame(rows, columns=["userId", "bin", "mean", "n", "sd"])


def tau_table(df, label):
    out = []
    for e in MAIN3:
        pr = per_runner(A.build(df, e))
        for b in LABELS:
            x = pr[pr.bin == b]
            for min_runs in (1, 5):
                y = x[x.n >= min_runs]
                if len(y) >= 5:
                    out.append(dict(label=label, estimator=e, bin=b, min_runs=min_runs, **tau_stats(y["mean"], y.n, y.sd)))
    return out


def placebo(df, label, n_draws=200, seed=21):
    """Flat runs in the place of the runs with climbing.  For every runner and class, as many of the
    runner's flat runs as the runner has runs of that class in the comparison are drawn at random
    and compared with the runner's other flat runs within +-30 days."""
    W = 30 * DAY
    out = []
    for e in ("G_flat", "G_trail_hrgap"):
        S = A.build(df, e)
        counts = per_runner(S)
        flats = {uid: g[(g.cls == "flat") & g[e].notna()][["start_ts", e]].values.astype(float) for uid, g in df[df.userId.isin(S.keys())].groupby("userId")}
        rng = np.random.default_rng(seed)
        acc = {b: [] for b in LABELS}
        for _ in range(n_draws):
            per = {b: [] for b in LABELS}
            for uid, b, n in zip(counts.userId.values, counts.bin.values, counts.n.values):
                F = flats[uid]
                if len(F) < n + 1:
                    continue
                mask = np.zeros(len(F), bool)
                mask[rng.choice(len(F), int(n), replace=False)] = True
                tt, yt, tc, yc = F[mask, 0], F[mask, 1], F[~mask, 0], F[~mask, 1]
                lo, hi = np.searchsorted(tc, tt - W, "left"), np.searchsorted(tc, tt + W, "right")
                k = hi > lo
                if not k.any():
                    continue
                cs = np.concatenate([[0.0], np.cumsum(yc)])
                d = yt[k] - (cs[hi[k]] - cs[lo[k]]) / (hi[k] - lo[k])
                per[b].append((d.mean(), d.size, d.std(ddof=1) if d.size > 1 else np.nan))
            for b in LABELS:
                x = np.array(per[b], float)
                if len(x) >= 5:
                    acc[b].append(tau_stats(x[:, 0], x[:, 1], x[:, 2]))
        for b in LABELS:
            t = pd.DataFrame(acc[b])
            if len(t):
                o = dict(label=label, estimator=e, bin=b, draws=len(t))
                o.update({c: float(t[c].mean()) for c in t.columns})
                o["trim_p2_5"], o["trim_p97_5"] = (float(v) for v in np.percentile(t.trim, [2.5, 97.5]))
                o["tau_p97_5"] = float(np.percentile(t.tau, 97.5))
                out.append(o)
    return out


def runner_boot(df, label, nb=2000):
    out = []
    for e in A.EST:
        rows = A.runner_means(A.build(df, e))
        rng = np.random.default_rng(A.SEED[e])
        for b in LABELS:
            u = np.array([rows[k][b] for k in rows if b in rows[k]])
            if u.size < 5:
                continue
            bs = [A.tmean(rng.choice(u, u.size)) for _ in range(nb)]
            out.append(dict(label=label, estimator=e, bin=b, trim=A.tmean(u), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_runners=int(u.size)))
    return out


def flat_low(df, label, nb=2000):
    """The lowest rung: flat runs climbing 4-8 m/km against the runner's flat runs climbing < 4 m/km."""
    W = 30 * DAY
    out = []
    for e in A.EST:
        rows = []
        for uid, g in df.groupby("userId"):
            f = g[(g.cls == "flat") & g[e].notna()]
            tar, comp = f[f.c >= 4], f[f.c < 4]
            if len(tar) == 0 or len(comp) == 0:
                continue
            tt, tc, yc = tar.start_ts.values, comp.start_ts.values, comp[e].values
            lo, hi = np.searchsorted(tc, tt - W, "left"), np.searchsorted(tc, tt + W, "right")
            k = hi > lo
            if not k.any():
                continue
            cs = np.concatenate([[0.0], np.cumsum(yc)])
            d = tar[e].values[k] - (cs[hi[k]] - cs[lo[k]]) / (hi[k] - lo[k])
            rows.append((uid, d.mean(), d.size, float(tar.c.values[k].mean()), float(np.mean([comp.c.values[a:b].mean() for a, b in zip(lo[k], hi[k])]))))
        R = pd.DataFrame(rows, columns=["userId", "d", "n", "c_target", "c_comp"])
        rng = np.random.default_rng(5)
        u = R.d.values
        bs = [A.tmean(rng.choice(u, u.size)) for _ in range(nb)]
        out.append(dict(label=label, estimator=e, trim=A.tmean(u), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_runners=len(R), n_runs=int(R.n.sum()),
                        climbing_target=float(np.average(R.c_target, weights=R.n)), climbing_comparators=float(np.average(R.c_comp, weights=R.n))))
    return out


def altitude_by_class(df, label):
    out = []
    d = df.copy()
    d["bin"] = np.where(d.c <= 8, "flat", [K.bin_of(c) for c in d.c])
    for b in ["flat"] + LABELS:
        x = d[d.bin == b].alt_mean
        out.append(dict(label=label, bin=b, runs=len(x), alt_med=float(x.median()), alt_q1=float(x.quantile(.25)), alt_q3=float(x.quantile(.75)),
                        above_1000_pct=float((x > 1000).mean() * 100), above_300_pct=float((x > 300).mean() * 100)))
    # within runner: altitude of a run with climbing minus that of its flat comparators
    S = A.build(d.assign(_alt=d.alt_mean), "G_flat")
    look = d.set_index("id").alt_mean
    rows = []
    for uid, s in S.items():
        fa = look.loc[s["fids"]].values
        cs = np.concatenate([[0.0], np.cumsum(fa)])
        comp = (cs[s["hi"]] - cs[s["lo"]]) / np.maximum(s["hi"] - s["lo"], 1)
        rows.append(pd.DataFrame(dict(userId=uid, bin=s["b"], d=look.loc[s["ids"]].values - comp)))
    R = pd.concat(rows, ignore_index=True)
    for b in LABELS:
        x = R[R.bin == b].d
        out.append(dict(label=label, bin=b + " minus comparators", runs=len(x), alt_med=float(x.median()), alt_q1=float(x.quantile(.25)), alt_q3=float(x.quantile(.75)),
                        above_1000_pct=np.nan, above_300_pct=float((x > 300).mean() * 100)))
    return out


# ------------------------------------------------------------------------------------------
# passes over the windows
# ------------------------------------------------------------------------------------------
def window_pass(r, w, hr_min=0.70, stay=2, altitude_swap=False):
    """Run values and grade-group means with another heart-rate threshold (hr_min, fraction of HRmax)
    or a longer stay in the grade group (stay: number of preceding 30-s windows in the same group).
    With altitude_swap, returns instead the classic estimate with the altitude correction and the
    HR-GAP estimate without it."""
    pos = {int(i): k for k, i in enumerate(w["run_id"])}
    dem = {v: K.demand(w, v) for v in ("flat", "trail", "trail_hrgap")}
    gbin = np.searchsorted(K.GRADE_EDGES, w["gw"], side="right")
    rows = []
    for rid, h in zip(r.id.values, r.hr_max_u.values):
        k = pos.get(int(rid))
        if k is None:
            continue
        sl = slice(w["a"][k], w["b"][k])
        hrw, gb = w["hrw"][sl], gbin[sl]
        ok = w["ok0"][sl] & (hrw >= hr_min * h) & (w["vw"][sl] >= 1.8) & (hrw < h) & ~w["walk"][sl]
        o = dict(id=int(rid))
        if altitude_swap:
            f = (hrw - K.HR_REST) / (h - K.HR_REST)
            with np.errstate(divide="ignore", invalid="ignore"):
                e1 = (ph.VO2_REST + (dem["flat"][0][sl] - ph.VO2_REST) / f) / ph.altitude_factor(w["zw"][sl])
                e2 = ph.VO2_REST + (dem["trail_hrgap"][0][sl] - ph.VO2_REST) / f
            o["G_flat_alt"], _ = K.run_value(e1, ok)
            o["G_trail_hrgap_noalt"], _ = K.run_value(e2, ok)
            rows.append(o)
            continue
        same = np.zeros(gb.size, bool)
        if gb.size > stay:
            same[stay:] = True
            for j in range(1, stay + 1):
                same[stay:] &= gb[stay:] == gb[stay - j:gb.size - j]
        run_ok = ok.sum() >= K.MIN_WINDOWS
        for v in ("flat", "trail", "trail_hrgap"):
            vo2, Af = dem[v][0][sl], dem[v][1][sl]
            with np.errstate(divide="ignore", invalid="ignore"):
                est = K.window_estimates(vo2, Af, hrw, K.HR_REST, h)
            o["G_" + v], _ = K.run_value(est, ok)
            for q, lab in enumerate(K.GRADE_LABELS):
                ms = ok & (gb == q) & same
                o[f"gs_{v}_{lab}"] = float(est[ms].mean()) if run_ok and ms.sum() >= 4 else np.nan
                if v == "flat":
                    o["gsn_" + lab] = int(ms.sum())
        rows.append(o)
    return pd.DataFrame(rows)


def grade_variant(r, new, name):
    """The grade-group analysis of s3_field.grade_bins with the columns of a window pass."""
    cols = [c for c in new.columns if c != "id"]
    d = r.drop(columns=[c for c in cols if c in r.columns]).merge(new, on="id", how="left")
    g = pd.DataFrame(A.grade_bins(d, "all"))
    g = g[(g.windows == "after 60 s in the bin") & (g.climbing != ">8")].copy()
    g["variant"] = name
    return g.drop(columns=["windows"])


def rejection_shares(r, w):
    """Windows by terrain of the run and grade group: how many each validity rule removes."""
    info = r.set_index("id")
    idx = pd.Index(w["run_id"])
    hm = info.hr_max_u.reindex(idx).values
    c = info.c.reindex(idx).values
    n = w["b"] - w["a"]
    hmw, cw = np.repeat(hm, n), np.repeat(c, n)
    keep = np.isfinite(cw)
    gbin = np.searchsorted(K.GRADE_EDGES, w["gw"], side="right")
    out = []
    for cls, m in (("flat", cw <= 8), ("8-25", (cw > 8) & (cw < 25)), (">=25", cw >= 25)):
        for q, lab in enumerate(K.GRADE_LABELS):
            s = keep & m & (gbin == q)
            if s.sum() == 0:
                continue
            hrw, vw = w["hrw"][s], w["vw"][s]
            low = hrw < 0.70 * hmw[s]
            slow = vw < 1.8
            valid = w["ok0"][s] & ~low & ~slow & (hrw < hmw[s]) & ~w["walk"][s]
            out.append(dict(climbing=cls, grade=lab, windows=int(s.sum()), not_steady_pct=float((~w["ok0"][s]).mean() * 100), low_hr_pct=float(low.mean() * 100),
                            slow_pct=float(slow.mean() * 100), walking_label_pct=float(w["walk"][s].mean() * 100), above_hrmax_pct=float((hrw >= hmw[s]).mean() * 100),
                            valid_pct=float(valid.mean() * 100), hr_frac_valid=float((hrw[valid] / hmw[s][valid]).mean() * 100), speed_valid=float(vw[valid].mean()),
                            hr_frac_all=float(np.nanmean(hrw / hmw[s]) * 100), speed_all=float(vw.mean())))
    return out


def slopes_table():
    out = []
    for fr in ("all", "design", "others"):
        for e in A.EST:
            s = A.within_slopes(A.frame(fr), e)
            for col in ("slope", "slope_int", "per_hour"):
                m, lo, hi = A.mean_ci(s[col])
                out.append(dict(label=fr, estimator=e, quantity=col, n=len(s), mean=m, lo=lo, hi=hi, median=float(s[col].median()),
                                q1=float(s[col].quantile(.25)), q3=float(s[col].quantile(.75)), frac_neg=float((s[col] < 0).mean() * 100)))
    return out


def main():
    t0 = time.time()
    r = A.frame("all")

    def save(rows, name):
        pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)
        print(name, f"{time.time() - t0:.0f} s", flush=True)

    save(tau_table(r, "all") + tau_table(A.frame("design"), "design") + tau_table(A.frame("others"), "others"), "checks_tau.csv")
    save(placebo(r, "all"), "checks_placebo.csv")
    save(runner_boot(r, "all") + runner_boot(A.frame("design"), "design") + runner_boot(A.frame("others"), "others"), "checks_runner_boot.csv")
    save(flat_low(r, "all") + flat_low(A.frame("others"), "others"), "checks_flat_low.csv")
    save(altitude_by_class(r, "all"), "checks_altitude.csv")
    save(slopes_table(), "checks_slopes.csv")

    w = K.load_windows()
    save(rejection_shares(r, w), "checks_windows.csv")

    alt = window_pass(r, w, altitude_swap=True)
    d = r.merge(alt, on="id", how="left")
    rows = []
    for col, ref in (("G_flat_alt", "classic with the altitude correction"), ("G_trail_hrgap_noalt", "HR-GAP without the altitude correction")):
        for x in A.summarise(A.build(d, col), "all_" + col, seed=90):
            x["estimator"], x["variant"] = col, ref
            rows.append(x)
    save(rows, "gaps_extra.csv")

    parts = []
    for name, kw in (("hr60", dict(hr_min=0.60)), ("hr80", dict(hr_min=0.80)), ("stay120", dict(stay=4)), ("stay180", dict(stay=6))):
        parts.append(grade_variant(r, window_pass(r, w, **kw), name))
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    # smooth and rough altitude traces: thirds of the roughness of the runs with climbing; all the flat runs stay as comparators
    q1, q2 = r[r.c > 8].alt_rough.quantile([1 / 3, 2 / 3])
    for name, m in (("smooth", r.alt_rough <= q1), ("rough", r.alt_rough > q2)):
        g = pd.DataFrame(A.grade_bins(r[(r.cls == "flat") | m], "all"))
        g = g[(g.windows == "after 60 s in the bin") & (g.climbing != ">8")].copy()
        g["variant"] = name
        parts.append(g.drop(columns=["windows"]))
    G = pd.concat(parts, ignore_index=True)
    G["roughness_q1"], G["roughness_q2"] = float(q1), float(q2)
    save(G, "checks_grade.csv")
    print("done", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
