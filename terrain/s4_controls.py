"""Step 4 of the terrain test: two controls of the field statistic.

(1) Flat-against-flat control.  Every flat run with an estimate is compared with the other flat
    runs of the same runner within +-30 days, exactly as a run with climbing is compared with
    them.  No difference of terrain is involved, so the statistic should be zero; its spread
    across runners gives the scale against which the differences by climbing class are read.
    The flat runs are also split at 4 m/km to look for a trend within the flat class.

(2) Decimation.  The workouts of the dataset were resampled to 500 points, so a run of 42 min or
    less is sampled every 5 s or less and a long run more coarsely.  To see whether the sampling
    itself produces a difference, the runs sampled every 5 s or less are thinned to every second
    and every third point, the whole pipeline is run again on the thinned recordings (targets
    and comparators), and the differences are compared with those of the same runs unthinned.

Writes <TERRAIN_OUT>/field/control_flat.csv and decimation.csv.

    FITREC_DIR=... TERRAIN_OUT=... python s4_controls.py [n_workers]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import core as K
import s1_windows as S1
import s3_field as A

OUT = A.OUT
W = 30 * A.DAY
MAIN3 = ["G_flat", "G_trail", "G_trail_hrgap"]


def flat_control(df, e, label):
    rows = []
    for uid, g in df.groupby("userId"):
        f = g[(g.cls == "flat") & g[e].notna()]
        if len(f) < 2:
            continue
        t, y, c = f.start_ts.values, f[e].values, f.c.values
        lo = np.searchsorted(t, t - W, side="left")
        hi = np.searchsorted(t, t + W, side="right")
        cs = np.concatenate([[0.0], np.cumsum(y)])
        n = hi - lo - 1                                    # the other flat runs in the window
        ok = n > 0
        d = np.full(y.size, np.nan)
        d[ok] = y[ok] - (cs[hi][ok] - cs[lo][ok] - y[ok]) / n[ok]
        rows.append(pd.DataFrame(dict(userId=uid, c=c, d=d)).dropna())
    R = pd.concat(rows, ignore_index=True)
    out = []
    rng = np.random.default_rng(3)
    for name, sub in (("0-8", R), ("0-4", R[R.c < 4]), ("4-8", R[R.c >= 4])):
        u = sub.groupby("userId").d.mean().values
        bs = [A.tmean(rng.choice(u, u.size)) for _ in range(2000)]
        out.append(dict(label=label, estimator=e, climbing=name, trim=A.tmean(u), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                        median=float(np.median(u)), n_runners=int(u.size), n_runs=int(len(sub)), sd_runners=float(u.std(ddof=1)),
                        frac_neg=float((u < 0).mean() * 100), frac_below_1met=float((u < -3.5).mean() * 100),
                        frac_above_1met=float((u > 3.5).mean() * 100), sd_run=float(sub.d.std(ddof=1))))
    return out


def thin_job(args):
    rows, k = args
    out = []
    for row in rows:
        try:
            d, w = S1.one(row, decimate=k)
        except Exception:
            continue
        o = dict(id=row["id"], k=k)
        if w is not None:
            h = float(row["hr_max_u"])
            sl = slice(0, w["st"].size)
            for v in ("flat", "trail", "trail_hrgap"):
                vo2, Af = K.demand(w, v)
                est = K.window_estimates(vo2, Af, w["hrw"], K.HR_REST, h)
                o["G_" + v], _ = K.run_value(est, K.valid_windows(w, sl, h, v))
        out.append(o)
    return out


def decimation(r, n_workers):
    fine = r[r.spacing <= 5].copy()
    recs = fine[["id", "file", "offset", "n", "hr_max_u"]].to_dict("records")
    chunks = [(recs[i:i + 300], k) for k in (1, 2, 3) for i in range(0, len(recs), 300)]
    res = []
    with ProcessPoolExecutor(n_workers) as ex:
        for part in ex.map(thin_job, chunks):
            res.extend(part)
    E = pd.DataFrame(res)
    base = fine.drop(columns=[c for c in fine.columns if c.startswith("G_")])
    S = {}
    for k in (1, 2, 3):
        d = base.merge(E[E.k == k].drop(columns=["k"]), on="id", how="left")
        S[k] = d.sort_values(["userId", "start_ts", "id"])
    # check: the unthinned pass must give the estimates of the main analysis
    chk = S[1][["id", "G_flat"]].merge(fine[["id", "G_flat"]], on="id", suffixes=("_new", "_main"))
    same = np.nanmax(np.abs(chk.G_flat_new - chk.G_flat_main)) if len(chk) else np.nan
    rows = []
    rng = np.random.default_rng(5)
    for e in MAIN3:
        # runs and comparators valid at every thinning, so that the same runs are compared
        v = S[1][e].notna().values & S[2][e].notna().values & S[3][e].notna().values
        B = {k: A.build(S[k], e, valid=v) for k in (1, 2, 3)}
        M = {k: A.runner_means(B[k]) for k in (1, 2, 3)}
        for b in A.LABELS:
            base_u = {u: M[1][u][b] for u in M[1] if b in M[1][u]}
            o = dict(estimator=e, bin=b, n_runners=len(base_u), n_runs=int(sum((s["b"] == b).sum() for s in B[1].values())),
                     trim_1=A.tmean(list(base_u.values())))
            if len(base_u) < 5:
                continue
            for k in (2, 3):
                ch = np.array([M[k][u][b] - base_u[u] for u in base_u if u in M[k] and b in M[k][u]])
                bs = [A.tmean(rng.choice(ch, ch.size)) for _ in range(2000)]
                o[f"trim_{k}"] = A.tmean([M[k][u][b] for u in base_u if u in M[k] and b in M[k][u]])
                o[f"change_{k}"] = A.tmean(ch)
                o[f"change_{k}_lo"], o[f"change_{k}_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(o)
    info = dict(runs_fine=len(fine), runners_fine=int(fine.userId.nunique()), max_abs_diff_unthinned=float(same),
                spacing_med={k: float(np.median(fine.spacing) * k) for k in (1, 2, 3)},
                valid_pct={e: {k: float(S[k][e].notna().mean() * 100) for k in (1, 2, 3)} for e in MAIN3},
                dur_max_min=float(fine.dur.max() / 60))
    return pd.DataFrame(rows), info


def main(n_workers=12):
    import json
    r = A.runs()
    ctl = []
    for fr in ("all", "design", "others"):
        for e in A.EST:
            ctl += flat_control(A.frame(fr), e, fr)
    pd.DataFrame(ctl).to_csv(os.path.join(OUT, "control_flat.csv"), index=False)
    print(pd.DataFrame(ctl).round(2).to_string())
    D, info = decimation(r, n_workers)
    D.to_csv(os.path.join(OUT, "decimation.csv"), index=False)
    json.dump(info, open(os.path.join(OUT, "decimation.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(info)
    print(D.round(2).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
