"""Step 2 of the terrain test: estimates of every reconstruction for every workout.

Reads desc.pkl and windows.npz (s1_windows.py) and writes runs.pkl: one row per workout with
  G_<variant>            estimate with the speed-based walking labels (as in earlier versions)
  G_<variant>_n          number of valid windows
  G_<variant>_nl         estimate without the walking labels
  G_<variant>_<anchor>   HRrest 45/65 bpm, HRmax -10/+10 bpm (windows and runs re-evaluated)
  G_<variant>_<anchor>r  HRmax -10/+10 bpm with the windows of the main analysis (arithmetic only)
  gb_<variant>_<bin>, gbn_<bin>      mean window estimate and number of valid windows by grade bin
  gs_<variant>_<bin>, gsn_<bin>      the same for windows preceded by 60 s in the same grade bin

    TERRAIN_OUT=/path/to/out python s2_estimates.py [check]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import core as K


def main(check=False):
    t0 = time.time()
    d = K.load_desc()
    w = K.load_windows()
    hm_u = K.hr_max_anchor(d)
    d = d.merge(hm_u, left_on="userId", right_index=True, how="left")
    hm = d.set_index("id").hr_max_u.reindex(w["run_id"]).values
    dem = {v: K.demand(w, v) for v in K.VARIANTS}
    gbin = np.searchsorted(K.GRADE_EDGES, w["gw"], side="right")          # 0 steep down ... 4 steep up
    rows = []
    for i in range(w["run_id"].size):
        sl = slice(w["a"][i], w["b"][i])
        h = hm[i]
        o = dict(id=int(w["run_id"][i]))
        hrw = w["hrw"][sl]
        gb = gbin[sl]
        same = np.zeros(gb.size, bool)
        if gb.size > 2:
            same[2:] = (gb[2:] == gb[1:-1]) & (gb[2:] == gb[:-2])
        for v in K.VARIANTS:
            vo2, A = dem[v][0][sl], dem[v][1][sl]
            ok = K.valid_windows(w, sl, h, v)
            est = K.window_estimates(vo2, A, hrw, K.HR_REST, h)
            o["G_" + v], o["G_" + v + "_n"] = K.run_value(est, ok)
            o["G_" + v + "_nl"], _ = K.run_value(est, K.valid_windows(w, sl, h, v, labels=False))
            if v != "trail_nodesc":
                for nm, (rest, dmax) in K.ANCHORS.items():
                    e2 = K.window_estimates(vo2, A, hrw, rest, h + dmax)
                    o[f"G_{v}_{nm}"], _ = K.run_value(e2, K.valid_windows(w, sl, h + dmax, v))
                    if dmax != 0:
                        o[f"G_{v}_{nm}r"], _ = K.run_value(e2, ok)
                run_ok = ok.sum() >= K.MIN_WINDOWS
                for k, lab in enumerate(K.GRADE_LABELS):
                    m = ok & (gb == k)
                    ms = m & same
                    o[f"gb_{v}_{lab}"] = float(est[m].mean()) if run_ok and m.sum() >= 4 else np.nan
                    o[f"gs_{v}_{lab}"] = float(est[ms].mean()) if run_ok and ms.sum() >= 4 else np.nan
                    if v == "flat":
                        o["gbn_" + lab] = int(m.sum())
                        o["gsn_" + lab] = int(ms.sum())
                if v == "flat":
                    o["hrfrac_ok"] = float(((hrw[ok] - K.HR_REST) / (h - K.HR_REST)).mean()) if ok.any() else np.nan
                    o["walk_share"] = float(w["walk"][sl].mean())
        rows.append(o)
        if i % 20000 == 0:
            print(i, f"{time.time() - t0:.0f} s", flush=True)
    r = d.merge(pd.DataFrame(rows), on="id", how="left")
    r["quality"] = K.quality(r)
    r["cls"] = K.terrain_class(r.c)
    r["bin"] = np.where(r.c <= 8, "flat", [K.bin_of(c) if np.isfinite(c) else "none" for c in r.c])
    ids, users = K.design_set(r)
    r["design"] = r.id.isin(ids)
    r["design_runner"] = r.userId.isin(users)
    r["int"] = (r.hr_med - K.HR_REST) / (r.hr_max_u - K.HR_REST)
    r.to_pickle(os.path.join(K.OUT, "runs.pkl"))
    print("done", len(r), "workouts;", int(r.quality.sum()), "pass the quality criteria;", int(r.design.sum()), "in the design set of",
          r[r.design].userId.nunique(), "runners;", f"{time.time() - t0:.0f} s")
    if check:
        # the window code must give the estimates of ascent.estimators.reconstruction
        sys.path.insert(0, K.ROOT)
        from ascent import estimators as es
        import s1_windows as S1
        rng = np.random.default_rng(0)
        sub = r[r.design].sample(300, random_state=1)
        worst = 0.0
        for _, row in sub.iterrows():
            t, hr, dist, alt = S1.streams(row)
            p = es.prep(t, hr, dist, alt, cad=None, walk_heuristic=True, max_gap=S1.MAX_GAP)
            for v in K.VARIANTS:
                a = es.reconstruction(p, K.HR_REST, float(row.hr_max_u), v).get("vo2max", np.nan)
                b = row["G_" + v]
                if np.isnan(a) != np.isnan(b):
                    worst = np.inf
                elif np.isfinite(a):
                    worst = max(worst, abs(a - b))
        print("check against ascent.estimators.reconstruction on 300 runs x 4 reconstructions: largest absolute difference", worst)


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "check")
