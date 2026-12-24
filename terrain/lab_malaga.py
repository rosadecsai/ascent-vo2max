"""Laboratory check 1b: the classic HR-speed estimate on level ground in a second, larger dataset.

Data: Mongin D, Garcia Romero J, Alvero Cruz JR (2021) Treadmill Maximal Exercise Tests from the
Exercise Physiology and Human Performance Lab of the University of Malaga (version 1.0.1).
PhysioNet, https://doi.org/10.13026/7ezk-j442.  992 maximal graded tests of 857 amateur and
professional athletes, breath-by-breath VO2 and HR with the treadmill speed; after a warm-up at
5 km/h the speed rises continuously or in steps of 0.5 to 1 km/h until exhaustion.

Unlike the Dublin tests these are not steady stages: HR and VO2 lag the speed.  The estimate is
computed as in the field test (30-s windows, HR from 70 % of HRmax to below HRmax, speed of at
least 1.8 m/s), and again with the speed of 60 s earlier.

    LAB_DIR=/path/with/malaga TERRAIN_OUT=/path/to/out python lab_malaga.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

import lab_common as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.environ.get("LAB_DIR", os.path.join(ROOT, "data", "lab"))
OUT = os.path.join(os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain")), "lab")
WIN = 30
MIN_WINDOWS = 6


def trimmed(x):
    x = np.asarray(x, float)
    lo, hi = np.percentile(x, [10, 90])
    return float(x[(x >= lo) & (x <= hi)].mean())


def one(g, info):
    g = g.dropna(subset=["time", "Speed", "HR", "VO2"]).sort_values("time")
    g = g[g.VO2 > 0]
    o = dict(ID_test=info.ID_test, athlete=int(info.ID), sex="F" if info.Sex == 1 else "M", age=float(info.Age), weight=float(info.Weight), excluded="")
    if len(g) < 60:
        o["excluded"] = "no gas exchange or heart rate"
        return o, None
    t = g.time.values.astype(float)
    tg = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1.0)
    sp = np.interp(tg, t, g.Speed.values) / 3.6                       # m/s
    hr = np.interp(tg, t, g.HR.values)
    vo2 = np.interp(tg, t, g.VO2.values) / info.Weight                # ml/kg/min
    rer = uniform_filter1d(np.interp(tg, t, g.VCO2.values), 30) / np.maximum(uniform_filter1d(np.interp(tg, t, g.VO2.values), 30), 1)
    vmax = sp.max()
    inc = np.flatnonzero(sp > 5.05 / 3.6)
    if inc.size == 0 or vmax < 8 / 3.6:
        o["excluded"] = "no running phase"
        return o, None
    a = int(inc[0])
    b = int(np.flatnonzero(sp >= vmax - 1e-9)[-1])
    if b - a < 240:
        o["excluded"] = "running phase shorter than 4 min"
        return o, None
    vo2s = uniform_filter1d(vo2, 30, mode="nearest")
    vo2max = float(vo2s[a:min(b + 16, tg.size)].max())
    hrmax = float(uniform_filter1d(hr, 10, mode="nearest")[a:min(b + 16, tg.size)].max())
    o.update(vo2max=vo2max, hrmax=hrmax, vpeak=vmax * 3.6, duration_min=(b - a) / 60, ramp=(vmax * 3.6 - 5.0) / ((b - a) / 60),
             rer_peak=float(rer[a:min(b + 16, tg.size)].max()), levels=int(np.unique(np.round(sp[a:b] * 3.6, 2)).size))
    st = np.arange(a, b - WIN + 1, WIN)
    rows = []
    for s in st:
        v, h, x = sp[s:s + WIN], hr[s:s + WIN], vo2[s:s + WIN]
        vl = sp[max(s - 60, 0):max(s - 60, 0) + WIN].mean()
        rows.append((s, v.mean(), h.mean(), x.mean(), h.max() - h.min(), v.std(), vl))
    w = pd.DataFrame(rows, columns=["s", "v", "hr", "vo2", "hr_range", "v_sd", "v_lag"])
    w["valid"] = (w.v >= 1.8) & (w.hr >= 0.70 * hrmax) & (w.hr < hrmax) & (w.hr_range <= 8) & (w.v_sd <= 0.15 * w.v) & (w.vo2 > L.VO2_REST + 5)
    w["f"] = (w.hr - L.HR_REST) / (hrmax - L.HR_REST)
    w["r"] = (w.vo2 - L.VO2_REST) / (vo2max - L.VO2_REST)
    w["yhat"] = L.VO2_REST + L.ACSM * 60 * w.v / w.f
    w["yhat_lag"] = L.VO2_REST + L.ACSM * 60 * w.v_lag / w.f
    w["E"] = L.ACSM * 60 * w.v / (w.vo2 - L.VO2_REST)
    w["K"] = w.r / w.f
    w["cost"] = (w.vo2 - L.VO2_REST) / (w.v * 60)
    w["pct_hrmax"] = w.hr / hrmax * 100
    w["ID_test"] = info.ID_test
    v = w[w.valid]
    o["n_valid"] = len(v)
    if len(v) < MIN_WINDOWS:
        o["excluded"] = "fewer than 6 valid windows"
        return o, w
    o.update(yhat=trimmed(v.yhat), yhat_lag=trimmed(v.yhat_lag), logE=np.log(v.E).mean(), logK=np.log(v.K).mean(), cost=v.cost.mean())
    o["vvo2max"] = (vo2max - L.VO2_REST) / o["cost"] * 60 / 1000
    return o, w


def main():
    os.makedirs(OUT, exist_ok=True)
    folder = glob.glob(os.path.join(LAB, "malaga", "*"))[0]
    si = pd.read_csv(os.path.join(folder, "subject-info.csv"))
    tm = pd.read_csv(os.path.join(folder, "test_measure.csv"))
    tests, wins = [], []
    by = dict(tuple(tm.groupby("ID_test")))
    for info in si.itertuples():
        if info.ID_test not in by:
            tests.append(dict(ID_test=info.ID_test, athlete=int(info.ID), excluded="no measurements"))
            continue
        o, w = one(by[info.ID_test], info)
        if o["excluded"] == "" and o["age"] < 18:
            o["excluded"] = "younger than 18"
        tests.append(o)
        if w is not None and o["excluded"] == "":
            wins.append(w)
    T = pd.DataFrame(tests)
    ok = T[T.excluded == ""].copy()
    Wd = pd.concat(wins, ignore_index=True)
    v = Wd[Wd.valid]
    J = dict(tests=len(T), tests_used=len(ok), athletes=int(ok.athlete.nunique()), excluded=T[T.excluded != ""].excluded.value_counts().to_dict(),
             men=int((ok.sex == "M").sum()), women=int((ok.sex == "F").sum()), age_med=float(ok.age.median()), age_q1=float(ok.age.quantile(.25)),
             age_q3=float(ok.age.quantile(.75)), age_max=float(ok.age.max()), vo2max_mean=float(ok.vo2max.mean()), vo2max_sd=float(ok.vo2max.std()),
             vo2max_min=float(ok.vo2max.min()), vo2max_max=float(ok.vo2max.max()), hrmax_mean=float(ok.hrmax.mean()),
             windows_valid_med=float(ok.n_valid.median()), ramp_med=float(ok.ramp.median()), ramp_q1=float(ok.ramp.quantile(.25)),
             ramp_q3=float(ok.ramp.quantile(.75)), duration_med=float(ok.duration_min.median()), rer_peak_med=float(ok.rer_peak.median()),
             share_rer_1_10=float((ok.rer_peak >= 1.10).mean() * 100), vpeak_med=float(ok.vpeak.median()))
    ag = [L.agreement(ok, "yhat", label="all"), L.agreement(ok, "yhat_lag", label="all"),
          L.agreement(ok[ok.sex == "M"], "yhat", label="men"), L.agreement(ok[ok.sex == "F"], "yhat", label="women"),
          L.agreement(ok[ok.sex == "M"], "yhat_lag", label="men"), L.agreement(ok[ok.sex == "F"], "yhat_lag", label="women"),
          L.agreement(ok[ok.age < 40], "yhat", label="age 18-39"), L.agreement(ok[ok.age >= 40], "yhat", label="age 40 or more"),
          L.agreement(ok[ok.rer_peak >= 1.10], "yhat", label="peak RER 1.10 or more"),
          L.agreement(ok.sort_values("ID_test").groupby("athlete").head(1), "yhat", label="one test per athlete")]
    fa = [L.factors(ok, "all"), L.factors(ok[ok.sex == "M"], "men"), L.factors(ok[ok.sex == "F"], "women")]
    pd.DataFrame(ag).to_csv(os.path.join(OUT, "malaga_agreement.csv"), index=False)
    pd.DataFrame(fa).to_csv(os.path.join(OUT, "malaga_factors.csv"), index=False)
    J["hrr"] = dict(K_med=float(np.exp(ok.logK).median()), K_q1=float(np.exp(ok.logK).quantile(.25)), K_q3=float(np.exp(ok.logK).quantile(.75)),
                    K_p2_5=float(np.exp(ok.logK).quantile(.025)), K_p97_5=float(np.exp(ok.logK).quantile(.975)),
                    share_K_within_5=float(((np.exp(ok.logK) - 1).abs() <= 0.05).mean() * 100),
                    share_K_within_10=float(((np.exp(ok.logK) - 1).abs() <= 0.10).mean() * 100),
                    E_med=float(np.exp(ok.logE).median()), E_q1=float(np.exp(ok.logE).quantile(.25)), E_q3=float(np.exp(ok.logE).quantile(.75)),
                    E_p2_5=float(np.exp(ok.logE).quantile(.025)), E_p97_5=float(np.exp(ok.logE).quantile(.975)),
                    share_E_within_10=float(((np.exp(ok.logE) - 1).abs() <= 0.10).mean() * 100),
                    points_diff_mean=float((v.r * 100 - v.f * 100).mean()), points_diff_sd=float((v.r * 100 - v.f * 100).std()),
                    by_band={f"{a}-{b}": dict(n=int(((v.pct_hrmax >= a) & (v.pct_hrmax < b)).sum()),
                                              K_mean=float(v[(v.pct_hrmax >= a) & (v.pct_hrmax < b)].K.mean()),
                                              E_mean=float(v[(v.pct_hrmax >= a) & (v.pct_hrmax < b)].E.mean()))
                             for a, b in ((70, 80), (80, 90), (90, 100))})
    net = ok.vo2max - L.VO2_REST
    J["what_if"] = dict(sd_error=float((ok.yhat - ok.vo2max).std()), sd_if_cost_known=float((net * (np.exp(ok.logK) - 1)).std()),
                        sd_if_reserve_exact=float((net * (np.exp(ok.logE) - 1)).std()))
    ok.to_csv(os.path.join(OUT, "malaga_tests.csv"), index=False)
    json.dump(J, open(os.path.join(OUT, "malaga_summary.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(json.dumps(J, indent=1, default=str))
    print(pd.DataFrame(ag).round(2).to_string())
    print(pd.DataFrame(fa).round(3).T.to_string())


if __name__ == "__main__":
    main()
