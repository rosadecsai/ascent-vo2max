"""Laboratory check 1: what the classic HR-speed estimate measures on level ground.

Data: Donne B, Fleming N, Campbell ... (2024) Graded Incremental Test Data (Cycling, Running,
Kayaking, Rowing): an open access dataset.  Zenodo, https://doi.org/10.5281/zenodo.10841412
(CC BY 4.0).  Running tests: motorised treadmill, 0 % gradient, 3-min stages, speed raised by
at least 1 km/h per stage to exhaustion; mean HR and VO2 of the last minute of each stage.

For every submaximal stage that the field test would use (HR from 70 % of HRmax to below HRmax)
the script computes the classic estimate with the field anchors (HRrest 55 bpm; HRmax = the
maximal HR of the test) and compares the test value with the measured VO2max.

    LAB_DIR=/path/with/dublin/data TERRAIN_OUT=/path/to/out python lab_dublin.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

import lab_common as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.environ.get("LAB_DIR", os.path.join(ROOT, "data", "lab"))
OUT = os.path.join(os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain")), "lab")
warnings.filterwarnings("ignore", category=UserWarning)


def num(x):
    return pd.to_numeric(x, errors="coerce")


def load():
    import openpyxl
    folder = os.path.join(LAB, "dublin", "data")
    S = pd.read_excel(os.path.join(folder, "Data_Summary.xlsx"))
    S = S[S.sport.astype(str).str.strip().str.lower() == "running"].copy()
    S["sex"] = S.gender.astype(str).str.strip().str.upper()
    S["athlete"] = S.DOB.astype(str) + "_" + S.sex
    S["age"] = (pd.to_datetime(S.test_date, errors="coerce") - pd.to_datetime(S.DOB, errors="coerce")).dt.days / 365.25
    tests, stages = [], []
    for _, s in S.iterrows():
        wb = openpyxl.load_workbook(os.path.join(folder, s.file), data_only=True, read_only=True)
        rows = [r for r in wb.worksheets[1].iter_rows(values_only=True) if r and any(v is not None for v in r)]
        d = pd.DataFrame([r[:4] for r in rows[1:]], columns=["speed", "hr", "vo2", "bla"]).apply(num)
        d = d.dropna(subset=["speed", "hr", "vo2"])
        k = {str(r[0]).strip().lower(): r[1] for r in wb.worksheets[2].iter_rows(values_only=True) if r and r[0] is not None}
        vo2max, hrmax = num(pd.Series([k.get("vo2max")]))[0], num(pd.Series([k.get("hrmax")]))[0]
        rest = d[d.speed == 0]
        ex = d[d.speed > 0].copy()
        if len(ex) < 3 or not np.isfinite(vo2max) or not np.isfinite(hrmax):
            tests.append(dict(file=s.file, athlete=s.athlete, sex=s.sex, excluded="fewer than 3 stages or no VO2max/HRmax"))
            continue
        hrmax = max(hrmax, ex.hr.max())
        vo2max = max(vo2max, ex.vo2.max())
        ex["file"] = s.file
        ex["vm"] = ex.speed * 1000 / 60                                        # m/min
        ex["pct_hrmax"] = ex.hr / hrmax * 100
        ex["valid"] = (ex.hr >= 0.70 * hrmax) & (ex.hr < hrmax)
        ex["f"] = (ex.hr - L.HR_REST) / (hrmax - L.HR_REST)
        ex["r"] = (ex.vo2 - L.VO2_REST) / (vo2max - L.VO2_REST)
        ex["yhat"] = L.VO2_REST + L.ACSM * ex.vm / ex.f
        ex["E"] = L.ACSM * ex.vm / (ex.vo2 - L.VO2_REST)
        ex["K"] = ex.r / ex.f
        ex["cost"] = (ex.vo2 - L.VO2_REST) / ex.vm                             # ml/kg per metre, net
        t = dict(file=s.file, athlete=s.athlete, sex=s.sex, age=s.age, weight=num(pd.Series([s.weight]))[0], vo2max=vo2max, hrmax=hrmax,
                 hr_rest_pre=rest.hr.iloc[0] if len(rest) else np.nan, vo2_rest_pre=rest.vo2.iloc[0] if len(rest) else np.nan,
                 n_stages=len(ex), n_valid=int(ex.valid.sum()), vpeak=ex.speed.max(), v_first=ex.speed.min(), excluded="")
        v = ex[ex.valid]
        if len(v) >= 2:
            t.update(yhat=v.yhat.mean(), logE=np.log(v.E).mean(), logK=np.log(v.K).mean(), cost=v.cost.mean(),
                     yhat_first=v.yhat.iloc[0], yhat_last=v.yhat.iloc[-1], pct_hrmax_lo=v.pct_hrmax.min(), pct_hrmax_hi=v.pct_hrmax.max())
            t["vvo2max"] = (vo2max - L.VO2_REST) / t["cost"] * 60 / 1000          # km/h: speed whose steady VO2 equals VO2max
            for nm, rest_hr in (("rest45", 45.0), ("rest65", 65.0), ("restpre", t["hr_rest_pre"])):
                if np.isfinite(rest_hr) and rest_hr < v.hr.min():
                    t["yhat_" + nm] = (L.VO2_REST + L.ACSM * v.vm / ((v.hr - rest_hr) / (hrmax - rest_hr))).mean()
            # the runner's own %HRR-%VO2R line, with the anchors of the estimator
            if len(v) >= 3 and v.f.std() > 0:
                b = np.polyfit(v.f * 100, v.r * 100, 1)
                t.update(hrr_slope=b[0], hrr_intercept=b[1], hrr_dev_max=float((v.r * 100 - v.f * 100).abs().max()))
        else:
            t["excluded"] = "fewer than 2 valid stages"
        tests.append(t)
        stages.append(ex)
    return pd.DataFrame(tests), pd.concat(stages, ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    T, St = load()
    ok = T[T.excluded == ""].copy()
    J = dict(tests_running=len(T), tests_used=len(ok), athletes=int(ok.athlete.nunique()), excluded=T[T.excluded != ""].excluded.value_counts().to_dict(),
             men=int((ok.sex == "M").sum()), women=int((ok.sex == "F").sum()), age_med=float(ok.age.median()), age_q1=float(ok.age.quantile(.25)),
             age_q3=float(ok.age.quantile(.75)), vo2max_mean=float(ok.vo2max.mean()), vo2max_sd=float(ok.vo2max.std()),
             vo2max_min=float(ok.vo2max.min()), vo2max_max=float(ok.vo2max.max()), hrmax_mean=float(ok.hrmax.mean()),
             stages_valid_med=float(ok.n_valid.median()), stages_valid_total=int(ok.n_valid.sum()),
             speed_min=float(St[St.valid].speed.min()), speed_max=float(St[St.valid].speed.max()),
             tests_per_athlete_max=int(ok.groupby("athlete").size().max()))
    ag = [L.agreement(ok, "yhat", label="all"), L.agreement(ok[ok.sex == "M"], "yhat", label="men"), L.agreement(ok[ok.sex == "F"], "yhat", label="women")]
    for nm in ("rest45", "rest65", "restpre", "first", "last"):
        ag.append(L.agreement(ok, "yhat_" + nm, label="all"))
    one = ok.sort_values("file").groupby("athlete").head(1)
    ag.append(L.agreement(one, "yhat", label="one test per athlete"))
    fa = [L.factors(ok, "all"), L.factors(ok[ok.sex == "M"], "men"), L.factors(ok[ok.sex == "F"], "women"), L.factors(one, "one test per athlete")]
    pd.DataFrame(ag).to_csv(os.path.join(OUT, "dublin_agreement.csv"), index=False)
    pd.DataFrame(fa).to_csv(os.path.join(OUT, "dublin_factors.csv"), index=False)
    # the reserve relation, runner by runner
    h = ok.dropna(subset=["hrr_slope"])
    v = St[St.valid]
    J["hrr"] = dict(n_tests=len(h), slope_med=float(h.hrr_slope.median()), slope_q1=float(h.hrr_slope.quantile(.25)), slope_q3=float(h.hrr_slope.quantile(.75)),
                    intercept_med=float(h.hrr_intercept.median()), intercept_q1=float(h.hrr_intercept.quantile(.25)),
                    intercept_q3=float(h.hrr_intercept.quantile(.75)),
                    K_med=float(np.exp(ok.logK).median()), K_q1=float(np.exp(ok.logK).quantile(.25)), K_q3=float(np.exp(ok.logK).quantile(.75)),
                    K_p2_5=float(np.exp(ok.logK).quantile(.025)), K_p97_5=float(np.exp(ok.logK).quantile(.975)),
                    share_K_within_5=float(((np.exp(ok.logK) - 1).abs() <= 0.05).mean() * 100),
                    share_K_within_10=float(((np.exp(ok.logK) - 1).abs() <= 0.10).mean() * 100),
                    E_med=float(np.exp(ok.logE).median()), E_q1=float(np.exp(ok.logE).quantile(.25)), E_q3=float(np.exp(ok.logE).quantile(.75)),
                    E_p2_5=float(np.exp(ok.logE).quantile(.025)), E_p97_5=float(np.exp(ok.logE).quantile(.975)),
                    share_E_within_5=float(((np.exp(ok.logE) - 1).abs() <= 0.05).mean() * 100),
                    share_E_within_10=float(((np.exp(ok.logE) - 1).abs() <= 0.10).mean() * 100),
                    points_diff_mean=float((v.r * 100 - v.f * 100).mean()), points_diff_sd=float((v.r * 100 - v.f * 100).std()),
                    by_band={f"{a}-{b}": dict(n=int(((v.pct_hrmax >= a) & (v.pct_hrmax < b)).sum()),
                                              K_mean=float(v[(v.pct_hrmax >= a) & (v.pct_hrmax < b)].K.mean()),
                                              E_mean=float(v[(v.pct_hrmax >= a) & (v.pct_hrmax < b)].E.mean()))
                             for a, b in ((70, 80), (80, 90), (90, 100))})
    # hypothetical: with every runner at the mean cost (K only) and with the reserve relation exact (E only)
    net = ok.vo2max - L.VO2_REST
    J["what_if"] = dict(sd_error=float((ok.yhat - ok.vo2max).std()), sd_if_cost_known=float((net * (np.exp(ok.logK) - 1)).std()),
                        sd_if_reserve_exact=float((net * (np.exp(ok.logE) - 1)).std()))
    ok.to_csv(os.path.join(OUT, "dublin_tests.csv"), index=False)
    St.to_csv(os.path.join(OUT, "dublin_stages.csv"), index=False)
    json.dump(J, open(os.path.join(OUT, "dublin_summary.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(json.dumps(J, indent=1, default=str))
    print(pd.DataFrame(ag).round(2).to_string())
    print(pd.DataFrame(fa).round(3).T.to_string())


if __name__ == "__main__":
    main()
