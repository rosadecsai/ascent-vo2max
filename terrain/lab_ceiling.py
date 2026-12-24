"""Laboratory check 3: how well can ANY estimator do with heart rate and speed?

The classic estimate fixes two things for every runner: the oxygen cost of running (ACSM) and the
reserve relation (%HRR = %VO2R).  This script asks whether a flexible model, trained on tests with
measured VO2max and given only what a watch has on level ground, does better, and what further
information is needed to do so.

Information sets (what the model is given, per test):
  demographics                     sex, age, body mass (and height where the dataset has it)
  HR and speed                     the classic estimate (mean, first, last), HRmax of the test, the
                                   line HR = a + b * speed over the valid stages (slope, speed at 80 %
                                   of HRmax, speed extrapolated to HRmax), the range of %HRmax covered
  HR, speed and demographics       both
  + peak speed                     the highest speed reached in the test (a maximal effort)
  + measured cost                  the runner's own net oxygen cost per metre (needs gas analysis)

Models: ridge regression, random forest, gradient boosting and support-vector regression, and the
mean of the four ("stack").  Every figure is out of sample: 5-fold cross-validation with all tests
of an athlete in the same fold, repeated N_REP times with different splits.  95 % intervals: 1000
bootstrap resamples of athletes.  Three further outputs: the same with stages up to 85 % of HRmax
only, the error against the number of athletes in training, and the transfer between the two
laboratories (trained on all tests of one, tested on the other).

    TERRAIN_OUT=/path/with/lab/results LAB_DIR=/path/with/lab/data python lab_ceiling.py
"""
import glob
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import lab_common as L
import lab_malaga as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.environ.get("LAB_DIR", os.path.join(ROOT, "data", "lab"))
OUT = os.path.join(os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain")), "lab")
KEEP = os.environ.get("CEILING_KEEP", os.path.join(OUT, "ceiling_predictions"))
N_REP = int(os.environ.get("CEILING_REPEATS", 10))
K = 5
MODELS = ("ridge", "forest", "boosting", "svr")
warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------- features
def line_features(v, hr, hrmax):
    """The line HR = a + b * speed (speed in km/h) over the valid stages of one test."""
    o = dict(hr_slope=np.nan, v_hrmax=np.nan, v80=np.nan, pct_lo=hr.min() / hrmax * 100, pct_hi=hr.max() / hrmax * 100,
             n_valid=float(len(v)))
    if len(v) >= 2 and np.ptp(v) > 0:
        b, a = np.polyfit(v, hr, 1)
        if b >= 1.0:                                        # bpm per km/h; a flat or falling line gives no speed at HRmax
            o.update(hr_slope=b, v_hrmax=float(np.clip((hrmax - a) / b, 5, 30)), v80=float(np.clip((0.8 * hrmax - a) / b, 2, 30)))
    return o


def dublin():
    T = pd.read_csv(os.path.join(OUT, "dublin_tests.csv"))
    S = pd.read_csv(os.path.join(OUT, "dublin_stages.csv"))
    rows = []
    for t in T.itertuples():
        s = S[(S.file == t.file) & (S.valid.astype(str) == "True")].sort_values("speed")
        o = dict(file=t.file, athlete=t.athlete, vo2max=t.vo2max, male=float(t.sex == "M"), age=t.age, weight=t.weight, hrmax=t.hrmax,
                 hr_pre=t.hr_rest_pre, yhat=t.yhat, yhat_first=t.yhat_first, yhat_last=t.yhat_last, cost=t.cost, vpeak=t.vpeak,
                 logE=t.logE, logK=t.logK)
        o.update(line_features(s.speed.to_numpy(float), s.hr.to_numpy(float), t.hrmax))
        # the same from stages at or below 85 % of HRmax only (clearly submaximal)
        u = s[s.pct_hrmax <= 85]
        if len(u) >= 2:
            o.update({k + "_85": v for k, v in line_features(u.speed.to_numpy(float), u.hr.to_numpy(float), t.hrmax).items()})
            o.update(yhat_85=u.yhat.mean(), yhat_first_85=u.yhat.iloc[0], yhat_last_85=u.yhat.iloc[-1])
        rows.append(o)
    return pd.DataFrame(rows)


def malaga():
    folder = glob.glob(os.path.join(LAB, "malaga", "*"))[0]
    si = pd.read_csv(os.path.join(folder, "subject-info.csv"))
    tm = pd.read_csv(os.path.join(folder, "test_measure.csv"))
    by = dict(tuple(tm.groupby("ID_test")))
    rows = []
    for info in si.itertuples():
        if info.ID_test not in by:
            continue
        o, w = M.one(by[info.ID_test], info)
        if o["excluded"] != "" or o["age"] < 18 or w is None:
            continue
        v = w[w.valid]
        r = dict(file=info.ID_test, athlete=o["athlete"], vo2max=o["vo2max"], male=float(o["sex"] == "M"), age=o["age"], weight=o["weight"],
                 height=float(info.Height), hrmax=o["hrmax"], yhat=o["yhat"], yhat_lag=o["yhat_lag"], yhat_first=float(v.yhat.iloc[0]),
                 yhat_last=float(v.yhat.iloc[-1]), cost=o["cost"], vpeak=o["vpeak"], ramp=o["ramp"], logE=o["logE"], logK=o["logK"])
        r.update(line_features(v.v.to_numpy(float) * 3.6, v.hr.to_numpy(float), o["hrmax"]))
        u = v[v.pct_hrmax <= 85]
        if len(u) >= M.MIN_WINDOWS:
            r.update({k + "_85": x for k, x in line_features(u.v.to_numpy(float) * 3.6, u.hr.to_numpy(float), o["hrmax"]).items()})
            r.update(yhat_85=M.trimmed(u.yhat), yhat_lag_85=M.trimmed(u.yhat_lag), yhat_first_85=float(u.yhat.iloc[0]),
                     yhat_last_85=float(u.yhat.iloc[-1]))
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- models
def fit_predict(name, Xtr, ytr, gtr, Xte, seed):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    A, B = imp.transform(Xtr), imp.transform(Xte)
    if name in ("ridge", "svr"):
        sc = StandardScaler().fit(A)
        A, B = sc.transform(A), sc.transform(B)
    if name == "ridge":
        m = RidgeCV(alphas=np.logspace(-3, 3, 13))
    elif name == "forest":
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, random_state=seed, n_jobs=1)
    elif name == "boosting":
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=10, l2_regularization=1.0,
                                          early_stopping=False, random_state=seed)
    else:
        p = A.shape[1]
        m = GridSearchCV(SVR(kernel="rbf", epsilon=0.5), {"C": [3, 10, 30, 100], "gamma": [0.1 / p, 0.3 / p, 1.0 / p]},
                         cv=GroupKFold(3), scoring="neg_root_mean_squared_error")
        m.fit(A, ytr, groups=gtr)
        return m.predict(B)
    m.fit(A, ytr)
    return m.predict(B)


def splits(groups, n_rep=N_REP, k=K, n_train=None):
    """(repeat, fold, train rows, test rows); athletes, not tests, are dealt to the folds.
    n_train: if given, only that many athletes of the training folds are used (learning curve)."""
    ath = np.unique(groups)
    for r in range(n_rep):
        rng = np.random.default_rng(1000 + r)
        perm = rng.permutation(ath)
        fold = {a: i % k for i, a in enumerate(perm)}
        f = np.array([fold[a] for a in groups])
        for j in range(k):
            tr = np.flatnonzero(f != j)
            if n_train is not None:
                keep = set(rng.permutation(np.unique(groups[tr]))[:n_train])
                tr = tr[[g in keep for g in groups[tr]]]
            yield r, j, tr, np.flatnonzero(f == j)


def cross_validate(df, sets, n_rep=N_REP, n_train=None, models=MODELS, n_jobs=8):
    """Out-of-fold predictions: {(set, model): array [tests, repeats]}; 'stack' is the mean of the models."""
    y, g = df.vo2max.to_numpy(float), df.athlete.to_numpy()

    def work(r, j, tr, te):
        out = []
        for s, cols in sets.items():
            X = df[cols].to_numpy(float)
            for m in models:
                out.append((s, m, r, te, fit_predict(m, X[tr], y[tr], g[tr], X[te], seed=10 * r + j)))
        return out
    res = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(work)(*t) for t in splits(g, n_rep, K, n_train))
    P = {}
    for chunk in res:
        for s, m, r, te, pred in chunk:
            P.setdefault((s, m), np.full((len(y), n_rep), np.nan))[te, r] = pred
    for s in sets:
        P[(s, "stack")] = np.mean([P[(s, m)] for m in models], axis=0)
    return P


def members(groups):
    codes = pd.factorize(groups, sort=True)[0]
    return [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]


def boot(stat, groups, nb=1000, seed=0):
    rng = np.random.default_rng(seed)
    mem = members(groups)
    reps = []
    for _ in range(nb):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(mem), len(mem))])
        reps.append(stat(idx))
    return np.percentile(np.array(reps, float), [2.5, 97.5], axis=0)


def summarise(P, df, label):
    """SD of the out-of-fold error (mean over the repeats) with its interval, and its difference from the classic estimate."""
    y, g = df.vo2max.to_numpy(float), df.athlete.to_numpy()
    e0 = df.yhat.to_numpy(float) - y
    rows = []
    for (s, m), pred in P.items():
        E = pred - y[:, None]

        def sd(idx):
            return E[idx].std(0, ddof=1).mean()

        def diff(idx):
            return E[idx].std(0, ddof=1).mean() - e0[idx].std(ddof=1)
        lo, hi = boot(sd, g)
        dlo, dhi = boot(diff, g)
        rows.append(dict(data=label, information=s, model=m, n_tests=len(y), n_athletes=len(np.unique(g)), sd=sd(np.arange(len(y))), sd_lo=lo,
                         sd_hi=hi, rmse=float(np.sqrt((E ** 2).mean(0)).mean()), bias=float(E.mean()),
                         r=float(np.mean([np.corrcoef(pred[:, i], y)[0, 1] for i in range(pred.shape[1])])),
                         mae=float(np.abs(E).mean()), mape=float((np.abs(E) / y[:, None]).mean() * 100),
                         diff_classic=diff(np.arange(len(y))), diff_lo=dlo, diff_hi=dhi))
    return pd.DataFrame(rows)


def reference_rows(df, label):
    """Estimates that need no training: the classic one, the same with each runner's cost known, and with the reserve relation exact."""
    y, g = df.vo2max.to_numpy(float), df.athlete.to_numpy()
    net = y - L.VO2_REST
    ref = {"classic estimate, as it is": df.yhat.to_numpy(float) - y,
           "classic, runner's cost known": net * (np.exp(df.logK.to_numpy(float)) - 1),
           "classic, reserve relation exact": net * (np.exp(df.logE.to_numpy(float)) - 1)}
    rows = []
    for s, e in ref.items():
        lo, hi = boot(lambda idx: e[idx].std(ddof=1), g)
        rows.append(dict(data=label, information=s, model="no training", n_tests=len(y), n_athletes=len(np.unique(g)), sd=e.std(ddof=1),
                         sd_lo=lo, sd_hi=hi, rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()),
                         r=float(np.corrcoef(e + y, y)[0, 1]), mae=float(np.abs(e).mean()), mape=float((np.abs(e) / y).mean() * 100)))
    lo, hi = boot(lambda idx: y[idx].std(ddof=1), g)
    rows.append(dict(data=label, information="no information (spread of VO2max)", model="no training", n_tests=len(y),
                     n_athletes=len(np.unique(g)), sd=y.std(ddof=1), sd_lo=lo, sd_hi=hi))
    return pd.DataFrame(rows)


def icc_oneway(df, col):
    """One-way random-effects ICC(1) of a per-test quantity among athletes with two or more tests."""
    d = df[df.groupby("athlete")[col].transform("size") >= 2]
    k = d.groupby("athlete").size()
    n, N = len(k), int(k.sum())
    gm = d[col].mean()
    msb = (k * (d.groupby("athlete")[col].mean() - gm) ** 2).sum() / (n - 1)
    msw = ((d[col] - d.groupby("athlete")[col].transform("mean")) ** 2).sum() / (N - n)
    k0 = (N - (k ** 2).sum() / N) / (n - 1)
    return dict(athletes=n, tests=N, icc=float((msb - msw) / (msb + (k0 - 1) * msw)), sd_within=float(np.sqrt(msw)),
                sd_between=float(np.sqrt(max((msb - msw) / k0, 0))))


HRS = ["yhat", "yhat_first", "yhat_last", "hrmax", "hr_slope", "v_hrmax", "v80", "pct_lo", "pct_hi", "n_valid"]


def sets_for(df, name):
    demo = ["male", "age", "weight"] + (["height"] if "height" in df else [])
    hrs = HRS + (["yhat_lag", "ramp"] if name == "malaga" else [])
    S = {"classic estimate, recalibrated": ["yhat"], "demographics": demo, "HR and speed": hrs, "HR, speed and demographics": hrs + demo,
         "+ peak speed (maximal effort)": hrs + demo + ["vpeak"], "+ measured cost (economy known)": hrs + demo + ["cost"]}
    if name == "dublin":
        S["+ pre-test heart rate"] = hrs + demo + ["hr_pre"]
    return S, hrs, demo


def transfer(data):
    """Train on all tests of one dataset and predict the other (inputs that both datasets have)."""
    demo = ["male", "age", "weight"]
    sets = {"HR and speed": HRS, "HR, speed and demographics": HRS + demo}
    rows = []
    for a, b in (("dublin", "malaga"), ("malaga", "dublin")):
        tr, te = data[a], data[b]
        yte = te.vo2max.to_numpy(float)
        e0 = te.yhat.to_numpy(float) - yte
        rows.append(dict(train="-", test=b, information="classic estimate, as it is", model="no training", sd=e0.std(ddof=1), bias=e0.mean(),
                         r=np.corrcoef(te.yhat, yte)[0, 1]))
        for s, cols in sets.items():
            preds = [fit_predict(m, tr[cols].to_numpy(float), tr.vo2max.to_numpy(float), tr.athlete.to_numpy(), te[cols].to_numpy(float), seed=0)
                     for m in MODELS]
            for m, p in zip(MODELS + ("stack",), preds + [np.mean(preds, 0)]):
                e = p - yte
                o = dict(train=a, test=b, information=s, model=m, sd=e.std(ddof=1), bias=e.mean(), r=np.corrcoef(p, yte)[0, 1])
                if m == "stack":
                    lo, hi = boot(lambda idx: e[idx].std(ddof=1) - e0[idx].std(ddof=1), te.athlete.to_numpy())
                    o.update(diff_classic=e.std(ddof=1) - e0.std(ddof=1), diff_lo=lo, diff_hi=hi)
                rows.append(o)
    return pd.DataFrame(rows)


def main():
    os.makedirs(KEEP, exist_ok=True)
    t0 = time.time()
    data = {"dublin": dublin(), "malaga": malaga()}
    out, curve, extra = [], [], {}
    for name, df in data.items():
        df.to_csv(os.path.join(KEEP, f"features_{name}.csv"), index=False)
        S, hrs, demo = sets_for(df, name)
        P = cross_validate(df, S)
        out += [reference_rows(df, name), summarise(P, df, name)]
        keep = pd.DataFrame({f"{s} | {m}": p.mean(1) for (s, m), p in P.items()})
        keep.insert(0, "vo2max", df.vo2max.to_numpy()); keep.insert(0, "test", np.arange(1, len(df) + 1))
        keep.to_csv(os.path.join(KEEP, f"predictions_{name}.csv"), index=False)
        print(name, "main run", round(time.time() - t0), "s", flush=True)
        # clearly submaximal: stages at or below 85 % of HRmax only
        d85 = df.dropna(subset=["yhat_85"]).reset_index(drop=True)
        h85 = [c + "_85" if c + "_85" in d85 else c for c in hrs]
        d85b = d85.copy(); d85b["yhat"] = d85b["yhat_85"]
        P85 = cross_validate(d85b, {"HR and speed, up to 85 % of HRmax": h85, "HR, speed and demographics, up to 85 % of HRmax": h85 + demo})
        r85 = summarise(P85, d85b, name)
        e = d85b.yhat.to_numpy(float) - d85b.vo2max.to_numpy(float)
        lo, hi = boot(lambda idx: e[idx].std(ddof=1), d85b.athlete.to_numpy())
        out += [r85, pd.DataFrame([dict(data=name, information="classic estimate, up to 85 % of HRmax", model="no training", n_tests=len(d85b),
                                        n_athletes=d85b.athlete.nunique(), sd=e.std(ddof=1), sd_lo=lo, sd_hi=hi, bias=float(e.mean()),
                                        rmse=float(np.sqrt((e ** 2).mean())), r=float(np.corrcoef(d85b.yhat, d85b.vo2max)[0, 1]))])]
        # learning curve: does more training data help?
        n_all = int(round(df.athlete.nunique() * (K - 1) / K))
        for n_train in [x for x in (20, 40, 80, 160, 320) if x < n_all] + [n_all]:
            Pc = cross_validate(df, {"HR, speed and demographics": hrs + demo}, n_rep=max(4, N_REP // 2), n_train=n_train)
            for m in MODELS + ("stack",):
                E = Pc[("HR, speed and demographics", m)] - df.vo2max.to_numpy(float)[:, None]
                curve.append(dict(data=name, athletes_in_training=n_train, model=m, sd=float(E.std(0, ddof=1).mean())))
        extra[name] = dict(icc_error=icc_oneway(df.assign(err=df.yhat - df.vo2max), "err"), icc_logE=icc_oneway(df, "logE"),
                           icc_logK=icc_oneway(df, "logK"), icc_vo2max=icc_oneway(df, "vo2max"))
        print(name, "done", round(time.time() - t0), "s", flush=True)
    R = pd.concat(out, ignore_index=True)
    R.to_csv(os.path.join(OUT, "ceiling_results.csv"), index=False)
    pd.DataFrame(curve).to_csv(os.path.join(OUT, "ceiling_learning_curve.csv"), index=False)
    json.dump(extra, open(os.path.join(OUT, "ceiling_repeat_tests.json"), "w"), indent=1)
    X = transfer(data)
    X.to_csv(os.path.join(OUT, "ceiling_transfer.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    print(R.round(2).to_string())
    print(X.round(2).to_string())
    print(pd.DataFrame(curve).pivot_table(index=["data", "athletes_in_training"], columns="model", values="sd").round(2).to_string())
    print(json.dumps(extra, indent=1))


if __name__ == "__main__":
    main()
