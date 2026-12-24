"""Helpers shared by the laboratory checks (open datasets with measured oxygen uptake).

Notation.  For a steady stage at speed v with heart rate HR and measured oxygen uptake VO2:

    f = (HR - HRrest) / (HRmax - HRrest)              fraction of the heart-rate reserve
    r = (VO2 - 3.5) / (VO2max - 3.5)                  fraction of the oxygen-uptake reserve
    classic estimate  Y = 3.5 + 0.2 v / f             (v in m/min; level cost of the ACSM equation)

    (Y - 3.5) = (VO2max - 3.5) * E * K     exactly, with
    E = 0.2 v / (VO2 - 3.5)    cost factor: assumed net cost of running over the runner's measured one
    K = r / f                  reserve factor: 1 if %HRR = %VO2R holds for this runner at this stage
"""
import numpy as np
import pandas as pd
from scipy import stats

VO2_REST = 3.5
ACSM = 0.2            # ml/kg per metre, net
HR_REST = 55.0        # the fixed value of the field test


def cluster_boot(df, fun, cluster, nb=2000, seed=0):
    """Percentile bootstrap of fun(df) resampling whole clusters (athletes) with replacement."""
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    codes = pd.factorize(df[cluster], sort=True)[0]
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    members = [order[s:s + c] for s, c in zip(starts, counts)]
    reps = []
    for _ in range(nb):
        pick = rng.integers(0, len(members), len(members))
        reps.append(fun(df.iloc[np.concatenate([members[i] for i in pick])]))
    reps = np.array(reps, float)
    return np.nanpercentile(reps, 2.5, axis=0), np.nanpercentile(reps, 97.5, axis=0)


def agreement(df, est="yhat", ref="vo2max", cluster="athlete", label="", nb=2000):
    """Agreement of an estimate with the measured value: bias, SD, limits of agreement, errors."""
    d = df.dropna(subset=[est, ref])
    err = d[est] - d[ref]
    lo, hi = cluster_boot(d, lambda x: (x[est] - x[ref]).mean(), cluster, nb)
    slope = stats.linregress(d[ref], err)
    return dict(label=label, estimate=est, n_tests=len(d), n_athletes=int(d[cluster].nunique()), ref_mean=float(d[ref].mean()),
                ref_sd=float(d[ref].std()), est_mean=float(d[est].mean()), bias=float(err.mean()), bias_lo=float(lo), bias_hi=float(hi),
                sd=float(err.std(ddof=1)), loa_lo=float(err.mean() - 1.96 * err.std(ddof=1)), loa_hi=float(err.mean() + 1.96 * err.std(ddof=1)),
                mae=float(err.abs().mean()), mape=float((err.abs() / d[ref]).mean() * 100), r=float(np.corrcoef(d[est], d[ref])[0, 1]),
                within_3_5=float((err.abs() <= 3.5).mean() * 100), prop_slope=float(slope.slope), prop_p=float(slope.pvalue),
                bias_pct=float((err / d[ref]).mean() * 100), sd_pct=float((err / d[ref]).std(ddof=1) * 100))


def factors(df, label="", cluster="athlete", nb=2000):
    """Spread of the cost factor E and of the reserve factor K across tests (logarithms, so that
    log E + log K is the log error of the net estimate), and what the estimate follows."""
    d = df.dropna(subset=["logE", "logK", "yhat", "vo2max"]).copy()
    tot = d.logE + d.logK

    def sds(x):
        return np.array([x.logE.std(ddof=1), x.logK.std(ddof=1), (x.logE + x.logK).std(ddof=1), np.corrcoef(x.logE, x.logK)[0, 1],
                         np.exp(x.logE.mean()), np.exp(x.logK.mean())])
    lo, hi = cluster_boot(d, sds, cluster, nb)
    v = sds(d)
    o = dict(label=label, n_tests=len(d), n_athletes=int(d[cluster].nunique()), sd_logE=v[0], sd_logE_lo=lo[0], sd_logE_hi=hi[0],
             sd_logK=v[1], sd_logK_lo=lo[1], sd_logK_hi=hi[1], sd_total=v[2], sd_total_lo=lo[2], sd_total_hi=hi[2],
             corr_EK=v[3], corr_EK_lo=lo[3], corr_EK_hi=hi[3], gmean_E=v[4], gmean_E_lo=lo[4], gmean_E_hi=hi[4],
             gmean_K=v[5], gmean_K_lo=lo[5], gmean_K_hi=hi[5],
             var_share_E=float(d.logE.var() / tot.var()), var_share_K=float(d.logK.var() / tot.var()),
             var_share_cov=float(2 * np.cov(d.logE, d.logK)[0, 1] / tot.var()))
    # what the estimate follows: log(Y - 3.5) on log(VO2max - 3.5) and log(net cost per metre)
    X = np.column_stack([np.ones(len(d)), np.log(d.vo2max - VO2_REST), np.log(d.cost)])
    y = np.log(d.yhat - VO2_REST)
    b = np.linalg.lstsq(X, y, rcond=None)[0]

    def coef(x):
        Xx = np.column_stack([np.ones(len(x)), np.log(x.vo2max - VO2_REST), np.log(x.cost)])
        return np.linalg.lstsq(Xx, np.log(x.yhat - VO2_REST), rcond=None)[0][1:]
    clo, chi = cluster_boot(d, coef, cluster, nb)
    res = y - X @ b
    o.update(b_vo2max=float(b[1]), b_vo2max_lo=float(clo[0]), b_vo2max_hi=float(chi[0]), b_cost=float(b[2]), b_cost_lo=float(clo[1]),
             b_cost_hi=float(chi[1]), r2=float(1 - res.var() / y.var()),
             r_est_vo2max=float(np.corrcoef(d.yhat, d.vo2max)[0, 1]), r_est_vvo2max=float(np.corrcoef(d.yhat, d.vvo2max)[0, 1]),
             r_est_vpeak=float(np.corrcoef(d.yhat, d.vpeak)[0, 1]) if "vpeak" in d and d.vpeak.notna().all() else np.nan,
             r_vo2max_cost=float(np.corrcoef(d.vo2max, d.cost)[0, 1]), cost_mean=float(d.cost.mean()), cost_sd=float(d.cost.std(ddof=1)),
             cost_cv=float(d.cost.std(ddof=1) / d.cost.mean() * 100))

    def rdiff(x):
        return np.corrcoef(x.yhat, x.vvo2max)[0, 1] - np.corrcoef(x.yhat, x.vo2max)[0, 1]
    dlo, dhi = cluster_boot(d, rdiff, cluster, nb)
    o.update(r_diff=float(rdiff(d)), r_diff_lo=float(dlo), r_diff_hi=float(dhi))
    return o
