"""Laboratory check 2: uphill running and walking with measured oxygen uptake.

Data: Brill JW, Kram R (2020) Data for "Does the preferred walk-run transition speed on steep
inclines minimize energetic cost, heart rate or neither?".  Zenodo,
https://doi.org/10.5281/zenodo.4397482 (CC BY 4.0).  Ten male trail runners walked and ran on a
treadmill at 0, 5, 10 and 15 degrees, 5 min per trial at about three speeds near the walk-run
transition; VO2 and HR are means of the last 2 min.

The true VO2max of a runner is the same in every trial, so the ratio between the estimates that a
reconstruction would give on an incline and on the level should be 1.  For two trials of a runner

    (Y_incline - 3.5) / (Y_level - 3.5) = [E_incline / E_level] * [m_incline / m_level]

    E = modelled net cost / measured net VO2          (cost model of the reconstruction)
    m = (VO2 - 3.5) / (HR - HRrest)                   (oxygen uptake per beat of the HR reserve)

and HRmax cancels.  The script reports both parts with the measured VO2 of each runner.

    LAB_DIR=/path/with/data.xlsx TERRAIN_OUT=/path/to/out python lab_brillkram.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ascent import physiology as ph  # noqa: E402
import lab_common as L  # noqa: E402

LAB = os.environ.get("LAB_DIR", os.path.join(ROOT, "data", "lab"))
OUT = os.path.join(os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain")), "lab")
K12 = L.ACSM * 60.0                      # net ml/kg/min per m/s on the level


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return np.nan, np.nan, np.nan, int(x.size), np.nan
    h = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h), int(x.size), float(stats.ttest_1samp(x, 0).pvalue)


def load():
    d = pd.read_excel(os.path.join(LAB, "data.xlsx"), sheet_name=0)
    d.columns = ["subject", "deg", "gait", "v", "pmet", "hr", "vo2", "rer"]
    d["gait"] = d.gait.astype(str).str.strip().str.upper()
    for c in ("subject", "deg", "v", "pmet", "hr", "vo2", "rer"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["subject", "deg", "v", "vo2"]).copy()
    th = np.radians(d.deg)
    d["grade"] = np.tan(th)                                   # rise over run
    d["vh"] = d.v * np.cos(th)                                # horizontal speed, what GPS gives
    d["net"] = d.vo2 - L.VO2_REST
    d["net_classic"] = K12 * d.vh                             # level cost on horizontal speed
    d["net_trail"] = K12 * d.v * ph.rel_cost_run(d.grade)     # Minetti running cost on path speed (trail and HR-GAP uphill)
    d["net_acsm"] = K12 * d.vh + 0.9 * 60.0 * d.vh * d.grade  # ACSM running equation with its grade term
    d["net_walk"] = K12 * d.v * ph.minetti_walk(d.grade) / ph.MINETTI_RUN0     # Minetti walking cost, same scaling
    for m in ("classic", "trail", "acsm", "walk"):
        d["E_" + m] = d["net_" + m] / d.net
    for rest in (45, 55, 65):
        d[f"m{rest}"] = d.net / (d.hr - rest)
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    J = dict(trials=len(d), subjects=int(d.subject.nunique()), inclines=sorted(d.deg.unique().tolist()),
             grades_pct={str(int(k)): float(np.tan(np.radians(k)) * 100) for k in sorted(d.deg.unique())},
             trials_run=int((d.gait == "R").sum()), trials_walk=int((d.gait == "W").sum()), hr_missing=int(d.hr.isna().sum()),
             speed_by_incline={str(int(k)): [float(g.v.min()), float(g.v.max())] for k, g in d.groupby("deg")},
             vo2_by_incline_run={str(int(k)): [float(g.vo2.mean()), float(g.vo2.std())] for k, g in d[d.gait == "R"].groupby("deg")},
             hr_by_incline_run={str(int(k)): [float(g.hr.mean()), float(g.hr.std())] for k, g in d[d.gait == "R"].groupby("deg")})
    rows, subj = [], []
    for gait, models in (("R", ("classic", "trail", "acsm")), ("W", ("classic", "trail", "walk"))):
        g = d[d.gait == gait]
        # per subject and incline: mean log E of each model and mean log m
        cols = {f"logE_{m}": np.log(g["E_" + m]) for m in models}
        cols.update({f"logm{r}": np.log(g[f"m{r}"]) for r in (45, 55, 65)})
        t = pd.concat([g[["subject", "deg"]], pd.DataFrame(cols)], axis=1).groupby(["subject", "deg"]).mean().reset_index()
        lev = t[t.deg == 0].set_index("subject")
        for deg in sorted(t.deg.unique()):
            x = t[t.deg == deg].set_index("subject")
            for m in models:
                mm, lo, hi, n, p = tci(x[f"logE_{m}"])
                rows.append(dict(gait=gait, deg=deg, quantity=f"E_{m} (absolute)", pct=(np.exp(mm) - 1) * 100, lo=(np.exp(lo) - 1) * 100,
                                 hi=(np.exp(hi) - 1) * 100, n=n, p=p))
            if deg == 0:
                continue
            common = x.index.intersection(lev.index)
            for m in models:
                dE = x.loc[common, f"logE_{m}"] - lev.loc[common, f"logE_{m}"]
                mm, lo, hi, n, p = tci(dE)
                rows.append(dict(gait=gait, deg=deg, quantity=f"cost part, {m}", pct=(np.exp(mm) - 1) * 100, lo=(np.exp(lo) - 1) * 100,
                                 hi=(np.exp(hi) - 1) * 100, n=n, p=p))
                for r in (45, 55, 65):
                    tot = dE + (x.loc[common, f"logm{r}"] - lev.loc[common, f"logm{r}"])
                    mm, lo, hi, n, p = tci(tot)
                    rows.append(dict(gait=gait, deg=deg, quantity=f"estimate, {m}, HRrest {r}", pct=(np.exp(mm) - 1) * 100,
                                     lo=(np.exp(lo) - 1) * 100, hi=(np.exp(hi) - 1) * 100, n=n, p=p))
                    if r == 55:
                        for sid, val in tot.items():
                            subj.append(dict(gait=gait, deg=deg, model=m, subject=int(sid), estimate_pct=(np.exp(val) - 1) * 100,
                                             cost_pct=(np.exp(dE[sid]) - 1) * 100))
            for r in (45, 55, 65):
                dm = x.loc[common, f"logm{r}"] - lev.loc[common, f"logm{r}"]
                mm, lo, hi, n, p = tci(dm)
                rows.append(dict(gait=gait, deg=deg, quantity=f"reserve part, HRrest {r}", pct=(np.exp(mm) - 1) * 100, lo=(np.exp(lo) - 1) * 100,
                                 hi=(np.exp(hi) - 1) * 100, n=n, p=p))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "brillkram_summary.csv"), index=False)
    pd.DataFrame(subj).to_csv(os.path.join(OUT, "brillkram_subjects.csv"), index=False)

    # HR at equal VO2: per runner, HR = a + b VO2 + c incline(deg) + g walking, over all trials
    co = []
    for sid, g in d.dropna(subset=["hr"]).groupby("subject"):
        X = np.column_stack([np.ones(len(g)), g.vo2, g.deg, (g.gait == "W").astype(float)])
        b = np.linalg.lstsq(X, g.hr.values, rcond=None)[0]
        res = g.hr.values - X @ b
        gr = g[g.gait == "R"]
        Xr = np.column_stack([np.ones(len(gr)), gr.vo2, gr.deg])
        br = np.linalg.lstsq(Xr, gr.hr.values, rcond=None)[0]
        # HR-VO2 line without an incline term: residuals by incline (running trials)
        b0 = np.polyfit(gr.vo2, gr.hr, 1)
        r0 = gr.hr.values - np.polyval(b0, gr.vo2)
        o = dict(subject=int(sid), slope_vo2=b[1], per_degree=b[2], walking=b[3], rmse=float(np.sqrt((res ** 2).mean())), n=len(g),
                 per_degree_run=br[2], r2_line_run=float(1 - r0.var() / gr.hr.var()))
        for deg in sorted(gr.deg.unique()):
            o[f"resid_{int(deg)}"] = float(r0[gr.deg.values == deg].mean())
        co.append(o)
    C = pd.DataFrame(co)
    C.to_csv(os.path.join(OUT, "brillkram_hr_vo2.csv"), index=False)
    J["hr_at_equal_vo2"] = {c: dict(zip(("mean", "lo", "hi", "n", "p"), tci(C[c]))) for c in C.columns if c not in ("subject", "n")}

    # walking against running at the same speed and incline (the two gaits were measured at the same speeds)
    p = d.pivot_table(index=["subject", "deg", "v"], columns="gait", values=["net", "hr"]).dropna()
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p = p.reset_index()
    p["log_ratio_net"] = np.log(p.net_W / p.net_R)
    p["d_hr"] = p.hr_W - p.hr_R
    p["model_ratio"] = ph.minetti_walk(np.tan(np.radians(p.deg))) / ph.minetti_run(np.tan(np.radians(p.deg)))
    wr = []
    for deg, g in p.groupby("deg"):
        s = g.groupby("subject")[["log_ratio_net", "d_hr"]].mean()
        mm, lo, hi, n, pv = tci(s.log_ratio_net)
        m2, lo2, hi2, _, p2 = tci(s.d_hr)
        wr.append(dict(deg=deg, pairs=len(g), subjects=n, walk_over_run_pct=(np.exp(mm) - 1) * 100, lo=(np.exp(lo) - 1) * 100, hi=(np.exp(hi) - 1) * 100,
                       p=pv, d_hr=m2, d_hr_lo=lo2, d_hr_hi=hi2, d_hr_p=p2, minetti_walk_over_run_pct=float((g.model_ratio.mean() - 1) * 100),
                       v_min=float(g.v.min()), v_max=float(g.v.max())))
    pd.DataFrame(wr).to_csv(os.path.join(OUT, "brillkram_walk_run.csv"), index=False)
    d.to_csv(os.path.join(OUT, "brillkram_trials.csv"), index=False)
    json.dump(J, open(os.path.join(OUT, "brillkram_summary.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
    print(json.dumps(J, indent=1, default=str))
    print(R.round(2).to_string())
    print(C.round(2).to_string())
    print(pd.DataFrame(wr).round(2).to_string())


if __name__ == "__main__":
    main()
