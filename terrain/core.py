"""Shared definitions of the terrain test: classes, selection, heart-rate anchors and the
reconstructions of the HR-speed method computed from the 30-s window statistics of s1_windows.py."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ascent import physiology as ph  # noqa: E402

OUT = os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain"))
HR_REST = 55.0
MIN_WINDOWS = 20                                   # 10 min of valid 30-s windows
BINS, LABELS = [8, 15, 25, 40], ["8-15", "15-25", "25-40", ">40"]      # climbing classes, m/km
CAP = dict(flat=30, hilly=60, mid=20)              # caps of the original design
VARIANTS = ["flat", "trail", "trail_nodesc", "trail_hrgap"]             # classic, trail, no-descent, HR-GAP
NAMES = {"G_flat": "Classic", "G_trail": "Trail", "G_trail_nodesc": "No-descent", "G_trail_hrgap": "HR-GAP"}
GRADE_EDGES = np.array([-0.08, -0.03, 0.03, 0.08])
GRADE_LABELS = ["steep_down", "down", "level", "up", "steep_up"]
ANCHORS = {"rest45": (45.0, 0.0), "rest65": (65.0, 0.0), "maxm10": (HR_REST, -10.0), "maxp10": (HR_REST, +10.0)}


def bin_of(c):
    return LABELS[min(np.searchsorted(BINS, c, side="right") - 1, 3)]


def load_desc():
    d = pd.read_pickle(os.path.join(OUT, "desc.pkl"))
    d["c"] = d.dplus_s / d.dist_s * 1000                     # climbing: elevation gain per km
    d["asym"] = (d.dplus_s - d.dminus_s).abs() / np.maximum(d.dplus_s + d.dminus_s, 1.0)
    d["spacing"] = d.dur / d.n
    return d


FLOW = [("running workouts with HR, GPS and altitude", lambda d: pd.Series(True, index=d.index)),
        ("duration >= 25 min", lambda d: d.dur >= 1500),
        ("moving > 80 % of the time", lambda d: d.frac_moving > 0.8),
        ("median HR > 100 bpm", lambda d: d.hr_med > 100),
        ("mean sample spacing <= 30 s", lambda d: d.spacing <= 30),
        ("mean altitude -100 to 3500 m", lambda d: d.alt_mean.between(-100, 3500)),
        ("climbing <= 150 m/km", lambda d: d.c <= 150),
        ("gain/loss imbalance <= 0.5", lambda d: d.asym <= 0.5),
        ("altitude roughness <= 5 m", lambda d: d.alt_rough <= 5)]


def quality(d):
    """Runs that pass the nine recording-quality criteria (no criterion uses heart-rate estimates)."""
    m = pd.Series(True, index=d.index)
    for _, f in FLOW:
        m &= f(d).fillna(False)
    return m


def hr_max_anchor(d):
    """HRmax per runner: 95th percentile, over all the runner's running workouts, of the 99th
    percentile of HR in each workout, limited to 150-210 bpm."""
    return d.groupby("userId").hr_p99.quantile(0.95).clip(150, 210).rename("hr_max_u")


def terrain_class(c):
    return np.where(c <= 8, "flat", np.where(c >= 25, "hilly", "mid"))


def design_set(d):
    """Runs of the original design (releases v1.0.0-v1.2.0): runners with >= 5 flat and >= 5 hilly
    valid runs; their most recent 30 flat, 60 hilly and 20 intermediate runs."""
    ok = d[quality(d)].copy()
    ok["cls"] = terrain_class(ok.c)
    cnt = ok.groupby("userId").cls.value_counts().unstack(fill_value=0)
    users = cnt[(cnt.get("flat", 0) >= 5) & (cnt.get("hilly", 0) >= 5)].index
    ok = ok[ok.userId.isin(users)].sort_values("start_ts", ascending=False)
    parts = [ok[ok.cls == cls].groupby("userId").head(cap) for cls, cap in CAP.items()]
    sel = pd.concat(parts)
    return sel.id.values, np.asarray(users)


# ------------------------------------------------------------------------------------------
# reconstructions from window statistics (same operations as ascent.estimators.reconstruction)
# ------------------------------------------------------------------------------------------
def load_windows():
    z = np.load(os.path.join(OUT, "windows.npz"))
    w = {k: z[k] for k in z.files}
    first = np.flatnonzero(np.r_[True, w["id"][1:] != w["id"][:-1]])
    w["run_id"] = w["id"][first]
    w["a"] = first
    w["b"] = np.r_[first[1:], w["id"].size]
    return w


def demand(w, variant):
    """Oxygen demand (ml/kg/min) and altitude factor of every window for a reconstruction."""
    if variant == "flat":
        return ph.acsm_level_vo2(w["vw"]), np.ones_like(w["vw"])
    factor = ph.strava_like_factor(w["gw"]) if variant == "trail_hrgap" else ph.rel_cost_run(w["gw"])
    vo2 = ph.VO2_REST + ph.ACSM_NET * 60.0 * w["sw"] * factor * 1.0
    return vo2, ph.altitude_factor(w["zw"])


def valid_windows(w, sl, hr_max, variant, labels=True):
    hrw = w["hrw"][sl]
    ok = w["ok0"][sl] & (hrw >= 0.70 * hr_max) & (w["vw"][sl] >= 1.8) & (hrw < hr_max)
    if labels:
        ok = ok & ~w["walk"][sl]
    if variant == "trail_nodesc":
        ok = ok & (w["gw"][sl] >= -0.03)
    return ok


def run_value(vmax_w, ok):
    """Run value: mean of the valid window estimates between their 10th and 90th percentiles;
    needs MIN_WINDOWS valid windows."""
    sel = vmax_w[ok]
    n = int(ok.sum())
    if sel.size >= 3 and n >= MIN_WINDOWS:
        lo, hi = np.percentile(sel, [10, 90])
        return float(sel[(sel >= lo) & (sel <= hi)].mean()), n
    return np.nan, n


def window_estimates(vo2, A, hrw, hr_rest, hr_max):
    return ph.vo2max_from_point(vo2, hrw, hr_rest, hr_max) / A
