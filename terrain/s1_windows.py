"""Step 1 of the terrain test: one pass over every running workout of the FitRec extract.

For each workout it computes (i) the terrain and quality descriptors used to select runs and
(ii) the statistics of every 30-s window that the reconstructions of the HR-speed method use.
Nothing here depends on the heart-rate anchors or on the choice of reconstruction, so every
estimate of the article can be recomputed from the two files this script writes:

    desc.pkl      one row per workout (index columns + descriptors)
    windows.npz   one row per 30-s window (workout id, start, mean HR, speed, grade, altitude,
                  path speed, the steady-window flag and the walking label)

The preprocessing (ascent.estimators.prep) and the window definition are those of the earlier
versions of this work (releases v1.0.0 to v1.2.0); the code below repeats the window loop of
ascent.estimators.reconstruction operation by operation, so that the estimates are identical.

    FITREC_DIR=/path/to/extract TERRAIN_OUT=/path/to/out python s1_windows.py [n_workers]
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ascent import estimators as es  # noqa: E402

FITREC = os.environ.get("FITREC_DIR", os.path.join(ROOT, "data", "fitrec"))
OUT = os.environ.get("TERRAIN_OUT", os.path.join(ROOT, "results", "terrain"))
MAX_GAP = 35.0          # s; as ascent.fitrec (workouts were resampled to 500 points)
WIN, WARM = es.WIN, es.WARMUP_G
_F = {}


def _file(k):
    """Arrays of one file of the extract.  If s0_convert.py has written memory-mappable copies
    (runs_NNN_<array>.npy) they are used, which keeps the memory of the worker processes low;
    otherwise the fitrec_runs_NNN.npz file written by tools/filtrar_fitrec.py is loaded."""
    if k not in _F:
        if os.path.exists(os.path.join(FITREC, f"runs_{k:03d}_hr.npy")):
            _F[k] = {a: np.load(os.path.join(FITREC, f"runs_{k:03d}_{a}.npy"), mmap_mode="r") for a in ("hr", "alt", "dist", "t")}
        else:
            z = np.load(os.path.join(FITREC, f"fitrec_runs_{k:03d}.npz"))
            _F[k] = {a: z[a] for a in ("hr", "alt", "dist", "t")}
    return _F[k]


def streams(row):
    f = _file(int(row["file"]))
    a, n = int(row["offset"]), int(row["n"])
    sl = slice(a, a + n)
    t = np.asarray(f["t"][sl], float)
    dist = np.asarray(f["dist"][sl], float)
    # GPS position jumps: cap the per-sample speed at 7 m/s and rebuild the cumulative distance
    inc = np.clip(np.diff(dist), 0.0, 7.0 * np.maximum(np.diff(t), 1.0))
    dist = np.concatenate([[0.0], np.cumsum(inc)])
    return t, np.asarray(f["hr"][sl], float), dist, np.asarray(f["alt"][sl], float)


def one(row, decimate=1):
    t, hr, dist, alt = streams(row)
    if decimate > 1:
        t, hr, dist, alt = t[::decimate], hr[::decimate], dist[::decimate], alt[::decimate]
    p = es.prep(t, hr, dist, alt, cad=None, walk_heuristic=False, max_gap=MAX_GAP)
    mv = p["moving"]
    g = p["grade"][mv]
    dz = np.diff(p["zs"])
    d = dict(id=row["id"], dplus_s=float(np.clip(dz, 0, None).sum()), dminus_s=float(-np.clip(dz, None, 0).sum()),
             dist_s=float(p["dist"][-1]), dur=float(p["t"][-1]),
             frac_steep=float(np.mean(np.abs(g) > 0.05)) if mv.any() else np.nan,
             frac_moving=float(mv.mean()), v_mean=float(p["v"][mv].mean()) if mv.any() else np.nan,
             hr_p99=float(np.percentile(p["hr"], 99)), hr_med=float(np.median(p["hr"][mv])) if mv.any() else np.nan,
             alt_mean=float(p["zs"].mean()), alt_rough=float(np.std(np.diff(p["alt"] - p["zs"]))))
    # 30-s windows after the first 3 min, exactly as in ascent.estimators.reconstruction
    n = p["t"].size
    st = np.arange(WARM, n - WIN + 1, WIN)
    w = None
    if st.size:
        walk = mv & (p["v"] < 1.9) & (p["grade"] > 0.08)      # speed-based walking label (no cadence in the data)
        hrw = np.array([p["hr"][s:s + WIN].mean() for s in st])
        vw = np.array([p["v"][s:s + WIN].mean() for s in st])
        gw = np.array([p["grade"][s:s + WIN].mean() for s in st])
        zw = np.array([p["zs"][s:s + WIN].mean() for s in st])
        path = p["v"] * np.sqrt(1.0 + p["grade"] ** 2)
        sw = np.array([path[s:s + WIN].mean() for s in st])
        ok0 = np.array([p["moving"][s:s + WIN].all() and not p["gap"][s:s + WIN].any()
                        and (p["hr"][s:s + WIN].max() - p["hr"][s:s + WIN].min()) <= 8
                        and p["v"][s:s + WIN].std() <= 0.15 * max(p["v"][s:s + WIN].mean(), 1e-6) for s in st])
        wk = np.array([walk[s:s + WIN].any() for s in st])
        w = dict(st=st.astype(np.int32), hrw=hrw, vw=vw, gw=gw, zw=zw, sw=sw, ok0=ok0, walk=wk)
    return d, w


def job(rows):
    desc, W = [], []
    for row in rows:
        try:
            d, w = one(row)
        except Exception as e:           # keep going; the workout is reported with its error
            desc.append(dict(id=row["id"], err=str(e)[:60]))
            continue
        desc.append(d)
        if w is not None:
            w["id"] = np.full(w["st"].size, row["id"], dtype=np.int64)
            W.append(w)
    keys = ("id", "st", "hrw", "vw", "gw", "zw", "sw", "ok0", "walk")
    return desc, {k: np.concatenate([w[k] for w in W]) for k in keys} if W else None


def main(n_workers=8):
    os.makedirs(OUT, exist_ok=True)
    idx = pd.read_csv(os.path.join(FITREC, "fitrec_runs_index.csv"))
    rows = idx.sort_values(["file", "offset"]).to_dict("records")
    chunks = [rows[i:i + 400] for i in range(0, len(rows), 400)]
    t0 = time.time()
    desc, parts = [], []
    with ProcessPoolExecutor(n_workers) as ex:
        for k, (d, w) in enumerate(ex.map(job, chunks)):
            desc.extend(d)
            if w is not None:
                parts.append(w)
            if k % 25 == 0:
                print(f"{k + 1}/{len(chunks)} chunks, {len(desc)} workouts, {time.time() - t0:.0f} s", flush=True)
    out = idx.merge(pd.DataFrame(desc), on="id", how="left")
    out.to_pickle(os.path.join(OUT, "desc.pkl"))
    keys = ("id", "st", "hrw", "vw", "gw", "zw", "sw", "ok0", "walk")
    np.savez(os.path.join(OUT, "windows.npz"), **{k: np.concatenate([p[k] for p in parts]) for k in keys})
    n_err = int(out["err"].notna().sum()) if "err" in out else 0
    print("done:", len(out), "workouts,", n_err, "with an error,", sum(p["id"].size for p in parts), "windows,",
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
