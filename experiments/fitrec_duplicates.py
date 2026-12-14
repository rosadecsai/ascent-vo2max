"""Repeated records in the FitRec extract (second revision).

The dataset stores some sessions more than once (same runner and start time, different record id).
This script counts them among the selected runs and repeats the field test without them, to show
that they do not drive any result.  A record is a repeat if it starts while an earlier record of
the same runner is still running (in most cases the start times are identical); the first record
of each group is kept.

Reads results/fitrec_estimates.pkl, fitrec_revision.pkl and fitrec_desc.pkl; writes
results/revision2/duplicates.json and gaps_nodup.csv (used by make_tables_rev.py and make_tables_rev2.py).
"""
import json
import os

import numpy as np
import pandas as pd

import fitrec_revision_analysis as A
import fitrec_revision2_analysis as R

OUT = os.path.join(A.RES, "revision2")


def groups(d):
    """Index of the first record of the group of overlapping records to which each record belongs."""
    d = d.sort_values(["userId", "start_ts", "id"])
    first = {}
    for _, g in d.groupby("userId", sort=False):
        end, head = -np.inf, None
        for i, s, e in zip(g.index, g.start_ts.values, (g.start_ts + g.dur).values):
            if s < end:
                first[i] = head
                end = max(end, e)
            else:
                head, end = i, e
                first[i] = i
    return pd.Series(first)


def cells(fr, ests):
    out = {}
    for e in ests:
        S = A.build(fr, e)
        rows = A.runner_means(S)
        for b in A.LABELS:
            x = np.array([rows[u][b] for u in rows if b in rows[u]])
            out[(e, b)] = (float(A.tmean(x)), int(x.size))
    return out


def main():
    df = pd.read_pickle(os.path.join(A.RES, "fitrec_estimates.pkl"))
    rev = pd.read_pickle(os.path.join(A.RES, "fitrec_revision.pkl"))
    df = df.merge(rev.drop(columns=["userId"]), on="id", how="left")
    df["bin"] = np.where(df.c <= 8, "flat", [A.bin_of(c) for c in df.c])
    g = groups(df)
    df["first"] = g.reindex(df.index)
    same = df.duplicated(["userId", "start_ts"], keep=False)
    size = df.groupby("first").size()
    rep = df[df["first"] != df.index]                     # the records that would be removed
    dd = df[df["first"] == df.index]                      # one record per session
    J = dict(records=int(len(df)), same_start_records=int(same.sum()),
             same_start_sessions=int(df[same].groupby(["userId", "start_ts"]).ngroups),
             same_start_extra=int(same.sum() - df[same].groupby(["userId", "start_ts"]).ngroups),
             same_start_runners=int(df[same].userId.nunique()),
             repeated_sessions=int((size > 1).sum()), repeats=int(len(rep)), repeats_runners=int(df[df["first"].isin(size[size > 1].index)].userId.nunique()),
             overlap_only=int(len(rep) - (same.sum() - df[same].groupby(["userId", "start_ts"]).ngroups)),
             distinct_sessions=int(len(dd)), max_copies=int(size.max()),
             flat_and_climbing=int(sum(1 for _, x in df[df["first"].isin(size[size > 1].index)].groupby("first") if (x.cls == "flat").any() and (x.cls != "flat").any())))
    # all running workouts of the dataset (before selection)
    desc = pd.read_pickle(os.path.join(A.RES, "fitrec_desc.pkl"))
    J["workouts"] = int(len(desc)); J["workouts_same_start_extra"] = int(desc.duplicated(["userId", "start_ts"]).sum())
    # the test without the repeats
    test, tdd = df[df.userId % 2 == 1], dd[dd.userId % 2 == 1]
    full = {**{("all",) + k: v for k, v in cells(df, R.EST).items()}, **{("test",) + k: v for k, v in cells(test, R.CONF).items()}}
    wo = {**{("all",) + k: v for k, v in cells(dd, R.EST).items()}, **{("test",) + k: v for k, v in cells(tdd, R.CONF).items()}}
    J["max_change_trim"] = float(max(abs(full[k][0] - wo[k][0]) for k in full))
    J["cells"] = len(full)
    J["runner_counts_changed"] = int(sum(full[k][1] != wo[k][1] for k in full))
    J["cells_detail"] = [dict(set=k[0], estimator=k[1], bin=k[2], trim=full[k][0], trim_without=wo[k][0], n=full[k][1], n_without=wo[k][1]) for k in full]
    s0, s1 = R.sets(df, "G_flat", "all"), R.sets(dd, "G_flat", "all")
    J["sets"] = s0; J["sets_without"] = s1
    J["slope_classic"] = R.within_slope(df, "G_flat")["slope"]; J["slope_classic_without"] = R.within_slope(dd, "G_flat")["slope"]
    J["slope_v2_test"] = R.within_slope(test, "v2")["slope"]; J["slope_v2_test_without"] = R.within_slope(tdd, "v2")["slope"]
    # the test without the repeats, with its bootstrap interval (a row of the robustness table)
    tabs = []
    for e in ("G_flat", "G_trail_hrgap"):
        tabs += A.summarise(A.build(dd, e), f"nodup|{e}", seed=A.SEED_ALL[e])
    pd.DataFrame(tabs).to_csv(os.path.join(OUT, "gaps_nodup.csv"), index=False)
    json.dump(J, open(os.path.join(OUT, "duplicates.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: v for k, v in J.items() if k != "cells_detail"}, indent=1, default=str))
    x = pd.DataFrame(J["cells_detail"]); x["d"] = (x.trim_without - x.trim)
    print(x[x.bin.isin(["25-40", ">40"])].round(2).to_string())


if __name__ == "__main__":
    main()
