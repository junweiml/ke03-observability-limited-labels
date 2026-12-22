#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E32 - weighting audit for the headline 71.5% share.

The 3515-record benchmark contains five equal-weight truncation levels
(100, 75, 50, 25 and 10 percent of the recorded dissociation window).  The
71.5% share below eps=1 is therefore the average of five controlled levels,
not a prevalence among naturally recorded windows.  This script reports both:

  * the equal-weight ladder share (71.5%), and
  * the full-window share (59.0%) and the full-window Arm S error ratio
    (3.97x), with curve-cluster bootstrap intervals.

Input:  ../data/benchmark.csv
Output: e32_full_window_audit.json

Usage:
    python e32_full_window_audit.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def boot_share(df, n_boot=2000, seed=0):
    df = df.copy()
    # Arm S and Arm R share the same physical curves; use curve as the unit.
    df["cluster"] = df.curve
    g = df.groupby("cluster").agg(n=("eps_diss", "size"),
                                  k=("eps_diss", lambda x: int((x < 1).sum())))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    n = g.n.values[idx].sum(axis=1)
    k = g.k.values[idx].sum(axis=1)
    vals = k / n
    return float((df.eps_diss < 1).mean()), [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def boot_ratio(sdf, n_boot=2000, seed=0):
    sdf = sdf.copy()
    sdf["cluster"] = sdf.curve
    groups = {c: g for c, g in sdf.groupby("cluster")}
    keys = list(groups.keys())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        g = pd.concat([groups[keys[i]] for i in pick], ignore_index=True)
        b = g.loc[g.eps_diss < 1, "rel"].median()
        w = g.loc[g.eps_diss >= 1, "rel"].median()
        vals.append(float(b / w))
    b = sdf.loc[sdf.eps_diss < 1, "rel"].median()
    w = sdf.loc[sdf.eps_diss >= 1, "rel"].median()
    return float(b / w), [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e32_full_window_audit.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = pd.read_csv(args.csv)
    levels = {}
    for frac, g in d.groupby("truncation_frac"):
        levels["%.2f" % frac] = {
            "n": int(len(g)),
            "share_eps_below_1": float((g.eps_diss < 1).mean()),
        }
    full = d[d.truncation_frac == 1.0].copy()
    s_full = d[(d.arm == "S") & (d.truncation_frac == 1.0) & d.k_off_true.notna()].copy()
    s_full["rel"] = (s_full.k_off_hat - s_full.k_off_true).abs() / s_full.k_off_true

    share_full, share_ci = boot_share(full, args.boot, args.seed)
    ratio_full, ratio_ci = boot_ratio(s_full, args.boot, args.seed)
    share_ladder = float(np.mean([v["share_eps_below_1"] for v in levels.values()]))

    out = {
        "definition": "eps_diss = k_off_ref * T_diss_s; full-window = truncation_frac 1.0",
        "n_total": int(len(d)),
        "levels": levels,
        "ladder_equal_weight_share_below_1": share_ladder,
        "full_window": {
            "n": int(len(full)),
            "n_curves": int(full.groupby(["arm", "curve"]).ngroups),
            "share_eps_below_1": share_full,
            "share_ci95_cluster": share_ci,
            "arm_R_share": float((full[full.arm == "R"].eps_diss < 1).mean()),
            "arm_S_share": float((full[full.arm == "S"].eps_diss < 1).mean()),
            "arm_S_n": int(len(s_full)),
            "arm_S_ratio": ratio_full,
            "ratio_ci95_cluster": ratio_ci,
        },
        "note": "The 71.5% headline is the equal-weight mean of five truncation levels; "
                "the full-window share is 59.0% across 703 full-window records.",
        "resample_unit": "curve",
        "n_boot": args.boot,
        "seed": args.seed,
    }
    path = args.out if os.path.isabs(args.out) else os.path.join(os.path.dirname(__file__), args.out)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print("[e32] ladder share %.4f; full-window share %.4f %s; ratio %.3f %s"
          % (share_ladder, share_full, share_ci, ratio_full, ratio_ci))
    print("[e32] wrote", args.out)


if __name__ == "__main__":
    main()
