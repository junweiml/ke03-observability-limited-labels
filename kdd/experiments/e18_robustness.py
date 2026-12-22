#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E18 - robustness of the headline numbers to the clustering and to the systems.

Three checks a reviewer is entitled to ask for:

1. Cluster bootstrap for the two headline numbers: the 71.5% share of records
   with eps < 1 and the 3.3x blind/sufficient error ratio.  Records from one
   curve share a fitted parameter and are not independent, so the resampling
   unit is the curve, not the record.

2. Per-system breakdown: the eps < 1 share, the blind/sufficient ratio, and the
   ranking overlap at the 50% and 10% windows, system by system, so that the
   aggregate claims cannot be driven by one system.

3. Leave-one-system-out (LOSO) design rule: recompute the 5% and 3% eps*
   thresholds with each of the six systems left out in turn, to show the range
   the rule takes when the calibration set changes.

Usage:
    python e18_robustness.py --csv ../data/benchmark.csv --out e18_robustness.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from e13_ranking import BOUND, Q, slowest_set
from e16_ci import crossing


def cluster_boot(df, stat, unit_cols, boot=2000, seed=0):
    units = df.groupby(unit_cols).groups
    keys = list(units.keys())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(boot):
        pick = rng.integers(0, len(keys), len(keys))
        parts = [df.loc[units[keys[i]]] for i in pick]
        d = pd.concat(parts, ignore_index=True)
        v = stat(d)
        if np.isfinite(v):
            vals.append(v)
    v = np.asarray(vals, float)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e18_robustness.json")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    # A physical curve appears in both arms (Arm S regenerates it, Arm R keeps
    # the real trace).  Resampling by arm:curve would treat those two versions
    # as independent; the physical unit is the curve, so use curve alone.
    df["cluster"] = df.curve

    s = df[(df.arm == "S") & df.k_off_true.notna() & (df.eps_diss > 0)].copy()
    s["rel"] = (s.k_off_hat - s.k_off_true).abs() / s.k_off_true

    # ---- 1) cluster bootstrap -------------------------------------------
    share_point = float((df.eps_diss < 1).mean())
    lo, hi = cluster_boot(df, lambda d: (d.eps_diss < 1).mean(), ["cluster"],
                          boot=args.boot)
    ratio_point = float(s[s.eps_diss < 1].rel.median() / s[s.eps_diss >= 1].rel.median())

    def ratio_stat(d):
        a = d.loc[d.eps_diss < 1, "rel"].median()
        b = d.loc[d.eps_diss >= 1, "rel"].median()
        return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else np.nan

    rlo, rhi = cluster_boot(s, ratio_stat, ["cluster"], boot=args.boot)
    print(f"[e18] share eps<1: {share_point:.4f} [{lo:.4f}, {hi:.4f}] (cluster bootstrap, {args.boot} draws)")
    print(f"[e18] blind/sufficient ratio: {ratio_point:.3f} [{rlo:.3f}, {rhi:.3f}]")

    # ---- 2) per-system ------------------------------------------------
    per = {}
    for sysname, d in df.groupby("system"):
        ds = d[(d.arm == "S") & d.k_off_true.notna() & (d.eps_diss > 0)].copy()
        ds["rel"] = (ds.k_off_hat - ds.k_off_true).abs() / ds.k_off_true
        rec = {"n": int(len(d)),
               "share_eps1": float((d.eps_diss < 1).mean()),
               "n_curves_R": int(d[d.arm == "R"].curve.nunique()),
               "n_curves_S": int(d[d.arm == "S"].curve.nunique())}
        if len(ds):
            rec["ratio_S"] = float(ds[ds.eps_diss < 1].rel.median() / ds[ds.eps_diss >= 1].rel.median())
        per[sysname] = rec

    # per-system ranking overlap (Arm R) and recall (Arm S)
    rk = {}
    for arm, valcol in (("R", "k_off_ref"), ("S", "k_off_true")):
        d0 = df[(df.arm == arm) & (~df.curve.isin(set(df[(df.arm == "R") & (df.k_off_ref <= BOUND)].curve)))]
        for sysname, d in d0.groupby("system"):
            if arm == "R" and d.curve.nunique() < 4:
                continue
            out = {}
            for f in (0.5, 0.1):
                dd = d[np.isclose(d.truncation_frac, f)]
                if arm == "R":
                    if len(dd) < 4:
                        continue
                    s_ref, k = slowest_set(dd[valcol].values, dd.curve.values)
                    s_hat, _ = slowest_set(dd.k_off_hat.values, dd.curve.values)
                    out[f"{f:.2f}"] = float(len(s_ref & s_hat) / k)
                else:
                    rec = []
                    for rep in sorted(dd.rep.dropna().unique()):
                        dr = dd[dd.rep == rep]
                        if len(dr) < 4:
                            continue
                        s_t, k = slowest_set(dr[valcol].values, dr.curve.values)
                        s_h, _ = slowest_set(dr.k_off_hat.values, dr.curve.values)
                        rec.append(len(s_t & s_h) / k)
                    if rec:
                        out[f"{f:.2f}"] = float(np.mean(rec))
            if out:
                rk.setdefault(arm, {})[sysname] = out

    # ---- 3) LOSO design rule -----------------------------------------
    loso = {}
    systems = sorted(s.system.unique())
    for tgt in (0.05, 0.03):
        vals = {}
        for hold in systems:
            part = s[s.system != hold]
            cr = crossing(part.eps_diss.values, part.rel.values, targets=[tgt])
            vals[hold] = float(cr[tgt])
        arr = np.asarray(list(vals.values()))
        loso[f"{tgt:.3f}"] = {"eps_by_held_out_system": vals,
                              "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr)),
                              "median": float(np.nanmedian(arr))}
        print(f"[e18] LOSO eps* for {tgt*100:.0f}%: min {np.nanmin(arr):.2f} max {np.nanmax(arr):.2f}")

    res = {"share_eps1": {"point": share_point, "ci95": [lo, hi],
                          "resample_unit": "curve", "n_boot": args.boot},
           "ratio": {"point": ratio_point, "ci95": [rlo, rhi],
                     "resample_unit": "curve", "n_boot": args.boot},
           "per_system": per, "per_system_ranking": rk, "loso_design_rule": loso}

    print("\n[e18] per system:")
    for k, v in per.items():
        print(f"  {k:20s} n={v['n']:4d} eps<1 {v['share_eps1']:.2f} "
              f"ratio {v.get('ratio_S', float('nan')):.2f}")
    print("[e18] per-system ranking overlap (Arm R) / recall (Arm S):")
    for arm in ("R", "S"):
        for k, v in rk.get(arm, {}).items():
            print(f"  Arm {arm} {k:20s} 50% {v.get('0.50', float('nan')):.2f} "
                  f"10% {v.get('0.10', float('nan')):.2f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"[e18] wrote {args.out}")


if __name__ == "__main__":
    main()
