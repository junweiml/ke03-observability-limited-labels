#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E16 - bootstrap uncertainty for Table 2 and for the design-rule thresholds.

Two intervals that the paper previously reported as point estimates only:

1. Table 2 (controlled grid): 95% bootstrap intervals for the median relative
   error of each estimator in each window bin.  The resampling unit is the
   replicate (one physical parameter draw rendered at all ten eps levels), so
   the paired design of the grid is preserved.

2. Design rule (Arm S of the benchmark): 95% bootstrap intervals for the eps at
   which the binned median crosses 5%, 3%, 2% and 1.5%.  The resampling unit is
   the curve (all truncation levels and noise replicates of that curve move
   together), so the interval reflects between-curve variability rather than
   pretending that 2925 records are independent.

Usage:
    python e16_ci.py --npz main_curves.npz --records main_records.csv \
        --csv ../data/benchmark.csv --out e16_ci.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

EDGES = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]
NAMES = ["[0,.03)", "[.03,.1)", "[.1,.3)", "[.3,1)", "[1,3)", "[3,10)", ">=10"]
TARGETS = [0.05, 0.03, 0.02, 0.015]
BINS = EDGES


def binof(e):
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        if lo <= e < hi:
            return i
    return len(NAMES) - 1


def table2_ci(npz_path, records_path, boot=2000, seed=0):
    import e9_estimators as E

    d = np.load(npz_path)
    X, T, S = d["X"], d["T_diss"], d["sigma"]
    eps, kt = d["eps"], d["k_off_true"]
    rec = pd.read_csv(records_path)
    est = E.estimates(X, T, S, 120.0)
    est["mle"] = rec.k_off_hat.values
    names = ["mle", "loglin", "twopoint", "init"]

    b = np.array([binof(e) for e in eps])
    rep = d["rep_id"].astype(int)
    reps = np.unique(rep)
    ridx = np.searchsorted(reps, rep)
    nrep = len(reps)

    rel = {k: np.abs(est[k] - kt) / kt for k in names}
    point = {k: [float(np.nanmedian(rel[k][b == j])) if np.isfinite(rel[k][b == j]).any() else None
                 for j in range(len(NAMES))] for k in names}

    rng = np.random.default_rng(seed)
    draws = {k: np.full((boot, len(NAMES)), np.nan) for k in names}
    for it in range(boot):
        cnt = np.bincount(rng.integers(0, nrep, nrep), minlength=nrep)
        w = cnt[ridx]
        take = np.repeat(np.arange(len(w)), w)
        bb = b[take]
        for k in names:
            v = rel[k][take]
            for j in range(len(NAMES)):
                m = bb == j
                if m.any() and np.isfinite(v[m]).any():
                    draws[k][it, j] = np.nanmedian(v[m])

    ci = {}
    for k in names:
        ci[k] = []
        for j in range(len(NAMES)):
            lo, hi = np.nanpercentile(draws[k][:, j], [2.5, 97.5])
            ci[k].append([float(lo), float(hi)])
    out = {"n_boot": boot, "seed": seed, "bins": NAMES,
           "point": point, "ci95": ci}
    print("[e16] Table 2 bootstrap 95% intervals")
    for j, nm in enumerate(NAMES):
        print(f"  {nm:9s} MLE {point['mle'][j]:.3f} [{ci['mle'][j][0]:.3f}, {ci['mle'][j][1]:.3f}]  "
              f"init {point['init'][j]:.3f} [{ci['init'][j][0]:.3f}, {ci['init'][j][1]:.3f}]")
    return out


def crossing(eps, rel, targets=TARGETS):
    xs, ys = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (eps >= lo) & (eps < hi)
        if m.sum() < 5:
            continue
        xs.append(np.sqrt(max(lo, 1e-4) * hi))
        ys.append(np.median(rel[m]))
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    out = {}
    for t in targets:
        above = np.where(ys <= t)[0]
        if len(above) == 0:
            out[t] = float("nan")
            continue
        j = int(above[0])
        if j == 0:
            out[t] = float(xs[0])
            continue
        x0, x1 = np.log(xs[j - 1]), np.log(xs[j])
        y0, y1 = np.log(ys[j - 1]), np.log(ys[j])
        out[t] = float(np.exp(x0 + (np.log(t) - y0) * (x1 - x0) / (y1 - y0)))
    return out


def design_rule_ci(csv_path, boot=1000, seed=0):
    df = pd.read_csv(csv_path)
    s = df[(df.arm == "S") & df.k_off_true.notna() & df.k_off_hat.notna() & (df.eps_diss > 0)].copy()
    s["rel"] = (s.k_off_hat - s.k_off_true).abs() / s.k_off_true
    curves = s.curve.unique()
    by = {c: s[s.curve == c] for c in curves}
    point = crossing(s.eps_diss.values, s.rel.values)

    rng = np.random.default_rng(seed)
    draws = {t: [] for t in TARGETS}
    for _ in range(boot):
        pick = rng.integers(0, len(curves), len(curves))
        part = pd.concat([by[curves[i]] for i in pick], ignore_index=True)
        cr = crossing(part.eps_diss.values, part.rel.values)
        for t in TARGETS:
            draws[t].append(cr[t])
    out = {"n_boot": boot, "seed": seed, "resample_unit": "curve", "targets": {}}
    print("[e16] design rule bootstrap 95% intervals (Arm S, resampling curves)")
    for t in TARGETS:
        v = np.asarray(draws[t], float)
        finite = np.isfinite(v)
        frac_unreached = float(1.0 - finite.mean())
        if finite.any():
            lo, hi = np.percentile(v[finite], [2.5, 97.5])
        else:
            lo, hi = float("nan"), float("nan")
        hi_out = float(hi) if frac_unreached < 0.025 else None
        out["targets"][f"{t:.3f}"] = {"eps": point[t],
                                       "ci95": [float(lo), hi_out],
                                       "frac_unreached": frac_unreached}
        if hi_out is None:
            print(f"  target {t*100:4.1f}%  eps* {point[t]:.3f} [{lo:.3f}, >max] "
                  f"(unreached in {frac_unreached*100:.0f}% of resamples)")
        else:
            print(f"  target {t*100:4.1f}%  eps* {point[t]:.3f} [{lo:.3f}, {hi:.3f}]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--records", default="main_records.csv")
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e16_ci.json")
    ap.add_argument("--boot-table", type=int, default=2000)
    ap.add_argument("--boot-rule", type=int, default=1000)
    args = ap.parse_args()

    out = {"table2": table2_ci(args.npz, args.records, boot=args.boot_table),
           "design_rule": design_rule_ci(args.csv, boot=args.boot_rule)}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[e16] wrote {args.out}")


if __name__ == "__main__":
    main()
