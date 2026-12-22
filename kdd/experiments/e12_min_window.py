#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E12 · Minimum observation window, calibrated on the released benchmark.

Reads the delivered benchmark CSV, so it needs numpy + pandas only (no scipy):
this is the one experiment that can be re-run anywhere.

It answers a single practical question:

    given a target median relative error on k_off, how long must the
    dissociation be observed, expressed as eps = k_off * T_diss?

Method: bin Arm S by eps, compute the median relative error per bin with a
bootstrap interval, then interpolate (in log-log) the eps at which the median
crosses each target.  Arm S is the semi-synthetic arm with known ground truth;
Arm R has no truth and is excluded from this calculation by construction.

Output: a printed table, a CSV, and a one-line rule per target.
"""

import argparse
import os
import numpy as np
import pandas as pd

BINS = [0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]
TARGETS = [0.05, 0.03, 0.02, 0.015]


def boot_median(x, n=2000, seed=0):
    if len(x) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e12_min_window.csv")
    ap.add_argument("--instrument", default="all", help="all | Octet_BLI | Biacore_T200_SPR")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    s = df[(df.arm == "S")].copy()
    if args.instrument != "all":
        s = s[s.instrument == args.instrument]
    s = s[s.k_off_true.notna() & s.k_off_hat.notna() & (s.eps_diss > 0)]
    s["rel"] = (s.k_off_hat - s.k_off_true).abs() / s.k_off_true
    print(f"[e12] arm=S instrument={args.instrument} n={len(s)}")

    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (s.eps_diss >= lo) & (s.eps_diss < hi)
        if m.sum() < 5:
            continue
        v = s.loc[m, "rel"].values
        lo95, hi95 = boot_median(v)
        rows.append(dict(eps_lo=lo, eps_hi=hi, n=int(m.sum()),
                         med=float(np.median(v)), ci_lo=lo95, ci_hi=hi95))
    tab = pd.DataFrame(rows)
    print("\n[e12] median relative error of the fitted k_off, by window number")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # log-log interpolation of the crossing point between the first bin below
    # the target and the first bin above it.
    xs = np.array([np.sqrt(max(r.eps_lo, 1e-4) * r.eps_hi) for r in tab.itertuples()])
    ys = tab.med.values
    rules = []
    for t in TARGETS:
        above = np.where(ys <= t)[0]
        if len(above) == 0:
            rules.append((t, np.nan))
            continue
        j = int(above[0])
        if j == 0:
            rules.append((t, float(xs[0])))
            continue
        x0, x1 = np.log(xs[j - 1]), np.log(xs[j])
        y0, y1 = np.log(ys[j - 1]), np.log(ys[j])
        xt = x0 + (np.log(t) - y0) * (x1 - x0) / (y1 - y0)
        rules.append((t, float(np.exp(xt))))

    print("\n[e12] design rule: a median relative error of ... requires eps >=")
    for t, e in rules:
        print(f"       {t*100:>4.1f}%  ->  eps >= {e:6.3f}"
              if np.isfinite(e) else f"       {t*100:>4.1f}%  ->  not reached in this range")

    # empirical check of the rule on held-out-ish strata: what fraction of
    # records meet the target when eps is above / below the 2% crossing
    e2 = dict((t, e) for t, e in rules)[0.02]
    if np.isfinite(e2):
        for label, m in [("eps >= eps*", s.eps_diss >= e2), ("eps <  eps*", s.eps_diss < e2)]:
            v = s.loc[m, "rel"]
            print(f"[e12] {label}: n={m.sum():5d}  median={v.median():.4f}  "
                  f"frac<=2%={(v <= 0.02).mean():.3f}")

    tab.to_csv(args.out, index=False)
    print(f"\n[e12] wrote {args.out}")


if __name__ == "__main__":
    main()
