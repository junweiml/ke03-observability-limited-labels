#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E11 - the numbers of §4.4: pooled vs observability-stratified ranking.

Recomputes, from the released curve tensor:
  * median relative error of the log-linear and initial-rate rules, pooled and
    stratified by window number (eps < 1 vs eps >= 1);
  * bootstrap 95% intervals (resampling records, 2000 draws, seed 0);
  * the same comparison in log10 space.

Usage:
    python e11_bootstrap.py --npz main_curves.npz --out e11_bootstrap.json
"""

import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="e11_bootstrap.json")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(args.npz)) or ".")
    import e9_estimators as E  # noqa: E402

    d = np.load(args.npz)
    X, T, S = d["X"], d["T_diss"], d["sigma"]
    eps, kt = d["eps"], d["k_off_true"]
    est = E.estimates(X, T, S, args.t_a)

    masks = {"pooled": np.ones(len(eps), dtype=bool),
             "eps<1": eps < 1,
             "eps>=1": eps >= 1}
    rng = np.random.default_rng(args.seed)
    out = {"n_records": int(len(eps)), "bootstrap": args.boot, "seed": args.seed,
           "groups": {}}
    for g, m in masks.items():
        row = {}
        for k in ("loglin", "init"):
            v = est[k][m]
            kk = kt[m]
            ok = np.isfinite(v) & (v > 0)
            rel = np.abs(v[ok] - kk[ok]) / kk[ok]
            lg = np.abs(np.log10(v[ok] / kk[ok]))
            bs = np.array([np.median(rel[rng.integers(0, len(rel), len(rel))])
                           for _ in range(args.boot)])
            row[k] = {
                "median_rel": float(np.median(rel)),
                "ci95_rel": [float(np.percentile(bs, 2.5)),
                             float(np.percentile(bs, 97.5))],
                "median_log10": float(np.median(lg)),
            }
        out["groups"][g] = row
        print(f"[e11] {g:6s} rel loglin {row['loglin']['median_rel']:.3f} "
              f"[{row['loglin']['ci95_rel'][0]:.3f}, {row['loglin']['ci95_rel'][1]:.3f}] | "
              f"init {row['init']['median_rel']:.3f} "
              f"[{row['init']['ci95_rel'][0]:.3f}, {row['init']['ci95_rel'][1]:.3f}] | "
              f"log10 loglin {row['loglin']['median_log10']:.3f} "
              f"init {row['init']['median_log10']:.3f}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[e11] wrote {args.out}")


if __name__ == "__main__":
    main()
