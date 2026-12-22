#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E17 - can the profile interval rescue the ranking?

E13 showed that ranking antibodies by k_off fitted to a short window keeps only
18% of the slowest-20% set (Arm R, 10% window) and that the selected set is then
100% censored.  This script asks the constructive question: does using the
information the fit already returns - the profile interval - recover the
ranking?

Three ranking scores are compared at every truncation level:

  point            k_off_hat (what a project would use today; the E13 baseline)
  upper            k_off_hat * exp(+w/2), the upper end of the 95% profile
                   interval on log k_off (conservative about slowness; censored
                   records have w = 12 and are therefore never selected)
  exclude_censored k_off_hat with censored records pushed to +inf (a hard gate
                   on the censored flag, then rank by the point estimate)

For Arm R the reference is the full-window fit (k_off_ref); for Arm S the truth
is k_off_true.  Metrics are the same as in E13 so the two scripts are directly
comparable.

Usage:
    python e17_ci_ranking.py --csv ../data/benchmark.csv --out e17_ci_ranking.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from e13_ranking import BOUND, Q, FRACS, slowest_set, pair_flip

SCORES = ("point", "upper", "exclude_censored")


def score_of(d, name):
    k = d.k_off_hat.values.astype(float)
    w = d.ci95_width_nat.values.astype(float)
    if name == "point":
        return k
    if name == "upper":
        return k * np.exp(w / 2.0)
    if name == "exclude_censored":
        return np.where(d.censored.values.astype(bool), np.inf, k)
    raise ValueError(name)


def arm_r(df):
    out = {}
    for f in FRACS:
        d = df[np.isclose(df.truncation_frac, f)].sort_values("curve")
        ref = d.k_off_ref.values
        s_ref, k = slowest_set(ref, d.curve.values)
        out[f"{f:.2f}"] = {}
        for name in SCORES:
            s = score_of(d, name)
            s_hat, _ = slowest_set(s, d.curve.values)
            sel = d[d.curve.isin(s_hat)]
            out[f"{f:.2f}"][name] = {
                "spearman": float(spearmanr(ref, s).statistic),
                "overlap_slowest": float(len(s_ref & s_hat) / k),
                "pair_flip": pair_flip(ref, s),
                "selected_censored_frac": float(sel.censored.mean()),
                "selected_bound_frac": float((sel.k_off_hat <= BOUND).mean()),
            }
    return out


def arm_s(df):
    out = {}
    for f in FRACS:
        out[f"{f:.2f}"] = {}
        for name in SCORES:
            recs = []
            for rep in sorted(df.rep.dropna().unique()):
                d = df[np.isclose(df.truncation_frac, f) & (df.rep == rep)].sort_values("curve")
                true = d.k_off_true.values
                s = score_of(d, name)
                s_true, k = slowest_set(true, d.curve.values)
                s_hat, _ = slowest_set(s, d.curve.values)
                sel = d[d.curve.isin(s_hat)]
                opt = d[d.curve.isin(s_true)]
                recs.append((len(s_true & s_hat) / k,
                             float(sel.k_off_true.mean() / opt.k_off_true.mean()),
                             float(spearmanr(true, s).statistic),
                             float(sel.censored.mean())))
            recs = np.asarray(recs)
            out[f"{f:.2f}"][name] = {
                "recall_slowest": float(recs[:, 0].mean()),
                "recall_sd": float(recs[:, 0].std(ddof=1)),
                "koff_ratio_vs_optimal": float(recs[:, 1].mean()),
                "spearman": float(recs[:, 2].mean()),
                "selected_censored_frac": float(recs[:, 3].mean()),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e17_ci_ranking.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    bound = set(df[(df.arm == "R") & (df.k_off_ref <= BOUND)].curve)
    R = df[(df.arm == "R") & (~df.curve.isin(bound))]
    S = df[(df.arm == "S") & (~df.curve.isin(bound))]

    res = {"q_slowest": Q,
           "scores": {"point": "k_off_hat",
                      "upper": "k_off_hat * exp(+ci95_width_nat/2)",
                      "exclude_censored": "k_off_hat with censored -> +inf"},
           "arm_R": arm_r(R), "arm_S": arm_s(S)}

    print("[e17] Arm R, 10% window: overlap with the full-window slowest-20% set")
    for name in SCORES:
        r = res["arm_R"]["0.10"][name]
        print(f"  {name:16s} overlap {r['overlap_slowest']:.3f}  spearman {r['spearman']:.3f}  "
              f"pair-flip {r['pair_flip']:.3f}  selected-censored {r['selected_censored_frac']:.2f}")
    print("[e17] Arm S, 10% window: recall of the true slowest-20% set")
    for name in SCORES:
        r = res["arm_S"]["0.10"][name]
        print(f"  {name:16s} recall {r['recall_slowest']:.3f}  koff-ratio {r['koff_ratio_vs_optimal']:.2f}  "
              f"spearman {r['spearman']:.3f}  selected-censored {r['selected_censored_frac']:.2f}")
    print("[e17] Arm R, 50% window:")
    for name in SCORES:
        r = res["arm_R"]["0.50"][name]
        print(f"  {name:16s} overlap {r['overlap_slowest']:.3f}  selected-censored {r['selected_censored_frac']:.2f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"[e17] wrote {args.out}")


if __name__ == "__main__":
    main()
