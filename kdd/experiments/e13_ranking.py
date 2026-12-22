#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E13 - what the window costs when labels are used to rank antibodies.

The paper's claim is not only that a short window inflates the error of one
label, but that the error lands on the decision a project actually makes:
which antibodies to carry forward.  This script measures that decision.

Two views, kept separate as everywhere else:

  Arm R (real curves, no ground truth)
      Rank the curves by reported k_off at each truncation level and compare
      the ranking with the full-window reference fit:
        * Spearman correlation with the reference ranking;
        * overlap of the slowest-20% set (smallest k_off = longest residence
          time, the candidates a discovery team would advance);
        * fraction of pairwise orderings that flip;
        * fraction of the selected set that is censored (profile interval did
          not close).

  Arm S (semi-synthetic, ground truth known)
      Select the slowest 20% by the estimated k_off and score against the true
      slowest 20%:
        * recall of the true slowest-20% set;
        * mean true k_off of the selected set / mean true k_off of the optimal
          set (1.0 = optimal; larger = the selected "slow" antibodies are in
          fact faster off);
        * Spearman correlation with the truth.

The nine curves whose full-window reference fit sits on the lower parameter
bound (k_off_ref <= 1.01e-9) are excluded from the ranking analysis, because a
bound hit is not a rankable value.  They are kept in the ``all_curves`` block,
which shows what happens when they are not excluded: they are selected as the
"slowest" antibodies.

Usage:
    python e13_ranking.py --csv ../data/benchmark.csv --out e13_ranking.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FRACS = [1.0, 0.75, 0.5, 0.25, 0.1]
Q = 0.20
BOUND = 1.01e-9


def slowest_set(values, curves, q=Q):
    k = max(1, int(round(q * len(values))))
    idx = np.argsort(values)[:k]
    return set(np.asarray(curves)[idx]), k


def pair_flip(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    da = np.sign(a[:, None] - a[None, :])
    db = np.sign(b[:, None] - b[None, :])
    m = ~np.eye(len(a), dtype=bool)
    return float(np.mean(da[m] != db[m]))


def arm_r(df):
    out = {}
    for f in FRACS:
        d = df[np.isclose(df.truncation_frac, f)].sort_values("curve")
        ref = d.k_off_ref.values
        hat = d.k_off_hat.values
        s_ref, k = slowest_set(ref, d.curve.values)
        s_hat, _ = slowest_set(hat, d.curve.values)
        sel = d[d.curve.isin(s_hat)]
        out[f"{f:.2f}"] = {
            "n_curves": int(len(d)),
            "k": int(k),
            "spearman": float(spearmanr(ref, hat).statistic),
            "overlap_slowest": float(len(s_ref & s_hat) / k),
            "pair_flip": pair_flip(ref, hat),
            "selected_censored_frac": float(sel.censored.mean()),
            "selected_bound_frac": float((sel.k_off_hat <= BOUND).mean()),
            "censored_frac_all": float(d.censored.mean()),
        }
    return out


def arm_s(df):
    out = {}
    for f in FRACS:
        recs = []
        for rep in sorted(df.rep.dropna().unique()):
            d = df[np.isclose(df.truncation_frac, f) & (df.rep == rep)].sort_values("curve")
            true = d.k_off_true.values
            hat = d.k_off_hat.values
            s_true, k = slowest_set(true, d.curve.values)
            s_hat, _ = slowest_set(hat, d.curve.values)
            sel = d[d.curve.isin(s_hat)]
            opt = d[d.curve.isin(s_true)]
            recs.append((len(s_true & s_hat) / k,
                         float(sel.k_off_true.mean() / opt.k_off_true.mean()),
                         float(spearmanr(true, hat).statistic),
                         float(sel.censored.mean()),
                         float((sel.k_off_hat <= BOUND).mean())))
        recs = np.asarray(recs)
        out[f"{f:.2f}"] = {
            "n_curves": int(df[np.isclose(df.truncation_frac, f) & (df.rep == 0)].shape[0]),
            "reps": int(len(recs)),
            "recall_slowest": float(recs[:, 0].mean()),
            "recall_sd": float(recs[:, 0].std(ddof=1)),
            "koff_ratio_vs_optimal": float(recs[:, 1].mean()),
            "spearman": float(recs[:, 2].mean()),
            "selected_censored_frac": float(recs[:, 3].mean()),
            "selected_bound_frac": float(recs[:, 4].mean()),
        }
    return out


def all_curves_block(df):
    """What happens when the bound-hit curves are NOT excluded."""
    out = {}
    for arm, valcol in (("R", "k_off_ref"), ("S", "k_off_true")):
        d = df[(df.arm == arm) & np.isclose(df.truncation_frac, 0.1)]
        if arm == "S":
            d = d[d.rep == 0]
        s_hat, k = slowest_set(d.k_off_hat.values, d.curve.values)
        sel = d[d.curve.isin(s_hat)]
        out[arm] = {
            "n_curves": int(len(d)),
            "k": int(k),
            "selected_censored_frac": float(sel.censored.mean()),
            "selected_bound_frac": float((sel.k_off_hat <= BOUND).mean()),
            "overlap_with_full": float(len(slowest_set(d[valcol].values, d.curve.values)[0] & s_hat) / k),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e13_ranking.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    bound_curves = set(df[(df.arm == "R") & (df.k_off_ref <= BOUND)].curve)
    print(f"[e13] bound-hit curves excluded from ranking: {len(bound_curves)}")
    R = df[(df.arm == "R") & (~df.curve.isin(bound_curves))]
    S = df[(df.arm == "S") & (~df.curve.isin(bound_curves))]

    res = {
        "q_slowest": Q,
        "bound_hit_curves_excluded": sorted(bound_curves),
        "arm_R": arm_r(R),
        "arm_S": arm_s(S),
        "all_curves_at_10pct": all_curves_block(df),
    }

    print("\n[e13] Arm R: stability of the slowest-20% ranking (vs full-window reference)")
    for f, r in res["arm_R"].items():
        print(f"  window {float(f):4.0%}  spearman {r['spearman']:.3f}  overlap {r['overlap_slowest']:.3f}  "
              f"pair-flip {r['pair_flip']:.3f}  selected-censored {r['selected_censored_frac']:.2f}")
    print("\n[e13] Arm S: selecting the true slowest 20% by the estimated k_off")
    for f, r in res["arm_S"].items():
        print(f"  window {float(f):4.0%}  recall {r['recall_slowest']:.3f}  koff-ratio {r['koff_ratio_vs_optimal']:.2f}  "
              f"spearman {r['spearman']:.3f}  selected-censored {r['selected_censored_frac']:.2f}")
    print("\n[e13] all curves, 10% window (bound hits kept):")
    for arm, r in res["all_curves_at_10pct"].items():
        print(f"  Arm {arm}: selected censored {r['selected_censored_frac']:.2f}, "
              f"selected at bound {r['selected_bound_frac']:.2f}, overlap {r['overlap_with_full']:.3f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)

    rows = []
    for f, r in res["arm_R"].items():
        rows.append(dict(arm="R", frac=float(f), **r))
    for f, r in res["arm_S"].items():
        rows.append(dict(arm="S", frac=float(f), **r))
    pd.DataFrame(rows).to_csv(os.path.splitext(args.out)[0] + ".csv", index=False)
    print(f"[e13] wrote {args.out}")


if __name__ == "__main__":
    main()
