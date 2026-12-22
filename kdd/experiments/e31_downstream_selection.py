#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E31 - what does the window do to a downstream selection decision, and can
a validity-aware protocol recover it?

The paper's ranking analysis (E13 / Sec. 4.7) asks how much of the "slowest
20%" set survives truncation.  This script asks the complementary ML question:
if a team ranks the Arm S antibody curves by fitted k_off_hat and selects the
slowest 20%, how many of the selected curves are truly in the slowest 20%
(precision), and what happens when the validity gate is used to (a) drop
flagged labels before selection or (b) trigger a re-measurement with the full
window instead of dropping them?

Design (no leakage, same curve set as E13):
  * Arm S, bound-hit curves excluded as in E13 (9 curves) -> 108 curves x 5
    truncation fractions x 5 replicates = 2,700 records.  Truth k_off_true is
    a property of the curve, so the true slowest-20% set is fixed (k = 22).
  * Gate scores are out-of-fold: 5 folds grouped by curve (same split as E14),
    each fold scored by a 9-feature logistic gate trained on the other folds.
  * For each truncation fraction and replicate, rank the 108 curves by
    k_off_hat (smallest = slowest) and evaluate:
      - all labels (baseline);
      - drop censored; drop eps_hat < 1; drop gate-flagged (score > 0);
      - re-measure gate-flagged: replace the flagged curve's label with the
        full-window (frac = 1.0) label of the same curve and replicate, and
        report the cost = share of curves that must be re-measured;
      - re-measure eps_hat < 1 (training-free trigger);
      - re-measure censored (training-free trigger).
    After a drop filter keeps m curves, select the k' = min(k, m) smallest
    k_off_hat among them.  Report precision (share of selected that are truly
    top-k), recall (share of the true top-k that is selected), retention
    (m / 108) and cost (share re-measured).

Input: ../data/benchmark.csv, e13_ranking.json (bound-hit exclusion list).
Output: e31_downstream_selection.json.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
for _p in (HERE, KDD):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e14_validity_gate import TAU, auc, fit_logreg, pred_logreg, gate_features  # noqa: E402

TOP_FRAC = 0.20


def oof_gate_scores(S, seed=0, n_folds=5):
    """Out-of-fold gate logit, folds grouped by curve (same recipe as E14)."""
    y = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int).values
    F = gate_features(S)
    curves = sorted(S.curve.unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(curves)
    folds = np.array_split(curves, n_folds)
    score = np.zeros(len(S), dtype=float)
    for k in range(n_folds):
        te = S.curve.isin(folds[k]).values
        m = fit_logreg(F.loc[~te], y[~te])
        score[te] = pred_logreg(m, F.loc[te])
    return score, y


def drop_eval(g, true_top, k, mask):
    kept = g[mask]
    m = len(kept)
    kk = min(k, m)
    sel = set(kept.nsmallest(kk, "k_off_hat").index) if kk > 0 else set()
    hit = len(sel & true_top)
    return {"n_kept": int(m), "retention": float(m / len(g)),
            "k_selected": int(kk), "hits": int(hit),
            "precision": float(hit / kk) if kk else None,
            "recall": float(hit / k),
            "true_top_lost": int(k - len(set(kept.index) & true_top))}


def remeasure_eval(g, full_g, true_top, k, flag):
    """Replace flagged labels with the full-window label of the same curve."""
    g2 = g.copy()
    idx = g.index[flag.values]
    g2.loc[idx, "k_off_hat"] = full_g.loc[idx, "k_off_hat"].values
    sel = set(g2.nsmallest(k, "k_off_hat").index)
    hit = len(sel & true_top)
    return {"cost": float(flag.mean()), "n_remeasured": int(flag.sum()),
            "precision": float(hit / k), "recall": float(hit / k),
            "hits": int(hit)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(KDD, "data", "benchmark.csv"))
    ap.add_argument("--e13", default=os.path.join(HERE, "e13_ranking.json"))
    ap.add_argument("--out", default="e31_downstream_selection.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    S_all = df[df.arm == "S"].copy()
    sc_all, y_all = oof_gate_scores(S_all)
    auc_all = float(auc(y_all, sc_all))
    excl = set()
    if os.path.exists(args.e13):
        excl = set(json.load(open(args.e13, encoding="utf-8")).get(
            "bound_hit_curves_excluded", []))
    n_all = S_all.curve.nunique()
    S = S_all[~S_all.curve.isin(excl)].copy()
    S["gate_score"], y = oof_gate_scores(S)
    cv_auc = float(auc(y, S.gate_score.values))

    curves = S.groupby("curve").agg(k_off_true=("k_off_true", "first")).reset_index()
    n_curves = len(curves)
    k = int(round(TOP_FRAC * n_curves))
    order = curves.sort_values("k_off_true", kind="mergesort").reset_index(drop=True)
    true_top = set(order.head(k).curve.tolist())
    kth = order.k_off_true.iloc[k - 1]
    nxt = order.k_off_true.iloc[k] if k < len(order) else np.nan

    out = {
        "definitions": {
            "task": "rank Arm S curves by k_off_hat (smallest = slowest), select slowest 20%",
            "precision": "share of selected curves that are in the true slowest 20%",
            "recall": "share of the true slowest 20% that is selected",
            "retention": "share of labels kept by a drop filter before ranking",
            "cost": "share of curves re-measured with the full window",
            "gate": "out-of-fold 9-feature logistic gate (5 folds by curve, same split as E14)",
            "exclusion": "bound-hit curves excluded as in E13",
        },
        "inputs": {
            "n_records": int(len(S)), "n_curves": int(n_curves),
            "n_curves_before_exclusion": int(n_all),
            "n_excluded": int(len(excl)), "k": int(k),
            "top_fraction": TOP_FRAC,
            "true_k_off_max": float(kth),
            "next_k_off": None if k >= len(order) else float(nxt),
            "tie_at_boundary": bool(np.isclose(kth, nxt)) if k < len(order) else False,
            "gate_oof_auc": cv_auc,
            "gate_oof_auc_all_2925": auc_all,
            "gate_oof_invalid_rate": float(y.mean()),
        },
        "by_frac": {},
    }

    for frac in sorted(S.truncation_frac.unique()):
        rec = {"by_rep": []}
        full = S[S.truncation_frac == 1.0].set_index(["rep", "curve"])
        for rep in sorted(S.rep.unique()):
            g = S[(S.truncation_frac == frac) & (S.rep == rep)].set_index("curve")
            assert len(g) == n_curves, (frac, rep, len(g))
            full_g = full.loc[rep]
            eps = (g.k_off_hat * g.T_diss_s).values
            row = {"rep": int(rep)}
            row["all"] = drop_eval(g, true_top, k, np.ones(len(g), dtype=bool))
            row["drop_censored"] = drop_eval(g, true_top, k, ~g.censored.values.astype(bool))
            row["drop_eps_lt1"] = drop_eval(g, true_top, k, eps >= 1.0)
            row["drop_gate"] = drop_eval(g, true_top, k, g.gate_score.values < 0)
            flag_gate = pd.Series(g.gate_score.values >= 0, index=g.index)
            flag_eps = pd.Series(eps < 1.0, index=g.index)
            flag_cens = pd.Series(g.censored.values.astype(bool), index=g.index)
            row["remeasure_gate"] = remeasure_eval(g, full_g, true_top, k, flag_gate)
            row["remeasure_eps_lt1"] = remeasure_eval(g, full_g, true_top, k, flag_eps)
            row["remeasure_censored"] = remeasure_eval(g, full_g, true_top, k, flag_cens)
            row["spearman_all"] = float(spearmanr(g.k_off_hat.values, g.k_off_true.values)[0])
            rec["by_rep"].append(row)

        rec["summary"] = {}
        for tag in ("all", "drop_censored", "drop_eps_lt1", "drop_gate"):
            vals = [r[tag] for r in rec["by_rep"]]
            rec["summary"][tag] = {
                "precision": float(np.mean([v["precision"] for v in vals])),
                "precision_sd": float(np.std([v["precision"] for v in vals])),
                "recall": float(np.mean([v["recall"] for v in vals])),
                "retention": float(np.mean([v["retention"] for v in vals])),
                "true_top_lost": float(np.mean([v["true_top_lost"] for v in vals])),
            }
        for tag in ("remeasure_gate", "remeasure_eps_lt1", "remeasure_censored"):
            vals = [r[tag] for r in rec["by_rep"]]
            rec["summary"][tag] = {
                "precision": float(np.mean([v["precision"] for v in vals])),
                "precision_sd": float(np.std([v["precision"] for v in vals])),
                "recall": float(np.mean([v["recall"] for v in vals])),
                "cost": float(np.mean([v["cost"] for v in vals])),
            }
        rec["summary"]["spearman_all"] = float(
            np.mean([r["spearman_all"] for r in rec["by_rep"]]))
        out["by_frac"]["%.2f" % frac] = rec
        s = rec["summary"]
        print("[e31] frac %.2f | all P %.3f | drop_gate P %.3f ret %.3f | "
              "remeasure_gate P %.3f cost %.3f | remeasure_eps P %.3f cost %.3f"
              % (frac, s["all"]["precision"], s["drop_gate"]["precision"],
                 s["drop_gate"]["retention"], s["remeasure_gate"]["precision"],
                 s["remeasure_gate"]["cost"], s["remeasure_eps_lt1"]["precision"],
                 s["remeasure_eps_lt1"]["cost"]))

    s10 = out["by_frac"]["0.10"]["summary"]
    out["summary"] = {
        "baseline_precision_frac1.00": out["by_frac"]["1.00"]["summary"]["all"]["precision"],
        "baseline_precision_frac0.10": s10["all"]["precision"],
        "drop_gate_precision_frac0.10": s10["drop_gate"]["precision"],
        "drop_gate_retention_frac0.10": s10["drop_gate"]["retention"],
        "remeasure_gate_precision_frac0.10": s10["remeasure_gate"]["precision"],
        "remeasure_gate_cost_frac0.10": s10["remeasure_gate"]["cost"],
        "remeasure_eps_precision_frac0.10": s10["remeasure_eps_lt1"]["precision"],
        "remeasure_eps_cost_frac0.10": s10["remeasure_eps_lt1"]["cost"],
        "gate_oof_auc": cv_auc,
    }
    print("[e31] gate OOF AUC (108 curves) %.3f | boundary tie: %s"
          % (cv_auc, out["inputs"]["tie_at_boundary"]))

    with open(os.path.join(HERE, args.out) if not os.path.isabs(args.out) else args.out,
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("[e31] wrote", args.out)


if __name__ == "__main__":
    main()
