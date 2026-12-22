#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E26 - how good is the full-window reference fit as a stand-in for truth?

Arm R (real curves) has no ground truth; the paper uses the full-window reference
fit as a proxy, exactly as E20/E22 do.  This script emulates that proxy on Arm S,
where the truth IS known: for every Arm S record the proxy reference is the
full-window (frac=1.0) fit of the SAME curve and replicate -- the same definition
used on real curves.  It then reports

  1. the quality of the reference itself (median / tail error of the full-window
     fit against the generating value, share of full-window fits that are invalid),
  2. agreement between the proxy label and the truth label (accuracy, kappa,
     sensitivity / specificity, rank correlation of the two errors),
  3. the blind/visible error ratio computed with truth vs with the proxy
     (including and excluding the frac=1.0 records, where the proxy error is 0
     by construction),
  4. a validity gate trained on truth labels vs on proxy labels, both scored
     against truth and against proxy.

Input: ../data/benchmark.csv.  Output: e26_proxy_validation.json.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from e14_validity_gate import TAU, auc, fit_logreg, pred_logreg, gate_features


def kappa(y1, y2):
    y1 = np.asarray(y1, int)
    y2 = np.asarray(y2, int)
    po = float((y1 == y2).mean())
    p1 = y1.mean()
    p2 = y2.mean()
    pe = float(p1 * p2 + (1 - p1) * (1 - p2))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def conf(y, yp):
    y = np.asarray(y, int)
    yp = np.asarray(yp, int)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "ppv": tp / (tp + fp) if tp + fp else None,
            "npv": tn / (tn + fn) if tn + fn else None}


def ratio_from(err, eps, cens, mask=None):
    m = ~cens if mask is None else (~cens & mask)
    e = np.asarray(err, float)[m]
    x = np.asarray(eps, float)[m]
    a = np.median(e[x < 1]) if (x < 1).any() else np.nan
    b = np.median(e[x >= 1]) if (x >= 1).any() else np.nan
    return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan"), \
        float(a), float(b), int((x < 1).sum()), int((x >= 1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e26_proxy_validation.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    S = df[df.arm == "S"].copy()
    S["err_true"] = np.abs(np.log(S.k_off_hat / S.k_off_true))
    S["y_true"] = ((S.censored) | (S.err_true > TAU)).astype(int)

    # proxy reference: the frac=1.0 fit of the same (system, curve, rep)
    full = S[S.truncation_frac == 1.0][["system", "curve", "rep", "k_off_hat", "censored"]]
    full = full.rename(columns={"k_off_hat": "k_off_refhat", "censored": "censored_full"})
    M = S.merge(full, on=["system", "curve", "rep"], how="left")
    assert M.k_off_refhat.notna().all(), "every S curve/rep must have a frac=1.0 record"
    M["err_proxy"] = np.abs(np.log(M.k_off_hat / M.k_off_refhat))
    M["y_proxy"] = ((M.censored) | (M.err_proxy > TAU)).astype(int)
    M["rel_true"] = np.abs(M.k_off_hat - M.k_off_true) / M.k_off_true
    M["rel_proxy"] = np.abs(M.k_off_hat - M.k_off_refhat) / M.k_off_refhat

    out = {"target": "invalid at tau=20% (censored or |log error| > log 1.2)",
           "definition": {
               "truth": "y_true = censored or |log(k_off_hat / k_off_true)| > log 1.2",
               "proxy": "y_proxy = censored or |log(k_off_hat / k_off_refhat)| > log 1.2, "
                        "where k_off_refhat is the frac=1.0 fit of the same curve and replicate "
                        "(same definition used on Arm R and on the external SPR curves)"},
           "n_records": int(len(M)),
           "n_curves": int(M.groupby(["system", "curve"]).ngroups)}

    # 1) reference quality (full-window fits)
    F = M[M.truncation_frac == 1.0]
    e_ref = np.abs(np.log(F.k_off_refhat / F.k_off_true))
    out["reference"] = {
        "n": int(len(F)),
        "median_err": float(np.median(e_ref)),
        "p90_err": float(np.percentile(e_ref, 90)),
        "share_err_gt_20pct": float((e_ref > TAU).mean()),
        "share_censored": float(F.censored.mean()),
        "share_invalid_truth_label": float(F.y_true.mean())}

    # 2) proxy vs truth label agreement
    acc = float((M.y_proxy == M.y_true).mean())
    out["agreement"] = {
        "accuracy": acc, "kappa": kappa(M.y_true, M.y_proxy),
        "confusion": conf(M.y_true, M.y_proxy),
        "base_rate_true": float(M.y_true.mean()),
        "base_rate_proxy": float(M.y_proxy.mean()),
        "spearman_err": float(spearmanr(M.err_proxy, M.err_true).correlation),
        "median_err_proxy": float(np.median(M.err_proxy)),
        "median_err_true": float(np.median(M.err_true)),
        "share_proxy_invalid_but_truth_valid": float(((M.y_proxy == 1) & (M.y_true == 0)).mean()),
        "share_truth_invalid_but_proxy_valid": float(((M.y_true == 1) & (M.y_proxy == 0)).mean())}

    # 3) blind/visible ratio with truth vs proxy
    r_true, a_t, b_t, n1_t, n0_t = ratio_from(M.err_true, M.eps_diss, M.censored)
    r_proxy, a_p, b_p, n1_p, n0_p = ratio_from(M.err_proxy, M.eps_diss, M.censored)
    r_proxy_lt1, a_p2, b_p2, n1_p2, n0_p2 = ratio_from(M.err_proxy, M.eps_diss, M.censored,
                                                       mask=(M.truncation_frac < 1.0))
    r_true_lt1, a_t2, b_t2, n1_t2, n0_t2 = ratio_from(M.err_true, M.eps_diss, M.censored,
                                                      mask=(M.truncation_frac < 1.0))
    out["ratio"] = {
        "truth": {"ratio": r_true, "median_blind": a_t, "median_visible": b_t,
                  "n_blind": n1_t, "n_visible": n0_t},
        "proxy": {"ratio": r_proxy, "median_blind": a_p, "median_visible": b_p,
                  "n_blind": n1_p, "n_visible": n0_p},
        "truth_excl_full_frac": {"ratio": r_true_lt1, "median_blind": a_t2, "median_visible": b_t2,
                                 "n_blind": n1_t2, "n_visible": n0_t2},
        "proxy_excl_full_frac": {"ratio": r_proxy_lt1, "median_blind": a_p2, "median_visible": b_p2,
                                 "n_blind": n1_p2, "n_visible": n0_p2}}

    def rel_ratio(rel, mask=None):
        m = np.ones(len(M), bool) if mask is None else np.asarray(mask, bool)
        e = np.asarray(rel, float)[m]
        x = M.eps_diss.values[m]
        a = np.median(e[x < 1]) if (x < 1).any() else np.nan
        b = np.median(e[x >= 1]) if (x >= 1).any() else np.nan
        return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan")

    out["ratio"]["rel_all"] = {
        "truth": rel_ratio(M.rel_true.values),
        "proxy": rel_ratio(M.rel_proxy.values),
        "truth_uncensored": rel_ratio(M.rel_true.values, ~M.censored.values),
        "proxy_uncensored": rel_ratio(M.rel_proxy.values, ~M.censored.values)}

    # 4) gate trained on truth vs proxy labels, 5-fold grouped CV by curve
    FS = gate_features(M)
    cols = list(FS.columns)
    curves = sorted(M.curve.unique())
    rng = np.random.default_rng(0)
    rng.shuffle(curves)
    folds = np.array_split(curves, 5)

    def cv_scores(y):
        sc = np.zeros(len(M))
        for k in range(5):
            te = M.curve.isin(folds[k]).values
            mod = fit_logreg(FS.loc[~te, cols], y[~te])
            sc[te] = pred_logreg(mod, FS.loc[te, cols])
        return sc

    s_true = cv_scores(M.y_true.values)
    s_proxy = cv_scores(M.y_proxy.values)
    out["gate"] = {
        "train_truth": {"auc_vs_truth": auc(M.y_true.values, s_true),
                        "auc_vs_proxy": auc(M.y_proxy.values, s_true)},
        "train_proxy": {"auc_vs_truth": auc(M.y_true.values, s_proxy),
                        "auc_vs_proxy": auc(M.y_proxy.values, s_proxy)}}
    # reference 0.958 is the truth-trained CV AUROC of E19; check it reproduces
    out["gate"]["reproduces_e19_truth_auc"] = bool(abs(out["gate"]["train_truth"]["auc_vs_truth"] - 0.958) < 5e-3)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print("[e26] reference: median err %.4f  p90 %.4f  invalid %.3f  censored %.3f"
          % (out["reference"]["median_err"], out["reference"]["p90_err"],
             out["reference"]["share_err_gt_20pct"], out["reference"]["share_censored"]))
    print("[e26] agreement: acc %.3f kappa %.3f  spearman %.3f  base true %.3f proxy %.3f"
          % (acc, out["agreement"]["kappa"], out["agreement"]["spearman_err"],
             out["agreement"]["base_rate_true"], out["agreement"]["base_rate_proxy"]))
    print("[e26] ratio: truth %.2f  proxy %.2f  truth(excl f=1) %.2f  proxy(excl f=1) %.2f"
          % (r_true, r_proxy, r_true_lt1, r_proxy_lt1))
    print("[e26] relative-error ratio (all): truth %.2f  proxy %.2f  (uncensored: %.2f / %.2f)"
          % (out["ratio"]["rel_all"]["truth"], out["ratio"]["rel_all"]["proxy"],
             out["ratio"]["rel_all"]["truth_uncensored"], out["ratio"]["rel_all"]["proxy_uncensored"]))
    print("[e26] gate: train-truth AUC %.3f (vs truth) | train-proxy AUC %.3f (vs truth), %.3f (vs proxy)"
          % (out["gate"]["train_truth"]["auc_vs_truth"], out["gate"]["train_proxy"]["auc_vs_truth"],
             out["gate"]["train_proxy"]["auc_vs_proxy"]))
    print("[e26] wrote %s" % args.out)


if __name__ == "__main__":
    main()
