#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E27 - censoring sensitivity: does the headline depend on how censored labels are treated?

The simulator does not reproduce the real arm's censoring profile: 11.9% of Arm S
records have a profile interval that never closes, against 27.8% of Arm R, and on
real curves censoring is common at moderate windows (eps 0.03-1) where the
simulated curves are almost never censored.  This script asks how much the
headline numbers depend on that difference:

  1. censoring profile by eps bin, Arm S vs Arm R;
  2. the blind/visible error ratio under four treatments of censored records:
     all records, censored excluded, censored imputed at the k_off lower bound,
     censored imputed at the profile-CI cap (relative error e^6 - 1);
  3. the validity gate with the standard target (censored or >20% error) vs a
     target that ignores censoring (error > 20% among uncensored records only),
     to show the gate is not merely a censoring detector.

Input: ../data/benchmark.csv.  Output: e27_censoring_sensitivity.json.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from e14_validity_gate import TAU, auc, fit_logreg, pred_logreg, gate_features

BINS = [0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]
BIN_LABELS = ["(0,0.01]", "(0.01,0.03]", "(0.03,0.1]", "(0.1,0.3]",
              "(0.3,1]", "(1,3]", "(3,10]", "(10,inf]"]


def ratio_rel(df, rel_col, eps_col, mask=None):
    m = np.ones(len(df), bool) if mask is None else np.asarray(mask, bool)
    d = df[m]
    a = d.loc[d[eps_col] < 1, rel_col].median()
    b = d.loc[d[eps_col] >= 1, rel_col].median()
    return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e27_censoring_sensitivity.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    S = df[df.arm == "S"].copy()
    R = df[df.arm == "R"].copy()
    S["rel_true"] = (S.k_off_hat - S.k_off_true).abs() / S.k_off_true
    R["rel_ref"] = (R.k_off_hat - R.k_off_ref).abs() / R.k_off_ref

    out = {"definitions": {
        "rel": "|k_hat - k| / k (Arm S: k = generating value; Arm R: k = full-window reference fit)",
        "censored": "profile interval did not close (ke03_lib.profile_ci_koff convention)",
        "ratio": "median rel where eps<1 divided by median rel where eps>=1",
        "impute_bound": "censored records get k_hat = 1e-9 s^-1 (the fit lower bound)",
        "impute_cap": "censored records get rel = exp(6) - 1 (profile-CI cap, width_nat = 12)"}}

    prof = {}
    for name, d in (("S", S), ("R", R)):
        b = pd.cut(d.eps_diss, BINS, labels=BIN_LABELS)
        g = d.groupby(b, observed=False).agg(n=("censored", "size"), censored=("censored", "mean"))
        prof[name] = {str(i): {"n": int(r.n), "censored_share": float(r.censored)}
                      for i, r in g.iterrows() if r.n > 0}
        prof[name]["overall"] = {"n": int(len(d)), "censored_share": float(d.censored.mean())}
    out["censoring_by_eps_bin"] = prof

    # ---- ratio sensitivity --------------------------------------------------
    ratio = {}
    for name, d, rel in (("S", S, "rel_true"), ("R", R, "rel_ref")):
        rec = {"all": ratio_rel(d, rel, "eps_diss"),
               "exclude_censored": ratio_rel(d, rel, "eps_diss", ~d.censored.values)}
        dd = d.copy()
        dd.loc[dd.censored, rel] = np.abs(1e-9 - dd.loc[dd.censored, "k_off_true" if name == "S" else "k_off_ref"]) / \
            dd.loc[dd.censored, "k_off_true" if name == "S" else "k_off_ref"]
        rec["impute_bound"] = ratio_rel(dd, rel, "eps_diss")
        dd2 = d.copy()
        dd2.loc[dd2.censored, rel] = np.exp(6.0) - 1.0
        rec["impute_cap"] = ratio_rel(dd2, rel, "eps_diss")
        rec["share_censored"] = float(d.censored.mean())
        rec["median_rel_censored"] = float(d.loc[d.censored, rel].median()) if d.censored.any() else None
        ratio[name] = rec
    out["ratio_sensitivity"] = ratio

    # ---- gate target sensitivity --------------------------------------------
    y_std = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int)
    S["y_std"] = y_std
    S["y_err_only"] = (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU).astype(int)
    FS = gate_features(S)
    cols = list(FS.columns)
    curves = sorted(S.curve.unique())
    rng = np.random.default_rng(0)
    rng.shuffle(curves)
    folds = np.array_split(curves, 5)

    def cv(y, mask=None):
        y = y.values if hasattr(y, "values") else np.asarray(y)
        idx = np.ones(len(S), bool) if mask is None else mask
        sc = np.full(len(S), np.nan)
        for k in range(5):
            te = S.curve.isin(folds[k]).values & idx
            tr = (~S.curve.isin(folds[k]).values) & idx
            if te.sum() == 0 or tr.sum() == 0:
                continue
            mod = fit_logreg(FS.loc[tr, cols], y[tr])
            sc[te] = pred_logreg(mod, FS.loc[te, cols])
        m = idx & np.isfinite(sc)
        return {"auc": auc(y[m], sc[m]), "n": int(m.sum()), "base_rate": float(y[m].mean())}

    out["gate_target_sensitivity"] = {
        "standard_target_includes_censored": cv(S.y_std),
        "error_only_uncensored": cv(S.y_err_only, (~S.censored).values)}
    # AUC of the standard-trained scores against the error-only label on uncensored records
    sc_std = np.full(len(S), np.nan)
    for k in range(5):
        te = S.curve.isin(folds[k]).values
        mod = fit_logreg(FS.loc[~te, cols], S.y_std.values[~te])
        sc_std[te] = pred_logreg(mod, FS.loc[te, cols])
    m = (~S.censored).values
    out["gate_target_sensitivity"]["standard_scores_vs_error_only_on_uncensored"] = {
        "auc": auc(S.y_err_only.values[m], sc_std[m]), "n": int(m.sum()),
        "base_rate": float(S.y_err_only.values[m].mean())}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print("[e27] censored share: S %.3f  R %.3f" % (prof["S"]["overall"]["censored_share"],
                                                   prof["R"]["overall"]["censored_share"]))
    for name in ("S", "R"):
        r = ratio[name]
        print("[e27] %s ratio: all %.2f  excl-cens %.2f  impute-bound %.2f  impute-cap %.2f"
              % (name, r["all"], r["exclude_censored"], r["impute_bound"], r["impute_cap"]))
    g = out["gate_target_sensitivity"]
    print("[e27] gate CV AUC: standard %.3f (n=%d) | error-only uncensored %.3f (n=%d) | "
          "standard scores vs error-only %.3f"
          % (g["standard_target_includes_censored"]["auc"],
             g["standard_target_includes_censored"]["n"],
             g["error_only_uncensored"]["auc"], g["error_only_uncensored"]["n"],
             g["standard_scores_vs_error_only_on_uncensored"]["auc"]))
    print("[e27] wrote %s" % args.out)


if __name__ == "__main__":
    main()
