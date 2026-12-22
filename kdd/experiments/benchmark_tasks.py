#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Starter baselines for the D&B benchmark tasks.

Tasks
-----
1. validity classification: from nine fit summaries, predict whether a label
   is invalid at 20% (censored or |log(k_hat/k_true)| > log 1.2).
2. error regression: predict |log(k_hat/k_true)| from the same summaries.

Protocol
--------
* Arm S is the supervised development arm.  Folds are assigned by **curve**
  (all five truncation levels and all five noise replicates of a curve stay in
  one fold), so no window/replicate of a curve leaks into a training fold.
* Arm R is a held-out transfer arm; its target is the full-window reference
  proxy, not a generating truth.
* The nine inputs are the same fit summaries used in E14: log k_off, log k_on,
  log T_diss, log n_points, truncation fraction, log eps_hat,
  log(k_on*T_diss), a bound-hit flag and log CI width.

Outputs
-------
e30-style JSON (benchmark_tasks.json) and two split files under ../data/splits.

Usage:
    python benchmark_tasks.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TAU = np.log(1.2)


def features(d):
    return pd.DataFrame(
        {
            "log_koff": np.log10(d.k_off_hat.clip(lower=1e-9)),
            "log_kon": np.log10(d.k_on_hat.clip(lower=1e-12)),
            "log_T": np.log10(d.T_diss_s),
            "log_n": np.log10(d.n_points),
            "trunc": d.truncation_frac,
            "log_eps_hat": np.log10((d.k_off_hat * d.T_diss_s).clip(lower=1e-12)),
            "log_konT": np.log10((d.k_on_hat * d.T_diss_s).clip(lower=1e-12)),
            "at_bound": (d.k_off_hat <= 1.01e-9).astype(float),
            "log_ci": np.log10(d.ci95_width_nat.clip(lower=1e-6)),
        },
        index=d.index,
    )


def ece_binary(y, p, nbins=10):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    edges = np.linspace(0, 1, nbins + 1)
    ece = 0.0
    for i in range(nbins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < nbins - 1 else p <= hi)
        if m.sum():
            ece += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def curve_folds(s, seed=20261222, n_splits=5):
    curves = np.array(sorted(s.curve.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(curves)
    folds = np.array_split(curves, n_splits)
    fold_of = {}
    for i, part in enumerate(folds):
        for c in part:
            fold_of[c] = i
    return s.curve.map(fold_of).astype(int).values, fold_of


def make_clf(name):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, random_state=0)
    raise ValueError(name)


def make_reg(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=200, random_state=0)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="benchmark_tasks.json")
    ap.add_argument("--splits", default=os.path.join("..", "data", "splits"))
    args = ap.parse_args()

    d = pd.read_csv(args.csv)
    d["invalid"] = np.nan
    s = d[d.arm == "S"].copy()
    r = d[d.arm == "R"].copy()
    s["invalid"] = (
        s.censored | (np.abs(np.log(s.k_off_hat / s.k_off_true)) > TAU)
    ).astype(int)
    r["invalid"] = (
        r.censored | (np.abs(np.log(r.k_off_hat / r.k_off_ref)) > TAU)
    ).astype(int)
    s["log_err_abs"] = np.abs(np.log(s.k_off_hat / s.k_off_true))
    r["log_err_abs"] = np.abs(np.log(r.k_off_hat / r.k_off_ref))
    Xs, Xr = features(s), features(r)

    folds, fold_of = curve_folds(s)
    os.makedirs(args.splits, exist_ok=True)
    pd.DataFrame(
        {"curve": sorted(fold_of), "fold": [fold_of[c] for c in sorted(fold_of)]}
    ).to_csv(os.path.join(args.splits, "armS_curve_5fold.csv"), index=False)
    pd.DataFrame(
        {"system": sorted(s.system.unique()), "fold": range(len(s.system.unique()))}
    ).to_csv(os.path.join(args.splits, "armS_system_loso.csv"), index=False)

    out = {
        "definition": {
            "feature_set": list(Xs.columns),
            "target_validity": "censored or |log(k_hat/k_true)| > log 1.2",
            "target_error": "|log(k_hat/k_true)|",
            "arm_R_target": "full-window reference proxy",
            "splits": "five folds grouped by curve (Arm S); Arm R transfer held out",
        },
        "n": {"arm_S": int(len(s)), "arm_R": int(len(r)), "curves_S": int(s.curve.nunique())},
        "validity": {},
        "error": {},
    }

    for name in ("logistic", "hgb"):
        oof = np.zeros(len(s))
        for f in range(5):
            tr, te = folds != f, folds == f
            m = make_clf(name).fit(Xs.loc[s.index[tr]], s.invalid.values[tr])
            oof[te] = m.predict_proba(Xs.loc[s.index[te]])[:, 1]
        m = make_clf(name).fit(Xs, s.invalid.values)
        p_r = m.predict_proba(Xr)[:, 1]
        out["validity"][name] = {
            "arm_S_cv": {
                "auroc": float(roc_auc_score(s.invalid, oof)),
                "ap": float(average_precision_score(s.invalid, oof)),
                "brier": float(brier_score_loss(s.invalid, oof)),
                "ece10": float(ece_binary(s.invalid, oof)),
            },
            "arm_R_transfer": {
                "auroc": float(roc_auc_score(r.invalid, p_r)),
                "ap": float(average_precision_score(r.invalid, p_r)),
                "brier": float(brier_score_loss(r.invalid, p_r)),
                "ece10": float(ece_binary(r.invalid, p_r)),
            },
        }
        print("[tasks] validity %-8s S AUROC %.3f  R AUROC %.3f"
              % (name, out["validity"][name]["arm_S_cv"]["auroc"],
                 out["validity"][name]["arm_R_transfer"]["auroc"]))

    for name in ("ridge", "hgb"):
        oof = np.zeros(len(s))
        for f in range(5):
            tr, te = folds != f, folds == f
            m = make_reg(name).fit(Xs.loc[s.index[tr]], s.log_err_abs.values[tr])
            oof[te] = m.predict(Xs.loc[s.index[te]])
        m = make_reg(name).fit(Xs, s.log_err_abs.values)
        p_r = m.predict(Xr)
        out["error"][name] = {
            "arm_S_cv": {
                "mae": float(mean_absolute_error(s.log_err_abs, oof)),
                "spearman": float(spearmanr(s.log_err_abs, oof).statistic),
                "r2": float(r2_score(s.log_err_abs, oof)),
            },
            "arm_R_transfer": {
                "mae": float(mean_absolute_error(r.log_err_abs, p_r)),
                "spearman": float(spearmanr(r.log_err_abs, p_r).statistic),
                "r2": float(r2_score(r.log_err_abs, p_r)),
            },
        }
        print("[tasks] error    %-8s S MAE %.3f  R Spearman %.3f"
              % (name, out["error"][name]["arm_S_cv"]["mae"],
                 out["error"][name]["arm_R_transfer"]["spearman"]))

    path = args.out if os.path.isabs(args.out) else os.path.join(os.path.dirname(__file__), args.out)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("[tasks] wrote", args.out)


if __name__ == "__main__":
    main()
