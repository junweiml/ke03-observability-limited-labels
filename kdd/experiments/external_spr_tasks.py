#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Common-feature validity transfer to the external SPR arm (E23).

The external SPR arm (1,356 usable curves, 6,780 records) has no generating
truth; its reference is the full-window 1:1 fit.  It also lacks the profile
CI width and point count used by the 9-feature in-domain gate.  We therefore
train a minimal 4-feature gate on Arm S and transfer it unchanged to the
external arm.  This is a transfer check, not the headline 9-feature gate.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
TAU = np.log(1.2)


def feat(d, kcol, tcol, fcol):
    return pd.DataFrame(
        {
            "log_koff": np.log10(d[kcol].clip(lower=1e-9)),
            "log_T": np.log10(d[tcol]),
            "log_eps_hat": np.log10((d[kcol] * d[tcol]).clip(lower=1e-12)),
            "trunc": d[fcol],
        }
    )


def model(name):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return HistGradientBoostingClassifier(max_iter=200, random_state=0)


def main():
    s = pd.read_csv(os.path.join(KDD, "data", "benchmark.csv"))
    s = s[s.arm == "S"].copy()
    s["invalid"] = s.censored.astype(bool) | (
        np.abs(np.log(s.k_off_hat / s.k_off_true)) > TAU
    )
    x = pd.read_csv(os.path.join(KDD, "data", "external", "external_spr.csv"))
    Xs = feat(s, "k_off_hat", "T_diss_s", "truncation_frac")
    Xx = feat(x, "k_off_hat", "T_diss_s", "truncation_frac")
    out = {
        "definition": {
            "in_domain": "Arm S, 2,925 records; 5-fold grouped by curve",
            "external": "1,356 SPR curves, 6,780 records; full-window 1:1 reference",
            "features": ["log k_off_hat", "log T_diss", "log eps_hat", "truncation_frac"],
            "target": "censored or |log(k_hat/k_ref)| > log 1.2",
        },
        "in_domain": {},
        "external": {},
    }
    for name in ["logistic", "hgb"]:
        pred = np.zeros(len(s))
        for tr, te in GroupKFold(n_splits=5).split(s, groups=s.curve):
            m = model(name)
            m.fit(Xs.iloc[tr], s.invalid.iloc[tr].astype(int))
            pred[te] = m.predict_proba(Xs.iloc[te])[:, 1]
        m = model(name)
        m.fit(Xs, s.invalid.astype(int))
        p = m.predict_proba(Xx)[:, 1]
        out["in_domain"][name] = {
            "auroc": float(roc_auc_score(s.invalid.astype(int), pred)),
            "ap": float(average_precision_score(s.invalid.astype(int), pred)),
        }
        out["external"][name] = {
            "auroc": float(roc_auc_score(x.invalid.astype(int), p)),
            "ap": float(average_precision_score(x.invalid.astype(int), p)),
            "n": int(len(x)),
            "n_curves": int(x.curve.nunique()),
            "invalid_rate": float(x.invalid.mean()),
        }
    with open(os.path.join(HERE, "external_spr_tasks.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
