#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E14 - a learned validity gate: can a model tell, before trusting a label,
whether the label meets a target precision?

Two gates are trained and evaluated on different inputs.

1. Summary gate (logistic regression, numpy only)
   Inputs are quantities a routine fit already returns (k_off_hat, k_on_hat,
   T_diss, n_points, truncation fraction, eps_hat, k_on_hat*T_diss, a
   bound-hit flag, and optionally the profile CI width).  Target: the label is
   invalid at tau = 20% (censored, or |log error| > log 1.2).
     * Arm S: 5-fold grouped cross-validation by curve (no curve in two folds).
     * Transfer: train on all of Arm S, test on Arm R, where the only available
       proxy for "error" is the change relative to the full-window reference
       fit (censored, or |log(k_off_hat/k_off_ref)| > log 1.2).
   The analytic rule "censored, or CI half-width > log 1.2" is reported as the
   baseline the gate has to match.

2. Trace gate (1D CNN, PyTorch)
   Input is the truncated sensorgram itself (the 8 dissociation traces,
   baseline-subtracted and normalised by the fitted dissociation-start
   amplitude), so the gate needs no fit at all.  Trained and tested on the
   controlled grid with a split by replicate (one physical system never appears
   in both train and test).  Target: |log error| > log 1.2.

Usage:
    python e14_validity_gate.py --csv ../data/benchmark.csv \
        --npz main_curves.npz --records main_records.csv --out e14_validity_gate.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

TAU = np.log(1.2)


def auc(y, s):
    y = np.asarray(y, int)
    r = rankdata(np.asarray(s, float))
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_logreg(X, y, l2=1e-2):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    Xs = np.c_[np.ones(len(X)), (X - mu) / sd]

    def nll(w):
        z = Xs @ w
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + l2 * np.sum(w[1:] ** 2))

    def grad(w):
        z = Xs @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xs.T @ (p - y)
        g[1:] += 2.0 * l2 * w[1:]
        return g

    res = minimize(nll, np.zeros(Xs.shape[1]), jac=grad, method="L-BFGS-B")
    return res.x, mu, sd


def pred_logreg(model, X):
    w, mu, sd = model
    Xs = np.c_[np.ones(len(X)), (np.asarray(X, float) - mu) / sd]
    return Xs @ w


def gate_features(d):
    """Nine summary features a routine fit already returns (also used by e20)."""
    f = pd.DataFrame(index=d.index)
    f["log_koff"] = np.log10(d.k_off_hat.clip(lower=1e-9))
    f["log_kon"] = np.log10(d.k_on_hat.clip(lower=1e-12))
    f["log_T"] = np.log10(d.T_diss_s)
    f["log_n"] = np.log10(d.n_points)
    f["trunc"] = d.truncation_frac
    f["log_eps_hat"] = np.log10((d.k_off_hat * d.T_diss_s).clip(lower=1e-12))
    f["log_konT"] = np.log10((d.k_on_hat * d.T_diss_s).clip(lower=1e-12))
    f["at_bound"] = (d.k_off_hat <= 1.01e-9).astype(float)
    f["log_ci"] = np.log10(d.ci95_width_nat.clip(lower=1e-6))
    return f


def summary_gate(df):
    tau = TAU

    S = df[df.arm == "S"].copy()
    R = df[df.arm == "R"].copy()
    S["y"] = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > tau)).astype(int)
    R["y"] = ((R.censored) | (np.abs(np.log(R.k_off_hat / R.k_off_ref)) > tau)).astype(int)
    FS = gate_features(S)
    FR = gate_features(R)

    full = list(FS.columns)
    cheap = [c for c in full if c != "log_ci"]

    out = {"target": "invalid at tau=20% (censored or |log error| > log 1.2)",
           "base_rate_S": float(S.y.mean()), "base_rate_R": float(R.y.mean()),
           "n_S": int(len(S)), "n_R": int(len(R))}

    curves = sorted(S.curve.unique())
    rng = np.random.default_rng(0)
    rng.shuffle(curves)
    folds = np.array_split(curves, 5)

    for name, cols in (("full", full), ("cheap_no_ci", cheap)):
        sc, yy = [], []
        for k in range(5):
            te = S.curve.isin(folds[k])
            m = fit_logreg(FS.loc[~te, cols], S.loc[~te, "y"])
            sc.append(pred_logreg(m, FS.loc[te, cols]))
            yy.append(S.loc[te, "y"].values)
        cv = auc(np.concatenate(yy), np.concatenate(sc))
        m = fit_logreg(FS[cols], S.y)
        tr = auc(R.y, pred_logreg(m, FR[cols]))
        out[f"gate_{name}"] = {"cv_auc_S": float(cv), "transfer_auc_R": float(tr),
                               "features": cols}
        print(f"[e14] summary gate ({name}): CV AUROC S {cv:.3f} | transfer AUROC R {tr:.3f}")

    # analytic baseline: censored, or CI half-width above the target
    s_ci = np.where(S.censored, 1e6, S.ci95_width_nat / 2.0)
    r_ci = np.where(R.censored, 1e6, R.ci95_width_nat / 2.0)
    out["analytic_ci_rule"] = {"auc_S": auc(S.y, s_ci), "auc_R": auc(R.y, r_ci)}
    print(f"[e14] analytic CI rule: AUROC S {out['analytic_ci_rule']['auc_S']:.3f} | "
          f"R {out['analytic_ci_rule']['auc_R']:.3f}")
    return out


def trace_gate(npz_path, records_path, epochs=20, seeds=(0, 1)):
    import torch
    import torch.nn as nn

    z = np.load(npz_path)
    X = z["X"].astype(np.float32)
    R0 = z["R0"].astype(np.float32)
    rep = z["rep_id"].astype(int)
    d = pd.read_csv(records_path)
    y = (np.abs(d.log_err.values) > TAU).astype(np.float32)

    D = X[:, :, 100:300]
    base = np.median(D[:, :, -10:], axis=2, keepdims=True)
    D = D - base
    scale = np.maximum(R0, 1e-3)[:, :, None]
    Dn = np.clip(D / scale, -1.5, 1.5).reshape(len(D), 8, 50, 4).mean(axis=3)
    mx = R0.max(axis=1, keepdims=True) + 1e-6
    mask = (R0 > 0.05 * mx).astype(np.float32)[:, :, None] * np.ones((1, 1, 50), dtype=np.float32)
    inp = np.concatenate([Dn, mask], axis=1).astype(np.float32)

    reps = np.unique(rep)
    rng = np.random.default_rng(1)
    rng.shuffle(reps)
    te = np.isin(rep, reps[:40])
    tr = ~te

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(
                nn.Conv1d(16, 24, 5, padding=2), nn.ReLU(),
                nn.Conv1d(24, 32, 5, padding=2), nn.ReLU(),
                nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                nn.Linear(32 * 8, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            return self.c(x).squeeze(-1)

    aucs = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        Xt = torch.tensor(inp[tr])
        yt = torch.tensor(y[tr])
        Xe = torch.tensor(inp[te])
        ye = y[te]
        n = len(Xt)
        bs = 64
        for _ in range(epochs):
            perm = torch.randperm(n)
            net.train()
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = lossf(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            s = net(Xe).numpy()
        aucs.append(auc(ye, s))
        print(f"[e14] trace gate seed {seed}: test AUROC {aucs[-1]:.3f}")

    return {"epochs": epochs, "seeds": list(seeds),
            "split": "by replicate (160 train / 40 test)",
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "auc_test": float(np.mean(aucs)), "auc_test_per_seed": [float(a) for a in aucs]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--records", default="main_records.csv")
    ap.add_argument("--out", default="e14_validity_gate.json")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    res = {"summary_gate": summary_gate(df)}
    if not args.no_trace:
        res["trace_gate"] = trace_gate(args.npz, args.records, epochs=args.epochs)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"[e14] wrote {args.out}")


if __name__ == "__main__":
    main()
