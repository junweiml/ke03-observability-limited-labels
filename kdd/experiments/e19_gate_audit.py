#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E19 - audit of the validity gate: calibration, ablations, LOSO, trace CV.

E14 reported AUROC for two gates.  A gate that would be used to discard labels
also needs to be (a) calibrated, (b) shown to need the window features, and
(c) shown to generalise across systems and across replicate folds.  This script
adds exactly those four checks and leaves e14_validity_gate.json untouched.

  1. Calibration of the summary gate: Brier score, ECE (10 bins), and
     precision / recall at threshold 0.5, on the grouped 5-fold CV scores
     (Arm S) and on the transfer scores (Arm R).
  2. Ablations: k_off only, and everything except the window / CI features.
  3. Leave-one-system-out (LOSO): train on five systems, test on the sixth.
  4. Trace gate: 5-fold cross-validation by replicate (2 seeds per fold).

Usage:
    python e19_gate_audit.py --csv ../data/benchmark.csv --npz main_curves.npz \
        --records main_records.csv --out e19_gate_audit.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from e14_validity_gate import TAU, auc, fit_logreg, pred_logreg


def feats(d):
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


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def calibration(y, s, nbins=10):
    y = np.asarray(y, float)
    p = sigmoid(np.asarray(s, float))
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, nbins + 1)
    ece = 0.0
    for i in range(nbins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < nbins - 1 else p <= edges[i + 1])
        if m.sum():
            ece += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"brier": brier, "ece_10bin": float(ece),
            "precision_at_0.5": float(tp / (tp + fp)) if tp + fp else None,
            "recall_at_0.5": float(tp / (tp + fn)) if tp + fn else None,
            "pos_rate_at_0.5": float(pred.mean()),
            "base_rate": float(y.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--records", default="main_records.csv")
    ap.add_argument("--out", default="e19_gate_audit.json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--no-trace", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    S = df[df.arm == "S"].copy()
    R = df[df.arm == "R"].copy()
    S["y"] = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int)
    R["y"] = ((R.censored) | (np.abs(np.log(R.k_off_hat / R.k_off_ref)) > TAU)).astype(int)
    FS, FR = feats(S), feats(R)
    full = list(FS.columns)
    cols = {"full": full,
            "koff_only": ["log_koff"],
            "no_window": ["log_koff", "log_kon", "at_bound"]}

    curves = sorted(S.curve.unique())
    rng = np.random.default_rng(0)
    rng.shuffle(curves)
    folds = np.array_split(curves, 5)

    out = {"target": "invalid at tau=20% (censored or |log error| > log 1.2)"}

    # ---- 1) calibration + 2) ablations ---------------------------------
    cal = {}
    for name, c in cols.items():
        sc, yy = [], []
        for k in range(5):
            te = S.curve.isin(folds[k])
            m = fit_logreg(FS.loc[~te, c], S.loc[~te, "y"])
            sc.append(pred_logreg(m, FS.loc[te, c]))
            yy.append(S.loc[te, "y"].values)
        sc = np.concatenate(sc)
        yy = np.concatenate(yy)
        m = fit_logreg(FS[c], S.y)
        sr = pred_logreg(m, FR[c])
        rec = {"cv_auc_S": auc(yy, sc), "transfer_auc_R": auc(R.y.values, sr),
               "calibration_S_cv": calibration(yy, sc),
               "calibration_R_transfer": calibration(R.y.values, sr)}
        cal[name] = rec
        print(f"[e19] {name:10s} CV AUROC S {rec['cv_auc_S']:.3f}  transfer R {rec['transfer_auc_R']:.3f}  "
              f"brier {rec['calibration_S_cv']['brier']:.3f}  ece {rec['calibration_S_cv']['ece_10bin']:.3f}  "
              f"prec/rec@0.5 {rec['calibration_S_cv']['precision_at_0.5']:.2f}/"
              f"{rec['calibration_S_cv']['recall_at_0.5']:.2f}")
    out["gates"] = cal

    # ---- 3) LOSO ---------------------------------------------------------
    loso = {}
    scores_all, y_all = [], []
    for sysname in sorted(S.system.unique()):
        te = S.system == sysname
        m = fit_logreg(FS.loc[~te, full], S.loc[~te, "y"])
        sc = pred_logreg(m, FS.loc[te, full])
        a = auc(S.loc[te, "y"].values, sc)
        loso[sysname] = {"auc": a, "n": int(te.sum()), "base_rate": float(S.loc[te, "y"].mean())}
        scores_all.append(sc)
        y_all.append(S.loc[te, "y"].values)
        print(f"[e19] LOSO held-out {sysname:20s} AUROC {a:.3f} (n={te.sum()}, base {S.loc[te,'y'].mean():.2f})")
    out["loso"] = {"per_system": loso,
                   "macro_auc": float(np.mean([v["auc"] for v in loso.values()])),
                   "min_auc": float(np.min([v["auc"] for v in loso.values()])),
                   "pooled_auc": auc(np.concatenate(y_all), np.concatenate(scores_all))}
    print(f"[e19] LOSO macro {out['loso']['macro_auc']:.3f} min {out['loso']['min_auc']:.3f}")

    # ---- 4) trace gate, 5-fold by replicate ------------------------------
    if not args.no_trace:
        import torch
        import torch.nn as nn

        z = np.load(args.npz)
        X = z["X"].astype(np.float32)
        R0 = z["R0"].astype(np.float32)
        rep = z["rep_id"].astype(int)
        d = pd.read_csv(args.records)
        y = (np.abs(d.log_err.values) > TAU).astype(np.float32)
        D = X[:, :, 100:300]
        base = np.median(D[:, :, -10:], axis=2, keepdims=True)
        D = D - base
        scale = np.maximum(R0, 1e-3)[:, :, None]
        Dn = np.clip(D / scale, -1.5, 1.5).reshape(len(D), 8, 50, 4).mean(axis=3)
        mx = R0.max(axis=1, keepdims=True) + 1e-6
        mask = (R0 > 0.05 * mx).astype(np.float32)[:, :, None] * np.ones((1, 1, 50), dtype=np.float32)
        inp = np.concatenate([Dn, mask], axis=1).astype(np.float32)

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

        reps = np.unique(rep)
        rng2 = np.random.default_rng(2)
        rng2.shuffle(reps)
        rep_folds = np.array_split(reps, args.folds)
        fold_aucs = []
        for fi, rf in enumerate(rep_folds):
            te = np.isin(rep, rf)
            tr = ~te
            aucs_seed = []
            for seed in range(args.seeds):
                torch.manual_seed(100 * fi + seed)
                np.random.seed(100 * fi + seed)
                net = Net()
                opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
                lossf = nn.BCEWithLogitsLoss()
                Xt = torch.tensor(inp[tr])
                yt = torch.tensor(y[tr])
                Xe = torch.tensor(inp[te])
                ye = y[te]
                n = len(Xt)
                for _ in range(args.epochs):
                    perm = torch.randperm(n)
                    net.train()
                    for i in range(0, n, 64):
                        idx = perm[i:i + 64]
                        opt.zero_grad()
                        loss = lossf(net(Xt[idx]), yt[idx])
                        loss.backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    s = net(Xe).numpy()
                aucs_seed.append(auc(ye, s))
            fold_aucs.append(float(np.mean(aucs_seed)))
            print(f"[e19] trace CV fold {fi+1}: AUROC {fold_aucs[-1]:.3f}")
        out["trace_cv"] = {"folds": args.folds, "seeds": args.seeds, "epochs": args.epochs,
                           "split": "by replicate, 5-fold",
                           "fold_aucs": fold_aucs,
                           "mean_auc": float(np.mean(fold_aucs)),
                           "sd_auc": float(np.std(fold_aucs, ddof=1))}
        print(f"[e19] trace CV mean {np.mean(fold_aucs):.3f} sd {np.std(fold_aucs, ddof=1):.3f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[e19] wrote {args.out}")


if __name__ == "__main__":
    main()
