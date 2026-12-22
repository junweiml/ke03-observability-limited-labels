#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E20 - the trace gate on *real* truncated sensorgrams (K).

E14 trained a 1D CNN on simulated dissociation traces (no fit needed) and got a
test AUROC of 0.909 on the 8-cycle grid.  This script asks whether the same idea
works on real, truncated BLI curves: given only the truncated trace, can a model
tell whether the label fitted from it would be invalid (censored, or more than
20% away from the full-window reference)?

Inputs
  * rawdata/germinal_bli.zip   (Zenodo 20221722, CC-BY-4.0) -- the raw sensorgrams
  * data/benchmark.csv         -- Arm R labels (no refitting needed)
  * main_curves.npz / main_records.csv -- the simulated grid (training set)

Design (fixed before seeing the real result):
  * Model: same 1D CNN as E14, but on single-cycle input (2 channels: the
    baseline-subtracted, peak-normalised 50-bin trace, and a cycle mask).
    A real curve is one cycle, not the 8-cycle panel of the grid.
  * Normalisation: by the trace's own peak after baseline subtraction, so no
    fitted amplitude is used on either arm ("no fit needed" stays true).
  * Labels: the E14 Arm R definition -- invalid if censored, or
    |log(k_off_hat / k_off_ref)| > log 1.2, read from benchmark.csv.
  * Train on 160 simulated replicates, test on the held-out 40 (same split as
    E14), then apply the trained model to the real records without retraining.
  * Uncertainty: 2000-draw cluster bootstrap by curve (records from one curve
    are not independent), plus per-fraction and per-system AUROC.
  * Baselines on the same records: the analytic CI rule and the summary gate
    trained on Arm S (both from e14_validity_gate.py), so the trace gate is
    compared like for like.

Output: e20_trace_real.json.  Without the zip the script still trains and
evaluates on the grid and writes {"real": {"status": "blocked", ...}}.

Runtime: ~1 min on CPU (12 epochs x 2 seeds).
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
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


def _prep_segment(d, n_bins=50):
    """d: (..., L) dissociation segment -> (..., n_bins), peak-normalised."""
    d = np.asarray(d, float)
    base = np.median(d[..., -10:], axis=-1, keepdims=True)
    x = d - base
    scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-6)
    x = np.clip(x / scale, -1.5, 1.5)
    L = x.shape[-1]
    k = L // n_bins
    return x[..., : k * n_bins].reshape(x.shape[:-1] + (n_bins, k)).mean(axis=-1)


def _resample(y, n=200):
    y = np.asarray(y, float)
    if len(y) == n:
        return y
    xi = np.linspace(0, len(y) - 1, n)
    return np.interp(xi, np.arange(len(y)), y)


def sim_inputs(npz_path, records_path):
    """Single-cycle inputs from the controlled grid: (N*8, 2, 50) + labels + rep."""
    z = np.load(npz_path)
    X = z["X"].astype(np.float64)
    R0 = z["R0"].astype(np.float64)
    rep = z["rep_id"].astype(int)
    d = pd.read_csv(records_path)
    y_rec = (np.abs(d.log_err.values) > TAU).astype(np.float32)

    N, K, _ = X.shape
    D = X[:, :, 100:300]                                  # dissociation part, 200 pts
    F = _prep_segment(D.reshape(N * K, -1)).reshape(N, K, -1)
    mx = R0.max(axis=1, keepdims=True) + 1e-6
    mask = (R0 > 0.05 * mx).astype(np.float64)
    inp = np.concatenate(
        [F.reshape(N * K, 1, -1),
         np.repeat(mask.reshape(N * K, 1, 1), 50, axis=2)], axis=1)
    y = np.repeat(y_rec, K)
    rp = np.repeat(rep, K)
    return inp.astype(np.float32), y, rp


def real_inputs(zip_path, bench_path, libdir):
    """Inputs for the Arm R records: truncate the raw trace, no fitting."""
    if libdir not in sys.path:
        sys.path.insert(0, libdir)
    import ke03_newdata as ND

    df = pd.read_csv(bench_path)
    R = df[(df.arm == "R") & np.isfinite(df.k_off_ref)].copy()
    sysd = ND.load_germinal(zip_path)
    by = {}
    for s, trs in sysd.items():
        for tr in trs:
            by[(s, str(tr.name))] = tr

    feats, meta = [], []
    excluded = {"no_raw_trace": 0, "short_window": 0}
    for _, rec in R.iterrows():
        tr = by.get((rec.system, str(rec.curve)))
        if tr is None:
            excluded["no_raw_trace"] += 1
            continue
        m = np.isfinite(tr.y)
        t, yy = tr.t[m], tr.y[m]
        t_a = float(tr.peak_t)
        t_end = t_a + float(rec.T_diss_s)
        sel = (t >= t_a) & (t <= t_end)
        if sel.sum() < 50:
            excluded["short_window"] += 1
            continue
        seg = _resample(yy[sel], 200)
        f = _prep_segment(seg[None, :])[0]
        feats.append(np.stack([f, np.ones_like(f)]).astype(np.float32))
        meta.append({"record_id": rec.record_id, "system": rec.system,
                     "curve": str(rec.curve), "frac": float(rec.truncation_frac),
                     "y": int(bool(rec.censored) or
                              abs(np.log(float(rec.k_off_hat) / float(rec.k_off_ref))) > TAU)})
    X = np.stack(feats) if feats else np.zeros((0, 2, 50), np.float32)
    return X, pd.DataFrame(meta), excluded, len(R)


def train_eval(Xtr, ytr, Xte, yte, Xr, epochs, seeds):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(
                nn.Conv1d(2, 24, 5, padding=2), nn.ReLU(),
                nn.Conv1d(24, 32, 5, padding=2), nn.ReLU(),
                nn.AdaptiveAvgPool1d(8), nn.Flatten(),
                nn.Linear(32 * 8, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            return self.c(x).squeeze(-1)

    sim_auc, real_scores = [], []
    Xt = torch.tensor(Xtr)
    yt = torch.tensor(ytr)
    Xe = torch.tensor(Xte)
    Xrr = torch.tensor(Xr) if len(Xr) else None
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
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
            se = net(Xe).numpy()
            sim_auc.append(auc(yte, se))
            print("[e20] seed %d: sim held-out AUROC %.3f" % (seed, sim_auc[-1]))
            if Xrr is not None and len(Xr):
                real_scores.append(net(Xrr).numpy())
    return sim_auc, (np.mean(real_scores, axis=0) if real_scores else None)


def cluster_ci(y, s, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in draw])
        vals.append(auc(y[idx], s[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def baseline_on_same_records(bench_path, ids):
    """Summary gate (trained on Arm S) and the analytic CI rule on the same records."""
    import e14_validity_gate as E14

    df = pd.read_csv(bench_path)
    S = df[df.arm == "S"].copy()
    R = df[df.arm == "R"].copy()
    S["y"] = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int)
    R["y"] = ((R.censored) | (np.abs(np.log(R.k_off_hat / R.k_off_ref)) > TAU)).astype(int)
    FS = E14.gate_features(S)
    cols = list(FS.columns)
    model = E14.fit_logreg(FS[cols], S.y)
    R2 = R.set_index("record_id").loc[ids]
    FR2 = E14.gate_features(R2)
    sc = E14.pred_logreg(model, FR2[cols])
    ci = np.where(R2.censored, 1e6, R2.ci95_width_nat / 2.0)
    return {"summary_gate_auc": auc(R2.y, sc), "analytic_ci_rule_auc": auc(R2.y, ci),
            "base_rate": float(R2.y.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--records", default="main_records.csv")
    ap.add_argument("--zip", default=os.path.join("..", "..", "rawdata", "germinal_bli.zip"))
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="e20_trace_real.json")
    args = ap.parse_args()

    inp, y, rep = sim_inputs(args.npz, args.records)
    reps = np.unique(rep)
    rng = np.random.default_rng(1)
    rng.shuffle(reps)
    te = np.isin(rep, reps[:40])
    tr = ~te
    print("[e20] sim single-cycle samples: train %d / test %d" % (tr.sum(), te.sum()))

    if os.path.exists(args.zip):
        Xr, M, excluded, n_R = real_inputs(args.zip, args.csv, args.libdir)
        print("[e20] real Arm R records: %d scored, %d excluded, %d total (%s)"
              % (len(M), sum(excluded.values()), n_R, excluded))
    else:
        Xr, M, excluded, n_R = np.zeros((0, 2, 50), np.float32), pd.DataFrame(), {}, 0

    sim_auc, real_scores = train_eval(inp[tr], y[tr], inp[te], y[te], Xr,
                                      args.epochs, tuple(range(args.seeds)))

    out = {
        "target": "invalid at tau=20% (censored or |log error| > log 1.2)",
        "model": "1D CNN on single-cycle trace (2 x 50), peak-normalised, no fitted input",
        "epochs": args.epochs,
        "seeds": list(range(args.seeds)),
        "sim": {"n_train": int(tr.sum()), "n_test": int(te.sum()),
                "auc_test": float(np.mean(sim_auc)),
                "auc_test_per_seed": [float(a) for a in sim_auc]},
    }
    if len(M) and real_scores is not None:
        yr = M["y"].values.astype(int)
        overall = auc(yr, real_scores)
        per_frac = {("%.2f" % f): auc(M.loc[M.frac == f, "y"], real_scores[(M.frac == f).values])
                    for f in sorted(M.frac.unique())}
        per_sys = {s: auc(M.loc[M.system == s, "y"], real_scores[(M.system == s).values])
                   for s in sorted(M.system.unique())}
        ci = cluster_ci(yr, real_scores, M.curve.values)
        base = baseline_on_same_records(args.csv, list(M.record_id))
        print("[e20] REAL Arm R AUROC %.3f (n=%d, base rate %.2f); cluster CI [%.3f, %.3f]"
              % (overall, len(yr), yr.mean(), ci[0], ci[1]))
        print("[e20] same records: summary gate %.3f, analytic CI rule %.3f"
              % (base["summary_gate_auc"], base["analytic_ci_rule_auc"]))
        out["real"] = {
            "status": "ok", "n": int(len(M)), "n_records": int(n_R),
            "excluded": excluded, "base_rate": float(yr.mean()),
            "auc": float(overall), "auc_ci95_cluster": ci,
            "per_frac": {k: float(v) for k, v in per_frac.items()},
            "per_system": {k: float(v) for k, v in per_sys.items()},
            "summary_gate_auc": float(base["summary_gate_auc"]),
            "analytic_ci_rule_auc": float(base["analytic_ci_rule_auc"]),
            "record_ids": list(M.record_id),
        }
    else:
        out["real"] = {
            "status": "blocked",
            "reason": "rawdata/germinal_bli.zip not found (Zenodo 20221722, CC-BY-4.0)",
            "how_to_run": "place the zip in rawdata/ and re-run: python e20_trace_real.py",
        }
        print("[e20] real arm blocked: %s" % out["real"]["reason"])

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("[e20] wrote %s" % args.out)


if __name__ == "__main__":
    main()
