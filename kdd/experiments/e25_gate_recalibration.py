#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E25 - few-shot recalibration of the validity gate on a new system.

E19 showed that the summary gate is well calibrated in-distribution (ECE 0.020)
but not after transfer to Arm R (ECE 0.219): the base rate doubles.  A user who
moves the gate to a new instrument or antibody system therefore needs to know
how many labelled records of the new system are required to restore calibration.

Design (no leakage):
  * Arm S, leave-one-system-out: train the gate on five systems, score the
    held-out system.  Then draw k curves of the held-out system as the labelled
    calibration set (one curve = 5 truncation fractions x 5 replicates = 25
    records), fit a one-dimensional calibration map on them, and evaluate
    Brier / ECE on the remaining curves of that system.
  * Arm R, transfer from Arm S: the same procedure with the proxy labels of
    Arm R; the calibration curves are drawn from Arm R's 118 curves.
  * k in {1, 2, 5, 10} curves (25-250 records) on Arm S, {1, 2, 5, 10, 20} on
    Arm R; 50 random draws per (system, k).
  * Maps compared: Platt scaling (a*s + b), temperature scaling (s / T),
    isotonic regression (PAVA), and no recalibration (sigmoid(s)).

Input: ../data/benchmark.csv.  Output: e25_gate_recalibration.json.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from e14_validity_gate import TAU, auc, fit_logreg, pred_logreg, gate_features


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def metrics_p(y, p, nbins=10):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0, 1, nbins + 1)
    ece = 0.0
    for i in range(nbins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < nbins - 1 else p <= edges[i + 1])
        if m.sum():
            ece += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return {"brier": brier, "ece_10bin": float(ece)}


def fit_platt(s, y):
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    if y.min() == y.max():
        return float(y.mean()), 0.0
    def nll(w):
        z = w[0] * s + w[1]
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 1e-3 * (w[0] ** 2 + w[1] ** 2))
    res = minimize(nll, np.array([1.0, 0.0]), method="Nelder-Mead",
                   options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-6})
    return float(res.x[0]), float(res.x[1])


def fit_temperature(s, y):
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    if y.min() == y.max():
        return 1.0
    def nll(logT):
        z = s / np.exp(logT)
        return float(np.sum(np.logaddexp(0.0, z) - y * z))
    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def pava(x, y):
    """Isotonic regression (non-decreasing) by pool-adjacent-violators."""
    order = np.argsort(x)
    xs = np.asarray(x, float)[order]
    ys = np.asarray(y, float)[order]
    vals, wts, cnt = [], [], []
    for yi in ys:
        vals.append(float(yi)); wts.append(1.0); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:] = [v]; wts[-2:] = [w]; cnt[-2:] = [cnt[-2] + cnt[-1]]
    return xs, np.repeat(vals, cnt)


def apply_isotonic(xs, yfit, s):
    return np.interp(np.asarray(s, float), xs, yfit, left=yfit[0], right=yfit[-1])


def recalibrate(method, s_cal, y_cal, s_te):
    if method == "none":
        return sigmoid(s_te)
    if method == "platt":
        a, b = fit_platt(s_cal, y_cal)
        return sigmoid(a * s_te + b)
    if method == "temperature":
        T = fit_temperature(s_cal, y_cal)
        return sigmoid(s_te / T)
    if method == "isotonic":
        xs, yf = pava(s_cal, y_cal)
        return apply_isotonic(xs, yf, s_te)
    raise ValueError(method)


def draw_eval(scores, y, groups, k_list, methods, n_draws, rng, min_test_groups=3):
    """scores/y/groups: arrays aligned by record; groups = curve ids."""
    uniq = sorted(pd.unique(groups))
    res = {}
    for k in k_list:
        if k > len(uniq) - min_test_groups:
            continue
        per_method = {m: {"brier": [], "ece": []} for m in methods}
        for _ in range(n_draws):
            pick = set(rng.choice(uniq, size=k, replace=False).tolist())
            cal = np.array([g in pick for g in groups])
            te = ~cal
            for m in methods:
                p = recalibrate(m, scores[cal], y[cal], scores[te])
                mt = metrics_p(y[te], p)
                per_method[m]["brier"].append(mt["brier"])
                per_method[m]["ece"].append(mt["ece_10bin"])
        res[str(k)] = {m: {"k": k,
                           "median_brier": float(np.median(per_method[m]["brier"])),
                           "median_ece": float(np.median(per_method[m]["ece"])),
                           "q75_ece": float(np.percentile(per_method[m]["ece"], 75))}
                       for m in methods}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--out", default="e25_gate_recalibration.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    S = df[df.arm == "S"].copy()
    R = df[df.arm == "R"].copy()
    S["y"] = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int)
    R["y"] = ((R.censored) | (np.abs(np.log(R.k_off_hat / R.k_off_ref)) > TAU)).astype(int)
    FS, FR = gate_features(S), gate_features(R)
    cols = list(FS.columns)
    methods = ["none", "platt", "temperature", "isotonic"]
    rng = np.random.default_rng(0)

    out = {"target": "invalid at tau=20% (censored or |log error| > log 1.2)",
           "calibration_unit": "curve (all records of the curve: 5 fractions x 5 reps = 25 in Arm S; "
                               "5 fractions in Arm R)",
           "n_draws": args.draws, "methods": methods, "loso_S": {}, "transfer_R": {}}

    # ---- Arm S: LOSO, target system held out --------------------------------
    base_S = {}
    per_system = {}
    for sysname in sorted(S.system.unique()):
        te = S.system == sysname
        mod = fit_logreg(FS.loc[~te, cols], S.loc[~te, "y"])
        sc = pred_logreg(mod, FS.loc[te, cols])
        y = S.loc[te, "y"].values
        g = S.loc[te, "curve"].values
        base_S[sysname] = {"n_records": int(te.sum()), "n_curves": int(len(pd.unique(g))),
                           "auc": auc(y, sc), "base_rate": float(y.mean()),
                           **metrics_p(y, sigmoid(sc))}
        draws = draw_eval(sc, y, g, [1, 2, 5, 10], methods, args.draws, rng)
        per_system[sysname] = {"baseline_no_recal": base_S[sysname], "by_k": draws}
        print("[e25] S held-out %-18s baseline ECE %.3f  k=5 platt ECE %.3f  k=10 platt ECE %.3f"
              % (sysname, base_S[sysname]["ece_10bin"],
                 draws.get("5", {}).get("platt", {}).get("median_ece", float("nan")),
                 draws.get("10", {}).get("platt", {}).get("median_ece", float("nan"))))

    out["loso_S"]["per_system"] = per_system
    out["loso_S"]["baseline_no_recal"] = {
        "median_brier": float(np.median([v["brier"] for v in base_S.values()])),
        "median_ece": float(np.median([v["ece_10bin"] for v in base_S.values()])),
        "per_system": {k: {"brier": v["brier"], "ece": v["ece_10bin"], "auc": v["auc"]}
                       for k, v in base_S.items()}}
    agg = {}
    for k in ["1", "2", "5", "10"]:
        agg[k] = {}
        for m in methods:
            vals = [per_system[s]["by_k"][k][m] for s in per_system if k in per_system[s]["by_k"]]
            if not vals:
                continue
            agg[k][m] = {"n_systems": len(vals),
                         "median_brier": float(np.median([v["median_brier"] for v in vals])),
                         "median_ece": float(np.median([v["median_ece"] for v in vals])),
                         "frac_systems_ece_lt_0.05": float(np.mean([v["median_ece"] < 0.05 for v in vals]))}
    out["loso_S"]["aggregate"] = agg

    # ---- Arm R: transfer from all of Arm S ----------------------------------
    mod = fit_logreg(FS[cols], S.y)
    sR = pred_logreg(mod, FR[cols])
    yR = R.y.values
    gR = R.curve.values
    base_R = {"n_records": int(len(R)), "n_curves": int(len(pd.unique(gR))),
              "auc": auc(yR, sR), "base_rate": float(yR.mean()),
              **metrics_p(yR, sigmoid(sR))}
    drawsR = draw_eval(sR, yR, gR, [1, 2, 5, 10, 20], methods, args.draws, rng, min_test_groups=5)
    out["transfer_R"] = {"baseline_no_recal": base_R, "by_k": drawsR}

    # ceiling with proxy labels: 5-fold grouped CV by curve on Arm R
    rcurves = sorted(pd.unique(gR))
    rng2 = np.random.default_rng(1)
    rng2.shuffle(rcurves)
    rfolds = np.array_split(rcurves, 5)
    cvR = {m: {"brier": [], "ece": []} for m in methods}
    for f in range(5):
        te = R.curve.isin(rfolds[f]).values
        cal = ~te
        for m in methods:
            p = recalibrate(m, sR[cal], yR[cal], sR[te])
            mt = metrics_p(yR[te], p)
            cvR[m]["brier"].append(mt["brier"]); cvR[m]["ece"].append(mt["ece_10bin"])
    out["transfer_R"]["cv_ceiling_by_curve"] = {
        m: {"mean_brier": float(np.mean(cvR[m]["brier"])),
            "mean_ece": float(np.mean(cvR[m]["ece"]))} for m in methods}
    print("[e25] R transfer baseline ECE %.3f  k=1 platt %.3f  k=5 platt %.3f  k=10 platt %.3f  k=20 platt %.3f"
          % (base_R["ece_10bin"],
             drawsR.get("1", {}).get("platt", {}).get("median_ece", float("nan")),
             drawsR.get("5", {}).get("platt", {}).get("median_ece", float("nan")),
             drawsR.get("10", {}).get("platt", {}).get("median_ece", float("nan")),
             drawsR.get("20", {}).get("platt", {}).get("median_ece", float("nan"))))

    out["summary"] = {
        "S_baseline_median_ece": out["loso_S"]["baseline_no_recal"]["median_ece"],
        "S_k5_platt_median_ece": agg.get("5", {}).get("platt", {}).get("median_ece"),
        "S_k10_platt_median_ece": agg.get("10", {}).get("platt", {}).get("median_ece"),
        "R_baseline_ece": base_R["ece_10bin"],
        "R_k5_platt_median_ece": drawsR.get("5", {}).get("platt", {}).get("median_ece"),
        "R_k10_platt_median_ece": drawsR.get("10", {}).get("platt", {}).get("median_ece"),
        "R_k20_platt_median_ece": drawsR.get("20", {}).get("platt", {}).get("median_ece"),
        "R_k20_isotonic_median_ece": drawsR.get("20", {}).get("isotonic", {}).get("median_ece"),
        "R_cv_ceiling_isotonic_ece": out["transfer_R"]["cv_ceiling_by_curve"]["isotonic"]["mean_ece"],
        "R_cv_ceiling_platt_ece": out["transfer_R"]["cv_ceiling_by_curve"]["platt"]["mean_ece"]}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("[e25] wrote %s" % args.out)


if __name__ == "__main__":
    main()
