#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E30 - deploying the validity gate on a new system: how many local labels,
and what if the learned gate does not transfer?

E29 showed that the Arm S summary gate does NOT transfer zero-shot to the
simulated prospective systems (pooled AUROC 0.706), while refitting it on one
system (960 labels) recovers 0.886.  This script answers the two operational
questions that follow, using the E29 labels already simulated (no new
simulation is needed):

  A. Calibration-size curve (few-shot refit vs Platt-only).  For each of the
     three simulated systems, the 10 sessions are split 5/5: labels from
     sessions 0-4 are the local pool, labels from sessions 5-9 (480 records)
     are the held-out evaluation set.  Draw n = 8..480 labels from the pool
     (n/4 curves x their 4 eps* windows), and compare on the held-out records
     of the SAME system:
       * refit : train the 9-feature logistic gate on the n local labels;
       * platt : keep the Arm S gate score, fit only a Platt map (a*s+b) on
                 the n local labels.
     Reported: AUROC / ECE / Brier, averaged over 20 random draws, per system
     and pooled across systems.

  B. Training-free fallback rules.  If no local labels are available at all,
     can a rule built only from observables still flag bad labels?  Evaluated
     on Arm S (reference) and on the E29 labels (score oriented so that higher
     means more likely invalid):
       * eps_rule  : score = -log10(eps_hat); flag if eps_hat < 1 (no training);
       * ci_rule   : analytic rule of E14 (censored or CI half-width > log 1.2;
                     no training);
       * eps_ci    : logistic on the two features (log_eps_hat, log_ci)
                     trained on Arm S only;
       * full_gate : the 9-feature Arm S gate (zero-shot baseline, E29 0.706).

Note on E29: its "refit" variant trains on one system's full set (10 sessions
x 24 curves x 4 windows = 960 labels), not 96.  The 96-label figure in the
first draft of the appendix was corrected to 960; the few-shot curve here is
the quantitative answer to "how many labels are actually needed".

Input: e29_prospective_in_silico.json, ../data/benchmark.csv.
Output: e30_gate_deployment.json.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
for _p in (HERE, KDD):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e14_validity_gate import TAU, auc, fit_logreg, pred_logreg, gate_features  # noqa: E402
from e25_gate_recalibration import sigmoid, metrics_p, fit_platt  # noqa: E402


def labels_from_e29(path):
    j = json.load(open(path, encoding="utf-8"))
    rows = []
    for c in j["curves_part1"]:
        if not c.get("ok"):
            continue
        for r in c["rows"]:
            d = {"session": c["session"], "system": c["system"],
                 "curve": c["curve"], "k_off_ref": c["k_off_ref"],
                 "k_off_true": c["k_off_true"]}
            d.update(r)
            rows.append(d)
    d = pd.DataFrame(rows)
    d["log_err"] = np.log(d.k_off_hat / d.k_off_ref)
    d["invalid"] = (d.censored | (d.log_err.abs() > TAU)).astype(int)
    d["uid"] = d.session.astype(str) + "_" + d.curve.astype(str)
    return j, d


def arm_s_gate(csv):
    bm = pd.read_csv(csv)
    S = bm[bm.arm == "S"].copy()
    y = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int)
    FS = gate_features(S)
    model = fit_logreg(FS, y.values)
    return S, y.values, FS, model


def rule_metrics(d, score, extra=None):
    """AUROC overall / per system / per target (higher score = more invalid)."""
    out = {"auroc_all": float(auc(d.invalid.values, score))}
    if extra:
        out.update(extra)
    out["per_system"] = {}
    for k, g in d.groupby("system"):
        out["per_system"][k] = {
            "n": int(len(g)), "n_invalid": int(g.invalid.sum()),
            "auroc": float(auc(g.invalid.values, score[g.index]))
            if g.invalid.nunique() > 1 else None}
    out["per_target"] = {}
    for k, g in d.groupby("target"):
        out["per_target"]["%.2f" % k] = {
            "n": int(len(g)), "n_invalid": int(g.invalid.sum()),
            "auroc": float(auc(g.invalid.values, score[g.index]))
            if g.invalid.nunique() > 1 else None}
    return out


def threshold_metrics(y, flag, name):
    y = np.asarray(y, int)
    f = np.asarray(flag, int)
    tp = int(((f == 1) & (y == 1)).sum())
    fp = int(((f == 1) & (y == 0)).sum())
    fn = int(((f == 0) & (y == 1)).sum())
    tn = int(((f == 0) & (y == 0)).sum())
    return {"rule": name, "n": int(len(y)), "flagged": int(f.sum()),
            "flagged_rate": float(f.mean()),
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "ppv": tp / (tp + fp) if tp + fp else None,
            "npv": tn / (tn + fn) if tn + fn else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def calibration_curve(d, model, ns=(8, 16, 32, 64, 96, 192, 384, 480),
                      n_draws=20, seed=20261222):
    d = d.copy()
    d["s0"] = pred_logreg(model, gate_features(d))
    rng = np.random.default_rng(seed)
    out = {"n_grid": list(ns), "n_draws": n_draws,
           "cal_sessions": [0, 1, 2, 3, 4], "eval_sessions": [5, 6, 7, 8, 9],
           "by_system": {}, "mean_across_systems": {}, "pooled": {}}
    ev = {s: d[(d.system == s) & (d.session >= 5)].copy() for s in ("fast", "mid", "slow")}
    pool = {s: d[(d.system == s) & (d.session < 5)].copy() for s in ("fast", "mid", "slow")}
    for s in ("fast", "mid", "slow"):
        out["by_system"][s] = {
            "n_pool": int(len(pool[s])), "n_pool_invalid": int(pool[s].invalid.sum()),
            "n_eval": int(len(ev[s])), "n_eval_invalid": int(ev[s].invalid.sum()),
            "zero_shot_auroc": float(auc(ev[s].invalid.values, ev[s].s0.values)),
            "zero_shot_ece": float(metrics_p(ev[s].invalid.values,
                                             sigmoid(ev[s].s0.values))["ece_10bin"]),
            "n_grid": {}}
    for n in ns:
        per_sys = {s: {"refit_auroc": [], "refit_ece": [], "refit_brier": [],
                       "platt_auroc": [], "platt_ece": [], "platt_brier": []}
                   for s in ("fast", "mid", "slow")}
        pooled = {"refit": {"y": [], "p": []}, "platt": {"y": [], "p": []}}
        for _ in range(n_draws):
            for s in ("fast", "mid", "slow"):
                uids = np.array(sorted(pool[s].uid.unique()))
                sel = rng.choice(uids, size=n // 4, replace=False)
                cal = pool[s][pool[s].uid.isin(sel)]
                e = ev[s]
                # refit: new 9-feature logistic on n local labels
                m2 = fit_logreg(gate_features(cal), cal.invalid.values)
                s2 = pred_logreg(m2, gate_features(e))
                p2 = sigmoid(s2)
                # platt only: keep Arm S score, recalibrate on n local labels
                a, b = fit_platt(cal.s0.values, cal.invalid.values)
                p0 = sigmoid(a * e.s0.values + b)
                for tag, p, sc in (("refit", p2, s2), ("platt", p0, p0)):
                    mp = metrics_p(e.invalid.values, p)
                    per_sys[s][tag + "_auroc"].append(float(auc(e.invalid.values, sc)))
                    per_sys[s][tag + "_ece"].append(mp["ece_10bin"])
                    per_sys[s][tag + "_brier"].append(mp["brier"])
                    pooled[tag]["y"].append(e.invalid.values)
                    pooled[tag]["p"].append(p)
        for s in ("fast", "mid", "slow"):
            out["by_system"][s]["n_grid"][str(n)] = {
                "refit_auroc": float(np.mean(per_sys[s]["refit_auroc"])),
                "refit_ece": float(np.mean(per_sys[s]["refit_ece"])),
                "refit_brier": float(np.mean(per_sys[s]["refit_brier"])),
                "platt_auroc": float(np.mean(per_sys[s]["platt_auroc"])),
                "platt_ece": float(np.mean(per_sys[s]["platt_ece"])),
                "platt_brier": float(np.mean(per_sys[s]["platt_brier"])),
            }
        out["mean_across_systems"][str(n)] = {
            tag: float(np.mean([out["by_system"][s]["n_grid"][str(n)][tag + "_auroc"]
                                for s in ("fast", "mid", "slow")]))
            for tag in ("refit", "platt")}
        for tag in ("refit", "platt"):
            y = np.concatenate(pooled[tag]["y"])
            p = np.concatenate(pooled[tag]["p"])
            out["pooled"].setdefault(str(n), {})[tag] = {
                "auroc": float(auc(y, p)),
                "ece": float(metrics_p(y, p)["ece_10bin"]),
                "brier": float(metrics_p(y, p)["brier"])}
        m = out["mean_across_systems"][str(n)]
        pl = out["pooled"][str(n)]
        print("[e30] n=%3d  refit AUROC %.3f (pooled %.3f) ECE %.3f | "
              "platt AUROC %.3f ECE %.3f"
              % (n, m["refit"], pl["refit"]["auroc"], pl["refit"]["ece"],
                 m["platt"], pl["platt"]["ece"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e29", default=os.path.join(HERE, "e29_prospective_in_silico.json"))
    ap.add_argument("--csv", default=os.path.join(KDD, "data", "benchmark.csv"))
    ap.add_argument("--out", default="e30_gate_deployment.json")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    j, d = labels_from_e29(args.e29)
    S, yS, FS, model = arm_s_gate(args.csv)
    d["s0"] = pred_logreg(model, gate_features(d))

    out = {
        "definitions": {
            "labels": "E29 part1 truncated labels (24 curves x 4 eps* windows per session-system)",
            "target": "invalid = censored or |log(k_off_hat/k_off_ref)| > log 1.2",
            "refit": "train the 9-feature logistic gate on n local labels of the target system",
            "platt": "keep the Arm S gate score, fit only a monotone Platt map (a*s+b) on n local labels",
            "n": "number of local labels drawn from the target system's pool (n/4 curves x 4 windows)",
            "note_e29_refit": "E29's refit variant trains on one system's full 960 labels; the 96-label figure in the first appendix draft was a misstatement and is corrected to 960",
        },
        "inputs": {
            "n_labels": int(len(d)), "n_invalid": int(d.invalid.sum()),
            "base_rate": float(d.invalid.mean()),
            "n_groups": int(d.groupby(["session", "system"]).ngroups),
            "armS_gate_auroc_e29": float(auc(d.invalid.values, d.s0.values)),
            "armS_gate_train_auc": float(auc(yS, pred_logreg(model, FS))),
            "e29_refit_auroc_pooled": float(j["part1_ideal_reference"]["summary"]["H3_refit_auroc_pooled"]),
        },
    }

    # ---- A. zero-shot + calibration-size curve --------------------------
    out["zero_shot"] = rule_metrics(d, d.s0.values)
    out["zero_shot"]["ece"] = float(metrics_p(d.invalid.values, sigmoid(d.s0.values))["ece_10bin"])
    out["zero_shot"]["brier"] = float(metrics_p(d.invalid.values, sigmoid(d.s0.values))["brier"])
    out["calibration_curve"] = calibration_curve(d, model, n_draws=args.draws, seed=args.seed)

    # ---- B. training-free fallback rules --------------------------------
    eps_hat = (d.k_off_hat * d.T_diss_s).clip(lower=1e-12)
    log_eps = np.log10(eps_hat)
    log_ci = np.log10(d.ci95_width_nat.clip(lower=1e-6))
    s_eps = pd.Series(-log_eps.values, index=d.index)          # higher = more invalid
    s_ci = pd.Series(np.where(d.censored, 1e6, d.ci95_width_nat / 2.0), index=d.index)

    epsS = (S.k_off_hat * S.T_diss_s).clip(lower=1e-12)
    FS2 = pd.DataFrame({"log_eps_hat": np.log10(epsS.values),
                        "log_ci": np.log10(S.ci95_width_nat.clip(lower=1e-6).values)})
    m2 = fit_logreg(FS2, yS)
    F2 = pd.DataFrame({"log_eps_hat": log_eps.values, "log_ci": log_ci.values})
    s_eps_ci = pd.Series(pred_logreg(m2, F2), index=d.index)

    fb = {}
    fb["eps_rule"] = rule_metrics(d, s_eps.values)
    fb["eps_rule"]["threshold"] = threshold_metrics(
        d.invalid.values, (eps_hat.values < 1.0).astype(int), "flag if eps_hat < 1")
    fb["ci_rule"] = rule_metrics(d, s_ci.values)
    fb["ci_rule"]["threshold"] = threshold_metrics(
        d.invalid.values, ((d.censored) | (d.ci95_width_nat / 2.0 > TAU)).values.astype(int),
        "censored or CI half-width > log 1.2")
    fb["eps_ci_logistic"] = rule_metrics(d, s_eps_ci.values)
    fb["eps_ci_logistic"]["threshold"] = threshold_metrics(
        d.invalid.values, (s_eps_ci.values > 0).astype(int), "logistic(eps, CI) > 0")
    fb["full_gate"] = rule_metrics(d, d.s0.values)
    fb["full_gate"]["threshold"] = threshold_metrics(
        d.invalid.values, (d.s0.values > 0).astype(int), "Arm S gate > 0")

    s_eps_S = -np.log10(epsS.values)
    s_ci_S = np.where(S.censored, 1e6, S.ci95_width_nat.values / 2.0)
    fb["reference_armS"] = {
        "eps_rule_auroc": float(auc(yS, s_eps_S)),
        "eps_rule_threshold": threshold_metrics(
            yS, (epsS.values < 1.0).astype(int), "flag if eps_hat < 1"),
        "ci_rule_auroc": float(auc(yS, s_ci_S)),
        "ci_rule_threshold": threshold_metrics(
            yS, ((S.censored.values) | (S.ci95_width_nat.values / 2.0 > TAU)).astype(int),
            "censored or CI half-width > log 1.2"),
        "eps_ci_logistic_auroc": float(auc(yS, pred_logreg(m2, FS2))),
        "full_gate_auroc": float(auc(yS, pred_logreg(model, FS))),
    }
    out["fallback_rules"] = fb

    bins = [0.0, 0.5, 1.0, 2.0, 5.0, np.inf]
    labels = ["<0.5", "0.5-1", "1-2", "2-5", ">5"]
    out["invalid_rate_by_eps_hat"] = {}
    for i in range(len(bins) - 1):
        m = (eps_hat.values >= bins[i]) & (eps_hat.values < bins[i + 1])
        if m.sum():
            out["invalid_rate_by_eps_hat"][labels[i]] = {
                "n": int(m.sum()), "n_invalid": int(d.invalid.values[m].sum()),
                "rate": float(d.invalid.values[m].mean())}

    for k in ("eps_rule", "ci_rule", "eps_ci_logistic", "full_gate"):
        print("[e30] %-15s AUROC %.3f" % (k, fb[k]["auroc_all"]))
    print("[e30] armS reference: eps %.3f  ci %.3f  eps_ci %.3f  full %.3f"
          % (fb["reference_armS"]["eps_rule_auroc"], fb["reference_armS"]["ci_rule_auroc"],
             fb["reference_armS"]["eps_ci_logistic_auroc"],
             fb["reference_armS"]["full_gate_auroc"]))

    with open(os.path.join(HERE, args.out) if not os.path.isabs(args.out) else args.out,
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("[e30] wrote", args.out)


if __name__ == "__main__":
    main()
