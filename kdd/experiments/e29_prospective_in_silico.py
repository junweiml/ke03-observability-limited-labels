#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E29 - in-silico pre-run of the prospective validation protocol (J).

WHY THIS SCRIPT EXISTS
----------------------
PROSPECTIVE_VALIDATION_PLAN.md (J) is a pre-registered wet-lab protocol with
four hypotheses H1-H4.  The wet-lab part cannot be run in this environment, but
the *analysis pipeline*, the *sample size* and the *expected effect sizes* can
be rehearsed before anyone spends instrument time.  This script does that: it
simulates the protocol's design (3 systems x 24 curves, long dissociation,
truncation at eps* in {0.59, 1.61, 3.08, 4.84}, same 1:1 Langmuir fit and the
same profile-CI code) and runs the H1-H4 decision rules on the simulated data.

It is a PRE-RUN, NOT A VALIDATION.  Because the simulator is calibrated to
reproduce the Arm S error-vs-eps curve (median relative error 3% at eps = 1.61,
5% at eps = 0.59), a "pass" here only says: *if* the design rule holds on new
systems as it does on Arm S, then the protocol as written is powered and its
analysis code returns the right answer.  It does not say that the rule holds.

DESIGN (follows PROSPECTIVE_VALIDATION_PLAN.md section 2)
---------------------------------------------------------
* Three systems with different k_off decades: fast 1e-2, mid 1e-3, slow 1e-4
  s^-1 (log10 scatter 0.2 dex, clipped to +-0.5 dex), 24 curves per system.
* One sensorgram per curve (single saturating concentration, 1:1 Langmuir),
  association t_a = 120 s, dissociation T_diss_full = eps_full / k_off_true
  with eps_full = 10 (the plan's "T_diss_full >= 10 / k_off_est").  Sampling is
  matched to the real BLI traces (300 association + 1500 dissociation points,
  relative noise sigma/Rmax ~ 0.10 with 0.6 dex curve-to-curve scatter), and
  12% of curves carry a two-component dissociation (15-35% slow component,
  8-20x slower off-rate) so that the simulated invalid-label rate at
  eps* = 1.61 (~5%) and the H1 share (~0.95) reproduce Arm S, which itself has
  real-curve heterogeneity that a pure Gaussian 1:1 simulator does not.
* Reference = full-window fit k_off_ref (same convention as Arm R / the plan:
  H1 and H4 compare the truncated label to the full-window reference).
* Truncation at T_diss = eps* / k_off_ref for eps* in {0.59, 1.61, 3.08, 4.84},
  refit with the same single-conc 1:1 model (ke03_multisys bounds) and the same
  profile-CI code (ke03_lib.profile_ci_koff); < 50 points -> excluded.
* H1: at eps* = 1.61, share with |log(k_hat/k_ref)| <= log 1.2, pass >= 0.90.
* H2: share of full-window curves with eps_full < 1 at a routine 600 s
  dissociation, pass >= 0.50.
* H3: summary gate trained on Arm S (e14 features, 9 inputs), Platt-calibrated
  on one system and scored on the other two; target = censored or
  |log(k_hat/k_ref)| > log 1.2; pass AUROC >= 0.85.  A few-shot *refit* of the
  gate on one system is reported as a secondary variant.
* H4: Spearman rho between truncated (eps* = 0.59) and full-window k_off,
  pass >= 0.90.

PART 2 (secondary) - instrument-capped reference
------------------------------------------------
The plan (section 2, option b) says a slow system cannot be dissociated for
10/k_off; the longest window the instrument allows (>= 60 min) is the reference
"with that caveat".  Part 2 simulates that: T_diss_full = min(10/k_off, 3600 s)
and truncations at {0.1, 0.25, 0.5, 0.75} of the full window.  It shows what
happens to the slow system (eps_full ~ 0.36, reference itself in the blind
zone) and to the mid system (eps_full ~ 3.6, the 4.84 window is unreachable).

UNITS
-----
Same as ke03_multisys: concentration is normalised to 1.0 in the fit, k_off in
1/s, k_on in 1/(concentration unit * s), Rmax in response units.

OUTPUT
------
e29_prospective_in_silico.json  (settings, per-session and pooled H1-H4,
per-eps* and per-system tables, crossing check, power, gate calibration,
part 2 capped-reference tables, per-curve fits).
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import binom, norm, rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
LIBDIR = os.path.abspath(os.path.join(KDD, "..", "04_lib"))
for _p in (HERE, KDD, LIBDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ke03_lib as L                       # noqa: E402
import ke03_multisys as MS                 # noqa: E402
from e14_validity_gate import (TAU, auc, fit_logreg, pred_logreg,  # noqa: E402
                               gate_features)
from e25_gate_recalibration import sigmoid, metrics_p, fit_platt  # noqa: E402

EPS_LEVELS = [0.59, 1.61, 3.08, 4.84]
EPS_FULL = 10.0
SYSTEMS = [("fast", -2.0), ("mid", -3.0), ("slow", -4.0)]
T_ROUTINE = 600.0
TARGETS = {0.05: 0.59, 0.03: 1.61, 0.02: 3.08, 0.015: 4.84}
H1_LEVEL = 1.61
H4_LEVEL = 0.59

# decision rules (PROSPECTIVE_VALIDATION_PLAN.md section 1)
RULES = {
    "H1": {"pass": 0.90, "fail": 0.85},
    "H2": {"pass": 0.50, "fail": 0.40},
    "H3": {"pass": 0.85, "fail": 0.75},
    "H4": {"pass": 0.90, "fail": 0.80},
}


def decision(value, rule):
    if value is None or not np.isfinite(value):
        return "na"
    if value >= rule["pass"]:
        return "pass"
    if value < rule["fail"]:
        return "fail"
    return "inconclusive"


# ----------------------------------------------------------------------------
# worker: one simulated curve -> full fit + truncated fits with profile CI
# ----------------------------------------------------------------------------
def _init(libdir):
    if libdir not in sys.path:
        sys.path.insert(0, libdir)


def one_curve(job):
    t_a = job["t_a"]
    T = job["T_diss_full"]
    t = np.concatenate([
        np.linspace(-job["t_base"], 0.0, job["n_base"], endpoint=False),
        np.linspace(0.0, t_a, job["n_assoc"], endpoint=False),
        np.linspace(t_a, t_a + T, job["n_diss"]),
    ])
    params = np.array([np.log(job["k_on"]), np.log(job["k_off"]),
                       job["Rmax"], job["offset"]])
    rng = np.random.default_rng(job["noise_seed"])
    clean = L.curves(params, [t], [1.0], t_a)[0]
    ms = job.get("misspec")
    if ms is not None:
        if ms[0] == "two_comp":
            sf, ratio = ms[1], ms[2]
            p_fast = params.copy(); p_fast[2] = job["Rmax"] * (1.0 - sf)
            p_slow = params.copy(); p_slow[1] = np.log(job["k_off"] / ratio)
            p_slow[2] = job["Rmax"] * sf; p_slow[3] = 0.0
            clean = (L.curves(p_fast, [t], [1.0], t_a)[0]
                     + L.curves(p_slow, [t], [1.0], t_a)[0])
        elif ms[0] == "drift":
            clean = clean + ms[1] * job["Rmax"] * np.maximum(t - t_a, 0.0) / T
    y = clean + rng.normal(0.0, job["sigma"], size=t.shape)
    tr = SimpleNamespace(t=t, y=y)
    base = dict(session=job["session"], part=job["part"], system=job["system"],
                curve=job["curve"], k_off_true=job["k_off"],
                k_on_true=job["k_on"], Rmax_true=job["Rmax"],
                sigma=job["sigma"], rel_noise=job["rel_noise"],
                T_diss_full=T, t_a=t_a, n_points_full=int(t.shape[0]))
    try:
        r, _, tt, yy, lb, ub = MS.fit_trace(tr, t_a=t_a)
    except Exception as ex:
        base["ok"] = False
        base["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:160])
        return base
    k_off_full = float(np.exp(r.x[1]))
    k_on_full = float(np.exp(r.x[0]))
    ci_full = L.profile_ci_koff(r, [tt], [yy], [1.0], t_a, LB=lb, UB=ub)
    base.update(
        ok=True, k_off_ref=k_off_full, k_on_ref=k_on_full,
        Rmax_ref=float(r.x[2]), rss_full=float(L.rss(r.x, [tt], [yy], [1.0], t_a)),
        n_points_full=int(len(tt)),
        eps_full_ref=float(k_off_full * T),
        ci_full_width=float(ci_full["width_nat"]),
        censored_full=bool(ci_full["censored"]),
    )
    rows = []
    for w in job["windows"]:
        if w["kind"] == "eps":
            T_w = float(w["value"]) / k_off_full
        else:
            T_w = float(w["value"]) * T
        t_end = t_a + T_w
        m = tt <= t_end
        n_win = int(m.sum())
        row = dict(window=w["name"], target=float(w["value"]),
                   T_diss_s=float(T_w), truncation_frac=float(T_w / T),
                   n_points=n_win, eps_win=float(k_off_full * T_w))
        if n_win < 50:
            row.update(k_off_hat=float("nan"), k_on_hat=float("nan"),
                       ci95_width_nat=12.0, censored=True, excluded=True)
            rows.append(row)
            continue
        tl, yl = [tt[m]], [yy[m]]
        try:
            rr = L.fit(tl, yl, [1.0], t_a, r.x.copy(), lb, ub)
            ci = L.profile_ci_koff(rr, tl, yl, [1.0], t_a, LB=lb, UB=ub)
            row.update(k_off_hat=float(np.exp(rr.x[1])),
                       k_on_hat=float(np.exp(rr.x[0])),
                       ci95_width_nat=float(ci["width_nat"]),
                       censored=bool(ci["censored"]), excluded=False)
        except Exception as ex:
            row.update(k_off_hat=float("nan"), k_on_hat=float("nan"),
                       ci95_width_nat=12.0, censored=True, excluded=True,
                       error="%s: %s" % (type(ex).__name__, str(ex)[:120]))
        rows.append(row)
    base["rows"] = rows
    return base


# ----------------------------------------------------------------------------
# small statistics helpers
# ----------------------------------------------------------------------------
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def binom_crit(n, p0, alpha=0.05):
    """Smallest k with P(X >= k | n, p0) <= alpha (one-sided exact test)."""
    for k in range(n + 1):
        if binom.sf(k - 1, n, p0) <= alpha:
            return k
    return n + 1


def binom_power(n, p_true, p0, alpha=0.05):
    kc = binom_crit(n, p0, alpha)
    return float(binom.sf(kc - 1, n, p_true)), int(kc)


def rho_power(n, rho_true, rho0, alpha=0.05):
    """Approximate power of a one-sided Fisher-z test of H0: rho = rho0."""
    se = 1.0 / np.sqrt(n - 3)
    zc = np.arctanh(rho0) + norm.ppf(1 - alpha) * se
    return float(norm.sf((zc - np.arctanh(rho_true)) / se))


def crossing(eps, med, targets=TARGETS):
    """Log-log interpolation of the eps at which the median rel. error crosses."""
    e = np.asarray(eps, float)
    m = np.asarray(med, float)
    ok = np.isfinite(e) & np.isfinite(m) & (e > 0) & (m > 0)
    e, m = e[ok], m[ok]
    if len(e) < 2:
        return {}
    o = np.argsort(m)
    out = {}
    for t, pred in targets.items():
        if m.min() <= t <= m.max():
            obs = float(np.exp(np.interp(np.log(t), np.log(m[o]), np.log(e[o]))))
            out["%.3f" % t] = {"predicted": pred, "observed": obs,
                               "ratio": obs / pred}
        else:
            out["%.3f" % t] = {"predicted": pred, "observed": None,
                               "ratio": None}
    return out


def boot_stat(df, stat_fn, n_boot=400, seed=0, unit="uid"):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(unit)]
    if not groups:
        return [float("nan"), float("nan")]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), size=len(groups))
        b = pd.concat([groups[i] for i in idx], ignore_index=True)
        v = stat_fn(b)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ----------------------------------------------------------------------------
# analysis of part 1 (ideal reference)
# ----------------------------------------------------------------------------
def records_frame(curves, eps_levels):
    """Flatten per-curve fits into a record table (one row per window)."""
    out = []
    for c in curves:
        if not c.get("ok"):
            continue
        base = {k: c[k] for k in ("session", "part", "system", "curve",
                                  "k_off_ref", "k_on_ref", "k_off_true",
                                  "T_diss_full", "eps_full_ref",
                                  "censored_full", "ci_full_width",
                                  "n_points_full", "Rmax_true", "sigma",
                                  "rel_noise")}
        full_row = dict(window="full", target=1.0, T_diss_s=c["T_diss_full"],
                        truncation_frac=1.0, n_points=c["n_points_full"],
                        eps_win=c["eps_full_ref"], k_off_hat=c["k_off_ref"],
                        k_on_hat=c["k_on_ref"], ci95_width_nat=c["ci_full_width"],
                        censored=c["censored_full"], excluded=False)
        for r in [full_row] + list(c["rows"]):
            d = dict(base)
            d.update(r)
            d["T_diss_full_s"] = c["T_diss_full"]
            d["uid"] = "%d_%s_%s" % (c["session"], c["part"], c["curve"])
            if np.isfinite(r["k_off_hat"]) and c["k_off_ref"] > 0:
                ratio = r["k_off_hat"] / c["k_off_ref"]
                d["log_err"] = float(np.log(ratio))
                d["err_rel"] = float(abs(r["k_off_hat"] - c["k_off_ref"]) / c["k_off_ref"])
                d["err_vs_true"] = float(abs(r["k_off_hat"] - c["k_off_true"]) / c["k_off_true"])
                d["invalid"] = bool(r["censored"] or abs(np.log(ratio)) > TAU)
                d["within20"] = bool(abs(np.log(ratio)) <= TAU)
            else:
                d["log_err"] = float("nan")
                d["err_rel"] = float("nan")
                d["err_vs_true"] = float("nan")
                d["invalid"] = True
                d["within20"] = False
            out.append(d)
    return pd.DataFrame(out)


def h1_metric(df):
    w = df[(df.window == "eps") & np.isclose(df.target, H1_LEVEL)]
    n = int(len(w))
    k = int(w.within20.sum())
    share = k / n if n else float("nan")
    return {"n": n, "n_within20": k, "share_within20": float(share),
            "wilson95": wilson(k, n), "decision": decision(share, RULES["H1"])}


def h2_metric(df, t_routine=T_ROUTINE):
    full = df[df.window == "full"].drop_duplicates(subset=["session", "part", "system", "curve"])
    eps_r = full.k_off_ref.values * t_routine
    n = int(len(full))
    k = int(np.sum(eps_r < 1.0))
    share = k / n if n else float("nan")
    return {"n_curves": n, "n_blind_at_routine": k, "share_blind": float(share),
            "wilson95": wilson(k, n), "decision": decision(share, RULES["H2"]),
            "routine_dissociation_s": t_routine,
            "median_eps_routine": float(np.median(eps_r)) if n else float("nan")}


def h4_metric(df, eps_level=H4_LEVEL):
    w = df[(df.window == "eps") & np.isclose(df.target, eps_level)]
    w = w[np.isfinite(w.k_off_hat)]
    if len(w) < 5:
        return {"n": int(len(w)), "rho": float("nan"), "p": float("nan"),
                "decision": "na"}
    r = spearmanr(w.k_off_hat.values, w.k_off_ref.values)
    rho = float(r.statistic)
    return {"n": int(len(w)), "rho": rho, "p_value": float(r.pvalue),
            "decision": decision(rho, RULES["H4"])}


def per_eps_table(df):
    out = {}
    w = df[df.window == "eps"]
    for t in sorted(w.target.unique()):
        s = w[np.isclose(w.target, t)]
        s = s[np.isfinite(s.k_off_hat)]
        n = int(len(s))
        if n == 0:
            continue
        k20 = int(s.within20.sum())
        kc = int(s.censored.sum())
        out["%.2f" % t] = {
            "eps_star": float(t), "n": n,
            "median_rel_error": float(s.err_rel.median()),
            "q25_rel_error": float(s.err_rel.quantile(0.25)),
            "q75_rel_error": float(s.err_rel.quantile(0.75)),
            "share_within20": float(k20 / n), "share_within20_wilson95": wilson(k20, n),
            "share_censored": float(kc / n),
            "share_invalid": float(s.invalid.mean()),
            "median_T_diss_s": float(s.T_diss_s.median()),
            "median_n_points": float(s.n_points.median()),
        }
    return out


def per_system_table(df):
    out = {}
    w = df[df.window == "eps"]
    for sysname, s0 in w.groupby("system"):
        d = {"n_curves": int(s0.curve.nunique()),
             "median_eps_full": float(s0.eps_full_ref.median()),
             "median_k_off_ref": float(s0.k_off_ref.median()), "by_eps": {}}
        for t in sorted(s0.target.unique()):
            s = s0[np.isclose(s0.target, t)]
            s = s[np.isfinite(s.k_off_hat)]
            if len(s) == 0:
                continue
            d["by_eps"]["%.2f" % t] = {
                "n": int(len(s)),
                "median_rel_error": float(s.err_rel.median()),
                "share_within20": float(s.within20.mean()),
                "share_censored": float(s.censored.mean()),
            }
        out[sysname] = d
    return out


def gate_analysis(df_win, model):
    """H3: Arm S gate scored on simulated truncated labels; Platt calibrated on
    one system and scored on the other two; plus a few-shot refit variant."""
    d = df_win[np.isfinite(df_win.k_off_hat)].copy()
    F = gate_features(d)
    s = pred_logreg(model, F)
    y = d.invalid.values.astype(int)
    d["score"] = s
    d["y"] = y
    out = {"n_labels": int(len(d)), "n_invalid": int(y.sum()),
           "base_rate": float(y.mean()), "auroc_all": auc(y, s),
           "calibration": {}, "refit": {}}
    rots = sorted(d.system.unique())
    aucs_cal, ece_before, ece_after = [], [], []
    for c in rots:
        cal = d[d.system == c]
        te = d[d.system != c]
        a, b = fit_platt(cal.score.values, cal.y.values)
        s_te = te.score.values
        p_raw = sigmoid(s_te)
        p_cal = sigmoid(a * s_te + b)
        aucs_cal.append(auc(te.y.values, s_te))
        ece_before.append(metrics_p(te.y.values, p_raw)["ece_10bin"])
        ece_after.append(metrics_p(te.y.values, p_cal)["ece_10bin"])
        out["calibration"][c] = {
            "platt_a": float(a), "platt_b": float(b),
            "auroc_heldout": float(auc(te.y.values, s_te)),
            "ece_before": float(ece_before[-1]),
            "ece_after": float(ece_after[-1]),
            "brier_before": float(metrics_p(te.y.values, p_raw)["brier"]),
            "brier_after": float(metrics_p(te.y.values, p_cal)["brier"]),
        }
        # secondary: refit the logistic gate on the one calibration system
        m2 = fit_logreg(gate_features(cal), cal.y.values)
        s2 = pred_logreg(m2, gate_features(te))
        s2_cal = pred_logreg(m2, gate_features(cal))
        a2, b2 = fit_platt(s2_cal, cal.y.values)
        out["refit"][c] = {
            "auroc_heldout": float(auc(te.y.values, s2)),
            "ece_after": float(metrics_p(te.y.values, sigmoid(s2))["ece_10bin"]),
            "platt_a": float(a2), "platt_b": float(b2),
            "ece_after_platt": float(metrics_p(te.y.values, sigmoid(a2 * s2 + b2))["ece_10bin"]),
        }
    out["auroc_rotation_mean"] = float(np.mean(aucs_cal))
    out["auroc_rotation_min"] = float(np.min(aucs_cal))
    out["ece_before_mean"] = float(np.mean(ece_before))
    out["ece_after_mean"] = float(np.mean(ece_after))
    out["refit_auroc_mean"] = float(np.mean([v["auroc_heldout"] for v in out["refit"].values()]))
    out["refit_ece_platt_mean"] = float(np.mean(
        [v["ece_after_platt"] for v in out["refit"].values()]))
    out["decision"] = decision(out["auroc_rotation_mean"], RULES["H3"])
    out["decision_refit"] = decision(out["refit_auroc_mean"], RULES["H3"])
    # diagnostics: where does the Arm S gate lose the ranking?
    out["per_target_auroc"] = {}
    for t, g in d.groupby("target"):
        key = "%.2f" % t
        if g.y.nunique() > 1:
            out["per_target_auroc"][key] = {
                "n": int(len(g)), "n_invalid": int(g.y.sum()),
                "auroc": float(auc(g.y.values, g.score.values))}
        else:
            out["per_target_auroc"][key] = {
                "n": int(len(g)), "n_invalid": int(g.y.sum()), "auroc": None}
    # feature shift in units of the Arm S training SD (OOD diagnostic)
    w, mu, sd = model
    out["feature_shift_z"] = {
        c: float((F[c].mean() - mu[i]) / sd[i]) for i, c in enumerate(F.columns)}
    return out


def analyse_session(df, model, seed=0):
    d = df[df.window == "eps"]
    res = {
        "H1": h1_metric(df),
        "H2": h2_metric(df),
        "H3": gate_analysis(d, model),
        "H4": h4_metric(df),
        "per_eps": per_eps_table(df),
    }
    # bootstrap CI for H4 (resample curves)
    w = d[np.isclose(d.target, H4_LEVEL) & np.isfinite(d.k_off_hat)]
    res["H4"]["bootstrap95"] = boot_stat(
        w, lambda b: float(spearmanr(b.k_off_hat, b.k_off_ref).statistic),
        n_boot=300, seed=seed)
    # bootstrap CI for H3 AUROC (resample curves within the label table)
    ok = d[np.isfinite(d.k_off_hat)].copy()
    ok["score"] = pred_logreg(model, gate_features(ok))
    res["H3"]["auroc_bootstrap95"] = boot_stat(
        ok, lambda b: float(auc(b.invalid.values.astype(int), b.score.values)),
        n_boot=200, seed=seed + 1)
    return res


def analyse_pooled(df, model, seed=0):
    d = df[df.window == "eps"]
    # attach gate scores once for pooled bootstrap
    ok = d[np.isfinite(d.k_off_hat)].copy()
    ok["score"] = pred_logreg(model, gate_features(ok))
    res = {
        "H1": h1_metric(df),
        "H2": h2_metric(df),
        "H3": gate_analysis(d, model),
        "H4": h4_metric(df),
        "per_eps": per_eps_table(df),
        "per_system": per_system_table(df),
    }
    w = d[np.isclose(d.target, H4_LEVEL) & np.isfinite(d.k_off_hat)]
    res["H4"]["bootstrap95"] = boot_stat(
        w, lambda b: float(spearmanr(b.k_off_hat, b.k_off_ref).statistic),
        n_boot=500, seed=seed)
    res["H3"]["auroc_bootstrap95"] = boot_stat(
        ok, lambda b: float(auc(b.invalid.values.astype(int), b.score.values)),
        n_boot=500, seed=seed + 1)
    # crossing check on the 4 eps* levels
    pe = res["per_eps"]
    eps = [v["eps_star"] for v in pe.values()]
    med = [v["median_rel_error"] for v in pe.values()]
    res["crossing"] = crossing(eps, med)
    return res


# ----------------------------------------------------------------------------
# part 2: instrument-capped reference
# ----------------------------------------------------------------------------
def analyse_capped(df):
    out = {"by_system": {}}
    full = df[df.window == "full"].drop_duplicates(subset=["system", "curve"])
    for sysname, s in df.groupby("system"):
        f = full[full.system == sysname]
        err_full = np.abs(f.k_off_ref - f.k_off_true) / f.k_off_true
        d = {
            "n_curves": int(len(f)),
            "median_k_off_true": float(f.k_off_true.median()),
            "median_T_diss_full_s": float(f.T_diss_full.median()),
            "median_eps_full_ref": float(f.eps_full_ref.median()),
            "reference_median_rel_error_vs_true": float(np.median(err_full)),
            "reference_share_within20_vs_true": float(np.mean(err_full <= 0.2)),
            "reference_share_censored": float(f.censored_full.mean()),
            "windows": {},
        }
        w = s[s.window != "full"]
        for t in sorted(w.target.unique()):
            z = w[np.isclose(w.target, t) & np.isfinite(w.k_off_hat)]
            if len(z) == 0:
                continue
            d["windows"]["frac%.2f" % t] = {
                "n": int(len(z)),
                "median_eps_win": float(z.eps_win.median()),
                "median_rel_error": float(z.err_rel.median()),
                "share_within20": float(z.within20.mean()),
                "share_censored": float(z.censored.mean()),
                "share_invalid": float(z.invalid.mean()),
            }
        out["by_system"][sysname] = d
    full_all = df[df.window == "full"].drop_duplicates(subset=["session", "system", "curve"])
    eps_r = full_all.k_off_ref.values * T_ROUTINE
    k = int(np.sum(eps_r < 1.0))
    out["H2_at_600s"] = {"n_curves": int(len(full_all)), "n_blind": k,
                         "share_blind": float(k / len(full_all)),
                         "wilson95": wilson(k, len(full_all)),
                         "decision": decision(k / len(full_all), RULES["H2"])}
    return out


# ----------------------------------------------------------------------------
# job construction
# ----------------------------------------------------------------------------
def build_jobs(args, part, sessions, eps_levels, fracs):
    rng = np.random.default_rng(args.seed + (0 if part == 1 else 777))
    jobs = []
    for s in range(sessions):
        for sysname, center in SYSTEMS:
            for ci in range(args.curves_per_system):
                k_off = 10.0 ** (center + rng.normal(0.0, args.k_off_scatter))
                k_off = float(np.clip(k_off, 10.0 ** (center - 0.5), 10.0 ** (center + 0.5)))
                k_on = float(10.0 ** rng.uniform(*args.k_on_range))
                Rmax = float(10.0 ** rng.uniform(np.log10(args.rmax_range[0]),
                                                 np.log10(args.rmax_range[1])))
                offset = float(rng.normal(0.0, 0.05 * Rmax))
                rn = float(args.rel_noise * np.exp(rng.normal(0.0, args.noise_scatter)))
                rn = float(np.clip(rn, args.rel_noise_min, args.rel_noise_max))
                sigma = float(rn * Rmax)
                noise_seed = int(rng.integers(0, 2 ** 31 - 1))
                T_full = EPS_FULL / k_off
                if part == 2:
                    T_full = min(T_full, args.cap_s)
                if part == 1:
                    windows = [{"kind": "eps", "value": e, "name": "eps"}
                               for e in eps_levels]
                else:
                    windows = [{"kind": "frac", "value": f, "name": "frac"}
                               for f in fracs]
                misspec = None
                u = rng.random()
                if u < args.p_strong_drift:
                    sign = 1.0 if rng.random() < 0.5 else -1.0
                    misspec = ("drift", sign * float(rng.uniform(*args.strong_drift_range)))
                elif u < args.p_strong_drift + args.p_misspec * args.two_comp_share:
                    misspec = ("two_comp",
                               float(rng.uniform(*args.sf_range)),
                               float(rng.uniform(*args.slow_ratio_range)))
                elif u < args.p_strong_drift + args.p_misspec:
                    sign = 1.0 if rng.random() < 0.5 else -1.0
                    misspec = ("drift", sign * float(rng.uniform(*args.drift_range)))
                jobs.append(dict(
                    session=s, part=part, system=sysname,
                    curve="%s_%s_c%02d" % (part, sysname, ci),
                    k_off=k_off, k_on=k_on, Rmax=Rmax, offset=offset,
                    sigma=sigma, rel_noise=args.rel_noise, noise_seed=noise_seed,
                    T_diss_full=T_full, t_a=args.t_a, t_base=args.t_base,
                    n_base=args.n_base, n_assoc=args.n_assoc,
                    n_diss=args.n_diss, windows=windows, misspec=misspec))
    return jobs


def run_jobs(args, jobs, tag):
    t0 = time.time()
    out = []
    with Pool(args.workers, initializer=_init, initargs=(LIBDIR,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one_curve, jobs, chunksize=1), 1):
            out.append(r)
            if i % 60 == 0 or i == len(jobs):
                print("[e29] %s %d/%d  (%.0f s)" % (tag, i, len(jobs), time.time() - t0),
                      flush=True)
    out.sort(key=lambda d: (d["session"], d["system"], d["curve"]))
    return out


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default=os.path.join(KDD, "data", "benchmark.csv"))
    ap.add_argument("--out", default="e29_prospective_in_silico.json")
    ap.add_argument("--sessions", type=int, default=10)
    ap.add_argument("--curves-per-system", type=int, default=24)
    ap.add_argument("--eps", default="0.59,1.61,3.08,4.84")
    ap.add_argument("--k-on-range", type=float, nargs=2, default=[-1.5, -0.5],
                    help="log10 k_on (concentration normalised to 1)")
    ap.add_argument("--k-off-scatter", type=float, default=0.20,
                    help="log10 SD of k_off around the system decade")
    ap.add_argument("--rmax-range", type=float, nargs=2, default=[0.2, 2.0])
    ap.add_argument("--rel-noise", type=float, default=0.10,
                    help="median relative noise sigma/Rmax")
    ap.add_argument("--noise-scatter", type=float, default=0.6,
                    help="log-SD of per-curve relative noise (curve heterogeneity)")
    ap.add_argument("--rel-noise-min", type=float, default=0.03)
    ap.add_argument("--rel-noise-max", type=float, default=0.50)
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--t-base", type=float, default=10.0)
    ap.add_argument("--n-base", type=int, default=30)
    ap.add_argument("--n-assoc", type=int, default=300)
    ap.add_argument("--n-diss", type=int, default=1500)
    ap.add_argument("--p-strong-drift", type=float, default=0.0,
                    help="fraction of curves with a strong linear drift (gross-error tail)")
    ap.add_argument("--strong-drift-range", type=float, nargs=2, default=[0.008, 0.015])
    ap.add_argument("--p-misspec", type=float, default=0.12,
                    help="fraction of curves with a mild model misspecification")
    ap.add_argument("--two-comp-share", type=float, default=1.0,
                    help="share of misspecified curves that are two-component")
    ap.add_argument("--sf-range", type=float, nargs=2, default=[0.15, 0.35],
                    help="slow component fraction range")
    ap.add_argument("--slow-ratio-range", type=float, nargs=2, default=[8.0, 20.0])
    ap.add_argument("--drift-range", type=float, nargs=2, default=[0.002, 0.008],
                    help="linear drift over the full window, fraction of Rmax")
    ap.add_argument("--cap-s", type=float, default=3600.0)
    ap.add_argument("--cap-fracs", default="0.1,0.25,0.5,0.75")
    ap.add_argument("--cap-sessions", type=int, default=2)
    ap.add_argument("--no-capped", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--pilot", action="store_true",
                    help="1 session, no part 2")
    args = ap.parse_args()
    if args.pilot:
        args.sessions = 1
        args.cap_sessions = 1
        args.no_capped = True
    eps_levels = [float(x) for x in args.eps.split(",")]
    fracs = [float(x) for x in args.cap_fracs.split(",")]

    # --- gate trained on Arm S ------------------------------------------------
    bm = pd.read_csv(args.benchmark)
    S = bm[bm.arm == "S"].copy()
    yS = ((S.censored) | (np.abs(np.log(S.k_off_hat / S.k_off_true)) > TAU)).astype(int)
    FS = gate_features(S)
    model = fit_logreg(FS, yS)
    gate_train = {"n_records": int(len(S)), "base_rate": float(yS.mean()),
                  "features": list(FS.columns),
                  "train_auc_S": float(auc(yS.values, pred_logreg(model, FS)))}
    print("[e29] gate trained on Arm S: n=%d base=%.3f train AUC=%.3f"
          % (len(S), yS.mean(), gate_train["train_auc_S"]), flush=True)

    # --- part 1 ---------------------------------------------------------------
    jobs1 = build_jobs(args, 1, args.sessions, eps_levels, fracs)
    print("[e29] part1: %d curves (%d sessions x 3 systems x %d)"
          % (len(jobs1), args.sessions, args.curves_per_system), flush=True)
    curves1 = run_jobs(args, jobs1, "part1")
    df1 = records_frame(curves1, eps_levels)
    sess1 = {}
    for s in sorted(df1.session.unique()):
        sess1["s%d" % s] = analyse_session(df1[df1.session == s], model, seed=100 + s)
        h = sess1["s%d" % s]
        print("[e29] part1 session %d: H1 %.3f (%s) H2 %.3f (%s) H3 AUC %.3f (%s) H4 rho %.3f (%s)"
              % (s, h["H1"]["share_within20"], h["H1"]["decision"],
                 h["H2"]["share_blind"], h["H2"]["decision"],
                 h["H3"]["auroc_rotation_mean"], h["H3"]["decision"],
                 h["H4"]["rho"], h["H4"]["decision"]), flush=True)
    pooled1 = analyse_pooled(df1, model, seed=7)

    def pass_rate(key, sub):
        vals = [v[key]["decision"] for v in sess1.values()]
        return {"pass": vals.count("pass"), "inconclusive": vals.count("inconclusive"),
                "fail": vals.count("fail"), "n_sessions": len(vals)}

    # --- power ----------------------------------------------------------------
    h1_obs = pooled1["H1"]["share_within20"]
    h2_obs = pooled1["H2"]["share_blind"]
    h4_obs = pooled1["H4"]["rho"]
    pw_h1_72, kc72 = binom_power(72, 0.95, 0.85)
    pw_h1_360, kc360 = binom_power(360, 0.95, 0.85)
    pw_h2_72, kc2 = binom_power(72, 2.0 / 3.0, 0.50)
    power = {
        "H1": {"rule": "one-sided exact binomial, H0 p=0.85, alpha=0.05",
               "p_true_assumed": 0.95,
               "n_per_session": 72, "k_crit": kc72, "power": pw_h1_72,
               "n_pooled_5sessions": 360, "k_crit_pooled": kc360,
               "power_pooled": pw_h1_360,
               "observed_share": h1_obs},
        "H2": {"rule": "one-sided exact binomial, H0 p=0.50, alpha=0.05",
               "p_true_assumed": 2.0 / 3.0, "n": 72, "k_crit": kc2,
               "power": pw_h2_72, "observed_share": h2_obs},
        "H3": {"rule": "AUROC >= 0.85; bootstrap 95% CI over curves",
               "observed_auroc": pooled1["H3"]["auroc_rotation_mean"],
               "bootstrap95": pooled1["H3"]["auroc_bootstrap95"],
               "n_labels": pooled1["H3"]["n_labels"],
               "n_invalid": pooled1["H3"]["n_invalid"],
               "invalid_rate": pooled1["H3"]["base_rate"]},
        "H4": {"rule": "Spearman rho >= 0.90; Fisher-z power vs H0 rho=0.80",
               "n": 72, "rho_assumed": 0.95,
               "power": rho_power(72, 0.95, 0.80),
               "observed_rho": h4_obs,
               "bootstrap95": pooled1["H4"]["bootstrap95"]},
    }

    # --- part 2 ---------------------------------------------------------------
    capped = None
    if not args.no_capped:
        jobs2 = build_jobs(args, 2, args.cap_sessions, eps_levels, fracs)
        print("[e29] part2 (cap %.0f s): %d curves" % (args.cap_s, len(jobs2)), flush=True)
        curves2 = run_jobs(args, jobs2, "part2")
        df2 = records_frame(curves2, eps_levels)
        capped = {"settings": {"cap_s": args.cap_s, "fracs": fracs,
                               "sessions": args.cap_sessions},
                  "pooled": analyse_capped(df2)}
        for sysname, v in capped["pooled"]["by_system"].items():
            print("[e29] part2 %-5s eps_full %.2f  ref med err %.3f  cens %.2f"
                  % (sysname, v["median_eps_full_ref"],
                     v["reference_median_rel_error_vs_true"],
                     v["reference_share_censored"]), flush=True)

    # --- assemble -------------------------------------------------------------
    res = {
        "definitions": {
            "eps": "eps = k_off * T_diss",
            "eps_full_ideal": EPS_FULL,
            "eps_levels": eps_levels,
            "reference": "full-window fit k_off_ref; H1/H4/error are relative to it",
            "invalid_label": "censored or |log(k_off_hat/k_off_ref)| > log 1.2",
            "within20": "|log(k_off_hat/k_off_ref)| <= log 1.2",
            "rules": RULES,
            "note": ("in-silico pre-run of PROSPECTIVE_VALIDATION_PLAN.md (J); "
                     "simulator calibrated to Arm S error-vs-eps curve; NOT a "
                     "substitute for the wet-lab study"),
            "systems": {s: 10.0 ** c for s, c in SYSTEMS},
            "H1_level": H1_LEVEL, "H4_level": H4_LEVEL,
            "routine_dissociation_s": T_ROUTINE,
        },
        "settings": {
            "sessions": args.sessions, "curves_per_system": args.curves_per_system,
            "n_curves_part1": int(df1.curve.nunique()),
            "k_on_log10_range": args.k_on_range,
            "k_off_scatter_log10": args.k_off_scatter,
            "rmax_range": args.rmax_range, "rel_noise": args.rel_noise,
            "noise_scatter": args.noise_scatter,
            "rel_noise_clip": [args.rel_noise_min, args.rel_noise_max],
            "p_misspec": args.p_misspec, "two_comp_share": args.two_comp_share,
            "sf_range": args.sf_range, "slow_ratio_range": args.slow_ratio_range,
            "p_strong_drift": args.p_strong_drift,
            "t_a": args.t_a, "n_base": args.n_base, "n_assoc": args.n_assoc,
            "n_diss": args.n_diss, "seed": args.seed,
        },
        "inputs": {"benchmark": args.benchmark, "gate_train": gate_train},
        "part1_ideal_reference": {
            "sessions": sess1, "pooled": pooled1,
            "summary": {
                "H1_share_pooled": h1_obs,
                "H1_wilson95_pooled": pooled1["H1"]["wilson95"],
                "H1_pass_sessions": pass_rate("H1", None),
                "H2_share_pooled": h2_obs,
                "H2_wilson95_pooled": pooled1["H2"]["wilson95"],
                "H2_pass_sessions": pass_rate("H2", None),
                "H3_auroc_pooled": pooled1["H3"]["auroc_rotation_mean"],
                "H3_auroc_bootstrap95_pooled": pooled1["H3"]["auroc_bootstrap95"],
                "H3_refit_auroc_pooled": pooled1["H3"]["refit_auroc_mean"],
                "H3_refit_ece_platt_pooled": pooled1["H3"]["refit_ece_platt_mean"],
                "H3_pass_sessions": pass_rate("H3", None),
                "H4_rho_pooled": h4_obs,
                "H4_bootstrap95_pooled": pooled1["H4"]["bootstrap95"],
                "H4_pass_sessions": pass_rate("H4", None),
                "all_expected_pass": bool(
                    pooled1["H1"]["decision"] == "pass"
                    and pooled1["H2"]["decision"] == "pass"
                    and pooled1["H3"]["decision"] == "pass"
                    and pooled1["H4"]["decision"] == "pass"),
            },
            "power": power,
        },
        "part2_capped_reference": capped,
        "curves_part1": curves1,
    }
    if not args.no_capped:
        res["curves_part2"] = curves2

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("[e29] wrote %s (%.1f MB)" % (args.out, os.path.getsize(args.out) / 1e6), flush=True)
    s = res["part1_ideal_reference"]["summary"]
    print("[e29] pooled: H1 %.3f  H2 %.3f  H3 %.3f  H4 %.3f  all_pass=%s"
          % (s["H1_share_pooled"], s["H2_share_pooled"], s["H3_auroc_pooled"],
             s["H4_rho_pooled"], s["all_expected_pass"]), flush=True)


if __name__ == "__main__":
    main()
