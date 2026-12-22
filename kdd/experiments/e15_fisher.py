#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E15 - closed-form Fisher information for the dissociation window.

The mechanism behind the benchmark is elementary but worth writing down
exactly.  For a dissociation trace R(t) = R0 exp(-k t) + c observed on
[0, T_diss], with u = t / T_diss and eps = k T_diss:

  * the per-point Fisher information for log k is proportional to
        g(eps, u) = eps^2 u^2 exp(-2 eps u) / sigma^2,
    which is maximised at eps = 1 (g(eps) = eps^2 exp(-2 eps));
  * integrated over the window, with no nuisance parameter,
        G(eps) = 1/4 - (2 eps^2 + 2 eps + 1) exp(-2 eps) / 4,  G(inf) = 1/4;
  * profiling out the amplitude R0 (offset known) gives
        W3(eps) = G(eps) - J1(eps)^2 / eps,  J1 = 1 - (1 + eps) exp(-eps);
  * profiling out both R0 and a free offset gives the small-eps expansion
        W2(eps) = eps^5 / 720 + O(eps^6),
    i.e. the cost of a short window is fifth order, not second.

This script evaluates the closed forms, computes the same information by a
numerical 3x3 Fisher matrix (central differences of the model), checks that the
two agree, and tabulates the variance and 95% CI-width ratios relative to a
full window.  It needs numpy only and no raw data.

Usage:
    python e15_fisher.py --out e15_fisher.json
"""

import argparse
import json

import numpy as np


def G(u):
    u = np.asarray(u, float)
    return 0.25 - (2 * u ** 2 + 2 * u + 1) * np.exp(-2 * u) / 4.0


def W3(u):
    u = np.asarray(u, float)
    J1 = 1.0 - (1.0 + u) * np.exp(-u)
    return G(u) - J1 ** 2 / u


def W2(u):
    u_in = np.asarray(u, float)
    scalar = u_in.ndim == 0
    u = np.atleast_1d(u_in)
    # series for small u, closed form otherwise (the closed form cancels badly)
    small = u < 0.15
    out = np.empty_like(u)
    us = u[small]
    out[small] = us ** 5 * (109 * us ** 2 - 210 * us + 210) / 151200.0
    ub = u[~small]
    if len(ub):
        Gb = 0.25 - (2 * ub ** 2 + 2 * ub + 1) * np.exp(-2 * ub) / 4.0
        K = (1 - np.exp(-2 * ub)) / 2.0
        H = (np.exp(2 * ub) - 1 - 2 * ub) * np.exp(-2 * ub) / 4.0
        J1 = 1 - (1 + ub) * np.exp(-ub)
        b = np.vstack([-H, -J1]).T
        C = np.empty((len(ub), 2, 2))
        C[:, 0, 0] = K
        C[:, 0, 1] = C[:, 1, 0] = 1 - np.exp(-ub)
        C[:, 1, 1] = ub
        out[~small] = Gb - np.einsum("ni,nij,nj->n", b, np.linalg.inv(C), b)
    return float(out[0]) if scalar else out


def fim_numeric(eps, known=(), n=200, k=1e-3, R0=100.0, c0=2.0, sigma=1.0):
    """Numerical Fisher information for log k with some nuisances fixed.

    known: subset of {"R0", "offset"} that is known (not estimated).
    Returns the variance of log k (inverse of the log k diagonal of F^-1).
    """
    T = eps / k
    t = np.linspace(0.0, T, n)
    e = np.exp(-k * t)
    cols = [-R0 * k * t * e]          # d/d log k
    if "R0" not in known:
        cols.append(e)                # d/d R0
    if "offset" not in known:
        cols.append(np.ones(n))       # d/d offset
    J = np.column_stack(cols) / sigma
    F = J.T @ J
    return float(np.linalg.inv(F)[0, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="e15_fisher.json")
    args = ap.parse_args()

    grid = np.array([0.008, 0.02, 0.04, 0.08, 0.2, 0.5, 1.0, 2.0, 5.0])
    out = {"kernel": {"form": "eps^2 exp(-2 eps)",
                      "argmax": 1.0,
                      "g_at_1": float(np.exp(-2.0))},
           "closed_form_checks": {},
           "tables": {}}

    # 1) closed form vs numerical FIM at a few eps values
    checks = []
    for eps in [0.02, 0.08, 0.2, 1.0, 2.0]:
        vG = fim_numeric(eps, known=("R0", "offset"))
        vQ = fim_numeric(eps, known=("offset",))
        vW2 = fim_numeric(eps)
        # Information scales as G(eps)/eps at fixed n (T = eps/k); compare
        # (eps / variance) ratios, normalised to eps = 1.
        checks.append({
            "eps": eps,
            "G_closed": float(G(eps) / G(1.0)),
            "G_numeric_rel": float((eps / vG) / (1.0 / fim_numeric(1.0, known=("R0", "offset")))),
            "Q_numeric_rel": float((eps / vQ) / (1.0 / fim_numeric(1.0, known=("offset",)))),
            "W2_closed": float(W2(eps) / W2(1.0)),
            "W2_numeric_rel": float((eps / vW2) / (1.0 / fim_numeric(1.0))),
        })
    out["closed_form_checks"] = checks
    print("[e15] closed-form vs numerical FIM (normalised to eps=1)")
    for r in checks:
        print(f"  eps={r['eps']:<5} G {r['G_closed']:.6g}/{r['G_numeric_rel']:.6g} "
              f"Q(num) {r['Q_numeric_rel']:.6g} "
              f"W2 {r['W2_closed']:.6g}/{r['W2_numeric_rel']:.6g}")

    # 2) variance and CI-width ratios relative to eps_full
    for eps_full in (0.08, 2.0):
        rows = []
        for f in (1.0, 0.75, 0.5, 0.25, 0.1):
            eps = f * eps_full
            row = {"frac": f, "eps": eps,
                   "var_ratio_G": float(f * G(eps_full) / G(eps)),
                   "var_ratio_Q_numeric": float(fim_numeric(eps, known=("offset",)) / fim_numeric(eps_full, known=("offset",))),
                   "var_ratio_W2": float(f * W2(eps_full) / W2(eps)),
                   "var_ratio_W2_numeric": float(fim_numeric(eps) / fim_numeric(eps_full)),
                   "ci_ratio_G": float(np.sqrt(f * G(eps_full) / G(eps))),
                   "ci_ratio_W2_numeric": float(np.sqrt(fim_numeric(eps) / fim_numeric(eps_full)))}
            rows.append(row)
        out["tables"][f"{eps_full}"] = rows
        print(f"\n[e15] variance / CI-width ratios relative to eps_full={eps_full}")
        for r in rows:
            print(f"  frac {r['frac']:4.2f}  eps {r['eps']:.4f}  "
                  f"Var ratio G {r['var_ratio_G']:.2f}  Q {r['var_ratio_Q_numeric']:.2f}  "
                  f"W2 {r['var_ratio_W2']:.1f} (num {r['var_ratio_W2_numeric']:.1f})  "
                  f"CI ratio G {r['ci_ratio_G']:.2f}  W2 {r['ci_ratio_W2_numeric']:.2f}")

    # 3) consistency check against the T200 anchor (observed ladder from E8/D1)
    eps_full = 0.07966757076
    obs = {1.0: 1.0, 0.5: 0.012690 / 0.007970, 0.25: 0.021900 / 0.007970, 0.1: 0.068300 / 0.007970}
    rows = []
    for f, o in obs.items():
        eps = f * eps_full
        rows.append({"frac": f, "eps": eps, "observed_ci_ratio": float(o),
                     "predicted_ci_ratio_G": float(np.sqrt(f * G(eps_full) / G(eps))),
                     "predicted_ci_ratio_W2": float(np.sqrt(fim_numeric(eps) / fim_numeric(eps_full)))})
    out["t200_consistency"] = {
        "eps_full": eps_full,
        "note": "observed CI-width ratios from the T200 truncation ladder (E2/E8); "
                "the T200 chain is a tail truncation (association phase intact), so "
                "the pinned-amplitude G prediction is a consistency check, not a "
                "confirmation of the pure-dissociation premise",
        "rows": rows,
    }
    print("\n[e15] T200 consistency check (observed vs pinned-amplitude G vs free-amplitude W2)")
    for r in rows:
        print(f"  frac {r['frac']:4.2f}  observed {r['observed_ci_ratio']:.2f}  "
              f"G {r['predicted_ci_ratio_G']:.2f}  W2 {r['predicted_ci_ratio_W2']:.2f}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[e15] wrote {args.out}")


if __name__ == "__main__":
    main()
