#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E9 (revised) - estimator-family sweep.

WHY THIS REPLACES THE CAPACITY SWEEP
------------------------------------
A regressor trained on curves can at best reproduce the maximum-likelihood fit,
because that fit *is* the label. Training a network to approach the MLE therefore
measures engineering, not information. What the paper actually claims is that the
error has a floor set by the window, independent of who estimates it.

So instead of one learner at many sizes, we take a FAMILY of estimators that use
the same curves and differ in sophistication, and ask whether their errors
converge to the same level once the window is long. If they do, the floor is a
property of the information, not of a particular estimator.

Estimators (all use only the recorded decay and T_diss):
  mle        1:1 global least-squares fit  (the label itself; read from CSV)
  loglin     log-linear regression over the whole decay
  twopoint   k = -ln(R(T)/R(0)) / T, median over usable cycles
  init       initial-rate estimate: slope of the first 10% of the decay / R(0)

Usage:
    python e9_estimators.py --npz main_curves.npz --csv main_records.csv
"""

import argparse
import csv
import numpy as np

EDGES = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]
NAMES = ["[0,.03)", "[.03,.1)", "[.1,.3)", "[.3,1)", "[1,3)", "[3,10)", ">=10"]


def binof(e):
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        if lo <= e < hi:
            return i
    return len(NAMES) - 1


def estimates(X, T, S, t_a, R0=None):
    """Return a dict of estimator name -> array of k_off estimates.

    If R0 (the true dissociation-start amplitude per cycle) is supplied, two
    oracle estimators are added. They remove the R0-k_off confounding of
    equation (2) but add no information about the decay shape, so the difference
    between them and their data-driven counterparts is a direct measurement of
    what the confound costs. This is the E10 ablation.
    """
    N, C, P = X.shape
    n_diss = int(round(P * 2.0 / 3.0))
    n_assoc = P - n_diss
    names = ["loglin", "twopoint", "init"]
    if R0 is not None:
        names += ["oracle_twopoint"]
    out = {k: np.full(N, np.nan) for k in names}

    for n in range(N):
        t = np.concatenate([np.linspace(-10.0, t_a, n_assoc, endpoint=False),
                            np.linspace(t_a, t_a + float(T[n]), n_diss)])
        m = t >= t_a
        if m.sum() < 4:
            continue
        u = (t[m] - t_a) / max(float(T[n]), 1e-9)
        sig = float(S[n])
        acc = {k: [] for k in names}
        for c in range(C):
            y = X[n, c, m].astype(np.float64)
            if np.abs(y).max() < 3.0 * sig:
                continue
            good = np.abs(y) > 2.0 * sig
            if good.sum() < 4:
                continue

            # log-linear over the whole decay
            sl = np.polyfit(u[good], np.log(np.abs(y[good])), 1)[0]
            acc["loglin"].append(-sl / float(T[n]))

            # two-point
            i0 = 0
            i1 = int(np.where(good)[0][-1])
            if i1 > i0:
                r = max(abs(y[i1] / y[i0]), 1e-9)
                acc["twopoint"].append(-np.log(r) / (float(T[n]) * (u[i1] - u[i0])))

            # initial rate: linear fit on the first 10% of the decay
            k = u <= 0.1
            if k.sum() >= 3 and abs(y[0]) > 3 * sig:
                s0 = np.polyfit(u[k] * float(T[n]), y[k], 1)[0]
                acc["init"].append(max(-s0 / y[0], 1e-8))

            # E10: same two-point rule, but R(0) taken from the generator
            if R0 is not None and i1 > i0 and abs(R0[n, c]) > 1e-9:
                r = max(abs(y[i1]) / abs(float(R0[n, c])), 1e-9)
                acc["oracle_twopoint"].append(
                    -np.log(r) / (float(T[n]) * u[i1]))

        for k_, v in acc.items():
            if v:
                out[k_][n] = float(np.median(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--csv", default="main_records.csv")
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--oracle-r0", action="store_true",
                    help="E10 ablation: add the two-point rule with the true R0 (oracle)")
    ap.add_argument("--out", default="e9_estimators.csv")
    args = ap.parse_args()

    d = np.load(args.npz)
    X, T, S = d["X"], d["T_diss"], d["sigma"]
    eps, k_true = d["eps"], d["k_off_true"]

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    k_mle = np.array([float(r["k_off_hat"]) for r in rows])

    est = estimates(X, T, S, args.t_a, R0=d["R0"] if args.oracle_r0 else None)
    est["mle"] = k_mle
    cols = ["mle", "loglin", "twopoint", "init"]
    if args.oracle_r0:
        cols.append("oracle_twopoint")

    print(f"[est] {len(eps)} records\n")
    table = []
    header = f"{'eps bin':<10}" + "".join(f"{k:>11}" for k in cols)
    print(header)
    for i, name in enumerate(NAMES):
        m = np.array([binof(e) == i for e in eps])
        line = f"{name:<10}"
        row = {"eps_bin": name, "n": int(m.sum())}
        for k in cols:
            v = est[k][m]
            v = v[np.isfinite(v) & (v > 0)]
            rel = np.abs(v - k_true[m][np.isfinite(est[k][m]) & (est[k][m] > 0)]) / \
                k_true[m][np.isfinite(est[k][m]) & (est[k][m] > 0)]
            med = float(np.median(rel)) if len(rel) else float("nan")
            row[k] = med
            line += f"{med:>11.4f}" if np.isfinite(med) else f"{'-':>11}"
        for k in cols:
            v = est[k][m]
            ok = np.isfinite(v) & (v > 0)
            lg = np.abs(np.log10(v[ok] / k_true[m][ok]))
            row[k + "_log"] = float(np.median(lg)) if len(lg) else float("nan")
        print(line)
        table.append(row)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print(f"\n[est] wrote {args.out}")

    # the claim we want to test: do the estimates converge as eps grows?
    last = table[-1]
    spread = [last[k] for k in ["mle", "loglin", "twopoint", "init"] if np.isfinite(last[k])]
    print(f"[est] at the largest windows, estimator spread = "
          f"{max(spread)/min(spread):.2f}x  ({', '.join(f'{x:.3f}' for x in spread)})")
    first = table[0]
    spread0 = [first[k] for k in ["mle", "loglin", "twopoint", "init"] if np.isfinite(first[k])]
    if spread0:
        print(f"[est] at the smallest windows, estimator spread = "
              f"{max(spread0)/min(spread0):.2f}x  ({', '.join(f'{x:.3f}' for x in spread0)})")


if __name__ == "__main__":
    main()
