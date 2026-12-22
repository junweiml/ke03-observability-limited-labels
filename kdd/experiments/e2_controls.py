#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Controls on the real T200 recording (KDD 2027, KE-03).

Two artefacts claimed in the paper were, until now, only present in the Chinese
manuscript and had no JSON of their own:

  * the point-count control  (``thinning 8206 -> 2987 points per cycle`` gives
    1.6654x, against a predicted sqrt(N0/N1) = 1.6575);
  * the misfit diagnostics   (lag-1 residual autocorrelation 0.993,
    max|e| = 12.1684 RU, model-independent tail slope 5.761e-4 -> 1.193e-4 /s
    on the highest-concentration cycle).

This script regenerates both and writes a single JSON.  It is deliberately
written so that the *prediction comes first*: the point-count ratio is compared
against sqrt(N0/N1), which is what independent noise requires, rather than being
reported as a bare number.

Needs: numpy, scipy, and the raw T200 file (rawdata/Example T200 Chip 1
Channel 2.txt, from Zenodo 7998652, CC-BY-4.0).  The file ships with the
package, so the default --raw resolves to it relative to this script.

Usage:
    python e2_controls.py --which both --target-points 2987
"""

import argparse
import json
import os
import sys

import numpy as np


def load_lib(libdir):
    libdir = os.path.abspath(libdir)
    if libdir not in sys.path:
        sys.path.insert(0, libdir)
    import ke03_lib  # noqa: E402
    return ke03_lib


def tail_slope(t, y, t_a, T, offset):
    """Model-independent log-slope of the dissociation tail over [t_a, t_a+T]."""
    m = (t >= t_a) & (t <= t_a + T)
    if m.sum() < 10:
        return float("nan")
    yy = np.log(np.maximum(y[m] - offset, 1e-9))
    return float(np.polyfit(t[m] - t_a, yy, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--raw", default=None, help="path to the T200 txt file")
    ap.add_argument("--which", choices=["pointcount", "residuals", "both"], default="both")
    ap.add_argument("--target-points", type=int, default=2987,
                    help="points per cycle after thinning (the paper thins each "
                         "cycle from ~8205 to 2987, not the 8-cycle total)")
    ap.add_argument("--out", default="e2_controls.json")
    args = ap.parse_args()

    if args.raw is None:
        here = os.path.dirname(os.path.abspath(__file__))
        args.raw = os.path.join(here, "..", "..", "rawdata",
                                "Example T200 Chip 1 Channel 2.txt")
    if not os.path.isfile(args.raw):
        ap.error("T200 raw file not found: %s (pass --raw PATH)" % args.raw)

    L = load_lib(args.libdir)
    t_list, y_list, conc, t_a, T_END = L.load_t200(args.raw)
    n_full = int(sum(len(t) for t in t_list))
    print(f"[ctrl] {len(t_list)} cycles, {n_full} points, t_a={t_a}s, t_end={T_END:.1f}s")

    out = {"n_points_full": n_full, "t_a": t_a, "t_end": T_END}

    # ---- full-window fit ------------------------------------------------
    p0 = np.concatenate([[np.log(3.02e-5), np.log(1.329e-4), 136.65],
                         np.zeros(len(t_list))])
    LB, UB = L.make_bounds(len(t_list))
    res = L.fit(t_list, y_list, conc, t_a, p0, LB, UB)
    base = L.profile_ci_koff(res, t_list, y_list, conc, t_a)
    out["full"] = dict(k_off=float(np.exp(res.x[1])), rmax=float(res.x[2]),
                       ci_width=base["width_nat"], censored=base["censored"])
    print(f"[ctrl] full window: k_off={np.exp(res.x[1]):.4e}  "
          f"CI={base['width_nat']:.5f}  censored={base['censored']}")

    # ---- point-count control -------------------------------------------
    if args.which in ("pointcount", "both"):
        # exact-count thinning: evenly spaced indices per cycle, so the target
        # count is actually reached (a stride would not hit 2987 exactly).
        n_per = max(10, int(args.target_points))
        t_thin, y_thin = [], []
        for t, y in zip(t_list, y_list):
            k = min(len(t), n_per)
            idx = np.unique(np.linspace(0, len(t) - 1, k).astype(int))
            t_thin.append(t[idx])
            y_thin.append(y[idx])
        n_thin = int(sum(len(t) for t in t_thin))

        p1 = res.x.copy()
        res2 = L.fit(t_thin, y_thin, conc, t_a, p1, LB, UB)
        base2 = L.profile_ci_koff(res2, t_thin, y_thin, conc, t_a)

        predicted = float(np.sqrt(n_full / n_thin))
        observed = float(base2["width_nat"] / base["width_nat"])
        out["pointcount"] = dict(
            n_full=n_full, n_thin=n_thin, per_cycle=n_per,
            n_full_per_cycle=n_full // len(t_list),
            n_thin_per_cycle=n_thin // len(t_list),
            ci_full=base["width_nat"], ci_thin=base2["width_nat"],
            ratio_observed=observed,
            ratio_predicted_independent_noise=predicted,
            rel_deviation=float(observed / predicted - 1.0),
            logvar_vs_logn_slope=float(
                np.log(base2["width_nat"] ** 2 / base["width_nat"] ** 2)
                / np.log(n_thin / n_full)),
        )
        print(f"[ctrl] thinning {n_full} -> {n_thin} ({n_per} per cycle)")
        print(f"[ctrl]   CI ratio observed   = {observed:.4f}")
        print(f"[ctrl]   CI ratio predicted  = {predicted:.4f}  (sqrt(N0/N1))")
        print(f"[ctrl]   relative deviation  = {out['pointcount']['rel_deviation']*100:+.3f}%")
        if abs(out["pointcount"]["rel_deviation"]) < 0.02:
            print("[ctrl]   -> behaves as the sampling-count identity: it measures the")
            print("[ctrl]      point-count effect and CANNOT attribute window vs points.")
        else:
            print("[ctrl]   -> does NOT match the identity; the attribution argument in")
            print("[ctrl]      the paper must be re-examined before submission.")

    # ---- misfit diagnostics --------------------------------------------
    if args.which in ("residuals", "both"):
        r = res.fun
        lag1 = float(np.corrcoef(r[:-1], r[1:])[0, 1])
        maxe = float(np.abs(r).max())
        slopes = {}
        slopes_hi = {}
        c_hi = int(np.argmax(conc))          # highest-concentration cycle (C=200)
        for T in (60.0, 180.0, T_END - t_a):
            s = []
            for c, (t, y) in enumerate(zip(t_list, y_list)):
                s.append(tail_slope(t, y, t_a, T, res.x[3 + c]))
            slopes[f"{T:.1f}s"] = float(np.median(s))
            # the two numbers quoted in the paper (5.76e-4 -> 1.19e-4 /s) are
            # the raw-signal slope of the highest-concentration cycle
            slopes_hi[f"{T:.1f}s"] = float(tail_slope(t_list[c_hi], y_list[c_hi],
                                                      t_a, T, 0.0))
        out["residuals"] = dict(
            lag1_autocorr=lag1, max_abs_residual_RU=maxe,
            rmax=float(res.x[2]), max_residual_frac_rmax=float(maxe / res.x[2]),
            tail_log_slope_per_s=slopes,
            tail_log_slope_per_s_highest_conc_raw=slopes_hi,
            highest_conc_cycle=int(c_hi),
            highest_conc_uM=float(conc[c_hi]),
        )
        print(f"[ctrl] residuals: lag1={lag1:.3f}  max|e|={maxe:.2f} RU "
              f"({maxe/res.x[2]*100:.1f}% of Rmax)")
        for k, v in slopes.items():
            print(f"[ctrl]   tail log-slope, median over cycles, window {k}: {v:.3e} /s")
        for k, v in slopes_hi.items():
            print(f"[ctrl]   tail log-slope, highest-conc cycle raw, window {k}: {v:.3e} /s")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[ctrl] wrote {args.out}")


if __name__ == "__main__":
    main()
