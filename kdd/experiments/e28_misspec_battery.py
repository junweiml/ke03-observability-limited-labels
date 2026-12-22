#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E28 - misspecification battery: two-component heterogeneity and baseline drift.

E9_misspec showed one wrong-model case (a 30% slow component, 8x slower off-rate).
This script widens the battery to ask whether the eps-dependence survives, and
what happens to the design rule, when the 1:1 model is wrong in other ways:

  * two-component truth, mild (15% slow, 4x) / base (30%, 8x) / severe (50%, 20x);
  * linear baseline drift during dissociation, positive (+10% of Rmax over the
    full window) or negative (-10%), fitted with the 1:1 model as-is.

For each scenario x eps level it reports the median relative error of the 1:1
fitted k_off, the blind/visible ratio (eps<1 vs eps>=1) and the eps* at which the
median crosses 5% and 3% (log-log interpolation, same rule as E12).

Usage:
    python e28_misspec_battery.py --reps 100 --workers 16
"""

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

SCEN = {
    "two_comp_mild": ("two_comp", 0.15, 4.0),
    "two_comp_base": ("two_comp", 0.30, 8.0),
    "two_comp_severe": ("two_comp", 0.50, 20.0),
    "drift_pos": ("drift", 0.01, 0.0),
    "drift_neg": ("drift", -0.01, 0.0),
}

_LIB = None


def _init(libdir):
    global _LIB
    d = os.path.abspath(libdir)
    if d not in sys.path:
        sys.path.insert(0, d)
    import ke03_lib
    _LIB = ke03_lib


def one(job):
    (scen, params, conc, t_a, eps, n_points, sigma, seed) = job
    L = _LIB
    kind, p1, p2 = SCEN[scen]
    rng = np.random.default_rng(seed)
    k_off = float(np.exp(params[1]))
    Rmax = float(params[2])
    T = eps / k_off
    C = len(conc)
    n_diss = int(round(n_points * 2.0 / 3.0))
    n_assoc = n_points - n_diss
    tgrids = []
    for _ in range(C):
        tgrids.append(np.concatenate([
            np.linspace(-10.0, t_a, n_assoc, endpoint=False),
            np.linspace(t_a, t_a + T, n_diss)]))

    if kind == "two_comp":
        slow_frac, slow_ratio = p1, p2
        p_slow = params.copy(); p_slow[1] = np.log(k_off / slow_ratio); p_slow[2] = Rmax * slow_frac
        p_fast = params.copy(); p_fast[2] = Rmax * (1.0 - slow_frac)
        fast = L.curves(p_fast, tgrids, conc, t_a)
        slow = L.curves(p_slow, tgrids, conc, t_a)
        ys = [f + s + params[3 + c] + rng.normal(0.0, sigma, size=f.shape)
              for c, (f, s) in enumerate(zip(fast, slow))]
    else:
        drift_frac = p1
        clean = L.curves(params, tgrids, conc, t_a)
        ys = []
        for c, y0 in enumerate(clean):
            t = tgrids[c]
            drift = drift_frac * Rmax * np.maximum(t - t_a, 0.0) / T
            ys.append(y0 + drift + rng.normal(0.0, sigma, size=y0.shape))

    p0 = params.copy()
    p0[0] += rng.normal(0, 0.2); p0[1] += rng.normal(0, 0.2)
    p0[2] *= rng.uniform(0.8, 1.2)
    LB, UB = L.make_bounds(C, rmax_max=2.0e3); LB[2] = 1.0
    try:
        res = L.fit(tgrids, ys, conc, t_a, p0, LB, UB, max_nfev=1500)
    except Exception:
        return None
    if not np.all(np.isfinite(res.x)):
        return None
    k_hat = float(np.exp(res.x[1]))
    return dict(scen=scen, eps=eps, k_true=k_off, k_hat=k_hat,
                rel=abs(k_hat - k_off) / k_off)


def crossing(eps_levels, meds, target):
    xs = np.asarray(eps_levels, float)
    ys = np.asarray(meds, float)
    above = np.where(ys <= target)[0]
    if len(above) == 0:
        return None
    j = int(above[0])
    if j == 0:
        return float(xs[0])
    x0, x1 = np.log(xs[j - 1]), np.log(xs[j])
    y0, y1 = np.log(ys[j - 1]), np.log(ys[j])
    if y0 == y1:
        return float(xs[j])
    xt = x0 + (np.log(target) - y0) * (x1 - x0) / (y1 - y0)
    return float(np.exp(xt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--eps", default="0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--n-cycles", type=int, default=8)
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--rel-noise", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="e28_misspec_battery.json")
    ap.add_argument("--csv", default="e28_misspec_battery.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    conc = np.geomspace(1.562, 200.0, args.n_cycles)
    eps_levels = sorted(float(x) for x in args.eps.split(","))
    base_jobs = []
    for rep in range(args.reps):
        k_on = 10.0 ** rng.uniform(-6.5, -3.5)
        k_off = 10.0 ** rng.uniform(-3.7, -1.0)
        Rmax = float(rng.uniform(50, 500))
        offs = rng.normal(0, 0.2, args.n_cycles)
        params = np.concatenate([[np.log(k_on), np.log(k_off), Rmax], offs])
        sigma = args.rel_noise * Rmax
        seed = int(rng.integers(0, 2 ** 31 - 1))
        base_jobs.append((params, conc, args.t_a, eps_levels, args.n_points, sigma, seed))

    jobs = []
    for scen in SCEN:
        for (params, cc, t_a, el, npnt, sigma, seed) in base_jobs:
            for e in el:
                jobs.append((scen, params, cc, t_a, e, npnt, sigma, seed))
    print("[e28] %d fits (%d scenarios x %d reps x %d eps)" % (len(jobs), len(SCEN), args.reps, len(eps_levels)))

    t0 = time.time()
    rows = [r for r in Pool(args.workers, initializer=_init, initargs=(args.libdir,))
            .imap_unordered(one, jobs, 8) if r is not None]
    print("[e28] %d/%d fits in %.0f s" % (len(rows), len(jobs), time.time() - t0))

    by = {}
    for r in rows:
        by.setdefault(r["scen"], {}).setdefault(r["eps"], []).append(r["rel"])

    out = {"definitions": {
        "rel": "|k_hat - k_true| / k_true",
        "ratio": "median rel over eps<1 divided by median rel over eps>=1",
        "eps_star": "eps at which median rel crosses 5% or 3% (log-log interpolation, as E12)"},
        "settings": {"reps": args.reps, "eps_levels": eps_levels, "rel_noise": args.rel_noise,
                     "n_points": args.n_points, "n_cycles": args.n_cycles,
                     "scenarios": {k: {"kind": v[0], "p1": v[1], "p2": v[2]} for k, v in SCEN.items()}},
        "scenarios": {}}

    csv_rows = []
    for scen in SCEN:
        meds, per_eps = [], {}
        for e in eps_levels:
            v = by.get(scen, {}).get(e, [])
            med = float(np.median(v)) if v else float("nan")
            meds.append(med)
            per_eps[str(e)] = {"n": len(v), "median_rel": med,
                               "q25": float(np.percentile(v, 25)) if v else None,
                               "q75": float(np.percentile(v, 75)) if v else None,
                               "share_rel_gt_0.9": float(np.mean(np.asarray(v) > 0.9)) if v else None}
            csv_rows.append({"scenario": scen, "eps": e, "n": len(v), "median_rel": med})
        blind = [r["rel"] for e in eps_levels if e < 1 for r in rows if r["scen"] == scen and r["eps"] == e]
        visible = [r["rel"] for e in eps_levels if e >= 1 for r in rows if r["scen"] == scen and r["eps"] == e]
        ratio = float(np.median(blind) / np.median(visible)) if blind and visible else float("nan")
        best_i = int(np.argmin(meds))
        out["scenarios"][scen] = {
            "per_eps": per_eps, "ratio_blind_visible": ratio,
            "eps_star_5pct": crossing(eps_levels, meds, 0.05),
            "eps_star_3pct": crossing(eps_levels, meds, 0.03),
            "min_median_rel": float(meds[best_i]),
            "eps_at_min": float(eps_levels[best_i]),
            "ratio_eps_0.1_to_min": float(meds[eps_levels.index(0.1)] / meds[best_i])
            if 0.1 in eps_levels and meds[best_i] > 0 else None,
            "median_rel_at_eps_0.2": per_eps["0.2"]["median_rel"],
            "median_rel_at_eps_5": per_eps["5.0"]["median_rel"],
            "share_rel_gt_0.9_at_eps_0.01": per_eps["0.01"]["share_rel_gt_0.9"]}
        print("[e28] %-15s ratio %.2f  eps*(5%%) %s  eps*(3%%) %s  med@0.2 %.3f  med@5 %.3f"
              % (scen, ratio,
                 ("%.2f" % out["scenarios"][scen]["eps_star_5pct"]) if out["scenarios"][scen]["eps_star_5pct"] else "none",
                 ("%.2f" % out["scenarios"][scen]["eps_star_3pct"]) if out["scenarios"][scen]["eps_star_3pct"] else "none",
                 out["scenarios"][scen]["median_rel_at_eps_0.2"],
                 out["scenarios"][scen]["median_rel_at_eps_5"]))

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    with open(args.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["scenario", "eps", "n", "median_rel"])
        w.writeheader(); w.writerows(csv_rows)
    print("[e28] wrote %s and %s" % (args.out, args.csv))


if __name__ == "__main__":
    main()
