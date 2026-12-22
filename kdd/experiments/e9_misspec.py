#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Misspecification check: does the window-limited floor survive a wrong model?

The paper's claims are made inside the 1:1 Langmuir class, and a referee is
entitled to ask whether the floor is an artefact of that choice. This script
answers it the cheap way: generate curves that are deliberately NOT 1:1 (a fast
component plus a 30% slow component), then fit them with the 1:1 model anyway --
exactly the situation the instrument faces on real data -- and ask whether the
error still rises as the window shortens.

If the plateau moves up but the eps-dependence stays, the claim survives: the
window still sets the error, and misspecification adds an offset rather than
changing the mechanism.

Usage:
    python e9_misspec.py --reps 100 --rel-noise 0.03
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
from multiprocessing import Pool

_LIB = None


def _init(libdir):
    global _LIB
    d = os.path.abspath(libdir)
    if d not in sys.path:
        sys.path.insert(0, d)
    import ke03_lib
    _LIB = ke03_lib


def one(job):
    (params, conc, t_a, eps, n_points, sigma, seed, slow_frac, slow_ratio) = job
    L = _LIB
    rng = np.random.default_rng(seed)
    k_on, k_off, Rmax = float(np.exp(params[0])), float(np.exp(params[1])), float(params[2])
    T = eps / k_off
    C = len(conc)
    n_diss = int(round(n_points * 2.0 / 3.0))
    n_assoc = n_points - n_diss

    # two-component truth: fast (1:1) + a slow fraction.
    # Offsets are added once, outside the model, so both components share them.
    p_slow = params.copy()
    p_slow[1] = np.log(k_off / slow_ratio)
    p_slow[2] = Rmax * slow_frac
    p_slow[3:] = 0.0
    p_fast = params.copy()
    p_fast[2] = Rmax * (1.0 - slow_frac)
    p_fast[3:] = 0.0

    tgrids = []
    for _ in range(C):
        tgrids.append(np.concatenate([
            np.linspace(-10.0, t_a, n_assoc, endpoint=False),
            np.linspace(t_a, t_a + T, n_diss)]))

    fast = L.curves(p_fast, tgrids, conc, t_a)
    slow = L.curves(p_slow, tgrids, conc, t_a)
    ys = [f + s + params[3 + c] + rng.normal(0.0, sigma, size=f.shape)
          for c, (f, s) in enumerate(zip(fast, slow))]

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
    return dict(eps=eps, k_true=k_off, k_hat=k_hat,
                rel=abs(k_hat - k_off) / k_off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--eps", default="0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--n-cycles", type=int, default=8)
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--rel-noise", type=float, default=0.03)
    ap.add_argument("--slow-frac", type=float, default=0.3)
    ap.add_argument("--slow-ratio", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="e9_misspec.csv")
    args = ap.parse_args()

    _init(args.libdir)
    rng = np.random.default_rng(args.seed)
    conc = np.geomspace(1.562, 200.0, args.n_cycles)
    eps_levels = sorted(float(x) for x in args.eps.split(","))
    jobs = []
    for rep in range(args.reps):
        k_on = 10.0 ** rng.uniform(-6.5, -3.5)
        k_off = 10.0 ** rng.uniform(-3.7, -1.0)
        Rmax = float(rng.uniform(50, 500))
        offs = rng.normal(0, 0.2, args.n_cycles)
        params = np.concatenate([[np.log(k_on), np.log(k_off), Rmax], offs])
        sigma = args.rel_noise * Rmax
        seed = int(rng.integers(0, 2**31 - 1))
        for e in eps_levels:
            jobs.append((params, conc, args.t_a, e, args.n_points, sigma,
                         seed, args.slow_frac, args.slow_ratio))

    t0 = time.time()
    rows = [r for r in Pool(args.workers, initializer=_init,
                            initargs=(args.libdir,)).imap_unordered(one, jobs, 2)
            if r is not None]
    print(f"[mis] {len(rows)}/{len(jobs)} fits in {time.time()-t0:.0f}s")

    by = {}
    for r in rows:
        by.setdefault(r["eps"], []).append(r["rel"])
    print("[mis] 1:1 fit on two-component data")
    print(f"{'eps':>8} {'n':>5} {'median rel err':>16}")
    out = []
    for e in sorted(by):
        v = by[e]
        out.append(dict(eps=e, n=len(v), med=float(np.median(v))))
        print(f"{e:8g} {len(v):5d} {np.median(v):16.4f}")
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["eps", "n", "med"])
        w.writeheader(); w.writerows(out)
    print(f"[mis] wrote {args.out}")


if __name__ == "__main__":
    main()
