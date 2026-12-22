#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E9 - controlled generation of window-limited sensorgrams (KDD 2027, KE-03).

WHY THIS SCRIPT EXISTS
----------------------
The published benchmark annotates *real* recordings, so the observation window
cannot be varied independently of everything else. To make a causal statement
("the error floor is set by the window, not by model capacity") we need a grid
where the window is the controlled variable and the ground truth is known.

DESIGN DECISIONS (each one removes a specific confound)
-------------------------------------------------------
1. eps is controlled exactly: T_diss = eps / k_off. eps is an input of the
   experiment, not an outcome.
2. PAIRED design: each replicate draws ONE set of physical parameters and ONE
   noise realisation, then renders it at every eps level. Without pairing, a
   cap on T_diss would silently drop low-k_off cases at large eps and make eps
   correlate with k_off. Pairing also enables paired tests across levels.
3. Number of points per cycle is FIXED across eps. Otherwise a longer window
   automatically buys more samples and the span effect is confounded with the
   sampling-density effect. The ML model therefore receives a normalised time
   grid u in [0,1] plus the scalar log T_diss.
4. The label is the FIT output, not the generating parameter. That is what an
   instrument reports, and it is what every downstream model is trained on.
5. Theory uses fim_weighted (Delta-t weights = per-unit sampling density),
   never fim_full, so the information number does not move when grids densify.

UNITS
-----
Concentrations in nM, k_on in 1/(nM*s), k_off in 1/s, responses in RU.
These are the units of ke03_lib (T200 fit: k_on ~ 3e-5 1/(nM*s) = 3e5 1/(M*s)).

OUTPUT
------
  --out  CSV, one row per simulated record (analysis side)
  --npz  curve tensor + oracle R0 (learning side, consumed by e9_train.py)
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
from multiprocessing import Pool

T_DISS_CAP = 5.0e4  # s; safety net, should not trigger under the defaults


def load_lib(libdir):
    libdir = os.path.abspath(libdir)
    if libdir not in sys.path:
        sys.path.insert(0, libdir)
    import ke03_lib  # noqa: E402
    return ke03_lib


_LIB = None


def _init_worker(libdir):
    """Modules are not picklable on Windows/spawn, so each worker loads its own."""
    global _LIB
    _LIB = load_lib(libdir)


def one_record(job):
    """Render -> add paired noise -> fit -> Fisher. Returns a dict or None."""
    (params, conc, t_a, eps_target, n_points, sigma,
     noise_seed, dt_ref, max_nfev, rep_id) = job
    L = _LIB
    rng = np.random.default_rng(noise_seed)
    t0 = time.time()

    k_on = float(np.exp(params[0]))
    k_off = float(np.exp(params[1]))
    Rmax = float(params[2])
    T_diss = eps_target / k_off
    n_cycles = len(conc)
    t_base = 10.0  # baseline before injection

    tgrids, weights = [], []
    n_diss = int(round(n_points * 2.0 / 3.0))
    n_assoc = n_points - n_diss
    for _ in range(n_cycles):
        # Split the budget explicitly: the decay must always be sampled with the
        # same number of points, otherwise a short window contains almost no
        # dissociation samples (eps=0.01 with a 300-point global grid leaves ~7)
        # and the regressor is starved rather than information-limited.
        t = np.concatenate([
            np.linspace(-t_base, t_a, n_assoc, endpoint=False),
            np.linspace(t_a, t_a + T_diss, n_diss),
        ])
        tgrids.append(t)
        weights.append(np.gradient(t))

    clean = L.curves(params, tgrids, conc, t_a)
    ys = [c + rng.normal(0.0, sigma, size=c.shape) for c in clean]

    # --- fit exactly as the instrument pipeline would ---------------------
    p0 = params.copy()
    p0[0] += rng.normal(0.0, 0.3)
    p0[1] += rng.normal(0.0, 0.3)
    p0[2] *= rng.uniform(0.8, 1.2)
    p0[3:] += rng.normal(0.0, 0.05, size=n_cycles)
    LB, UB = L.make_bounds(n_cycles, rmax_max=2.0e3)
    LB[2] = 1.0
    try:
        res = L.fit(tgrids, ys, conc, t_a, p0, LB, UB, max_nfev=max_nfev)
    except Exception:
        return None
    if not np.all(np.isfinite(res.x)):
        return None

    k_off_hat = float(np.exp(res.x[1]))
    k_on_hat = float(np.exp(res.x[0]))
    # cheap analogue of the real data's censoring: a fit resting on a bound
    # means the interval would not have closed either.
    at_bound = bool(res.x[1] <= LB[1] + 1e-3 or res.x[1] >= UB[1] - 1e-3)

    try:
        _, _, v_kk = L.fim_weighted(res.x, tgrids, conc, t_a, weights)
        ci_log = L.ci_from_variance(v_kk, sigma=sigma, dt_ref=dt_ref)
    except Exception:
        v_kk, ci_log = float("nan"), float("nan")

    # dissociation-start amplitude per cycle: the oracle feature for E10
    lam = k_on * conc + k_off
    Req = Rmax * k_on * conc / lam
    R0 = Req * (1.0 - np.exp(-lam * t_a)) + params[3:]

    return dict(
        _curve=np.stack(ys).astype(np.float32),
        _r0=np.asarray(R0, dtype=np.float32),
        rep_id=rep_id,
        eps_target=float(eps_target),
        T_diss=float(T_diss),
        k_on_true=k_on, k_off_true=k_off, rmax_true=Rmax,
        k_on_hat=k_on_hat, k_off_hat=k_off_hat, rmax_hat=float(res.x[2]),
        eps_hat=k_off_hat * T_diss,
        rel_err=abs(k_off_hat - k_off) / k_off,
        log_err=float(np.log(k_off_hat / k_off)),
        decay_frac=float(1.0 - np.exp(-eps_target)),
        sigma_used=float(sigma), rel_noise=float(sigma / Rmax),
        n_points=int(n_points), n_cycles=int(n_cycles),
        fim_var_w=float(v_kk), ci95_log_pred=float(ci_log),
        at_bound=at_bound,
        rss=float(res.cost * 2.0), nfev=int(res.nfev),
        seconds=float(time.time() - t0),
    )


def build_jobs(args, eps_levels):
    """Paired replicates: one parameter draw + one noise seed per replicate."""
    rng = np.random.default_rng(args.seed)
    conc = np.geomspace(args.c_lo, args.c_hi, args.n_cycles)
    jobs, skipped = [], 0
    k_on_lo, k_on_hi = args.k_on_range
    k_off_lo, k_off_hi = args.k_off_range

    for rep in range(args.reps):
        k_on = 10.0 ** rng.uniform(k_on_lo, k_on_hi)
        k_off = 10.0 ** rng.uniform(k_off_lo, k_off_hi)
        Rmax = float(rng.uniform(50.0, 500.0))
        offsets = rng.normal(0.0, 0.2, size=args.n_cycles)
        params = np.concatenate([[np.log(k_on), np.log(k_off), Rmax], offsets])
        sigma = args.rel_noise * Rmax
        noise_seed = int(rng.integers(0, 2 ** 31 - 1))

        if max(eps_levels) / k_off > T_DISS_CAP:
            skipped += 1  # drop the WHOLE replicate, keeping the design paired
            continue
        for eps in eps_levels:
            jobs.append((params, conc, args.t_a, eps, args.n_points,
                         sigma, noise_seed, args.dt_ref, args.max_nfev, rep))
    if skipped:
        print(f"[e9] skipped {skipped}/{args.reps} replicates "
              f"(T_diss > {T_DISS_CAP:g}s)")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--out", default="main_records.csv")
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--reps", type=int, default=200, help="paired replicates")
    ap.add_argument("--eps", default="0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--n-cycles", type=int, default=8)
    ap.add_argument("--c-lo", type=float, default=1.562)
    ap.add_argument("--c-hi", type=float, default=200.0)
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--rel-noise", type=float, default=0.01)
    ap.add_argument("--k-on-range", type=float, nargs=2, default=[-6.5, -3.5])
    ap.add_argument("--k-off-range", type=float, nargs=2, default=[-3.7, -1.0])
    ap.add_argument("--dt-ref", type=float, default=0.1)
    ap.add_argument("--max-nfev", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--pilot", action="store_true", help="20 replicates")
    args = ap.parse_args()
    if args.pilot:
        args.reps = 20

    load_lib(args.libdir)
    eps_levels = sorted(float(x) for x in args.eps.split(","))
    jobs = build_jobs(args, eps_levels)
    print(f"[e9] {len(jobs)} records = {args.reps} reps x {len(eps_levels)} eps levels, "
          f"{args.workers} workers", flush=True)

    rows, curves, r0s, failed, done = [], [], [], 0, 0
    with Pool(args.workers, initializer=_init_worker,
              initargs=(args.libdir,)) as pool:
        for r in pool.imap_unordered(one_record, jobs, chunksize=2):
            done += 1
            if r is None:
                failed += 1
            else:
                curves.append(r.pop("_curve"))
                r0s.append(r.pop("_r0"))
                rows.append(r)
            if done % 50 == 0:
                print(f"[e9] {done}/{len(jobs)}  ok={len(rows)} failed={failed}",
                      flush=True)

    if not rows:
        print("[e9] nothing produced; check --libdir and bounds", flush=True)
        return
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[e9] wrote {len(rows)} rows -> {args.out}  (failed {failed})", flush=True)

    X = np.stack(curves)
    R0 = np.stack(r0s)
    np.savez_compressed(
        args.npz, X=X, R0=R0,
        eps=np.array([r["eps_target"] for r in rows], dtype=np.float32),
        k_off_true=np.array([r["k_off_true"] for r in rows], dtype=np.float64),
        k_off_hat=np.array([r["k_off_hat"] for r in rows], dtype=np.float64),
        T_diss=np.array([r["T_diss"] for r in rows], dtype=np.float32),
        sigma=np.array([r["sigma_used"] for r in rows], dtype=np.float32),
        rep_id=np.array([r["rep_id"] for r in rows], dtype=np.int32),
    )
    print(f"[e9] wrote curves {X.shape} -> {args.npz} "
          f"({X.nbytes / 1e6:.0f} MB uncompressed)", flush=True)

    import statistics
    by = {}
    for r in rows:
        by.setdefault(r["eps_target"], []).append(r["rel_err"])
    print("[e9] median relative error by eps (first thing to look at):")
    for eps in sorted(by):
        v = by[eps]
        print(f"      eps={eps:<6g} n={len(v):<5d} med={statistics.median(v):.4f}")


if __name__ == "__main__":
    main()
