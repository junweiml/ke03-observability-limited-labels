#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E9 · Learning under a window-limited label (KDD 2027, KE-03).

WHAT THIS TESTS
---------------
Given the curves produced by e9_generate.py, train a regressor to map a
sensorgram to k_off, exactly as a downstream model would, and ask:

    does more capacity / more data move the error in the blind zone (eps < 1)?

If the error in the blind zone is flat in both capacity and data, the limit is
informational, not parametric.  The comparison of interest is threefold:

    (a) supervised on the LABEL (what an instrument reports)   <- realistic
    (b) supervised on the LABEL, information-weighted          <- E11
    (c) supervised on the TRUTH (oracle ceiling)               <- upper bound

The gap (a) - (c) is the part of the error that no architecture can remove;
(c) close to (a) would mean the label is not the binding constraint (it is not
expected, and if we see it, the claim is dead).

RIGOUR NOTES
------------
* Splits are by replicate (rep_id), never by row: one physical system never
  appears in both train and test.
* Inputs are raw response (fixed global scale) plus log10 T_diss and log10
  sigma.  No per-curve normalisation: that would divide out the very
  amplitude-to-noise ratio that determines precision.
* `--oracle-r0` adds the true dissociation-start amplitude.  It is the E10
  ablation: if the floor disappears, the floor is attributable to the
  R0-k_off confound, not to capacity.

USAGE
-----
    python e9_train.py --npz main_curves.npz --sweep both --epochs 30
    python e9_train.py --npz main_curves.npz --only base --oracle-r0   # E10
"""

import argparse
import os
import numpy as np

EPS_BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 1.0), (1.0, 3.0), (3.0, np.inf)]
EPS_NAMES = ["[0,0.1)", "[0.1,0.3)", "[0.3,1)", "[1,3)", ">=3"]

# capacity ladder: (name, hidden dims)
CAPACITY = [
    ("tiny", [64, 64]),
    ("small", [128, 128]),
    ("base", [256, 256]),
    ("large", [512, 512]),
    ("xl", [1024, 1024]),
    ("huge", [2048, 2048, 2048]),
]


def load(npz_path, feat="ratio", t_a=120.0, ratio_pts=24):
    d = np.load(npz_path)
    X = d["X"].astype(np.float32)            # (N, C, P)
    N, C, P = X.shape
    T = d["T_diss"].astype(np.float32)
    S = d["sigma"].astype(np.float32)

    if feat == "raw":
        feats = [X.reshape(N, C * P) / 100.0]
    elif feat == "phys":
        # Model-free estimate of the window number per cycle, then a small set of
        # summaries. If a ridge model on these features cannot approach the label
        # floor, the problem is the information content of the curves; if it can,
        # the problem is the network, and only then is a capacity sweep meaningful.
        eps_hat = np.full((N, C), np.nan, dtype=np.float64)
        amp = np.zeros((N, C), dtype=np.float64)
        for n in range(N):
            t = np.linspace(-10.0, t_a + float(T[n]), P)
            m = t >= t_a
            if m.sum() < 4:
                continue
            u = (t[m] - t_a) / max(float(T[n]), 1e-9)
            for c in range(C):
                y = X[n, c, m].astype(np.float64)
                a = float(np.abs(y).max())
                amp[n, c] = a
                if a < 3.0 * float(S[n]):
                    continue                      # buried in noise, skip
                lo = np.abs(y) > 2.0 * float(S[n])
                if lo.sum() < 4:
                    continue
                sl = np.polyfit(u[lo], np.log(np.abs(y[lo])), 1)[0]
                eps_hat[n, c] = float(np.clip(-sl, 1e-4, 60.0))
        with np.errstate(invalid="ignore"):
            lg = np.log10(np.where(np.isfinite(eps_hat), eps_hat, np.nan))
            f = np.column_stack([
                np.nanmedian(lg, axis=1),
                np.nanmean(lg, axis=1),
                np.nanmin(lg, axis=1),
                np.nanmax(lg, axis=1),
                np.nanstd(lg, axis=1),
                np.nanmedian(np.where(np.isfinite(lg), np.abs(lg), np.nan), axis=1),
            ])
        f = np.nan_to_num(f, nan=0.0)
        feats = [f,
                 np.log10(np.maximum(amp.max(axis=1), 1e-6))[:, None],
                 np.log10(np.maximum(amp.mean(axis=1), 1e-6))[:, None]]
    elif feat == "logratio":
        # Log of the normalised decay. log y is linear in u with slope -eps, so
        # even a linear model can read eps off these: this is the representation
        # check that separates "no information" from "network cannot learn".
        u = np.linspace(0.0, 1.0, ratio_pts)
        R = np.empty((N, C, ratio_pts), dtype=np.float32)
        for n in range(N):
            t = np.linspace(-10.0, t_a + float(T[n]), P)
            m = t >= t_a
            if m.sum() < 3:
                m = np.zeros_like(t, dtype=bool)
                m[-ratio_pts:] = True
            tt = t[m]
            raw = np.empty((C, ratio_pts), dtype=np.float32)
            for c in range(C):
                raw[c] = np.interp(t_a + u * (tt[-1] - t_a), tt, X[n, c, m])
            scale = max(float(np.abs(raw[:, 0]).max()), 1e-6)
            floor = 0.5 * float(S[n]) / scale
            R[n] = np.log10(np.maximum(np.abs(raw / scale), floor))
        feats = [R.reshape(N, C * ratio_pts)]
    else:
        u = np.linspace(0.0, 1.0, ratio_pts)
        R = np.empty((N, C, ratio_pts), dtype=np.float32)
        for n in range(N):
            t = np.linspace(-10.0, t_a + float(T[n]), P)
            m = t >= t_a
            if m.sum() < 3:
                m = np.zeros_like(t, dtype=bool)
                m[-ratio_pts:] = True
            tt = t[m]
            raw = np.empty((C, ratio_pts), dtype=np.float32)
            for c in range(C):
                yy = X[n, c, m]
                raw[c] = np.interp(t_a + u * (tt[-1] - t_a), tt, yy)
            # Normalise by ONE scale for the whole record (the largest
            # dissociation-start amplitude), never per cycle: at low analyte
            # concentration R(t_a) is close to zero and dividing by it turns a
            # small signal into pure noise.
            scale = max(float(np.abs(raw[:, 0]).max()), 1e-6)
            R[n] = raw / scale
        feats = [R.reshape(N, C * ratio_pts),
                 np.log10(np.maximum(np.abs(X).mean(axis=(1, 2)), 1e-6))[:, None]]

    feats.append(np.stack([np.log10(T), np.log10(np.maximum(S, 1e-6))], axis=1))
    meta = dict(
        eps=d["eps"].astype(np.float64),
        k_true=d["k_off_true"].astype(np.float64),
        k_label=d["k_off_hat"].astype(np.float64),
        rep=d["rep_id"].astype(np.int64),
        T_diss=d["T_diss"].astype(np.float64),
        R0=d["R0"].astype(np.float32),
        C=C, P=P,
    )
    return feats, meta


def split_by_rep(rep, seed=0, frac=(0.7, 0.15, 0.15)):
    reps = np.unique(rep)
    rng = np.random.default_rng(seed)
    rng.shuffle(reps)
    n = len(reps)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    tr, va, te = reps[:a], reps[a:b], reps[b:]
    mask = lambda keep: np.isin(rep, keep)
    return mask(tr), mask(va), mask(te)


def eps_bin(eps):
    for i, (lo, hi) in enumerate(EPS_BINS):
        if lo <= eps < hi:
            return i
    return len(EPS_BINS) - 1


def report(pred_log10, k_true, eps, tag, rows, extra=""):
    k_pred = 10.0 ** pred_log10
    rel = np.abs(k_pred - k_true) / k_true
    for i, name in enumerate(EPS_NAMES):
        m = np.array([eps_bin(e) == i for e in eps])
        if m.sum() == 0:
            continue
        rows.append(dict(model=tag, eps_bin=name, n=int(m.sum()),
                         med_rel=float(np.median(rel[m])),
                         mean_log_err=float(np.mean(np.abs(pred_log10[m] - np.log10(k_true[m])))),
                         note=extra))
    rows.append(dict(model=tag, eps_bin="ALL", n=int(len(rel)),
                     med_rel=float(np.median(rel)),
                     mean_log_err=float(np.mean(np.abs(pred_log10 - np.log10(k_true)))),
                     note=extra))
    return rows


# ------------------------------------------------------------------ torch
def run_torch(feats, meta, args, hidden, n_train_groups, target, oracle_r0, rows):
    import torch
    import torch.nn as nn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    Xall = np.concatenate(feats, axis=1)
    if oracle_r0:
        Xall = np.concatenate([Xall, np.log10(np.maximum(meta["R0"].mean(1, keepdims=True), 1e-3))],
                              axis=1)
    y = np.log10(meta["k_label"] if target == "label" else meta["k_true"])
    if target == "eps":
        # Predict the window number and divide by T_diss, which is known at test
        # time. This is the physically correct decomposition: the curve
        # determines eps, and k_off = eps / T_diss follows.
        y = np.log10(np.maximum(meta["eps"], 1e-8))

    m_tr, m_va, m_te = split_by_rep(meta["rep"], seed=args.seed)
    if n_train_groups is not None:
        reps = np.unique(meta["rep"][m_tr])
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(reps, size=min(n_train_groups, len(reps)), replace=False)
        m_tr = np.isin(meta["rep"], keep)

    # --- standardise inputs and centre the target on the training split -----
    # without this the network does not train at all: the raw response scale is
    # O(1) while log10 k_off is O(-3), and a 2400-dim input with unit-variance
    # init saturates immediately.
    mu = Xall[m_tr].mean(0)
    sd = Xall[m_tr].std(0) + 1e-8
    Xall = (Xall - mu) / sd
    y_mean = float(y[m_tr].mean())
    y = y - y_mean

    xt = torch.tensor(Xall[m_tr]); yt = torch.tensor(y[m_tr], dtype=torch.float32)
    xv = torch.tensor(Xall[m_va]); yv = torch.tensor(y[m_va], dtype=torch.float32)
    xe = torch.tensor(Xall[m_te])

    # --- E11: sample weights, computable WITHOUT ground truth --------------
    # eps is known at training time (eps = k_off_label * T_diss), so every
    # weight below is a function of observable quantities only.
    wmode = getattr(args, "weights", "none")
    if wmode == "none":
        wt = torch.ones(int(m_tr.sum()), dtype=torch.float32)
    else:
        e = np.clip(meta["eps"][m_tr], 1e-6, None)
        if wmode == "decay":                      # fraction of the decay observed
            w = 1.0 - np.exp(-e)
        elif wmode == "fisher":                   # analytic single-point kernel
            w = e ** 2 * np.exp(-2.0 * e)
        elif wmode == "thresh":                   # hard validity gate at eps = 1
            w = (e >= 1.0).astype(np.float64)
        else:
            raise SystemExit(f"unknown --weights {wmode}")
        w = w / max(w.mean(), 1e-12)              # keep the loss scale comparable
        wt = torch.tensor(w, dtype=torch.float32)

    layers, prev = [], Xall.shape[1]
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.SiLU()]
        prev = h
    layers += [nn.Linear(prev, 1)]
    net = nn.Sequential(*layers).to(device)
    n_par = sum(p.numel() for p in net.parameters())

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)
    lossf = nn.MSELoss()
    best, best_state, patience = 1e9, None, 0

    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            pred = net(xt[idx].to(device)).squeeze(-1)
            loss = (wt[idx].to(device) * (pred - yt[idx].to(device)) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(lossf(net(xv.to(device)).squeeze(-1), yv.to(device)))
        if v < best - 1e-6:
            best, patience = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break

    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(xe.to(device)).squeeze(-1).cpu().numpy() + y_mean
    if target == "eps":
        pred = pred - np.log10(np.maximum(meta["T_diss"][m_te], 1e-9))
    tag = (f"cap={n_par/1e3:.0f}k|ntr={int(m_tr.sum())}|{target}"
           + ("|+R0" if oracle_r0 else "")
           + (f"|w={wmode}" if wmode != "none" else ""))
    return report(pred, meta["k_true"][m_te], meta["eps"][m_te], tag, rows), n_par


# ------------------------------------------------------------------ ridge
def run_ridge(feats, meta, args, target, rows):
    Xall = np.concatenate(feats, axis=1).astype(np.float64)
    y = np.log10(meta["k_label"] if target == "label" else meta["k_true"])
    m_tr, _, m_te = split_by_rep(meta["rep"], seed=args.seed)
    mu = Xall[m_tr].mean(0)
    sd = Xall[m_tr].std(0) + 1e-8
    Z = (Xall - mu) / sd
    A = np.hstack([Z[m_tr], np.ones((m_tr.sum(), 1))])
    lam = float(args.ridge_lambda) * np.eye(A.shape[1]); lam[-1, -1] = 0
    w = np.linalg.solve(A.T @ A + lam, A.T @ y[m_tr])
    pred = np.hstack([Z[m_te], np.ones((m_te.sum(), 1))]) @ w
    return report(pred, meta["k_true"][m_te], meta["eps"][m_te], f"ridge|{target}", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", choices=["ratio", "raw", "phys", "logratio"], default="ratio")
    ap.add_argument("--t-a", type=float, default=120.0)
    ap.add_argument("--ratio-pts", type=int, default=24)
    ap.add_argument("--npz", default="main_curves.npz")
    ap.add_argument("--out", default="e9_results.csv")
    ap.add_argument("--sweep", choices=["capacity", "data", "both", "none"], default="both")
    ap.add_argument("--only", default=None, help="single capacity name, e.g. base")
    ap.add_argument("--target", choices=["label", "truth", "eps"], default="label")
    ap.add_argument("--oracle-r0", action="store_true", help="E10 ablation")
    ap.add_argument("--weights", choices=["none", "decay", "fisher", "thresh"], default="none",
                    help="E11: observable-only sample weights")
    ap.add_argument("--data-sizes", default="25,50,100,200",
                    help="training-set sizes in REPLICATES (groups), not rows")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "torch", "ridge"], default="auto")
    ap.add_argument("--ridge-lambda", type=float, default=1.0)
    args = ap.parse_args()

    feats, meta = load(args.npz, feat=args.feat, t_a=args.t_a, ratio_pts=args.ratio_pts)
    print(f"[e9t] {len(meta['eps'])} records, {meta['C']}x{meta['P']} curve, "
          f"{len(np.unique(meta['rep']))} replicates", flush=True)

    # the label's own error is the reference floor
    rows = []
    report(np.log10(meta["k_label"]), meta["k_true"], meta["eps"], "floor=label", rows)

    backend = args.backend
    if backend == "auto":
        try:
            import torch  # noqa: F401
            backend = "torch"
        except Exception:
            backend = "ridge"
    print(f"[e9t] backend={backend}", flush=True)

    try:
        if backend == "ridge":
            rows = run_ridge(feats, meta, args, args.target, rows)
        else:
            caps = CAPACITY if args.only is None else [c for c in CAPACITY if c[0] == args.only]
            if args.sweep in ("capacity", "both"):
                for name, hidden in caps:
                    rows, n_par = run_torch(feats, meta, args, hidden, None,
                                            args.target, args.oracle_r0, rows)
                    print(f"[e9t] {name:6s} {n_par/1e6:6.2f}M params done", flush=True)
            if args.sweep in ("data", "both"):
                base = [c for c in CAPACITY if c[0] == "base"][0]
                for n in [int(x) for x in args.data_sizes.split(",")]:
                    rows, n_par = run_torch(feats, meta, args, base[1], n,
                                            args.target, args.oracle_r0, rows)
                    print(f"[e9t] n_train={n} done", flush=True)
    except ImportError:
        print("[e9t] torch missing -> falling back to ridge", flush=True)
        rows = run_ridge(feats, meta, args, args.target, rows)

    import csv
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[e9t] wrote {len(rows)} rows -> {args.out}", flush=True)

    print("\n[e9t] median relative error (rows = model, cols = eps bin)")
    tags = []
    for r in rows:
        if r["model"] not in tags:
            tags.append(r["model"])
    print(f"{'model':<34s}" + "".join(f"{n:>10s}" for n in EPS_NAMES + ["ALL"]))
    for t in tags:
        line = f"{t:<34s}"
        for b in EPS_NAMES + ["ALL"]:
            v = [r["med_rel"] for r in rows if r["model"] == t and r["eps_bin"] == b]
            line += f"{v[0]:>10.4f}" if v else f"{'-':>10s}"
        print(line)


if __name__ == "__main__":
    main()
