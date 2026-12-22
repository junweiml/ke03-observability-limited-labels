#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 3 - the ranking reversal (pooled vs stratified).

Two estimators (log-linear and initial-rate) are compared under two protocols.
Pooled, log-linear looks better; restricted to the informative records, the
initial-rate rule is three times better. This is the figure that motivates
observability-stratified reporting.
"""

import argparse
import csv
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join("..", "experiments", "main_curves.npz"))
    ap.add_argument("--csv", default=os.path.join("..", "experiments", "main_records.csv"))
    ap.add_argument("--out", default="fig3_protocol.pdf")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(os.path.dirname(args.npz)))
    import e9_estimators as E  # noqa: E402

    d = np.load(args.npz)
    X, T, S = d["X"], d["T_diss"], d["sigma"]
    eps, kt = d["eps"], d["k_off_true"]
    est = E.estimates(X, T, S, 120.0)

    def rel(k, m=None):
        v = est[k]
        ok = np.isfinite(v) & (v > 0)
        r = np.where(ok, np.abs(v - kt) / kt, np.nan)
        return float(np.nanmedian(r if m is None else r[m]))

    groups = [("pooled", np.ones_like(eps, dtype=bool)),
              (r"$\varepsilon<1$", eps < 1),
              (r"$\varepsilon\geq 1$", eps >= 1)]
    a = [rel("loglin", m) for _, m in groups]
    b = [rel("init", m) for _, m in groups]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.arange(len(groups))
    w = 0.36
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    # shade the blind-zone group for visual consistency with Figures 1, 2 and 4
    ax.axvspan(0.5, 1.5, color="0.92", zorder=0, lw=0)
    ax.bar(idx - w / 2, a, w, label="log-linear", color="0.75", edgecolor="k", lw=0.6, zorder=2)
    ax.bar(idx + w / 2, b, w, label="initial rate", color="0.25", edgecolor="k", lw=0.6, zorder=2)
    for i, (va, vb) in enumerate(zip(a, b)):
        ax.text(i - w / 2, va + 0.02, f"{va:.2f}", ha="center", fontsize=6)
        ax.text(i + w / 2, vb + 0.02, f"{vb:.2f}", ha="center", fontsize=6)
    ax.set_xticks(idx)
    ax.set_xticklabels([g for g, _ in groups], fontsize=7)
    ax.set_ylabel("median relative error")
    ax.legend(frameon=False, fontsize=6.5)
    ax.set_ylim(0, max(max(a), max(b)) * 1.25)
    ax.text(1.0, max(max(a), max(b)) * 1.17, "blind zone", ha="center",
            color="0.35", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"[fig3] wrote {args.out}")
    print(f"[fig3]  pooled {a[0]:.3f} vs {b[0]:.3f};  eps>=1 {a[2]:.3f} vs {b[2]:.3f}")


if __name__ == "__main__":
    main()
