#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 1 · distribution of the window number eps over the released benchmark.

    python fig1_eps_distribution.py --table     # numbers only, no matplotlib
    python fig1_eps_distribution.py             # writes fig1_eps_distribution.pdf

The two panels separate the balanced five-level truncation ladder (71.5%) from
the 703 full-window records (59.0%): the first is a controlled stress test, the
second is the full-window benchmark prevalence.
"""

import argparse
import numpy as np
import pandas as pd

DEFAULT_CSV = r"..\data\benchmark.csv"
EDGES = np.logspace(-3, 2, 26)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default="fig1_eps_distribution.pdf")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df.eps_diss.notna() & (df.eps_diss > 0)]
    eps_all = df.eps_diss.values
    blind = float((eps_all < 1).mean())
    full = df[df.truncation_frac == 1.0]
    eps_full = full.eps_diss.values
    blind_full = float((eps_full < 1).mean())
    print(f"[fig1] n={len(eps_all)}  fraction eps<1 = {blind:.4f}")
    print(f"[fig1] n_full={len(eps_full)}  fraction eps<1 = {blind_full:.4f}")

    counts, _ = np.histogram(eps_all, bins=EDGES)
    for lo, hi, c in zip(EDGES[:-1], EDGES[1:], counts):
        print(f"       {lo:8.4f} .. {hi:8.4f}  {c:5d}  {'#' * int(c / 10)}")

    if args.table:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0), sharey=True)
    panels = [(axes[0], df, f"all records (n={len(eps_all)})\n{blind*100:.1f}% below 1"),
              (axes[1], full, f"full window (n={len(eps_full)})\n{blind_full*100:.1f}% below 1")]
    for ax, d, title in panels:
        # shade the observability-limited (blind) regime eps < 1
        ax.axvspan(EDGES[0], 1.0, color="0.92", zorder=0, lw=0)
        for arm, colour, label in [("R", "0.65", "Arm R (real curves)"),
                                   ("S", "0.15", "Arm S (semi-synthetic)")]:
            v = d.loc[d.arm == arm, "eps_diss"].values
            if len(v):
                ax.hist(np.clip(v, EDGES[0], EDGES[-1]), bins=EDGES, color=colour,
                        alpha=0.55 if arm == "R" else 0.85, label=label,
                        histtype="stepfilled",
                        weights=np.ones_like(v) / len(v), zorder=2)
        ax.axvline(1.0, color="crimson", lw=1.0, ls="--", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel(r"$\varepsilon = k_{\mathrm{off}}T_{\mathrm{diss}}$")
        ax.set_title(title, fontsize=7)
    axes[0].set_ylabel("share of records")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"[fig1] wrote {args.out}")


if __name__ == "__main__":
    main()
