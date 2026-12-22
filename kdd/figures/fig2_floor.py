#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 2 - error ladder across the estimator family (Table 2 as a figure)."""

import argparse
import csv
import os
import numpy as np

EDGES = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
SERIES = [("mle", "MLE (label)", "o", "-"),
          ("loglin", "log-linear", "s", "--"),
          ("twopoint", "two-point", "^", ":"),
          ("init", "initial rate", "d", "-.")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "experiments", "e9_estimators.csv"))
    ap.add_argument("--out", default="fig2_floor.pdf")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    # representative abscissa per bin; the last bin is open-ended, so 15 is used
    # rather than a geometric midpoint that would stretch the axis to 100.
    x = [0.017, 0.055, 0.173, 0.548, 1.73, 5.48, 15.0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axvspan(0.01, 1.0, color="0.92", zorder=0, lw=0)
    for key, label, marker, ls in SERIES:
        y = [float(r[key]) if r[key] else np.nan for r in rows]
        ax.plot(x, y, marker=marker, ls=ls, ms=3.5, lw=1.2, label=label,
                color="black" if key == "mle" else None, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.03, 30.0)
    ax.axvline(1.0, color="crimson", lw=0.8, ls=":")
    ax.set_xlabel(r"window number $\varepsilon$")
    ax.set_ylabel("median relative error")
    ax.text(0.012, 0.037, "blind zone", color="0.35", fontsize=6.5)
    ax.legend(frameon=False, fontsize=6.2, loc="upper left",
              bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=0.9,
              handlelength=1.6)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"[fig2] wrote {args.out}")


if __name__ == "__main__":
    main()
