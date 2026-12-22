#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 4 - published constants against their own observation window."""

import argparse
import csv
import os
import numpy as np

CSV = os.path.join("..", "..", "05_results_original", "literature_audit.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--out", default="fig4_audit.pdf")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    groups = {}
    for r in rows:
        try:
            e = float(r["eps_diss"]); k = float(r["k_off_per_s"])
        except (ValueError, KeyError):
            continue
        if not (e > 0 and k > 0):
            continue
        g = r["source_group"]
        groups.setdefault(g, []).append((e, k))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axvspan(0.01, 1.0, color="0.92", zorder=0, lw=0)
    style = {"A_vendor_same_system": ("0.2", "o", "same package"),
             "B_own_fit_same_system": ("0.45", "o", "own fit, same system"),
             "C_published_cross_system": ("0.65", "s", "cross-system")}
    for g, pts in groups.items():
        e, k = zip(*pts)
        c, m, lab = style.get(g, ("0.4", "s", g))
        ax.scatter(e, k, s=14, marker=m, facecolor=c, edgecolor="k", linewidth=0.3,
                   label=f"{lab} (n={len(pts)})")
    ax.axvline(1.0, color="crimson", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"window number $\varepsilon$ (record's own)")
    ax.set_ylabel(r"published $k_{\mathrm{off}}$ (s$^{-1}$)")
    ax.text(0.012, 0.45, "blind zone", color="0.35", fontsize=6.5)
    ax.legend(frameon=False, fontsize=5.8, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"[fig4] wrote {args.out}  groups={ {k: len(v) for k, v in groups.items()} }")


if __name__ == "__main__":
    main()
