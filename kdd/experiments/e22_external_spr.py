#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E22 - external SPR check on the SPR half of the Germinal archive (L).

Zenodo 20221722 ships three packages: Germinal_BLI.zip (used for the benchmark)
and two SPR design packages (PDL1_FAB and IL3).  The benchmark never used the
SPR half.  E21 ran the same five-fraction ladder on the highest-concentration
(1000 nM) traces of both packages; this script summarises what came out, next
to the benchmark's Arm R numbers computed the same way.

Reported per dataset and pooled:
  * n curves, n records (5 fractions each)
  * censored share
  * share of records with eps = k_off_full * T_diss < 1
  * median |log(k_off_hat / k_off_full)| in the blind zone and above it, and
    their ratio ("blind/visible"), the reference-relative analogue of the 3.3x
    headline (which is computed on Arm S with a known truth)
  * 2000-draw cluster bootstrap by curve for the share and the ratio

Inputs (produced by e21_expand_spr.py on the 1000 nM traces):
    e21_external_pdl1.json   165 curves from PDL1_FAB_Germinal_data_package-3.zip
    e21_external_il3.json    100 curves from Germinal_IL3_data_package.zip

Usage:
    python e22_external_spr.py --out e22_external_spr.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def records_from_e21(path, name):
    d = json.load(open(path, encoding="utf-8"))
    rows = []
    for c in d["curves"]:
        kfull = c["k_off"]
        for r in c["ladder"]:
            if r["k_off"] is None or not np.isfinite(r["k_off"]):
                continue
            rows.append({"dataset": name, "curve": c["curve"], "frac": r["frac"],
                         "eps": kfull * r["T_diss"],
                         "err": abs(np.log(r["k_off"] / kfull)),
                         "cens": bool(r["censored"])})
    return pd.DataFrame(rows), d


def summarise(df):
    u = df[~df.cens]
    a = float(u.loc[u.eps < 1, "err"].median()) if (u.eps < 1).any() else float("nan")
    b = float(u.loc[u.eps >= 1, "err"].median()) if (u.eps >= 1).any() else float("nan")
    return {"n_curves": int(df.curve.nunique()), "n_records": int(len(df)),
            "censored_share": float(df.cens.mean()),
            "share_eps_below_1": float((df.eps < 1).mean()),
            "share_eps_below_1_uncensored": float((u.eps < 1).mean()),
            "median_err_blind": a, "median_err_visible": b,
            "ratio_log": float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan"),
            "ratio_rel": float((np.exp(a) - 1) / (np.exp(b) - 1)) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan")}


def cluster_ci(df, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    units = df.groupby("curve").groups
    keys = list(units.keys())
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        d = pd.concat([df.loc[units[keys[i]]] for i in pick], ignore_index=True)
        v = fn(d)
        if np.isfinite(v):
            vals.append(v)
    v = np.asarray(vals, float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def share_stat(d):
    return float((d.eps < 1).mean())


def ratio_stat(d):
    u = d[~d.cens]
    a = u.loc[u.eps < 1, "err"].median() if (u.eps < 1).any() else np.nan
    b = u.loc[u.eps >= 1, "err"].median() if (u.eps >= 1).any() else np.nan
    return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else np.nan


def benchmark_armR(csv_path):
    df = pd.read_csv(csv_path)
    r = df[(df.arm == "R") & np.isfinite(df.k_off_ref)].copy()
    r["err"] = np.abs(np.log(r.k_off_hat / r.k_off_ref))
    r["eps"] = r.eps_diss
    r["cens"] = r.censored.astype(bool)
    r["curve"] = r.curve.astype(str)
    return summarise(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdl1", default="e21_external_pdl1.json")
    ap.add_argument("--il3", default="e21_external_il3.json")
    ap.add_argument("--csv", default=os.path.join("..", "data", "benchmark.csv"))
    ap.add_argument("--out", default="e22_external_spr.json")
    args = ap.parse_args()

    f1, d1 = records_from_e21(args.pdl1, "PDL1_FAB_SPR")
    f2, d2 = records_from_e21(args.il3, "IL3_SPR")
    out = {"definitions": {
        "eps": "k_off at the full window * T_diss of the record",
        "err": "|log(k_off_hat / k_off_full)|, reference-relative (no truth exists for real curves)",
        "ratio": "median err where eps<1 divided by median err where eps>=1, censored records excluded",
        "ci": "2000-draw cluster bootstrap by curve (records of one curve are not independent)"},
        "inputs": {"pdl1": {"file": args.pdl1, "n_curves": int(d1["n_curves"]),
                            "n_errors": int(d1["n_errors"])},
                   "il3": {"file": args.il3, "n_curves": int(d2["n_curves"]),
                           "n_errors": int(d2["n_errors"])}},
        "datasets": {}, "benchmark_armR": {}}

    for name, f in (("PDL1_FAB_SPR", f1), ("IL3_SPR", f2)):
        s = summarise(f)
        s["share_ci95"] = cluster_ci(f, share_stat)
        s["ratio_ci95"] = cluster_ci(f, ratio_stat)
        out["datasets"][name] = s
        print("[e22] %-13s curves %3d records %4d cens %.3f share %.3f [%.3f, %.3f] "
              "ratio %.2f [%.2f, %.2f]"
              % (name, s["n_curves"], s["n_records"], s["censored_share"],
                 s["share_eps_below_1"], s["share_ci95"][0], s["share_ci95"][1],
                 s["ratio_log"], s["ratio_ci95"][0], s["ratio_ci95"][1]))

    pooled = pd.concat([f1, f2], ignore_index=True)
    sp = summarise(pooled)
    sp["share_ci95"] = cluster_ci(pooled, share_stat)
    sp["ratio_ci95"] = cluster_ci(pooled, ratio_stat)
    out["pooled"] = sp
    print("[e22] %-13s curves %3d records %4d cens %.3f share %.3f [%.3f, %.3f] ratio %.2f [%.2f, %.2f]"
          % ("pooled", sp["n_curves"], sp["n_records"], sp["censored_share"],
             sp["share_eps_below_1"], sp["share_ci95"][0], sp["share_ci95"][1],
             sp["ratio_log"], sp["ratio_ci95"][0], sp["ratio_ci95"][1]))

    br = benchmark_armR(args.csv)
    out["benchmark_armR"] = br
    print("[e22] benchmark Arm R: curves %d records %d cens %.3f share %.3f ratio %.2f"
          % (br["n_curves"], br["n_records"], br["censored_share"],
             br["share_eps_below_1"], br["ratio_log"]))

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("[e22] wrote %s" % args.out)


if __name__ == "__main__":
    main()
