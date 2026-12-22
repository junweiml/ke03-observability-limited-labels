#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E24 - third-instrument spot check: Octet BLI example tray (DukeCHSI/TitrationAnalysis).

The TitrationAnalysis v1.0.0 repository ships a 14-trace Octet BLI example tray
(7 concentrations x 2 replicates; ligand AE.A244_gp120, analyte CH31).  It is a
different instrument from the Germinal BLI archive and a different antibody-
antigen pair, so it is used here as a small external spot check, not as part of
the benchmark:

  * every trace goes through the same parser (ke03_newdata) and the same 1:1 fit
    plus five-fraction ladder (ke03_multisys.run_trace) as E21/E23;
  * reported: n fitted, censored share, share of records with eps < 1, and the
    reference-relative blind/visible error ratio with a cluster bootstrap by
    trace.  n = 14 traces (one system, one titration series), so this is
    descriptive: it is reported with that caveat.

The tray sits inside the TitrationAnalysis zip as a nested zip; nothing is
extracted to disk.

Usage:
    python e24_bli_tray.py --zip ../../rawdata/TitrationAnalysis-v1.0.0.zip \
        --out e24_bli_tray.json
"""

import argparse
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd


def _iter_tray(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        cand = [n for n in z.namelist()
                if n.lower().endswith(".zip") and "bli" in n.lower() and "tray" in n.lower()]
        if not cand:
            raise SystemExit("no nested BLI tray zip found in %s" % zip_path)
        blob = z.read(cand[0])
        name = cand[0]
    zt = zipfile.ZipFile(io.BytesIO(blob))
    out = []
    for n in zt.namelist():
        if n.endswith("/") or not n.lower().endswith(".txt") or n.rsplit("/", 1)[-1].startswith("._"):
            continue
        out.append((n, zt.read(n).decode("utf-8", errors="replace")))
    return name, sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=os.path.join("..", "..", "rawdata", "TitrationAnalysis-v1.0.0.zip"))
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--out", default="e24_bli_tray.json")
    args = ap.parse_args()

    if not os.path.isfile(args.zip):
        ap.error("zip not found: %s (TitrationAnalysis is not redistributed; pass --zip)" % args.zip)
    libdir = os.path.abspath(args.libdir)
    if libdir not in sys.path:
        sys.path.insert(0, libdir)
    import ke03_newdata as ND
    import ke03_multisys as MS

    nested, members = _iter_tray(args.zip)
    curves, errors = [], []
    for name, raw in members:
        stem = name.rsplit("/", 1)[-1][:-4]
        m = re.search(r"Conc1\s+([0-9.eE+-]+)", raw)
        conc_M = float(m.group(1)) if m else float("nan")
        t, ch = ND._parse_matrix(raw)
        if t is None or len(t) < 50:
            errors.append({"file": stem, "error": "unparseable or <50 points"})
            continue
        best, bi = -np.inf, None
        for j in range(ch.shape[1]):
            s, _ = ND._curve_score(t, ch[:, j])
            if s > best:
                best, bi = s, j
        if bi is None:
            errors.append({"file": stem, "error": "no usable response column"})
            continue
        tr = ND.Trace(t, ch[:, bi], stem, "BLI_tray_Octet", bi + 1)
        if tr.nan_frac > 0.5:
            errors.append({"file": stem, "error": "nan_frac > 0.5"})
            continue
        res = MS.run_trace(tr)
        if not res.get("ok"):
            errors.append({"file": stem, "error": res.get("error", "fit failed")})
            continue
        curves.append({"curve": stem, "conc_M": conc_M, "n_points": int(len(t)),
                       "channel": int(bi + 1), "k_on": res["k_on"], "k_off": res["k_off"],
                       "Rmax": res["Rmax"], "eps_full": res["eps_full"],
                       "n_censored": res["n_censored"], "n_usable_levels": res["n_usable_levels"],
                       "amp_uncensored": res["amp_uncensored"],
                       "usable": bool(res["usable"]), "replicated": bool(res["replicated"]),
                       "ladder": res["ladder"]})
        print("[e24] %-10s conc %.3g M  k_off %.3g  eps %.3g  censored %d  usable %s"
              % (stem, conc_M, res["k_off"], res["eps_full"], res["n_censored"], res["usable"]))

    rows = []
    for c in curves:
        for r in c["ladder"]:
            if r["k_off"] is None or not np.isfinite(r["k_off"]):
                continue
            rows.append({"curve": c["curve"], "eps": c["k_off"] * r["T_diss"],
                         "err": abs(np.log(r["k_off"] / c["k_off"])), "cens": bool(r["censored"])})
    df = pd.DataFrame(rows)

    def summarise(d):
        u = d[~d.cens]
        a = float(u.loc[u.eps < 1, "err"].median()) if (u.eps < 1).any() else float("nan")
        b = float(u.loc[u.eps >= 1, "err"].median()) if (u.eps >= 1).any() else float("nan")
        return {"n_curves": int(d.curve.nunique()), "n_records": int(len(d)),
                "censored_share": float(d.cens.mean()),
                "share_eps_below_1": float((d.eps < 1).mean()),
                "share_eps_below_1_uncensored": float((u.eps < 1).mean()),
                "median_err_blind": a, "median_err_visible": b,
                "ratio_log": float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan")}

    def cluster_ci(fn, n=1000, seed=0):
        rng = np.random.default_rng(seed)
        groups = [g[["eps", "err", "cens"]].to_numpy(float) for _, g in df.groupby("curve", sort=True)]
        vals = []
        for _ in range(n):
            pick = rng.integers(0, len(groups), len(groups))
            d = pd.DataFrame(np.vstack([groups[i] for i in pick]), columns=["eps", "err", "cens"])
            d["cens"] = d["cens"].astype(bool)
            v = fn(d)
            if np.isfinite(v):
                vals.append(v)
        v = np.asarray(vals, float)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def share(d):
        return float((d.eps < 1).mean())

    def ratio(d):
        u = d[~d.cens]
        if not (u.eps < 1).any() or not (u.eps >= 1).any():
            return float("nan")
        a = float(u.loc[u.eps < 1, "err"].median())
        b = float(u.loc[u.eps >= 1, "err"].median())
        return float(a / b) if b > 0 else float("nan")

    s = summarise(df)
    s["share_ci95"] = cluster_ci(share)
    s["ratio_ci95"] = cluster_ci(ratio)
    out = {"definitions": {
        "eps": "k_off at the full window * T_diss of the record",
        "err": "|log(k_off_hat / k_off_full)| (reference-relative)",
        "ratio": "median err where eps<1 divided by median err where eps>=1, censored excluded",
        "ci": "1000-draw cluster bootstrap by trace (n=14 traces, descriptive only)"},
        "input": {"file": os.path.basename(args.zip), "nested": nested,
                  "n_members": len(members), "n_fit_ok": len(curves), "n_errors": len(errors),
                  "errors": errors,
                  "note": "Octet BLI example tray: 7 concentrations x 2 replicates, one system "
                          "(AE.A244_gp120 / CH31); exploratory, not part of the benchmark"},
        "summary": s, "curves": curves}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[e24] curves %d records %d cens %.3f share %.3f [%.3f, %.3f] ratio %.2f [%.2f, %.2f]"
          % (s["n_curves"], s["n_records"], s["censored_share"], s["share_eps_below_1"],
             s["share_ci95"][0], s["share_ci95"][1], s["ratio_log"],
             s["ratio_ci95"][0], s["ratio_ci95"][1]))
    print("[e24] wrote %s" % args.out)


if __name__ == "__main__":
    main()
