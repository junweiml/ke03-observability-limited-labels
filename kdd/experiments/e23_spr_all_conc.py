#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E23 - external SPR check over ALL five concentrations (10-1000 nM).

E22 summarised the 1000 nM traces of the two Germinal SPR design packages
(PDL1_FAB, IL3; 265 fitted curves).  A referee can ask whether that result is an
artefact of picking one concentration.  Each antibody in those packages was
measured at five concentrations (10, 31.6, 100, 316.2, 1000 nM); this script
runs the same five-fraction ladder on every trace and reports:

  * per dataset x concentration: n traces, fit failures, censored share,
    share of records with eps = k_off_full * T_diss < 1, median error in the
    blind zone vs above it and their ratio (reference-relative, as in E22)
  * pooled per dataset and overall (cluster bootstrap by antibody, 1000 draws)
  * consistency of the full-window k_off across concentrations of the same
    antibody (spread, fraction within 2x, rank correlation vs 1000 nM)

Single-source modules are reused: ke03_newdata for parsing / column choice,
ke03_multisys.run_trace for the 1:1 fit and the five-fraction ladder.  Nothing
is refitted differently from E21/E22; the only change is the set of traces.

Inputs (the two SPR design packages are not redistributed; pass their paths):
    --pdl1-zip  PDL1_FAB_Germinal_data_package-3.zip
    --il3-zip   Germinal_IL3_data_package.zip

Usage:
    python e23_spr_all_conc.py --pdl1-zip ../../rawdata/PDL1_FAB_Germinal_data_package-3.zip \
        --il3-zip ../../rawdata/Germinal_IL3_data_package.zip --workers 16
"""

import argparse
import json
import os
import re
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CONCS = ["10.0", "31.6", "100.0", "316.2", "1000.0"]
CONC_LABEL = {"10.0": "10nM", "31.6": "31.6nM", "100.0": "100nM",
              "316.2": "316.2nM", "1000.0": "1000nM"}
CONC_NM = {"10.0": 10.0, "31.6": 31.6, "100.0": 100.0, "316.2": 316.2, "1000.0": 1000.0}
CONC_RE = re.compile(r"_(10\.0|31\.6|100\.0|316\.2|1000\.0)\.csv$")

_LIBDIR = None


def _init(libdir):
    global _LIBDIR
    _LIBDIR = os.path.abspath(libdir)
    if _LIBDIR not in sys.path:
        sys.path.insert(0, _LIBDIR)


def _parse_one(zip_path, member, dataset, conc_raw, curve, antibody):
    import ke03_newdata as ND
    import ke03_multisys as MS
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read(member).decode("utf-8", errors="replace")
    if raw.count(",") > raw.count("\t"):
        raw = raw.replace(",", "\t")
    t, ch = ND._parse_matrix(raw)
    if t is None or len(t) < 50:
        return {"dataset": dataset, "conc": CONC_LABEL[conc_raw], "conc_nM": CONC_NM[conc_raw],
                "curve": curve, "antibody": antibody, "ok": False,
                "error": "unparseable or <50 points"}
    best, bi = -np.inf, None
    for j in range(ch.shape[1]):
        s, _ = ND._curve_score(t, ch[:, j])
        if s > best:
            best, bi = s, j
    if bi is None:
        return {"dataset": dataset, "conc": CONC_LABEL[conc_raw], "conc_nM": CONC_NM[conc_raw],
                "curve": curve, "antibody": antibody, "ok": False,
                "error": "no usable response column"}
    tr = ND.Trace(t, ch[:, bi], curve, "%s_%s" % (dataset, CONC_LABEL[conc_raw]), bi + 1)
    if tr.nan_frac > 0.5:
        return {"dataset": dataset, "conc": CONC_LABEL[conc_raw], "conc_nM": CONC_NM[conc_raw],
                "curve": curve, "antibody": antibody, "ok": False,
                "error": "nan_frac > 0.5"}
    res = MS.run_trace(tr)
    if not res.get("ok"):
        return {"dataset": dataset, "conc": CONC_LABEL[conc_raw], "conc_nM": CONC_NM[conc_raw],
                "curve": curve, "antibody": antibody, "ok": False,
                "error": res.get("error", "fit failed")}
    return {"dataset": dataset, "conc": CONC_LABEL[conc_raw], "conc_nM": CONC_NM[conc_raw],
            "curve": curve, "antibody": antibody, "ok": True,
            "k_on": res["k_on"], "k_off": res["k_off"], "Rmax": res["Rmax"],
            "eps_full": res["eps_full"], "n_censored": res["n_censored"],
            "n_usable_levels": res["n_usable_levels"],
            "amp_uncensored": res["amp_uncensored"],
            "usable": bool(res["usable"]), "replicated": bool(res["replicated"]),
            "ladder": res["ladder"]}


def _work(job):
    return _parse_one(*job)


def list_traces(zip_path, dataset):
    """Yield (zip_path, member, dataset, conc_raw, curve, antibody) for raw traces."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if "__MACOSX" in n or n.rsplit("/", 1)[-1].startswith("._"):
                continue
            if "/raw_data/" not in n or "/blanks/" in n:
                continue
            m = CONC_RE.search(n)
            if not m:
                continue
            stem = n.rsplit("/", 1)[-1][:-4]
            antibody = stem[:-(len(m.group(1)) + 1)]
            out.append((zip_path, n, dataset, m.group(1), stem, antibody))
    return sorted(out, key=lambda x: (x[3], x[4]))


def records_from_curves(curves):
    rows = []
    for c in curves:
        if not c.get("ok"):
            continue
        kfull = c["k_off"]
        for r in c["ladder"]:
            if r["k_off"] is None or not np.isfinite(r["k_off"]):
                continue
            rows.append({"dataset": c["dataset"], "conc": c["conc"], "conc_nM": c["conc_nM"],
                         "antibody": c["antibody"], "curve": c["curve"],
                         "frac": r["frac"], "eps": kfull * r["T_diss"],
                         "err": abs(np.log(r["k_off"] / kfull)),
                         "cens": bool(r["censored"])})
    return pd.DataFrame(rows)


def summarise(df):
    u = df[~df.cens]
    a = float(u.loc[u.eps < 1, "err"].median()) if (u.eps < 1).any() else float("nan")
    b = float(u.loc[u.eps >= 1, "err"].median()) if (u.eps >= 1).any() else float("nan")
    return {"n_antibodies": int(df.antibody.nunique()),
            "n_curves": int(df.curve.nunique()), "n_records": int(len(df)),
            "censored_share": float(df.cens.mean()),
            "share_eps_below_1": float((df.eps < 1).mean()),
            "share_eps_below_1_uncensored": float((u.eps < 1).mean()),
            "median_err_blind": a, "median_err_visible": b,
            "ratio_log": float(a / b) if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan"),
            "ratio_rel": float((np.exp(a) - 1) / (np.exp(b) - 1))
            if (np.isfinite(a) and np.isfinite(b) and b > 0) else float("nan")}


def _share(df):
    return float((df.eps < 1).mean())


def _ratio(df):
    u = df[~df.cens]
    if not (u.eps < 1).any() or not (u.eps >= 1).any():
        return float("nan")
    a = float(u.loc[u.eps < 1, "err"].median())
    b = float(u.loc[u.eps >= 1, "err"].median())
    return float(a / b) if b > 0 else float("nan")


def cluster_ci(df, fn, n=1000, seed=0, unit="antibody"):
    """Cluster bootstrap by antibody (all concentrations of one antibody move together)."""
    rng = np.random.default_rng(seed)
    groups = [g[["eps", "err", "cens"]].to_numpy(float) for _, g in df.groupby(unit, sort=True)]
    keys = list(range(len(groups)))
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        arr = np.vstack([groups[i] for i in pick])
        d = pd.DataFrame(arr, columns=["eps", "err", "cens"])
        d["cens"] = d["cens"].astype(bool)
        v = fn(d)
        if np.isfinite(v):
            vals.append(v)
    v = np.asarray(vals, float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def consistency(curves, dataset):
    ok = [c for c in curves if c.get("ok") and c["dataset"] == dataset]
    piv = {}
    for c in ok:
        piv.setdefault(c["antibody"], {})[c["conc"]] = c["k_off"]
    multi = {a: v for a, v in piv.items() if len(v) >= 3}
    spreads, log_sd = [], []
    for a, v in multi.items():
        vals = np.array(list(v.values()), float)
        spreads.append(float(vals.max() / vals.min()))
        log_sd.append(float(np.std(np.log(vals))))
    ref = "1000nM"
    rho = {}
    for conc in ["10nM", "31.6nM", "100nM", "316.2nM"]:
        xs, ys = [], []
        for a, v in piv.items():
            if ref in v and conc in v:
                xs.append(np.log(v[ref]))
                ys.append(np.log(v[conc]))
        if len(xs) >= 5:
            r = spearmanr(xs, ys).correlation
            rho["%s_vs_%s" % (ref, conc)] = {"n": len(xs), "spearman": float(r)}
    out = {"n_antibodies": len(piv), "n_with_ge3_concentrations": len(multi),
           "median_spread_ge3": float(np.median(spreads)) if spreads else None,
           "frac_within_2x_ge3": float(np.mean([s <= 2.0 for s in spreads])) if spreads else None,
           "frac_within_3x_ge3": float(np.mean([s <= 3.0 for s in spreads])) if spreads else None,
           "median_log_sd_ge3": float(np.median(log_sd)) if log_sd else None,
           "spearman_vs_1000nM": rho}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdl1-zip", default=os.path.join("..", "..", "rawdata",
                                                       "PDL1_FAB_Germinal_data_package-3.zip"))
    ap.add_argument("--il3-zip", default=os.path.join("..", "..", "rawdata",
                                                      "Germinal_IL3_data_package.zip"))
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="e23_spr_all_conc.json")
    args = ap.parse_args()

    for p in (args.pdl1_zip, args.il3_zip):
        if not os.path.isfile(p):
            ap.error("zip not found: %s (the SPR design packages are not redistributed; "
                     "pass --pdl1-zip / --il3-zip)" % p)

    jobs = []
    inputs = {}
    for name, zp in (("PDL1_FAB_SPR", args.pdl1_zip), ("IL3_SPR", args.il3_zip)):
        tr = list_traces(zp, name)
        jobs.extend(tr)
        inputs[name] = {"file": os.path.basename(zp), "n_traces": len(tr),
                        "concentrations_nM": [10.0, 31.6, 100.0, 316.2, 1000.0]}
        print("[e23] %s: %d traces" % (name, len(tr)))

    with Pool(args.workers, initializer=_init, initargs=(args.libdir,)) as pool:
        curves = pool.map(_work, jobs, chunksize=4)
    curves.sort(key=lambda c: (c["dataset"], c["conc_nM"], c["curve"]))

    for name in ("PDL1_FAB_SPR", "IL3_SPR"):
        cc = [c for c in curves if c["dataset"] == name]
        errs = {}
        for c in cc:
            if not c.get("ok"):
                errs[c["error"]] = errs.get(c["error"], 0) + 1
        inputs[name]["n_fit_ok"] = int(sum(1 for c in cc if c.get("ok")))
        inputs[name]["n_errors"] = int(sum(1 for c in cc if not c.get("ok")))
        inputs[name]["error_breakdown"] = errs
        print("[e23] %s: fitted %d / %d" % (name, inputs[name]["n_fit_ok"], len(cc)))

    df = records_from_curves(curves)
    out = {"definitions": {
        "eps": "k_off at the full window of that trace * T_diss of the record",
        "err": "|log(k_off_hat / k_off_full)|, reference-relative (no truth exists for real curves)",
        "ratio": "median err where eps<1 divided by median err where eps>=1, censored excluded",
        "ci": "1000-draw cluster bootstrap by antibody (concentrations of one antibody move together)",
        "frame": "SPR design packages of Zenodo 20221722, five concentrations 10-1000 nM"},
        "inputs": inputs, "per_concentration": {}, "pooled": {}, "consistency": {}}

    for name in ("PDL1_FAB_SPR", "IL3_SPR"):
        out["per_concentration"][name] = {}
        for conc in ["10nM", "31.6nM", "100nM", "316.2nM", "1000nM"]:
            d = df[(df.dataset == name) & (df.conc == conc)]
            if len(d) == 0:
                continue
            s = summarise(d)
            s["share_ci95"] = cluster_ci(d, _share, n=1000)
            s["ratio_ci95"] = cluster_ci(d, _ratio, n=1000)
            out["per_concentration"][name][conc] = s
            print("[e23] %-12s %-7s curves %3d rec %4d cens %.3f share %.3f ratio %.2f"
                  % (name, conc, s["n_curves"], s["n_records"], s["censored_share"],
                     s["share_eps_below_1"], s["ratio_log"]))
        d = df[df.dataset == name]
        s = summarise(d)
        s["share_ci95"] = cluster_ci(d, _share, n=1000)
        s["ratio_ci95"] = cluster_ci(d, _ratio, n=1000)
        out["pooled"][name] = s
        out["consistency"][name] = consistency(curves, name)
        print("[e23] %-12s POOLED curves %3d rec %4d cens %.3f share %.3f [%.3f, %.3f] ratio %.2f [%.2f, %.2f]"
              % (name, s["n_curves"], s["n_records"], s["censored_share"],
                 s["share_eps_below_1"], s["share_ci95"][0], s["share_ci95"][1],
                 s["ratio_log"], s["ratio_ci95"][0], s["ratio_ci95"][1]))

    s = summarise(df)
    s["share_ci95"] = cluster_ci(df, _share, n=1000)
    s["ratio_ci95"] = cluster_ci(df, _ratio, n=1000)
    out["pooled"]["ALL"] = s
    print("[e23] ALL POOLED curves %d rec %d cens %.3f share %.3f [%.3f, %.3f] ratio %.2f [%.2f, %.2f]"
          % (s["n_curves"], s["n_records"], s["censored_share"], s["share_eps_below_1"],
             s["share_ci95"][0], s["share_ci95"][1], s["ratio_log"],
             s["ratio_ci95"][0], s["ratio_ci95"][1]))

    out["curves"] = [{k: c[k] for k in c if k != "ladder"} |
                     {"ladder": [{"frac": r["frac"], "T_diss": r["T_diss"], "k_off": r["k_off"],
                                  "censored": r["censored"]} for r in c["ladder"]]}
                     if c.get("ok") else c for c in curves]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("[e23] wrote %s" % args.out)


if __name__ == "__main__":
    main()
