#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E21 - drop-in ingestion for an additional SPR/BLI dataset (L).

Expanding the benchmark to new instruments or new antibody-antigen systems is a
data problem, not a modelling problem: the window protocol already exists.  This
script is the ingestion path a collaborator (or a future release) can run on a
new folder of curves, without touching the released benchmark:

    python e21_expand_spr.py --dir ../../rawdata/new_spr --out e21_expand_spr.json

It reuses the single-source modules for everything that matters:
  * parsing and column selection: ke03_newdata._parse_matrix / _curve_score
  * fitting and the 5-fraction ladder: ke03_multisys.fit_trace /
    truncation_ladder (1:1 Langmuir, profile CI, censored flag)

Accepted input: one file per curve (.csv/.tsv/.txt), first column time, other
columns response channels (header rows are skipped automatically; Germinal-style
tab matrices work as-is).  A sub-directory name is used as the system label.

Output per curve: k_off at the full window, eps_full = k_off * T_diss, the
ladder (5 fractions), n_censored, amp_uncensored, usable / replicated flags.
Output per system: n, share with eps_full < 1, median amp_uncensored,
censored count -- the same quantities the paper reports for the six Germinal
systems, so a new dataset can be read against them directly.

With the repository as shipped, `rawdata/new_spr/` is an empty drop-box (its
README explains the layout) and the smoke-test output `e21_expand_spr.json`
was produced from the two real curves in
04_lib/kinetics-identifiability/data/minimal_test.  The two SPR design packages
used in the paper (PDL1_FAB, IL3) are not redistributed; their outputs travel as
e21_external_pdl1.json / e21_external_il3.json and are summarised by
e22_external_spr.py.  See DATA_EXTENSION_JKL.md.
"""

import argparse
import json
import os
import sys

import numpy as np


def _iter_files(root):
    exts = (".csv", ".tsv", ".txt")
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if fn.lower().endswith(exts):
                yield os.path.join(dirpath, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("..", "..", "rawdata", "new_spr"))
    ap.add_argument("--libdir", default=os.path.join("..", "..", "04_lib"))
    ap.add_argument("--out", default="e21_expand_spr.json")
    args = ap.parse_args()

    if args.libdir not in sys.path:
        sys.path.insert(0, args.libdir)
    import ke03_newdata as ND
    import ke03_multisys as MS

    files = list(_iter_files(args.dir)) if os.path.isdir(args.dir) else []
    if not files:
        reason = ("input directory not found: %s" % args.dir if not os.path.isdir(args.dir)
                  else "no .csv/.tsv/.txt curves in %s (see rawdata/new_spr/README.md)" % args.dir)
        out = {"status": "blocked", "reason": reason,
               "how_to_run": "put one file per curve in that directory and re-run"}
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print("[e21] blocked: %s" % reason)
        return

    rows, errors = [], []
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        system = os.path.basename(os.path.dirname(path)) or "external"
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
        if raw.count(",") > raw.count("\t"):          # CSV -> the tab format _parse_matrix expects
            raw = raw.replace(",", "\t")
        t, ch = ND._parse_matrix(raw)
        if t is None or len(t) < 50:
            errors.append({"file": os.path.basename(path), "error": "unparseable or <50 points"})
            continue
        best, bi = -np.inf, None
        for j in range(ch.shape[1]):
            s, _ = ND._curve_score(t, ch[:, j])
            if s > best:
                best, bi = s, j
        if bi is None:
            errors.append({"file": os.path.basename(path), "error": "no usable response column"})
            continue
        tr = ND.Trace(t, ch[:, bi], stem, system, bi + 1)
        if tr.nan_frac > 0.5:
            errors.append({"file": os.path.basename(path), "error": "nan_frac > 0.5"})
            continue
        res = MS.run_trace(tr)
        if not res.get("ok"):
            errors.append({"file": os.path.basename(path), "error": res.get("error", "fit failed")})
            continue
        rows.append({"system": system, "curve": stem, "k_on": res["k_on"], "k_off": res["k_off"],
                     "Rmax": res["Rmax"], "eps_full": res["eps_full"],
                     "n_censored": res["n_censored"], "n_usable_levels": res["n_usable_levels"],
                     "amp_uncensored": res["amp_uncensored"], "usable": res["usable"],
                     "replicated": res["replicated"],
                     "ladder": res["ladder"]})
        print("[e21] %s/%s: k_off=%.3g eps_full=%.2f censored=%d amp_unc=%.2f"
              % (system, stem, res["k_off"], res["eps_full"], res["n_censored"],
                 res["amp_uncensored"] if np.isfinite(res["amp_uncensored"]) else float("nan")))

    by_sys = {}
    for r in rows:
        by_sys.setdefault(r["system"], []).append(r)
    summary = {}
    for s, rs in sorted(by_sys.items()):
        amps = [r["amp_uncensored"] for r in rs if np.isfinite(r["amp_uncensored"])]
        summary[s] = {
            "n": len(rs),
            "share_eps_below_1": float(np.mean([r["eps_full"] < 1.0 for r in rs])),
            "median_eps_full": float(np.median([r["eps_full"] for r in rs])),
            "median_amp_uncensored": float(np.median(amps)) if amps else None,
            "n_with_censored": int(sum(r["n_censored"] > 0 for r in rs)),
            "frac_replicated": float(np.mean([r["replicated"] for r in rs])),
        }
        print("[e21] system %s: n=%d share(eps<1)=%.2f median_amp=%.2f"
              % (s, summary[s]["n"], summary[s]["share_eps_below_1"],
                 summary[s]["median_amp_uncensored"] or float("nan")))

    out = {"status": "ok", "input_dir": args.dir, "n_curves": len(rows),
           "n_errors": len(errors), "errors": errors, "by_system": summary,
           "curves": rows}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("[e21] wrote %s (%d curves, %d errors)" % (args.out, len(rows), len(errors)))


if __name__ == "__main__":
    main()
