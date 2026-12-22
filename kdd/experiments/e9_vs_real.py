#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E9 audit · does the simulator reproduce the real window-limited error?

WHY THIS EXISTS
---------------
E9 makes a controlled claim on simulated data.  That claim is only relevant to
the real benchmark if the simulator and the instrument disagree by a little, not
by an order of magnitude.  This script is the bridge: it puts the real
window-binned error next to the simulated one at matched window numbers and
prints the ratio.

WHAT MAKES THE COMPARISON FAIR
------------------------------
* Only Arm S of the real benchmark is used (the arm with a generating parameter).
* Censored real records are excluded: their profile interval never closed, so
  they carry no interval at all, and the simulator does not have an equivalent
  state.  They are reported separately as a fraction, because excluding them
  silently would be the easy way to make the two curves agree.
* Bins are the same on both sides, computed from ``eps`` itself.
* No tuning: the script has no parameters to make the agreement better.

USAGE
-----
    python e9_vs_real.py --sim main_records.csv
    python e9_vs_real.py --rel-only      # real side only, no simulator needed
"""

import argparse
import os
import numpy as np
import pandas as pd

EDGES = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]
DEFAULT_REAL = os.path.join("..", "data", "benchmark.csv")


def real_table(path):
    d = pd.read_csv(path)
    s = d[(d.arm == "S") & d.k_off_true.notna() & d.k_off_hat.notna() & d.eps_diss.gt(0)].copy()
    s["rel"] = (s.k_off_hat - s.k_off_true).abs() / s.k_off_true
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (s.eps_diss >= lo) & (s.eps_diss < hi)
        sub = s[m]
        if len(sub) == 0:
            continue
        nc = sub[~sub.censored]
        out.append(dict(eps_lo=lo, eps_hi=hi, n=len(sub),
                        n_cens=int(sub.censored.sum()),
                        med_all=float(sub.rel.median()),
                        med_uncens=float(nc.rel.median()) if len(nc) else np.nan))
    return s, pd.DataFrame(out)


def sim_table(path):
    d = pd.read_csv(path)
    d["rel"] = (d.k_off_hat - d.k_off_true).abs() / d.k_off_true
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (d.eps_target >= lo) & (d.eps_target < hi)
        sub = d[m]
        if len(sub) == 0:
            continue
        nb = sub[~sub.at_bound] if "at_bound" in sub else sub
        out.append(dict(eps_lo=lo, eps_hi=hi, n=len(sub),
                        n_bound=int(sub.at_bound.sum()) if "at_bound" in sub else 0,
                        med_all=float(sub.rel.median()),
                        med_nobound=float(nb.rel.median()) if len(nb) else np.nan))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=DEFAULT_REAL)
    ap.add_argument("--sim", default="main_records.csv")
    ap.add_argument("--rel-only", action="store_true")
    ap.add_argument("--out", default="e9_vs_real.csv")
    args = ap.parse_args()

    s, rt = real_table(args.real)
    print(f"[audit] real Arm S n={len(s)}  censored={int(s.censored.sum())} "
          f"({s.censored.mean()*100:.1f}%)")
    print("\n[audit] real, by window number")
    print(rt.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if args.rel_only:
        return

    try:
        st = sim_table(args.sim)
    except FileNotFoundError:
        print(f"\n[audit] {args.sim} not found -- run e9_generate.py first")
        return

    print("\n[audit] simulated, by window number")
    print(st.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    m = rt.merge(st, on=["eps_lo", "eps_hi"], suffixes=("_real", "_sim"))
    m["ratio_all"] = m.med_all_sim / m.med_all_real
    m["ratio_clean"] = m.med_nobound / m.med_uncens
    m["log_ratio"] = np.log10(m.ratio_clean)

    print("\n[audit] simulated / real  (clean = uncensored real vs non-bound simulated)")
    print(m[["eps_lo", "eps_hi", "n_real", "n_sim", "med_uncens",
             "med_nobound", "ratio_clean", "log_ratio"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    bad = m[np.abs(m.log_ratio) > np.log10(2.0)]
    if len(bad):
        print(f"\n[audit] FLAG: {len(bad)} bin(s) differ by more than 2x --")
        print("        the simulator is not reproducing the real mechanism there.")
        print("        Do not report E9 as a model of the real data until this is explained.")
    else:
        print("\n[audit] OK: every bin agrees within a factor of two.")

    m.to_csv(args.out, index=False)
    print(f"\n[audit] wrote {args.out}")


if __name__ == "__main__":
    main()
