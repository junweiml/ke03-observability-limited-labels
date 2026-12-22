#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""External BLI window audit on the Dryad Mtb mAb data (Ishida et al. 2021).

The two human mAbs L1AM04 and T1AM09 each have four concentrations.  We fit
the four curves of one antibody globally with the same 1:1 model used in the
main benchmark, take the full-window fit as reference, and refit after
truncating the dissociation phase to the five benchmark levels.

The source paper used a 2:1 global fit.  This re-fit is therefore a
model-mismatch stress test, not a claim that the 1:1 parameters are the
published values.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(KDD), "04_lib"))
import ke03_lib as L  # noqa: E402


TRUNCS = [1.0, 0.75, 0.5, 0.25, 0.1]
T_A_FROM_FILE = 480.0
T0 = 390.0
T_A = T_A_FROM_FILE - T0


def load_antibody(df, prefix, time_col, n_points, reported_kdis):
    specs = [
        (prefix + " 250nM", 250e-9),
        (prefix + " 125nM", 125e-9),
        (prefix + " 62.5nM", 62.5e-9),
        (prefix + " 31.3nM", 31.3e-9),
    ]
    tgrids, ys = [], []
    for col, _ in specs:
        sub = df[[time_col, col]].dropna()
        tgrids.append(sub[time_col].values - T0)
        ys.append(sub[col].values)
    conc = np.array([s[1] for s in specs])
    p0 = np.array([np.log(2.5e5), np.log(reported_kdis), 1.0] + [0.0] * 4)
    lb = np.array([np.log(1.0), np.log(1e-6), 1e-4] + [-1.0] * 4)
    ub = np.array([np.log(1e8), np.log(10.0), 10.0] + [1.0] * 4)
    return tgrids, ys, conc, p0, lb, ub, reported_kdis


def main():
    df = pd.read_csv(
        os.path.join(KDD, "data", "external", "mtb_bli_kinetics_raw.csv")
    )
    config = [
        ("L1AM04", "Time0", 0.019),
        ("T1AM09", "Time1", 0.0069),
    ]
    rows = []
    summaries = []
    for name, time_col, reported in config:
        tgrids, ys, conc, p0, lb, ub, reported = load_antibody(
            df, name, time_col, len(df), reported
        )
        full = L.fit(tgrids, ys, conc, T_A, p0, lb, ub, max_nfev=20000)
        k_ref = float(np.exp(full.x[1]))
        t_full = max(t[-1] - T_A for t in tgrids)
        summaries.append(
            {
                "antibody": name,
                "k_off_ref_1_s": k_ref,
                "k_on_ref_1_Ms": float(np.exp(full.x[0])),
                "Rmax": float(full.x[2]),
                "T_diss_full_s": float(t_full),
                "reported_k_dis_1_s": float(reported),
                "full_fit_cost": float(full.cost),
            }
        )
        for frac in TRUNCS:
            tt, yy = [], []
            for t, y in zip(tgrids, ys):
                keep = t <= T_A + frac * (t[-1] - T_A)
                tt.append(t[keep])
                yy.append(y[keep])
            rr = L.fit(tt, yy, conc, T_A, full.x, lb, ub, max_nfev=20000)
            k_hat = float(np.exp(rr.x[1]))
            t_diss = frac * t_full
            rows.append(
                {
                    "antibody": name,
                    "truncation_frac": frac,
                    "T_diss_s": float(t_diss),
                    "k_off_hat_1_s": k_hat,
                    "eps_diss": float(k_ref * t_diss),
                    "log_error": float(abs(np.log(k_hat / k_ref))),
                    "cost": float(rr.cost),
                }
            )
    out = {
        "source": "Dryad doi:10.5061/dryad.dv41ns200 (Ishida et al. 2021)",
        "n_curves": 8,
        "n_antibodies": 2,
        "t_assoc_s": T_A,
        "truncs": TRUNCS,
        "model": "1:1 Langmuir with per-cycle offsets; global fit per antibody",
        "summaries": summaries,
        "ladder": rows,
    }
    with open(os.path.join(HERE, "external_bli.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(KDD, "data", "external", "mtb_bli_ladder.csv"), index=False
    )
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
