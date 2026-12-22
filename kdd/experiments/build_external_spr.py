#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert the E23 external SPR curves into the held-out Arm X table."""

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)


def main():
    src = os.path.join(HERE, "e23_spr_all_conc.json")
    j = json.load(open(src, encoding="utf-8"))
    rows = []
    for c in j["curves"]:
        if not c.get("ok"):
            continue
        for r in c["ladder"]:
            err = abs(float(np.log(float(r["k_off"]) / float(c["k_off"]))))
            rows.append(
                {
                    "record_id": "X_%s_%s_f%.2f"
                    % (c["dataset"], c["curve"], float(r["frac"])),
                    "arm": "X",
                    "modality": "real",
                    "instrument": "SPR",
                    "source": "zenodo20221722",
                    "dataset": c["dataset"],
                    "system": c["dataset"],
                    "conc": c["conc"],
                    "conc_nM": c["conc_nM"],
                    "curve": c["curve"],
                    "antibody": c["antibody"],
                    "truncation_frac": float(r["frac"]),
                    "T_diss_s": float(r["T_diss"]),
                    "k_off_ref": float(c["k_off"]),
                    "k_off_hat": float(r["k_off"]),
                    "k_on_ref": float(c["k_on"]),
                    "Rmax": float(c["Rmax"]),
                    "eps_diss": float(c["k_off"]) * float(r["T_diss"]),
                    "censored": bool(r["censored"]),
                    "invalid": bool(r["censored"]) or err > np.log(1.2),
                    "log_error": float(err),
                    "n_usable_levels": int(c["n_usable_levels"]),
                    "usable": bool(c["usable"]),
                    "replicated": bool(c["replicated"]),
                }
            )
    df = pd.DataFrame(rows)
    out = os.path.join(KDD, "data", "external", "external_spr.csv")
    df.to_csv(out, index=False)
    print("wrote", out, df.shape, "curves", df.curve.nunique(),
          "invalid", round(float(df.invalid.mean()), 3))


if __name__ == "__main__":
    main()
