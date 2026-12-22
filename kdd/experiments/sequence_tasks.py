#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Task S: sequence-to-k_dis baselines on the 486-antibody external set.

Three regimes are reported:

* seen_target: 5-fold random split by antibody; the target antigen is a
  categorical input, so this tests a new antibody against a known target.
* new_target: 5-fold grouped by antigen; the antigen is not an input, so this
  tests a new target.
* new_target_sequence: the same grouped split, but a UniProt antigen sequence
  is provided as amino-acid composition + length; target identity is still
  unseen.  This tests whether a known target sequence helps a new target.

The target is log10(k_dis / s^-1), using the 364 antibodies for which a
kinetic fit is reported.  The source file and the split files are in
data/external/ and data/splits/.
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
DATA = os.path.join(KDD, "data")
AAS = "ACDEFGHIKLMNPQRSTVWY"


def aa_features(cdrh3):
    seq = str(cdrh3)
    n = max(len(seq), 1)
    return [len(seq)] + [seq.count(a) / n for a in AAS]


def feature_frame(df, include_antigen, target_sequences=None):
    rows = []
    for _, r in df.iterrows():
        rows.append(aa_features(r.cdrh3))
    cols = ["cdrh3_len"] + ["aa_" + a for a in AAS]
    X = pd.DataFrame(rows, columns=cols, index=df.index)
    for lc in sorted(df.lc_germline.dropna().unique()):
        X["lc_" + lc] = (df.lc_germline == lc).astype(float)
    if include_antigen:
        for ag in sorted(df.antigen.dropna().unique()):
            X["ag_" + ag] = (df.antigen == ag).astype(float)
    if target_sequences is not None:
        rows = []
        for _, r in df.iterrows():
            seq = target_sequences.get(r.antigen, "")
            rows.append(aa_features(seq))
        Xt = pd.DataFrame(
            rows,
            columns=["agseq_len"] + ["agseq_" + a for a in AAS],
            index=df.index,
        )
        X = pd.concat([X, Xt], axis=1)
    return X


def run_split(df, split_path, include_antigen, model, target_sequences=None,
              alpha=1.0, scale=False):
    sp = pd.read_csv(split_path)
    m = df.merge(sp[["antibody_id", "fold"]], on="antibody_id", how="inner")
    if len(m) != len(df):
        raise ValueError("split does not cover all training rows")
    X = feature_frame(m, include_antigen, target_sequences)
    y = np.log10(m.kdis_1_s.astype(float))
    yp = np.full(len(m), np.nan)
    for fold in sorted(sp.fold.unique()):
        test = m.fold.values == fold
        est = (
            (make_pipeline(StandardScaler(), Ridge(alpha=alpha)) if scale else Ridge(alpha=alpha))
            if model == "ridge"
            else HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=1
            )
        )
        est.fit(X.loc[~test], y.loc[~test])
        yp[test] = est.predict(X.loc[test])
    return {
        "mae": float(mean_absolute_error(y, yp)),
        "spearman": float(spearmanr(y, yp).statistic),
        "r2": float(r2_score(y, yp)),
        "n_folds": int(sp.fold.nunique()),
    }


def main():
    df = pd.read_csv(os.path.join(DATA, "external", "seq486.csv"))
    df = df[df.kdis_1_s.notna()].reset_index(drop=True)
    ts = pd.read_csv(os.path.join(DATA, "external", "target_sequences.csv"))
    target_sequences = dict(zip(ts.antigen, ts.sequence))
    out = {
        "definition": {
            "target": "log10(k_dis / s^-1)",
            "features": "CDRH3 amino-acid composition + length + LC germline",
            "seen_target_extra": "one-hot target antigen",
            "n": int(len(df)),
            "n_antigens": int(df.antigen.nunique()),
        },
        "seen_target": {
            "ridge": run_split(
                df,
                os.path.join(DATA, "splits", "seq486_random_5fold.csv"),
                True,
                "ridge",
            ),
            "hgb": run_split(
                df,
                os.path.join(DATA, "splits", "seq486_random_5fold.csv"),
                True,
                "hgb",
            ),
        },
        "new_target": {
            "ridge": run_split(
                df,
                os.path.join(DATA, "splits", "seq486_antigen_5fold.csv"),
                False,
                "ridge",
            ),
            "hgb": run_split(
                df,
                os.path.join(DATA, "splits", "seq486_antigen_5fold.csv"),
                False,
                "hgb",
            ),
        },
        "new_target_sequence": {
            "ridge": run_split(
                df,
                os.path.join(DATA, "splits", "seq486_antigen_5fold.csv"),
                False,
                "ridge",
                target_sequences=target_sequences,
                alpha=10.0,
                scale=True,
            ),
        },
    }
    path = os.path.join(HERE, "sequence_tasks.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
