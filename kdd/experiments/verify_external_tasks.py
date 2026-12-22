#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify the Task S and external BLI numbers quoted in the paper."""

import json
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
SEQ = json.load(open(os.path.join(HERE, "sequence_tasks.json"), encoding="utf-8"))
BLI = json.load(open(os.path.join(HERE, "external_bli.json"), encoding="utf-8"))
SPR = json.load(open(os.path.join(HERE, "external_spr_tasks.json"), encoding="utf-8"))
VTRACE = json.load(open(os.path.join(HERE, "task_v_trace.json"), encoding="utf-8"))

CHECKS = [
    ("sequence n", SEQ["definition"]["n"], 364),
    ("sequence antigens", SEQ["definition"]["n_antigens"], 11),
    ("seen-target ridge MAE", SEQ["seen_target"]["ridge"]["mae"], 0.422),
    ("seen-target ridge Spearman", SEQ["seen_target"]["ridge"]["spearman"], 0.805),
    ("seen-target ridge R2", SEQ["seen_target"]["ridge"]["r2"], 0.578),
    ("seen-target HGB MAE", SEQ["seen_target"]["hgb"]["mae"], 0.475),
    ("seen-target HGB Spearman", SEQ["seen_target"]["hgb"]["spearman"], 0.735),
    ("seen-target HGB R2", SEQ["seen_target"]["hgb"]["r2"], 0.447),
    ("new-target ridge Spearman", SEQ["new_target"]["ridge"]["spearman"], -0.148),
    ("new-target HGB Spearman", SEQ["new_target"]["hgb"]["spearman"], -0.199),
    ("new-target-seq ridge MAE", SEQ["new_target_sequence"]["ridge"]["mae"], 0.861),
    ("new-target-seq ridge Spearman",
     SEQ["new_target_sequence"]["ridge"]["spearman"], 0.305),
    ("new-target-seq ridge R2", SEQ["new_target_sequence"]["ridge"]["r2"], -0.402),
    ("external BLI curves", BLI["n_curves"], 8),
    ("external BLI antibodies", BLI["n_antibodies"], 2),
    ("external SPR records", SPR["external"]["logistic"]["n"], 6780),
    ("external SPR curves", SPR["external"]["logistic"]["n_curves"], 1356),
    ("external SPR invalid rate", SPR["external"]["logistic"]["invalid_rate"], 0.708),
    ("SPR in-domain logistic AUROC", SPR["in_domain"]["logistic"]["auroc"], 0.856),
    ("SPR in-domain HGB AUROC", SPR["in_domain"]["hgb"]["auroc"], 0.891),
    ("SPR external logistic AUROC", SPR["external"]["logistic"]["auroc"], 0.899),
    ("SPR external HGB AUROC", SPR["external"]["hgb"]["auroc"], 0.868),
    ("Task V-trace records", VTRACE["definition"]["n"], 584),
    ("Task V-trace AUROC", VTRACE["trace_only_auroc"], 0.822),
    ("Task V-trace summary gate", VTRACE["summary_gate_auroc"], 0.822),
]


def main():
    bad = 0
    for name, got, want in CHECKS:
        ok = abs(float(got) - float(want)) <= 2e-3
        print("%-34s %10.4f  want %8.3f  %s" % (name, float(got), float(want), "PASS" if ok else "FAIL"))
        bad += not ok
    # reference k_off and the 10% window result
    refs = {s["antibody"]: s["k_off_ref_1_s"] for s in BLI["summaries"]}
    ten = {r["antibody"]: r["log_error"] for r in BLI["ladder"] if r["truncation_frac"] == 0.1}
    for name, got, want in [
        ("L1AM04 1:1 k_off_ref", refs["L1AM04"], 0.0217),
        ("T1AM09 1:1 k_off_ref", refs["T1AM09"], 0.0075),
        ("L1AM04 10% log error", ten["L1AM04"], 0.0975),
        ("T1AM09 10% log error", ten["T1AM09"], 0.1637),
    ]:
        ok = abs(got - want) <= 2e-3
        print("%-34s %10.4f  want %8.4f  %s" % (name, got, want, "PASS" if ok else "FAIL"))
        bad += not ok
    print("%d/%d passed" % (len(CHECKS) + 4 - bad, len(CHECKS) + 4))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
