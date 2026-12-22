#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify the D&B task baselines reported in the paper.

Reads experiments/benchmark_tasks.json and compares the numbers quoted in
Section 3.6 with the stored results.  Exit code 0 = all pass.
"""

import json
import os
import sys


CHECKS = [
    ("validity logistic Arm S AUROC", ("validity", "logistic", "arm_S_cv", "auroc"), 0.958, 2e-3),
    ("validity hgb Arm S AUROC", ("validity", "hgb", "arm_S_cv", "auroc"), 0.955, 2e-3),
    ("validity logistic Arm R AUROC", ("validity", "logistic", "arm_R_transfer", "auroc"), 0.816, 2e-3),
    ("validity hgb Arm R AUROC", ("validity", "hgb", "arm_R_transfer", "auroc"), 0.837, 2e-3),
    ("error ridge Arm S MAE", ("error", "ridge", "arm_S_cv", "mae"), 0.955, 2e-3),
    ("error hgb Arm S MAE", ("error", "hgb", "arm_S_cv", "mae"), 0.419, 2e-3),
    ("error ridge Arm R Spearman", ("error", "ridge", "arm_R_transfer", "spearman"), 0.060, 2e-3),
    ("error hgb Arm R Spearman", ("error", "hgb", "arm_R_transfer", "spearman"), 0.400, 2e-3),
    ("validity logistic system-LOSO AUROC", ("validity", "logistic", "arm_S_system_loso", "auroc"), 0.956, 2e-3),
    ("validity hgb system-LOSO AUROC", ("validity", "hgb", "arm_S_system_loso", "auroc"), 0.948, 2e-3),
    ("error ridge system-LOSO MAE", ("error", "ridge", "arm_S_system_loso", "mae"), 1.103, 2e-3),
    ("error hgb system-LOSO MAE", ("error", "hgb", "arm_S_system_loso", "mae"), 0.468, 2e-3),
    ("ranking rule overlap", ("ranking", "rule_overlap"), 0.182, 2e-3),
    ("ranking ridge overlap", ("ranking", "ridge", "overlap"), 0.409, 2e-3),
    ("ranking hgb overlap", ("ranking", "hgb", "overlap"), 0.136, 2e-3),
    ("ranking huber overlap", ("ranking", "huber", "overlap"), 0.545, 2e-3),
    ("ranking huber Spearman", ("ranking", "huber", "spearman"), 0.582, 2e-3),
]


def get(obj, keys):
    for k in keys:
        obj = obj[k]
    return float(obj)


def main():
    path = os.path.join(os.path.dirname(__file__), "benchmark_tasks.json")
    j = json.load(open(path, encoding="utf-8"))
    bad = 0
    for name, keys, want, tol in CHECKS:
        got = get(j, keys)
        ok = abs(got - want) <= tol
        print("%-36s %8.4f  want %.3f  %s" % (name, got, want, "PASS" if ok else "FAIL"))
        bad += (not ok)
    print("%d/%d passed" % (len(CHECKS) - bad, len(CHECKS)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
