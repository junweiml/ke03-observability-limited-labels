#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check that the unified curves.npz covers the 118 benchmark curves."""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KDD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(KDD, "data"))
import load_curves as LC  # noqa: E402


def main():
    cs = LC.load_curves(os.path.join(KDD, "data", "curves.npz"))
    df = pd.read_csv(os.path.join(KDD, "data", "benchmark.csv"))
    arm_r = df[df.arm == "R"]
    ids = {c["curve_id"] for c in cs}
    bench_ids = set(arm_r.curve)
    n_cycles = sum(len(c["cycles"]) for c in cs)
    n_points = sum(sum(len(x[0]) for x in c["cycles"]) for c in cs)
    checks = [
        ("curves == 118", len(cs), 118),
        ("cycles == 125", n_cycles, 125),
        ("points == 391713", n_points, 391713),
        ("curve ids equal benchmark Arm R", int(ids == bench_ids), 1),
        ("T200 8 cycles", len(next(c for c in cs if c["curve_id"] == "T200_8cycles")["cycles"]), 8),
    ]
    bad = 0
    for name, got, want in checks:
        ok = got == want
        print("%-34s %8s  want %8s  %s" % (name, got, want, "PASS" if ok else "FAIL"))
        bad += not ok
    print("%d/%d passed" % (len(checks) - bad, len(checks)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
