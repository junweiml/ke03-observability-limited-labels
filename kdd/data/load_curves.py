"""Load the released real-curve arrays (`curves.npz`).

Returns one dict per curve.  Each dict has its cycles as (t, y, conc) triples
and the absolute association start `t_a`.  The T200 curve has eight cycles;
the Germinal BLI traces have one cycle each.
"""

import os

import numpy as np


def load_curves(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "curves.npz")
    z = np.load(path, allow_pickle=False)
    out = []
    for i, cid in enumerate(z["curve_id"]):
        cyc = np.where(z["cycle_curve"] == i)[0]
        cycles = []
        for j in cyc:
            a, b = z["cycle_offsets"][j], z["cycle_offsets"][j + 1]
            cycles.append((z["t"][a:b], z["y"][a:b], float(z["conc"][j])))
        out.append(
            {
                "curve_id": str(cid),
                "source": str(z["source"][i]),
                "system": str(z["system"][i]),
                "t_a": float(z["t_assoc"][i]),
                "cycles": cycles,
            }
        )
    return out


if __name__ == "__main__":
    cs = load_curves()
    print("curves", len(cs), "cycles", sum(len(c["cycles"]) for c in cs))
