# 04_lib — shared library, from-scratch rebuild, and the benchmark gate

| File | What it is |
|---|---|
| `ke03_lib.py` | simulator / fitter shared by `e9_generate.py`, `e9_misspec.py`, `e2_controls.py` |
| `ke03_newdata.py` | loader for the Germinal BLI archive (`../rawdata/germinal_bli.zip`) |
| `ke03_multisys.py` | multi-system helpers used by the rebuild |
| `build_koff_window_benchmark.py` | rebuilds `dataset/` from `../rawdata/` (numpy + scipy) |
| `check_benchmark_gate.py` | deterministic gate over `dataset/` (standard library only) |
| `test_benchmark_gate.py` | bidirectional self-test of the gate (standard library only) |
| `dataset/` | the construction-time dataset the gate checks (pre-release schema) |

## What runs out of the box

```
python check_benchmark_gate.py     # -> gate passes, exit 0
python test_benchmark_gate.py      # -> clean PASS, then each planted violation FAILs, exit 0
```

Both need only the Python standard library and read `dataset/` next to them, so
the gate and its self-test can be checked without rebuilding anything. Set
`KE03_ROOT` to gate a dataset stored elsewhere.

## Rebuilding the benchmark from raw data

```
python build_koff_window_benchmark.py
```

Needs numpy + scipy and the two public packages under `../rawdata/` (the Germinal
BLI archive and the T200 example recording, both shipped). It rewrites `dataset/`,
so run it only when you want a fresh build — the released benchmark used in the
paper is `../kdd/data/benchmark.csv`.

## Two tools that are not here

`reconcile_benchmark_envs.py` (compares two machines) and `validate_outputs.py`
(checks the whole report tree) are workspace tools of the full project, not part
of the public artifact.

## Note on `dataset/`

`dataset/` holds the construction-time dataset in the pre-release schema
(`k_off_ref`, `T_diss_s`, `ci95_width_usable`, ...), which is what the gate
validates. It is the same 3515 records (Arm S 2925 + Arm R 590) as the released
benchmark, curated there to the 23 fields the paper documents.
