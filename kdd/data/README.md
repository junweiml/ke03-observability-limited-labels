# Benchmark data

`benchmark.csv` / `benchmark.json` contain **3515 records** from seven
antibody-derived systems on two label-free instruments.

- **Arm S**: 2925 semi-synthetic records (117 base curves x 5 truncation levels
  x 5 noise replicates) with generating parameters.
- **Arm R**: 590 real-curve records (118 curves x 5 truncation levels), where
  the full-window fit is the reference, not a generating truth.
- `eps_diss = k_off_ref * T_diss_s` (the generating value in Arm S); it is a
  design covariate, not the truncated label.

## Targets

`invalid = censored OR |log(k_hat / k_true)| > log(1.2)` on Arm S. On Arm R,
the same target uses the full-window reference fit as a proxy. The absolute
log error is `|log(k_hat / k_true)|`.

## Splits

`splits/armS_curve_5fold.csv` gives a five-fold split grouped by physical
curve: all truncation levels and all noise replicates of a curve stay in the
same fold. `splits/armS_system_loso.csv` gives a leave-one-system-out split.

## Raw sensorgrams

The source recordings are in `../rawdata/`:

- `germinal_bli.zip`: six BLI systems, 117 real traces;
- `Example T200 Chip 1 Channel 2.txt`: one SPR recording (eight cycles).

`../04_lib/ke03_newdata.py` is the loader for the Germinal archive, and
`../04_lib/ke03_lib.py` contains the T200 loader and the shared fitter.

## Starter baselines

From `../experiments/`:

```bash
python benchmark_tasks.py
python verify_benchmark_tasks.py
```

The code, benchmark, and raw data are released under MIT (code) and
CC-BY-4.0 (derived data and bundled recordings).
