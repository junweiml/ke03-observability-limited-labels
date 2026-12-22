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

The code and core benchmark are released under MIT (code) and CC-BY-4.0
(derived benchmark and bundled recordings); external additions follow their
upstream terms (see below).

## External additions (D&B)

- `external/seq486.csv`: 486 antibodies (CDRH3, LC germline, target); 364 have
  an SPR k_dis label. Used by `experiments/sequence_tasks.py`.
- `external/mtb_bli_curves.csv`: 8 raw BLI curves from two human anti-AM mAbs
  (plus 4 CS-35 control curves), used by `experiments/external_bli.py`.
- `external/mtb_bli_ladder.csv`: 1:1 re-fit window ladder for the two human
  mAbs.
- `external/external_spr.csv`: 6,780 records from 1,356 usable Germinal SPR
  curves (reference-relative external arm).

These external files are **not** merged into `benchmark.csv`; the 3,515-record
window benchmark and its 59.0/71.5 numbers are unchanged. See
`external/README.md` for the source citations and licence notes.

## Unified curve arrays

`curves.npz` stores the 118 benchmark curves as concatenated arrays with
`curve_offsets` / `cycle_offsets` and `cycle_curve`; the T200 curve has eight
cycles and the 117 Germinal BLI curves one cycle each. It contains 125 cycles
and 391,713 points. `load_curves.py` returns one dict per curve with
`(t, y, concentration)` cycles and `t_a`. The benchmark's per-record `n_points`
can differ by a few edge points because the ladder truncates to the common
`T_END`.
