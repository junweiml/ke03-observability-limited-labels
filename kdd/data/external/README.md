# External data used by the D&B release

These files support **Task S** (sequence-to-k_dis) and the external BLI window
audit. They are kept separate from `data/benchmark.csv`; the 3,515-record
window benchmark is unchanged.

## 1. 486-antibody sequence set

Source: Zenodo record 15707494,
<https://zenodo.org/records/15707494>, file
`00Library_Biophysics_486Abs(1).csv`, from the study
"High-throughput machine learning-aided antibody discovery for cell surface
antigens" (Institute for Protein Innovation).

- `seq486_source.csv`: the downloaded table, unchanged.
- `seq486.csv`: cleaned 486-row table. The columns are `antibody_id`,
  `antigen`, `hc_germline`, `lc_germline`, `cdrh3`, `kdis_1_s`, `kd_nM`,
  `ka_1_Ms`, `psr`, `sec`.
- 364/486 rows have a numeric `kdis_1_s`; Task S uses those 364 rows.
- The dataset is *not* window-annotated. It has one VH germline (VH1-69), four
  LC germlines, 11 target labels and 485 unique CDRH3 strings.
- Redistribution note: the upstream study/dataset is recorded in the FLAb
  dataset index as CC BY-NC 4.0; verify the Zenodo record before commercial
  reuse. This artifact uses it for non-commercial research and cites the
  record.

## 2. UniProt target sequences

Source: UniProt REST (accessed 2026-12-22), CC BY 4.0. `target_sequences.csv`
holds the 11 human target antigen sequences used only by the Task S
target-sequence variant. `source` states the exact FASTA URL. Target identity
is still unseen in the grouped split; only amino-acid composition and length
are given to the model.

## 3. Dryad Mtb mAb BLI kinetics

Source: Dryad <https://doi.org/10.5061/dryad.dv41ns200>, from
Ishida et al., *Communications Biology* 4:1181 (2021),
<https://doi.org/10.1038/s42003-021-02714-w>. The Dryad readme states
"Licenses/restrictions placed on the data: None".

- `mtb_bli_kinetics_raw.csv`: original downloaded table (1,600 rows, 27
  variables; the readme says 751 rows, but the downloaded table stacks the
  three time grids and has 1,600 rows with NaNs).
- `mtb_bli_curves.csv`: long form, 12 curves (L1AM04, T1AM09 and the CS-35
  control; four concentrations each), with `time_s`, `signal`,
  `t_assoc_s`, `t_diss_full_s` and `phase`.
- `mtb_bli_ladder.csv`: the 2 human mAbs x 5 truncation fractions used by
  `experiments/external_bli.py`; the fits are 1:1 re-fits, while the original
  study published a global 2:1 fit.
- `mtb_bli_epitope_binning.csv` and `mtb_bli_readme.txt`: original supporting
  files, not used by the benchmark tasks.
- Association starts at 480 s for the L1AM04/T1AM09 exports and at 540 s for
  CS-35. The full dissociation windows are 59.83 s, 119.84 s and 199.81 s.

## 4. Reproduce

From `kdd/experiments/`:

```bash
python build_external_spr.py       # rebuild external_spr.csv from e23 JSON
python sequence_tasks.py
python external_bli.py
python external_spr_tasks.py
python verify_external_tasks.py    # expected: 29/29 passed
```

Task S uses `data/splits/seq486_random_5fold.csv` (seen target),
`data/splits/seq486_antigen_5fold.csv` (new target), and the target-sequence
variant of the latter. The external BLI audit uses the 8 L1AM04/T1AM09
curves; CS-35 is retained in the raw/curve tables but is not part of the audit.

## 5. External SPR arm

`external_spr.csv` contains 6,780 records from 1,356 usable curves in the two
Germinal SPR packages (PDL1_FAB and IL3; source Zenodo 20221722, CC-BY-4.0).
The reference is the full-window 1:1 fit; 70.8% of records meet the 20%
validity definition. This arm is kept separate from the 3,515-record
benchmark. A common four-feature gate trained on Arm S transfers to it at
AUROC 0.899 (logistic) and 0.868 (gradient boosting); see
`experiments/external_spr_tasks.json`.
