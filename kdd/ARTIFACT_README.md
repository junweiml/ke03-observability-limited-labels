# Artifact: Observability-Limited Labels

This directory contains everything needed to check the numbers in the paper
without trusting the prose. It is organised so that a reviewer can run one
command and see a PASS/FAIL table for every headline claim. The artifact is
submitted to the KDD 2027 **Datasets & Benchmarks** track; the public repository
is https://github.com/junweiml/ke03-observability-limited-labels .

## Requirements

- Python >= 3.11 (paper environment: 3.13.14; `requirements.txt` has fallback pins for 3.11)
- `numpy`, `pandas` for verification (no network, no rawdata needed)
- `scipy` for regenerating the controlled grid
- `scikit-learn` for the D&B starter baselines
- `matplotlib` only if you want to redraw the figures
- `torch` (CPU) only for the trace gate of §4.7 (`e14_validity_gate.py --no-trace` skips it)

Pinned versions used in the paper: numpy 2.5.5, scipy 1.18.1, pandas 3.0.1,
scikit-learn 1.8.0, Python 3.13.14; torch 2.16.0 (CPU) for the trace gate only. On Python 3.11 the
requirements file selects numpy 2.3.3 / scipy 1.16.3 / pandas 2.3.3 instead;
the released aggregates were unchanged under that fallback.

## One command

```bash
run_all.cmd                  # Windows
python verify_numbers.py     # or directly; defaults to data/ and experiments/
```

Expected output ends with `254/254 passed`. Every row shows the number printed in
the paper and the number recomputed from the released data; a discrepancy is a
FAIL, not a warning. `run_all.cmd` then runs the submission compliance check,
which is expected to report **9/10** until the author block is filled in.

The D&B starter baselines and their assertions are run separately:

```bash
cd experiments
python benchmark_tasks.py
python verify_benchmark_tasks.py    # expected: 17/17 passed
python sequence_tasks.py            # Task S, 364 antibodies
python external_bli.py              # external Dryad BLI audit
python build_external_spr.py        # rebuild external SPR arm
python external_spr_tasks.py        # external SPR transfer gate
python verify_external_tasks.py     # expected: 29/29 passed
python verify_curves.py             # expected: 5/5 passed
```

## What is here

```
run_all.cmd                  one-command runner (verify + compliance)
reproduce_all.py             cross-platform one-command runner (verify + compliance, parses results)
CITATION.cff                 citation metadata for the artifact
verify_numbers.py            recompute 254 headline numbers, PASS/FAIL per claim
verify_benchmark_tasks.py    verify the D&B task baseline numbers (in experiments/)
check_submission.py          pre-submission compliance check of the PDF
apply_authors.py             fill the single-blind author block from authors.json
data/benchmark.csv           the released benchmark (3515 records), ASCII path
data/benchmark.json          same records with metadata (n, truncs, reps, seed)
experiments/
  e9_generate.py             controlled grid: eps as an experimental variable
  e9_estimators.py           estimator-family sweep (Table 2) + E10 with --oracle-r0
  e11_bootstrap.py           §4.5 ranking reversal, log-space and bootstrap intervals
  e9_misspec.py              deliberate misspecification check (Appendix D)
  e9_train.py                neural regressor attempts (negative result, §4.6)
  e11_weighted.csv           E11 observable-only sample-weighting runs (§4.6)
  e9_vs_real.py              simulator vs real benchmark, matched bins
  e12_min_window.py          design rule from the released benchmark
  e13_ranking.py             §4.8 ranking impact of the window (Arm R / Arm S)
  e14_validity_gate.py       §4.7 learned validity gate (summary + trace CNN)
  e15_fisher.py              §4.2 Fisher closed forms + T200 consistency check
  e16_ci.py                  §4.1 / §5.4 bootstrap intervals (Table 2, design rule)
  e17_ci_ranking.py          §4.8 CI-aware ranking (negative result)
  e18_robustness.py          §3.3 / §5.4 cluster bootstrap, per-system, LOSO
  e19_gate_audit.py          §4.7 calibration, ablations, LOSO, 5-fold trace CV
  e20_trace_real.py          §4.7 trace gate on real truncated curves (needs rawdata/germinal_bli.zip)
  e21_expand_spr.py          L: ingest an additional SPR/BLI dataset into the window protocol
  e22_external_spr.py        §7 external SPR check (reads the two e21_external_*.json)
  e23_spr_all_conc.py        Appendix E: five-concentration external SPR (needs the two SPR zips)
  e24_bli_tray.py            Appendix E: Octet BLI example tray (needs TitrationAnalysis zip)
  e25_gate_recalibration.py  Appendix E: few-shot gate recalibration on a new system
  e26_proxy_validation.py    Appendix E: proxy-label validation on Arm S
  e27_censoring_sensitivity.py  Appendix E: censoring sensitivity of ratio and gate
  e28_misspec_battery.py     Appendix E: two-component / drift misspecification battery
  e29_prospective_in_silico.py  Appendix E: in-silico pre-run of the prospective protocol (J)
  e30_gate_deployment.py     Appendix E: few-shot gate refit curve + training-free fallback rules
  e31_downstream_selection.py  Appendix E: downstream selection, drop vs re-measure flagged labels
  e32_full_window_audit.py     §3.3: full-window vs balanced-truncation-ladder weighting audit
  benchmark_tasks.py           D&B starter baselines (validity, error, ranking; grouped by curve)
  verify_benchmark_tasks.py    assertions for the D&B baseline numbers
  sequence_tasks.py            Task S: sequence-to-k_dis baselines, incl. target-sequence variant
  external_bli.py              external Dryad BLI 1:1 window audit
  build_external_spr.py        rebuild the held-out external SPR arm
  external_spr_tasks.py        common-feature transfer gate
  verify_external_tasks.py     assertions for Task S + external BLI + external SPR
  verify_curves.py             118-curve npz coverage check
  e2_controls.py             point-count control + misfit diagnostics
  chembl_census.py           the Introduction's ChEMBL counts (needs network)
  e9_estimators.csv          output of the estimator sweep
  e10.csv                    E10 oracle-R0 ablation (§4.4)
  e11_bootstrap.json         §4.5 medians, bootstrap intervals, log-space errors
  e9_misspec.csv             output of the misspecification check
  e9_vs_real.csv             simulator-vs-real calibration table (sigma = 3%)
  e9_vs_real_sigma1.csv      same comparison at sigma = 1% (Appendix D)
  e12_min_window.csv         output of the design rule
  e13_ranking.json/.csv      output of the ranking analysis
  e14_validity_gate.json     output of the validity gate
  e15_fisher.json            output of the Fisher check
  e16_ci.json                output of the bootstrap intervals
  e17_ci_ranking.json        output of the CI-aware ranking
  e18_robustness.json        output of the robustness checks
  e19_gate_audit.json        output of the gate audit
  e20_trace_real.json        trace gate on real records: AUROC 0.822 [0.772, 0.868], n=584; sim 0.734
  e21_expand_spr.json        plumbing check on the two bundled real curves (n=2)
  e21_external_pdl1.json     ladder output, 165 PDL1 Fab SPR curves (1000 nM)
  e21_external_il3.json      ladder output, 100 IL3 SPR curves (1000 nM)
  e22_external_spr.json      external SPR summary: share 0.567, ratio 6.46; Arm R 0.717 / 3.27
  e23_spr_all_conc.json      five-concentration SPR: 1,356 curves, share 0.561, ratio 8.47
  e24_bli_tray.json          BLI example tray: 14 curves, share 0.814, ratio 4.66
  e25_gate_recalibration.json  Arm R ECE 0.219 -> 0.134 (k=5) -> 0.076 (k=20 isotonic)
  e26_proxy_validation.json  truth/proxy agreement 0.919, kappa 0.781; ratio 3.13 vs 4.25
  e27_censoring_sensitivity.json  ratio 2.70-4.32 (S), 3.10-18.10 (R); gate AUC 0.916
  e28_misspec_battery.json/.csv  misspecification battery (5 scenarios x 10 eps x 100 reps)
  e29_prospective_in_silico.json  in-silico pre-run: H1 0.942, H2 0.632, H3 0.706, H4 0.998
  e30_gate_deployment.json   few-shot refit AUROC 0.52->0.93 (n=8->480); eps rule 0.784 (E29)
  e31_downstream_selection.json  precision@20%: 0.927 full / 0.773 at 10%; re-measure 0.873
  e32_full_window_audit.json  ladder 71.5% vs full-window 59.0%; full-window ratio 3.97
  benchmark_tasks.json        D&B baseline AUROC / MAE / Spearman
  sequence_tasks.json         Task S seen-target / new-target / target-sequence metrics
  task_v_trace.json           Task V-trace: raw-trace AUROC 0.822, n=584
  external_bli.json           external BLI reference fits + window ladder
  external_spr_tasks.json     external SPR transfer metrics
  ../data/external/           external SPR, 486 sequence set, UniProt target sequences, BLI raw/curves
  ../data/curves.npz          unified 118-curve array file
  ../data/load_curves.py      loader for curves.npz
  ../data/splits/             five curve-grouped folds and system-LOSO split
  e2_controls.json           point-count control + misfit diagnostics (from rawdata)
  chembl_census.json         timestamped census output
figures/                     plotting scripts for Figures 1-4
../rawdata/                  T200 example (1.0 MB) + germinal_bli.zip (10.8 MB, CC-BY-4.0) + new_spr/ README
```

## What is deliberately NOT here

- **The full raw instrument archive** (~193 MB). It is public (Zenodo 7998652 and
  20221722, CC-BY-4.0) and is needed only to rebuild the benchmark from scratch.
  The single 1.0 MB T200 example recording needed by `e2_controls.py` and the
  10.8 MB Germinal BLI package needed by `e20_trace_real.py` **are** included
  under `../rawdata/`. The two SPR design packages (about 129 MB) are not; their
  derived outputs travel as `e21_external_*.json`, `e22_external_spr.json` and
  `e23_spr_all_conc.json`. E24 needs the 55.8 MB TitrationAnalysis package
  (public, GitHub `DukeCHSI/TitrationAnalysis` v1.0.0); its derived output travels
  as `e24_bli_tray.json`. E25-E32 need only the released benchmark (E30 reads the E29 JSON).
- **Model checkpoints.** The paper trains no large model; the trace gate of §4.7 is a
  small 1D CNN trained from scratch by `e14_validity_gate.py` in about a minute on CPU.

## Reproducing each claim

| Claim in the paper | Command | Runtime |
|---|---|---|
| Table 1, §3 aggregates, §4 Table 2, intro counts | `verify_numbers.py` | seconds |
| Table 2 from scratch | `e9_generate.py --reps 200 --rel-noise 0.03` then `e9_estimators.py` | ~1 min |
| §4.4 oracle-R0 ablation | `e9_estimators.py --oracle-r0 --out e10.csv` | ~15 s |
| §4.5 ranking + bootstrap | `e11_bootstrap.py` | ~10 s |
| §4.6 neural regressor (negative result) | `e9_train.py --sweep both --epochs 30` (writes `e9_results.csv`, which is not shipped) | CPU minutes |
| Appendix D misspecification | `e9_misspec.py --reps 100` | ~20 s |
| Design rule (§5.4) | `e12_min_window.py` | seconds |
| §4.1 / §5.4 bootstrap intervals | `e16_ci.py` | ~15 s |
| §4.2 / Appendix D Fisher check | `e15_fisher.py` | seconds |
| §4.7 validity gate | `e14_validity_gate.py` (torch CPU) | ~60 s |
| §4.8 ranking impact | `e13_ranking.py` | seconds |
| §4.8 CI-aware ranking | `e17_ci_ranking.py` | seconds |
| §3.3 / §5.4 robustness | `e18_robustness.py` | ~5 min (pandas concat per draw) |
| §4.7 gate audit | `e19_gate_audit.py` (torch CPU) | ~20 s |
| §4.7 trace gate on real traces (E20) | `e20_trace_real.py` | ~55 s (CPU) |
| L: ingest new curves (E21) | `e21_expand_spr.py --dir ../../rawdata/new_spr --out e21_new_spr.json` | seconds + fit time |
| §7 external SPR summary (E22) | `e22_external_spr.py` | ~4 min (bootstrap by curve) |
| Appendix E five-concentration SPR (E23) | `e23_spr_all_conc.py --pdl1-zip ... --il3-zip ...` | ~6 min (16 workers) |
| Appendix E BLI tray (E24) | `e24_bli_tray.py --zip ...` | seconds |
| Appendix E gate recalibration (E25) | `e25_gate_recalibration.py` | ~15 s |
| Appendix E proxy validation (E26) | `e26_proxy_validation.py` | ~10 s |
| Appendix E censoring sensitivity (E27) | `e27_censoring_sensitivity.py` | seconds |
| Appendix E misspecification battery (E28) | `e28_misspec_battery.py --reps 100 --workers 16` | ~1 min |
| Appendix E prospective pre-run (E29) | `e29_prospective_in_silico.py --sessions 10 --workers 16` | ~4 min |
| Appendix E gate deployment (E30) | `e30_gate_deployment.py` | ~10 s |
| Appendix E downstream selection (E31) | `e31_downstream_selection.py` | ~3 s |
| §3.3 weighting audit (E32) | `e32_full_window_audit.py` | seconds |
| D&B task baselines (§3.6) | `benchmark_tasks.py` then `verify_benchmark_tasks.py` | seconds |
| Figures 1-4 | `figures/fig1…`, `fig3_protocol.py` | seconds |
| Point-count control, misfit stats | `cd experiments && python e2_controls.py --which both` | ~40 s |

## Known limits of the artifact

- The full raw archive (~193 MB) is not redistributed; the T200 recording
  (`e2_controls.py`) and the 10.8 MB Germinal BLI package (`e20_trace_real.py`)
  are. Without `rawdata/germinal_bli.zip`, `e20_trace_real.py` still runs its
  simulated arm and writes `"real": {"status": "blocked"}`.
- The SPR design packages are not shipped (about 129 MB); `e22_external_spr.py`
  runs from the derived `e21_external_*.json` files and `e23_spr_all_conc.py` needs
  the packages themselves. E24 likewise needs the TitrationAnalysis package; its
  derived output is shipped. E25-E32 need only the released benchmark.
- Per-record fitted values are not bit-reproducible across numpy/scipy versions;
  aggregates are. The data card states which comparisons are legitimate.

## Licence

Code: MIT. Core derived data: CC-BY-4.0, inherited from the sources. External
`data/external/` files retain their upstream terms (Dryad readme states no
restrictions; the 486-antibody set is recorded upstream as CC BY-NC 4.0;
the external SPR table is derived from Zenodo 20221722, CC-BY-4.0).
