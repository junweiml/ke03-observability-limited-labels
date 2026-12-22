# Observability-Limited Labels — KDD 2027 D&B benchmark artifact

Code, data and verification scripts for the paper

> KDD 2027 Datasets & Benchmarks Track, Cycle 2 submission.
> Public repository: https://github.com/junweiml/ke03-observability-limited-labels

> **Observability-Limited Labels: A Window-Annotated Benchmark and a Task Suite
> for Learning Antibody–Antigen Binding Kinetics**

This repository is organised so that a reviewer can check every headline number
without trusting the prose: one command recomputes 254 numbers from the released
data and prints a PASS/FAIL table.

## Quick start

```bash
pip install -r requirements.txt
cd kdd
python verify_numbers.py        # expected: 254/254 passed
python check_submission.py      # expected: 9/10 (author block is a placeholder)
cd experiments
python benchmark_tasks.py       # D&B starter baselines (validity, error, ranking)
python verify_benchmark_tasks.py  # expected: 17/17 passed
python sequence_tasks.py        # Task S: 486-antibody sequence set
python external_bli.py          # external Dryad BLI window audit
python build_external_spr.py    # rebuild the 1,356-curve external SPR arm
python external_spr_tasks.py    # common-feature transfer gate
python verify_external_tasks.py # expected: 29/29 passed
python verify_curves.py         # expected: 5/5 passed
```

On Windows, `kdd\run_all.cmd` runs both; `python reproduce_all.py` runs both on any platform and parses the results.

The two controls that need the raw T200 recording run out of the box as well
(the 1.0 MB example file is included under `rawdata/`):

```bash
cd kdd/experiments
python e2_controls.py --which both
```

Expected: point-count ratio `1.6654` vs `sqrt(8206/2987) = 1.6575` (deviation
`+0.48%`, log-variance slope `-1.009`); residual lag-1 `0.993`, max|e| `12.17 RU`
(8.9% of Rmax), highest-concentration-cycle tail log-slope `5.76e-4 -> 1.19e-4 /s`.

## Layout

```
kdd/
KE03_DNB_2027_draft.pdf   compiled paper (14 pages: 8 content + refs + 5 appendix pages)
  ke03_kdd.tex                     ACM sigconf source
  references.bib                   bibliography
  verify_numbers.py                recomputes 254 headline numbers, PASS/FAIL per claim
  check_submission.py              pre-submission compliance check of the PDF
  data/benchmark.csv               released benchmark (3515 records, 23 fields)
  data/benchmark.json              same records with metadata (n, truncs, reps, seed)
  data/splits/                     curve-grouped 5-fold and system-LOSO split files
  data/external/                   external SPR, 486 sequence set, UniProt target sequences + Dryad BLI
  data/curves.npz                 118 real curves as concatenated arrays
  data/load_curves.py             loader for curves.npz
  experiments/                     controlled grid, estimator sweep, controls, ChEMBL census
  experiments/benchmark_tasks.py   D&B starter baselines + task JSON
  experiments/sequence_tasks.py    Task S: sequence-to-k_dis baselines
  experiments/external_bli.py      external BLI 1:1 window audit
  experiments/external_spr_tasks.py  external SPR transfer gate
  figures/                         plotting scripts and PDFs for Figures 1-4
04_lib/                           ke03_lib + newdata/multisys, the from-scratch rebuild, the gate and its self-test (see 04_lib/README.md)
rawdata/                           T200 example (1.0 MB) + germinal_bli.zip (10.8 MB) + new_spr/ README
05_results_original/               literature audit table + E4 (vendor evidence) + E7 (audit census); see its README
```

## Reproducing each claim

| Claim in the paper | Command (from `kdd/`) | Runtime |
|---|---|---|
| Table 1, §3 aggregates, Table 2, intro counts | `python verify_numbers.py` | seconds |
| Table 2 from scratch | `cd experiments && python e9_estimators.py` | ~15 s |
| §4.4 oracle-R0 ablation | `cd experiments && python e9_estimators.py --oracle-r0 --out e10.csv` | ~15 s |
| §4.5 ranking + bootstrap | `cd experiments && python e11_bootstrap.py` | ~10 s |
| §4.6 neural regressor (negative result) | `cd experiments && python e9_train.py --sweep both --epochs 30` (writes `e9_results.csv`, which is not shipped) | CPU minutes |
| Appendix D misspecification | `cd experiments && python e9_misspec.py --reps 100` | ~20 s |
| Design rule (§5.4) | `cd experiments && python e12_min_window.py` | seconds |
| §4.1 / §5.4 bootstrap intervals | `cd experiments && python e16_ci.py` | ~15 s |
| §4.2 / Appendix D Fisher check | `cd experiments && python e15_fisher.py` | seconds |
| §4.7 validity gate | `cd experiments && python e14_validity_gate.py` (torch CPU; `--no-trace` skips the CNN) | ~60 s |
| §4.8 ranking impact | `cd experiments && python e13_ranking.py` | seconds |
| §4.8 CI-aware ranking | `cd experiments && python e17_ci_ranking.py` | seconds |
| §3.3 / §5.4 robustness | `cd experiments && python e18_robustness.py` | ~5 min |
| §4.7 gate audit | `cd experiments && python e19_gate_audit.py` | ~20 s |
| §4.7 trace gate on real traces (E20) | `cd experiments && python e20_trace_real.py` | ~55 s (CPU) |
| L: ingest new curves (E21) | `cd experiments && python e21_expand_spr.py --dir ../../rawdata/new_spr` | seconds + fit time |
| §7 external SPR summary (E22) | `cd experiments && python e22_external_spr.py` | ~4 min |
| Appendix E five-concentration SPR (E23) | `cd experiments && python e23_spr_all_conc.py --pdl1-zip ... --il3-zip ...` | ~6 min |
| Appendix E BLI tray (E24) | `cd experiments && python e24_bli_tray.py --zip ...` | seconds |
| Appendix E gate recalibration (E25) | `cd experiments && python e25_gate_recalibration.py` | ~15 s |
| Appendix E proxy validation (E26) | `cd experiments && python e26_proxy_validation.py` | ~10 s |
| Appendix E censoring sensitivity (E27) | `cd experiments && python e27_censoring_sensitivity.py` | seconds |
| Appendix E misspecification battery (E28) | `cd experiments && python e28_misspec_battery.py --reps 100 --workers 16` | ~1 min |
| Appendix E prospective pre-run (E29) | `cd experiments && python e29_prospective_in_silico.py --sessions 10 --workers 16` | ~4 min |
| Appendix E gate deployment (E30) | `cd experiments && python e30_gate_deployment.py` | ~10 s |
| Appendix E downstream selection (E31) | `cd experiments && python e31_downstream_selection.py` | ~3 s |
| §3.3 weighting audit (E32) | `cd experiments && python e32_full_window_audit.py` | seconds |
| D&B task baselines (§3.6) | `cd experiments && python benchmark_tasks.py` | seconds |
| Task S sequence baselines (Appendix G) | `cd experiments && python sequence_tasks.py` | seconds |
| External BLI audit (Appendix G) | `cd experiments && python external_bli.py` | seconds |
| External SPR transfer (Appendix G) | `cd experiments && python external_spr_tasks.py` | seconds |
| Unified curve coverage | `cd experiments && python verify_curves.py` | seconds |
| Simulator vs real benchmark | `cd experiments && python e9_vs_real.py` | seconds |
| Point-count control, misfit stats | `cd experiments && python e2_controls.py --which both` | ~40 s |
| Figures 1-4 | `cd figures && python fig1_eps_distribution.py` (and `fig2_floor.py`, `fig3_protocol.py`, `fig4_audit.py`) | seconds each |
| Rebuild the grid | `cd experiments && python e9_generate.py --reps 200 --rel-noise 0.03 --workers 8` | ~30 s |

Pinned versions: Python 3.13.14, numpy 2.5.5, scipy 1.18.1, pandas 3.0.1, scikit-learn 1.8.0,
matplotlib 3.11.2, pymupdf 2.3 (`requirements.txt`); torch 2.16.0 (CPU) is needed
only for the trace gate of §4.7. The requirements file also carries fallback pins
for Python 3.11. Per-record fitted values are not bit-reproducible across
numpy/scipy versions; aggregates are. The data card (Appendix A) states which
comparisons are legitimate.

## What is deliberately not here

- The full raw instrument archive (~193 MB). It is public (Zenodo 7998652 and
  20221722, CC-BY-4.0) and is needed only to rebuild the benchmark from scratch.
  The T200 example recording (`e2_controls.py`) and the 10.8 MB Germinal BLI
  package (`e20_trace_real.py`) are included; the two SPR design packages are
  not, and their derived outputs travel as `e21_external_*.json`,
  `e22_external_spr.json` and `e23_spr_all_conc.json`. E24's source package
(TitrationAnalysis) is not shipped either; its derived output is. E25-E32 need
  only the released benchmark (E30 reads the E29 JSON).
- Model checkpoints — the paper trains no large model; the trace gate of §4.7 is a
  small 1D CNN trained from scratch by `e14_validity_gate.py` in about a minute on CPU.

## Provenance and licence

- Code: MIT (see `LICENSE`).
- Derived benchmark and bundled T200 recording: CC-BY-4.0 (see `DATA_LICENSE`
  and `rawdata/PROVENANCE.md`), inherited from the public sources.
- External `kdd/data/external/*`: retain their upstream terms (the Dryad BLI
  readme states no restrictions; the 486-antibody set is recorded upstream as
  CC BY-NC 4.0). See `kdd/data/external/README.md`.

## Citation

If you use the benchmark or the protocol, please cite the paper (see
`kdd/references.bib`).
