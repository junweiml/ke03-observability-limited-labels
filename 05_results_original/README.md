# 05_results_original — evidence behind the audit and the vendor claim

| File | What it backs |
|---|---|
| `literature_audit.csv` | the audited published records behind Figure 4 and Appendix B: 18 cross-system + 17 same-system, plus the 2 excluded candidates |
| `E7_literature_audit.json` | the full-text census behind the audit (4,836 papers screened) and the audit summary |
| `E4_bli_multisystem.json` | the multi-system BLI analysis, including the vendor evidence of §5.2 |

## The vendor evidence

`E4_bli_multisystem.json` → `keyNumbers` holds the two numbers quoted in §5.2:

- `vendor_koff_header_all_zero: true` — all 14 vendor sensorgram headers carry a
  `Koff` field of exactly zero, i.e. the vendor's own pipeline did not resolve it;
- `vendor_self_window_kd_ratio: 1.7532…` — the vendor's own analysis changes its
  reported `k_d` by 1.75× when only the dissociation window changes from 300 s to
  600 s.

## One column needs a warning

`ci_width_reestimate_x_extrap` in `literature_audit.csv` is **not** a measurement.
It re-estimates a CI width with a scaling exponent fitted on one system (the real
T200 data, slope −1.753) and extrapolates it to each record's own window number.
Read it as an illustration of the window effect, not as a per-record quantity; the
exponent is not claimed to hold across systems. Every other column is read off the
record's own text.
