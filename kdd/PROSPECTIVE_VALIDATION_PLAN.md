# Prospective validation plan (J) — pre-registered protocol for a wet-lab collaborator

> 状态（2026-12-22）：湿实验**未执行**。本文件是可交给湿实验合作者的现成方案；它不能在
> 当前环境完成（需要真实仪器与抗体），但设计、样本量、判据与分析命令都已写死，
> 照做即可产出可写进论文 §5.4 / §7 的前瞻性验证结果。
>
> **已完成 in-silico 预演**（`e29_prospective_in_silico.py`，10 sessions × 72 曲线，
> 附录 F）：H1 0.942 [0.922, 0.957]（9/10 通过）、H2 0.632 [0.596, 0.666]（10/10）、
> H4 ρ=0.998（10/10）通过；H3 按本文写法（Arm S 门 + Platt 重校准）AUROC 0.706
> [0.634, 0.782]（2/10），原因是特征 OOD（log T 比 Arm S 高 2.9 SD）与失配型无效标签
> （eps*=0.59 内 0.887、1.61 内 0.507）；在单个新体系上重拟合门（96 标签）恢复到 0.886。
> 预演不替代湿实验：它只说明方案在规则成立时功效足够、分析代码能给出正确结论。
>
> **部署含义（E30/E31，附录 F）**：Arm S 门零样本到新体系 AUROC 0.71，按目标体系本地标签
> 重拟合：n=96→0.74、192→0.85、384→0.93；无本地标签时 ε 规则 0.784、CI 规则 0.705。
> 选择候选时不要丢弃 flagged 标签（10% 窗 precision 0.77→0.55），应重测（33% 成本→0.87）。
>
> 所有数字口径与论文一致：`eps = k_off * T_diss`，误差用 `|log(k_off_hat / k_off_ref)|`，
> 阈值 20%（`log 1.2`），censored 指 profile CI 未越阈（`ke03_lib.profile_ci_koff` 约定）。

---

## 1. What this study tests

The paper's design rule (Table 3) says: to keep the median relative error of a
`k_off` label at 3%, observe the dissociation for `eps* = 1.61`; for 5%, `eps* = 0.59`.
It is calibrated on 117 real BLI curves from six Germinal systems and 5 T200
records, i.e. **inside one frame**. This protocol tests the rule on **new
antibody–antigen systems** measured in one lab session.

Four pre-registered hypotheses, each with a fixed decision rule:

| # | Hypothesis | Metric | Pass | Fail |
|---|---|---|---|---|
| H1 | At `eps* = 1.61`, labels stay within 20% of the full-window reference | share with `|log(k_off_hat/k_off_ref)| <= log 1.2` | >= 0.90 | < 0.85 |
| H2 | The blind zone is not a quirk of the six Germinal systems | share of full-window curves with `eps_full < 1` at a routine 600 s dissociation | >= 0.50 | < 0.40 |
| H3 | A gate trained on Arm S transfers to new systems | AUROC for "invalid label" (censored or >20% error), summary gate recalibrated on one system, scored on the other two | >= 0.85 | < 0.75 |
| H4 | Truncation preserves the *fast* end of the ranking | Spearman rho between truncated and full-window `k_off` at `eps* = 0.59` | >= 0.90 | < 0.80 |

H1 and H2 are the primary endpoints; H3 and H4 are secondary and are reported
regardless of outcome.

## 2. Design

**Systems.** Three antibody–antigen pairs that are **not** in the two source
datasets (Zenodo 7998652: CH31/AE.A244; Zenodo 20221722: the six Germinal
systems). One pair per system, preferably with different `k_off` decades
(e.g. one fast `k_off ~ 1e-2 s^-1`, one mid `1e-3`, one slow `1e-4`), because the
rule is a statement about `eps`, and a design that only samples one decade
cannot test it.

**Curves.** 24 antibodies per system -> 72 curves. One sensorgram per curve on a
single instrument (Octet BLI or Biacore SPR; record which), with:

- association until a clear plateau (at least 3 concentrations if the instrument
  supports a cycle panel, otherwise one saturating concentration);
- **long dissociation**: `T_diss_full >= 10 / k_off_est`, i.e. 10 min at
  `k_off = 1e-2`, 100 min at `1e-3`, 1000 min at `1e-4` is impractical — so
  either (a) measure the fast/mid decade with full dissociation, or (b) for the
  slow system record the longest dissociation the instrument allows (>= 60 min)
  and treat the full window as the reference *with that caveat* (the reference
  itself can be in the blind zone; report `eps_full` per curve, which H2 does).
  **Do not shorten the dissociation to save time** — that is the treatment.
- 8 curves per system repeated on a second sensor (repeatability check, 10%).

**Truncation instead of re-measuring.** For each curve, truncate the *same*
trace at `T_diss = eps* / k_off_full` for `eps* in {0.59, 1.61, 3.08, 4.84}`
(the 5%, 3%, 2%, 1.5% rows of Table 3) and refit each truncation with the same
1:1 Langmuir model and the same profile-CI code. This is exactly what the
benchmark does, so the labels are directly comparable to Arm R.

Total: 72 full fits + 72 x 4 truncated fits + 8 repeats = 368 fits; one
instrument session if the slow system is measured overnight.

## 3. Blinding and pre-registration

1. Before the first measurement, freeze this protocol (version + date) on OSF or
   as a Zenodo deposit; include the analysis script hash.
2. The person who runs the fits does not choose which curves to drop. Exclusion
   rule, fixed in advance: fewer than 50 points in the truncated window, or a
   fit that hits a parameter bound at the full window (same rule as §7 of the
   paper, which removed 9 of 118 Arm R curves).
3. Report every curve that enters, including failures, in a flow line
   (`n measured -> n fitted -> n analysed`).

## 4. Sample size

- 72 curves x 4 windows = 288 truncated labels. At a true pass rate of 0.95, the
  95% Wilson interval on H1 is `[0.918, 0.969]` (half-width 0.026).
- One-sided exact binomial test of `p = 0.85` against `p = 0.95` at
  `alpha = 0.05` needs **n = 59** labels for 80% power; 288 labels give > 99%.
  Testing `p = 0.90` against `p = 0.95` needs n = 179, still covered.
- H2 at n = 72 curves: if the true share is 0.70, the interval is `[0.59, 0.80]`;
  the test against 0.50 has > 90% power.
- H3 at n = 288 labels with 2/3 systems for scoring: an AUROC of 0.85 has a
  standard error of about 0.03 at a 25% invalid rate, so the 0.85 threshold is
  separable from 0.75.

## 5. Analysis (fixed commands)

The scripts already exist; nothing new is written for the analysis:

1. **Per-curve fit and ladder** — `04_lib/ke03_multisys.py` (`fit_trace`,
   `truncation_ladder`), same as `e21_expand_spr.py`. Put one file per curve in
   `rawdata/new_spr/<system>/` and run:
   `python experiments/e21_expand_spr.py --dir ../../rawdata/new_spr`
2. **Design-rule check (H1, H4)** — recompute the crossing in `eps` on the new
   curves with the same binning as `e12_min_window.py` / `e16_ci.py`; compare the
   observed crossing to `{0.59, 1.61, 3.08, 4.84}`.
3. **Gate (H3)** — `e19_gate_audit.py` (calibration, ECE, precision/recall at 0.5)
   and `e20_trace_real.py` (single-cycle trace gate, once the raw traces exist).
4. **Ranking (H4)** — Spearman and slow-set overlap exactly as in `e13_ranking.py`.

Table shells to fill (same shape as Tables 3–5 of the paper, so they can drop in):

| eps* | target | predicted T_diss | n labels | share within 20% [95% CI] | median rel. error |
|---|---|---|---|---|---|
| 0.59 | 5% | `0.59 / k_off` | | | |
| 1.61 | 3% | `1.61 / k_off` | | | |
| 3.08 | 2% | `3.08 / k_off` | | | |
| 4.84 | 1.5% | `4.84 / k_off` | | | |

## 6. What each outcome means for the paper

- **H1 passes, H2 passes**: the design rule is no longer "a property of this
  frame" (§3.5, §7); §5.4 can state it as validated on independent systems, and
  the Limitations paragraph "Heterogeneity across systems" gets a prospective
  number instead of only a range.
- **H1 fails**: the rule is frame-specific. That is a publishable negative
  result for the *rule* but it does not touch the two main claims (blind-zone
  prevalence, noise floor), which are measured on the benchmark itself. The
  paper would then say so explicitly rather than recommend the rule.
- **H3 fails while H1 passes**: the gate is the fragile part, not the rule —
  matches what §4.7 already reports about transfer calibration (ECE 0.219).
- **H4 fails**: consistent with §4.8; the paper already reports that the slow end
  of the ranking is not recoverable by filtering.

## 7. Data management

- Raw sensorgrams, fit outputs and the analysis script go to Zenodo with the
  window annotations (CC-BY-4.0, same licence as the source data).
- No human-subject data; antibody sequences are published or commercial and are
  not redistributed beyond identifiers.
- Record instrument, sensor type, concentrations, buffer, temperature and the
  exact dissociation start (`t_a`) — the last is what the whole protocol hinges
  on and is the field most often missing from public kinetics data.

## 8. Timeline and roles

| Step | Who | Time |
|---|---|---|
| Freeze protocol + deposit | PI / author | day 0 |
| Measure 72 curves (+8 repeats) | wet lab | 1–2 sessions |
| Fit + ladder (`e21_expand_spr.py`) | analyst | 1 h |
| H1–H4 analysis | analyst | 2 h |
| Write-up (1 table, 1 paragraph) | author | 0.5 day |

## 9. Why this is worth doing before the camera-ready (not before submission)

It cannot be finished before the 2027-01-25 deadline, and nothing in the current
paper depends on it: every claim is measured on the released benchmark and every
number in the PDF is reproduced by `verify_numbers.py`. It is the natural
camera-ready extension (due 2027-05-17) and the strongest answer to the one
reviewer question the current data cannot answer: *does the rule hold outside
the six systems it was fitted on?*
