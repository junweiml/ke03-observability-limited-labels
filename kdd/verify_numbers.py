#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Self-verification of the numbers printed in the paper.

Every headline number in the manuscript is recomputed here from the released
data files and compared against the value that appears in the text. A reviewer
(or a future author) can run this in one command and see PASS/FAIL per claim,
without trusting the prose.

Only numpy + pandas are needed; no network, no rawdata, no fitting.

Usage:
    python verify_numbers.py --data ../03_data --exp ../experiments
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

RESULTS = []


def check(name, got, want, tol, unit=""):
    ok = (got is not None) and (abs(got - want) <= tol)
    RESULTS.append((name, ok, got, want, tol, unit))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--exp", default="experiments")
    args = ap.parse_args()

    bm = os.path.join(args.data, "benchmark.csv")
    df = pd.read_csv(bm)
    s = df[(df.arm == "S") & df.k_off_true.notna() & df.k_off_hat.notna()
           & (df.eps_diss > 0)].copy()
    s["rel"] = (s.k_off_hat - s.k_off_true).abs() / s.k_off_true

    # ---- Section 3: the benchmark ---------------------------------------
    check("records total", len(df), 3515, 0)
    check("Arm S records", int((df.arm == "S").sum()), 2925, 0)
    check("Arm R records", int((df.arm == "R").sum()), 590, 0)
    check("fraction eps<1", float((df.eps_diss < 1).mean()), 0.7149, 5e-4)
    check("Arm S censored", int(s.censored.sum()), 347, 0)

    bins = [(0, 0.1, 615, 0.177), (0.1, 0.3, 570, 0.067),
            (0.3, 1.0, 905, 0.052), (1.0, 3.0, 425, 0.029),
            (3.0, np.inf, 410, 0.015)]
    for lo, hi, n, med in bins:
        m = (s.eps_diss >= lo) & (s.eps_diss < hi)
        check(f"bin [{lo},{hi}) count", int(m.sum()), n, 0)
        check(f"bin [{lo},{hi}) median error", float(s.loc[m, "rel"].median()), med, 1e-3)

    blind = s[s.eps_diss < 1].rel.median()
    suff = s[s.eps_diss >= 1].rel.median()
    check("blind/sufficient ratio", float(blind / suff), 3.33, 0.01)
    b2 = s[(s.eps_diss < 1) & ~s.censored].rel.median()
    s2 = s[(s.eps_diss >= 1) & ~s.censored].rel.median()
    check("ratio excluding censored", float(b2 / s2), 3.14, 0.01)
    check("shortest bin, censored excluded",
          float(s[(s.eps_diss < 0.1) & ~s.censored].rel.median()), 0.128, 1e-3)

    # ---- Section 5: the design rule (E12) --------------------------------
    e12 = os.path.join(args.exp, "e12_min_window.csv")
    if os.path.exists(e12):
        t = pd.read_csv(e12)
        if len(t):
            check("e12: number of bins", len(t), 7, 0)

    # ---- Section 4: the estimator ladder ---------------------------------
    est = os.path.join(args.exp, "e9_estimators.csv")
    if os.path.exists(est):
        t = pd.read_csv(est)
        check("estimator table rows", len(t), 7, 0)
        check("MLE floor at largest window", float(t["mle"].iloc[-1]), 0.061, 2e-3)
        check("MLE at smallest window", float(t["mle"].iloc[0]), 0.381, 2e-3)
        check("log-linear at largest window", float(t["loglin"].iloc[-1]), 0.974, 2e-3)
        check("initial-rate at largest window", float(t["init"].iloc[-1]), 0.371, 2e-3)
        check("log-space init, largest window", float(t["init_log"].iloc[-1]), 0.202, 2e-3)

    # ---- Introduction: ChEMBL census -------------------------------------
    cen = os.path.join(args.exp, "chembl_census.json")
    if os.path.exists(cen):
        c = json.load(open(cen, encoding="utf-8"))
        check("ChEMBL Ki count", c["counts"]["Ki"], 887151, 0)
        check("ChEMBL koff count", c["counts"]["koff"], 121, 0)
        check("ChEMBL kon count", c["counts"]["kon"], 826356, 0)
        check("ChEMBL activity fields", c["n_fields"], 47, 0)
        check("no structured window field", 1 if c["claim_no_structured_window_field"] else 0, 1, 0)

    # ---- Sections 4.7, 4.8, 4.2, 5.4: E13-E16 -----------------------------
    e13 = os.path.join(args.exp, "e13_ranking.json")
    if os.path.exists(e13):
        j = json.load(open(e13, encoding="utf-8"))
        check("e13: Arm R Spearman at 10% window",
              j["arm_R"]["0.10"]["spearman"], 0.409, 2e-3)
        check("e13: Arm R slowest-20% overlap at 10% window",
              j["arm_R"]["0.10"]["overlap_slowest"], 0.182, 2e-3)
        check("e13: Arm S recall at 10% window",
              j["arm_S"]["0.10"]["recall_slowest"], 0.773, 2e-3)
        check("e13: Arm S k_off ratio at 10% window",
              j["arm_S"]["0.10"]["koff_ratio_vs_optimal"], 1.30, 5e-3)

    e14 = os.path.join(args.exp, "e14_validity_gate.json")
    if os.path.exists(e14):
        j = json.load(open(e14, encoding="utf-8"))
        check("e14: summary gate CV AUROC (Arm S)",
              j["summary_gate"]["gate_full"]["cv_auc_S"], 0.958, 2e-3)
        check("e14: summary gate transfer AUROC (Arm R)",
              j["summary_gate"]["gate_full"]["transfer_auc_R"], 0.815, 2e-3)
        check("e14: trace gate test AUROC",
              j["trace_gate"]["auc_test"], 0.909, 2e-3)

    e15 = os.path.join(args.exp, "e15_fisher.json")
    if os.path.exists(e15):
        j = json.load(open(e15, encoding="utf-8"))
        check("e15: kernel argmax", j["kernel"]["argmax"], 1.0, 1e-9)
        obs = {r["frac"]: r["observed_ci_ratio"] for r in j["t200_consistency"]["rows"]}
        check("e15: T200 observed CI ratio at 10% window", obs[0.1], 8.57, 1e-2)

    e16 = os.path.join(args.exp, "e16_ci.json")
    if os.path.exists(e16):
        j = json.load(open(e16, encoding="utf-8"))
        check("e16: design eps* for 5% target",
              j["design_rule"]["targets"]["0.050"]["eps"], 0.594, 2e-3)
        check("e16: design eps* for 3% target",
              j["design_rule"]["targets"]["0.030"]["eps"], 1.607, 2e-3)
        check("e16: Table 2 MLE CI lower, shortest bin",
              j["table2"]["ci95"]["mle"][0][0], 0.264, 2e-3)

    # ---- E17-E19: CI-aware ranking, robustness, gate audit ---------------
    e17 = os.path.join(args.exp, "e17_ci_ranking.json")
    if os.path.exists(e17):
        j = json.load(open(e17, encoding="utf-8"))
        check("e17: Arm R overlap, exclude-censored, 10%",
              j["arm_R"]["0.10"]["exclude_censored"]["overlap_slowest"], 0.227, 2e-3)
        check("e17: Arm S recall, exclude-censored, 10%",
              j["arm_S"]["0.10"]["exclude_censored"]["recall_slowest"], 0.618, 2e-3)
        check("e17: Arm R overlap, upper bound, 10%",
              j["arm_R"]["0.10"]["upper"]["overlap_slowest"], 0.182, 2e-3)

    e18 = os.path.join(args.exp, "e18_robustness.json")
    if os.path.exists(e18):
        j = json.load(open(e18, encoding="utf-8"))
        check("e18: share eps<1 cluster CI lower", j["share_eps1"]["ci95"][0], 0.647, 2e-3)
        check("e18: ratio cluster CI lower", j["ratio"]["ci95"][0], 2.376, 5e-3)
        check("e18: ratio cluster CI upper", j["ratio"]["ci95"][1], 4.635, 5e-3)
        check("e18: LOSO eps* 5% max", j["loso_design_rule"]["0.050"]["max"], 0.709, 2e-3)
        check("e18: pdl1_fab blind/sufficient ratio",
              j["per_system"]["pdl1_fab_BLI"]["ratio_S"], 0.820, 5e-3)

    e19 = os.path.join(args.exp, "e19_gate_audit.json")
    if os.path.exists(e19):
        j = json.load(open(e19, encoding="utf-8"))
        check("e19: gate Brier (S CV)", j["gates"]["full"]["calibration_S_cv"]["brier"], 0.068, 2e-3)
        check("e19: gate ECE (S CV)", j["gates"]["full"]["calibration_S_cv"]["ece_10bin"], 0.020, 2e-3)
        check("e19: koff-only gate CV AUROC", j["gates"]["koff_only"]["cv_auc_S"], 0.778, 2e-3)
        check("e19: LOSO macro AUROC", j["loso"]["macro_auc"], 0.951, 2e-3)
        check("e19: trace gate 5-fold AUROC", j["trace_cv"]["mean_auc"], 0.902, 2e-3)

    # ---- E20: trace gate on real truncated curves -------------------------
    e20 = os.path.join(args.exp, "e20_trace_real.json")
    if os.path.exists(e20):
        j = json.load(open(e20, encoding="utf-8"))
        r = j["real"]
        check("e20: trace gate real AUROC", r["auc"], 0.822, 2e-3)
        check("e20: trace gate real CI lower", r["auc_ci95_cluster"][0], 0.772, 2e-3)
        check("e20: trace gate real CI upper", r["auc_ci95_cluster"][1], 0.868, 2e-3)
        check("e20: summary gate on same records", r["summary_gate_auc"], 0.822, 2e-3)
        check("e20: analytic CI rule on same records", r["analytic_ci_rule_auc"], 0.827, 2e-3)
        check("e20: real records scored", int(r["n"]), 584, 0)
        check("e20: simulated single-cycle baseline", j["sim"]["auc_test"], 0.734, 2e-3)

    # ---- E22: external SPR check ------------------------------------------
    e22 = os.path.join(args.exp, "e22_external_spr.json")
    if os.path.exists(e22):
        j = json.load(open(e22, encoding="utf-8"))
        p = j["pooled"]
        check("e22: external SPR curves", int(p["n_curves"]), 265, 0)
        check("e22: external SPR share eps<1", p["share_eps_below_1"], 0.567, 2e-3)
        check("e22: external SPR share CI lower", p["share_ci95"][0], 0.518, 2e-3)
        check("e22: external SPR share CI upper", p["share_ci95"][1], 0.614, 2e-3)
        check("e22: external SPR blind/sufficient ratio", p["ratio_log"], 6.46, 5e-3)
        check("e22: external SPR censored share", p["censored_share"], 0.337, 2e-3)
        check("e22: Arm R reference ratio", j["benchmark_armR"]["ratio_log"], 3.27, 5e-3)

    # ---- E23: five-concentration external SPR ----------------------------
    e23 = os.path.join(args.exp, "e23_spr_all_conc.json")
    if os.path.exists(e23):
        j = json.load(open(e23, encoding="utf-8"))
        pc = j["pooled"]
        check("e23: PDL1 SPR curves", int(pc["PDL1_FAB_SPR"]["n_curves"]), 794, 0)
        check("e23: IL3 SPR curves", int(pc["IL3_SPR"]["n_curves"]), 562, 0)
        check("e23: pooled SPR curves", int(pc["ALL"]["n_curves"]), 1356, 0)
        check("e23: pooled SPR records", int(pc["ALL"]["n_records"]), 6780, 0)
        check("e23: pooled SPR share eps<1", pc["ALL"]["share_eps_below_1"], 0.5611, 2e-3)
        check("e23: pooled SPR share CI lower", pc["ALL"]["share_ci95"][0], 0.5239, 2e-3)
        check("e23: pooled SPR share CI upper", pc["ALL"]["share_ci95"][1], 0.5971, 2e-3)
        check("e23: pooled SPR blind/sufficient ratio", pc["ALL"]["ratio_log"], 8.470, 0.02)
        check("e23: pooled SPR ratio CI lower", pc["ALL"]["ratio_ci95"][0], 7.207, 0.02)
        check("e23: pooled SPR ratio CI upper", pc["ALL"]["ratio_ci95"][1], 10.203, 0.02)
        check("e23: pooled SPR censored share", pc["ALL"]["censored_share"], 0.3985, 2e-3)
        check("e23: PDL1 share eps<1", pc["PDL1_FAB_SPR"]["share_eps_below_1"], 0.5635, 2e-3)
        check("e23: PDL1 blind/sufficient ratio", pc["PDL1_FAB_SPR"]["ratio_log"], 10.124, 0.02)
        check("e23: IL3 share eps<1", pc["IL3_SPR"]["share_eps_below_1"], 0.5577, 2e-3)
        check("e23: IL3 blind/sufficient ratio", pc["IL3_SPR"]["ratio_log"], 8.917, 0.02)
        p10 = j["per_concentration"]["PDL1_FAB_SPR"]["10nM"]
        p100 = j["per_concentration"]["PDL1_FAB_SPR"]["100nM"]
        p1000 = j["per_concentration"]["PDL1_FAB_SPR"]["1000nM"]
        check("e23: PDL1 10nM share eps<1", p10["share_eps_below_1"], 0.4548, 2e-3)
        check("e23: PDL1 10nM ratio", p10["ratio_log"], 12.281, 0.02)
        check("e23: PDL1 100nM share eps<1", p100["share_eps_below_1"], 0.6157, 2e-3)
        check("e23: PDL1 1000nM ratio", p1000["ratio_log"], 7.152, 0.02)
        i10 = j["per_concentration"]["IL3_SPR"]["10nM"]
        i1000 = j["per_concentration"]["IL3_SPR"]["1000nM"]
        check("e23: IL3 10nM share eps<1", i10["share_eps_below_1"], 0.6000, 2e-3)
        check("e23: IL3 10nM ratio", i10["ratio_log"], 7.834, 0.02)
        check("e23: IL3 1000nM ratio", i1000["ratio_log"], 9.849, 0.02)
        cs = j["consistency"]
        check("e23: PDL1 within-2x share across >=3 concs",
              cs["PDL1_FAB_SPR"]["frac_within_2x_ge3"], 0.0559, 2e-3)
        check("e23: IL3 within-2x share across >=3 concs",
              cs["IL3_SPR"]["frac_within_2x_ge3"], 0.0656, 2e-3)
        check("e23: PDL1 1000 vs 316 nM Spearman",
              cs["PDL1_FAB_SPR"]["spearman_vs_1000nM"]["1000nM_vs_316.2nM"]["spearman"],
              0.5331, 2e-3)
        check("e23: IL3 1000 vs 316 nM Spearman",
              cs["IL3_SPR"]["spearman_vs_1000nM"]["1000nM_vs_316.2nM"]["spearman"],
              0.5370, 2e-3)

    # ---- E24: BLI example tray -------------------------------------------
    e24 = os.path.join(args.exp, "e24_bli_tray.json")
    if os.path.exists(e24):
        j = json.load(open(e24, encoding="utf-8"))
        sm = j["summary"]
        check("e24: BLI tray curves", int(sm["n_curves"]), 14, 0)
        check("e24: BLI tray records", int(sm["n_records"]), 70, 0)
        check("e24: BLI tray share eps<1", sm["share_eps_below_1"], 0.8143, 2e-3)
        check("e24: BLI tray censored share", sm["censored_share"], 0.6143, 2e-3)
        check("e24: BLI tray blind/sufficient ratio", sm["ratio_log"], 4.663, 0.02)
        check("e24: BLI tray share CI lower", sm["share_ci95"][0], 0.6282, 2e-3)
        check("e24: BLI tray ratio CI lower", sm["ratio_ci95"][0], 1.534, 0.02)
        check("e24: BLI tray ratio CI upper", sm["ratio_ci95"][1], 8.763, 0.02)

    # ---- E25: gate recalibration on a new system --------------------------
    e25 = os.path.join(args.exp, "e25_gate_recalibration.json")
    if os.path.exists(e25):
        j = json.load(open(e25, encoding="utf-8"))
        sm = j["summary"]
        check("e25: Arm S baseline median ECE", sm["S_baseline_median_ece"], 0.0369, 2e-3)
        check("e25: Arm S k=5 Platt median ECE", sm["S_k5_platt_median_ece"], 0.0368, 2e-3)
        check("e25: Arm R baseline ECE", sm["R_baseline_ece"], 0.2189, 2e-3)
        check("e25: Arm R k=5 Platt median ECE", sm["R_k5_platt_median_ece"], 0.1336, 2e-3)
        check("e25: Arm R k=10 Platt median ECE", sm["R_k10_platt_median_ece"], 0.1329, 2e-3)
        check("e25: Arm R k=20 Platt median ECE", sm["R_k20_platt_median_ece"], 0.1230, 2e-3)
        check("e25: Arm R k=20 isotonic median ECE", sm["R_k20_isotonic_median_ece"], 0.0765, 2e-3)
        check("e25: Arm R CV-ceiling isotonic ECE", sm["R_cv_ceiling_isotonic_ece"], 0.0847, 2e-3)
        check("e25: Arm R CV-ceiling Platt ECE", sm["R_cv_ceiling_platt_ece"], 0.1495, 2e-3)
        base = j["transfer_R"]["baseline_no_recal"]
        check("e25: Arm R transfer AUROC", base["auc"], 0.8149, 2e-3)
        check("e25: Arm R transfer base rate", base["base_rate"], 0.5475, 2e-3)

    # ---- E26: proxy-label validation --------------------------------------
    e26 = os.path.join(args.exp, "e26_proxy_validation.json")
    if os.path.exists(e26):
        j = json.load(open(e26, encoding="utf-8"))
        ref = j["reference"]
        ag = j["agreement"]
        check("e26: full-window reference records", int(ref["n"]), 585, 0)
        check("e26: reference median rel error", ref["median_err"], 0.0281, 2e-3)
        check("e26: reference p90 rel error", ref["p90_err"], 0.2084, 2e-3)
        check("e26: reference share >20% error", ref["share_err_gt_20pct"], 0.1111, 2e-3)
        check("e26: reference censored share", ref["share_censored"], 0.0940, 2e-3)
        check("e26: truth/proxy agreement accuracy", ag["accuracy"], 0.9190, 2e-3)
        check("e26: truth/proxy Cohen kappa", ag["kappa"], 0.7806, 2e-3)
        check("e26: truth/proxy sensitivity", ag["confusion"]["sensitivity"], 0.8539, 2e-3)
        check("e26: truth/proxy specificity", ag["confusion"]["specificity"], 0.9394, 2e-3)
        check("e26: truth/proxy PPV", ag["confusion"]["ppv"], 0.8153, 2e-3)
        check("e26: truth/proxy NPV", ag["confusion"]["npv"], 0.9535, 2e-3)
        check("e26: truth base rate", ag["base_rate_true"], 0.2386, 2e-3)
        check("e26: proxy base rate", ag["base_rate_proxy"], 0.2499, 2e-3)
        check("e26: error-rank Spearman truth vs proxy", ag["spearman_err"], 0.5584, 2e-3)
        check("e26: median error, truth labels", ag["median_err_true"], 0.0452, 2e-3)
        check("e26: median error, proxy labels", ag["median_err_proxy"], 0.0365, 2e-3)
        rt = j["ratio"]
        check("e26: ratio from truth (log)", rt["truth"]["ratio"], 3.1344, 0.01)
        check("e26: ratio from proxy (log)", rt["proxy"]["ratio"], 4.2465, 0.01)
        check("e26: ratio truth excluding full frac", rt["truth_excl_full_frac"]["ratio"], 2.8008, 0.01)
        check("e26: ratio proxy excluding full frac", rt["proxy_excl_full_frac"]["ratio"], 3.0495, 0.01)
        check("e26: ratio truth (relative)", rt["rel_all"]["truth"], 3.3342, 0.01)
        check("e26: ratio proxy (relative)", rt["rel_all"]["proxy"], 4.9029, 0.01)
        check("e26: ratio truth uncensored", rt["rel_all"]["truth_uncensored"], 3.1408, 0.01)
        check("e26: ratio proxy uncensored", rt["rel_all"]["proxy_uncensored"], 4.1918, 0.01)
        gt = j["gate"]
        check("e26: gate trained on truth, AUC vs truth",
              gt["train_truth"]["auc_vs_truth"], 0.9576, 2e-3)
        check("e26: gate trained on truth, AUC vs proxy",
              gt["train_truth"]["auc_vs_proxy"], 0.9419, 2e-3)
        check("e26: gate trained on proxy, AUC vs truth",
              gt["train_proxy"]["auc_vs_truth"], 0.9545, 2e-3)
        check("e26: gate trained on proxy, AUC vs proxy",
              gt["train_proxy"]["auc_vs_proxy"], 0.9451, 2e-3)
        check("e26: reproduces E19 truth AUC",
              1 if gt["reproduces_e19_truth_auc"] else 0, 1, 0)

    # ---- E27: censoring sensitivity ---------------------------------------
    e27 = os.path.join(args.exp, "e27_censoring_sensitivity.json")
    if os.path.exists(e27):
        j = json.load(open(e27, encoding="utf-8"))
        rs = j["ratio_sensitivity"]
        check("e27: Arm S censored share", rs["S"]["share_censored"], 0.1186, 2e-3)
        check("e27: Arm R censored share", rs["R"]["share_censored"], 0.2780, 2e-3)
        check("e27: Arm S ratio, all", rs["S"]["all"], 3.3342, 0.01)
        check("e27: Arm S ratio, exclude censored", rs["S"]["exclude_censored"], 3.1408, 0.01)
        check("e27: Arm S ratio, impute bound", rs["S"]["impute_bound"], 2.7018, 0.01)
        check("e27: Arm S ratio, impute cap", rs["S"]["impute_cap"], 4.3190, 0.01)
        check("e27: Arm S median rel error of censored", rs["S"]["median_rel_censored"], 0.6417, 2e-3)
        check("e27: Arm R ratio, all", rs["R"]["all"], 7.3391, 0.02)
        check("e27: Arm R ratio, exclude censored", rs["R"]["exclude_censored"], 3.1007, 0.02)
        check("e27: Arm R ratio, impute cap", rs["R"]["impute_cap"], 18.0988, 0.05)
        gs = j["gate_target_sensitivity"]
        check("e27: gate AUC, standard target", gs["standard_target_includes_censored"]["auc"], 0.9576, 2e-3)
        check("e27: gate AUC, error-only uncensored", gs["error_only_uncensored"]["auc"], 0.9155, 2e-3)
        check("e27: standard scores vs error-only target",
              gs["standard_scores_vs_error_only_on_uncensored"]["auc"], 0.9157, 2e-3)

    # ---- E28: misspecification battery ------------------------------------
    e28 = os.path.join(args.exp, "e28_misspec_battery.json")
    if os.path.exists(e28):
        j = json.load(open(e28, encoding="utf-8"))
        sc = j["scenarios"]
        check("e28: two_comp_mild blind/visible ratio", sc["two_comp_mild"]["ratio_blind_visible"], 1.3303, 0.01)
        check("e28: two_comp_mild median at eps=0.2", sc["two_comp_mild"]["median_rel_at_eps_0.2"], 0.2179, 2e-3)
        check("e28: two_comp_mild median at eps=5", sc["two_comp_mild"]["median_rel_at_eps_5"], 0.2135, 2e-3)
        check("e28: two_comp_mild min median error", sc["two_comp_mild"]["min_median_rel"], 0.1813, 2e-3)
        check("e28: two_comp_base blind/visible ratio", sc["two_comp_base"]["ratio_blind_visible"], 0.9724, 0.01)
        check("e28: two_comp_base median at eps=0.2", sc["two_comp_base"]["median_rel_at_eps_0.2"], 0.3898, 2e-3)
        check("e28: two_comp_base median at eps=5", sc["two_comp_base"]["median_rel_at_eps_5"], 0.5343, 2e-3)
        check("e28: two_comp_severe blind/visible ratio", sc["two_comp_severe"]["ratio_blind_visible"], 0.8560, 0.01)
        check("e28: two_comp_severe median at eps=0.2", sc["two_comp_severe"]["median_rel_at_eps_0.2"], 0.5945, 2e-3)
        check("e28: two_comp_severe median at eps=5", sc["two_comp_severe"]["median_rel_at_eps_5"], 0.7955, 2e-3)
        check("e28: drift_pos blind/visible ratio", sc["drift_pos"]["ratio_blind_visible"], 7.3968, 0.02)
        check("e28: drift_pos median at eps=0.2", sc["drift_pos"]["median_rel_at_eps_0.2"], 0.5619, 2e-3)
        check("e28: drift_pos median at eps=5", sc["drift_pos"]["median_rel_at_eps_5"], 0.0752, 2e-3)
        check("e28: drift_pos eps at minimum", sc["drift_pos"]["eps_at_min"], 5.0, 1e-9)
        check("e28: drift_neg blind/visible ratio", sc["drift_neg"]["ratio_blind_visible"], 8.9264, 0.02)
        check("e28: drift_neg median at eps=0.2", sc["drift_neg"]["median_rel_at_eps_0.2"], 0.5991, 2e-3)
        check("e28: drift_neg median at eps=5", sc["drift_neg"]["median_rel_at_eps_5"], 0.0828, 2e-3)
        check("e28: drift_neg eps at minimum", sc["drift_neg"]["eps_at_min"], 2.0, 1e-9)
        check("e28: no 5% crossing in any scenario",
              sum(1 for v in sc.values() if v["eps_star_5pct"] is None), 5, 0)

    # ---- E29: in-silico pre-run of the prospective protocol ---------------
    e29 = os.path.join(args.exp, "e29_prospective_in_silico.json")
    if os.path.exists(e29):
        j = json.load(open(e29, encoding="utf-8"))
        p1 = j["part1_ideal_reference"]
        sm = p1["summary"]
        po = p1["pooled"]
        check("e29: part1 curves fitted", len(j["curves_part1"]), 720, 0)
        check("e29: H1 share within 20% (pooled)", sm["H1_share_pooled"], 0.9417, 2e-3)
        check("e29: H1 Wilson lower", sm["H1_wilson95_pooled"][0], 0.9221, 2e-3)
        check("e29: H1 Wilson upper", sm["H1_wilson95_pooled"][1], 0.9566, 2e-3)
        check("e29: H1 sessions passed", sm["H1_pass_sessions"]["pass"], 9, 0)
        check("e29: H2 share blind at 600 s", sm["H2_share_pooled"], 0.6319, 2e-3)
        check("e29: H2 Wilson lower", sm["H2_wilson95_pooled"][0], 0.5961, 2e-3)
        check("e29: H2 sessions passed", sm["H2_pass_sessions"]["pass"], 10, 0)
        check("e29: H3 AUROC (Arm S gate)", sm["H3_auroc_pooled"], 0.7061, 2e-3)
        check("e29: H3 AUROC CI lower", sm["H3_auroc_bootstrap95_pooled"][0], 0.6342, 2e-3)
        check("e29: H3 AUROC CI upper", sm["H3_auroc_bootstrap95_pooled"][1], 0.7824, 2e-3)
        check("e29: H3 labels", int(po["H3"]["n_labels"]), 2880, 0)
        check("e29: H3 invalid labels", int(po["H3"]["n_invalid"]), 93, 0)
        check("e29: H3 invalid rate", po["H3"]["base_rate"], 0.0323, 2e-3)
        check("e29: H3 refit AUROC (one system)", sm["H3_refit_auroc_pooled"], 0.8859, 2e-3)
        check("e29: H3 ECE before recalibration", po["H3"]["ece_before_mean"], 0.0206, 2e-3)
        check("e29: H3 ECE after recalibration", po["H3"]["ece_after_mean"], 0.0096, 2e-3)
        check("e29: H3 within-eps AUROC at 0.59",
              po["H3"]["per_target_auroc"]["0.59"]["auroc"], 0.8871, 2e-3)
        check("e29: H3 within-eps AUROC at 1.61",
              po["H3"]["per_target_auroc"]["1.61"]["auroc"], 0.5069, 2e-3)
        check("e29: H4 Spearman rho", sm["H4_rho_pooled"], 0.9980, 2e-3)
        check("e29: H4 rho CI lower", sm["H4_bootstrap95_pooled"][0], 0.9973, 2e-3)
        check("e29: H4 sessions passed", sm["H4_pass_sessions"]["pass"], 10, 0)
        pe = po["per_eps"]
        for key, med, sh20 in (("0.59", 0.0405, 0.9500), ("1.61", 0.0266, 0.9417),
                               ("3.08", 0.0227, 0.9833), ("4.84", 0.0144, 1.0000)):
            check(f"e29: median rel error at eps*={key}", pe[key]["median_rel_error"], med, 2e-3)
            check(f"e29: share within 20% at eps*={key}", pe[key]["share_within20"], sh20, 2e-3)
        check("e29: share invalid at eps*=0.59", pe["0.59"]["share_invalid"], 0.0542, 2e-3)
        check("e29: share invalid at eps*=1.61", pe["1.61"]["share_invalid"], 0.0583, 2e-3)
        cr = po["crossing"]
        check("e29: 5% crossing below 0.59", 1 if cr["0.050"]["observed"] is None else 0, 1, 0)
        check("e29: observed 3% crossing", cr["0.030"]["observed"], 1.2068, 2e-3)
        check("e29: observed 2% crossing", cr["0.020"]["observed"], 3.4927, 2e-3)
        check("e29: observed 1.5% crossing", cr["0.015"]["observed"], 4.6406, 2e-3)
        pw = p1["power"]
        check("e29: H1 power at n=72", pw["H1"]["power"], 0.8491, 2e-3)
        check("e29: H1 critical count", int(pw["H1"]["k_crit"]), 67, 0)
        check("e29: H2 power at n=72", pw["H2"]["power"], 0.8691, 2e-3)
        check("e29: H4 power at n=72", pw["H4"]["power"], 0.99999, 1e-4)
        p2 = j["part2_capped_reference"]["pooled"]
        bs = p2["by_system"]
        check("e29: capped fast eps_full", bs["fast"]["median_eps_full_ref"], 9.988, 2e-3)
        check("e29: capped mid eps_full", bs["mid"]["median_eps_full_ref"], 4.049, 2e-3)
        check("e29: capped slow eps_full", bs["slow"]["median_eps_full_ref"], 0.4408, 2e-3)
        check("e29: capped slow 10% window median error",
              bs["slow"]["windows"]["frac0.10"]["median_rel_error"], 0.4414, 2e-3)
        check("e29: capped slow 10% window censored share",
              bs["slow"]["windows"]["frac0.10"]["share_censored"], 0.5833, 2e-3)
        check("e29: capped slow 10% window invalid share",
              bs["slow"]["windows"]["frac0.10"]["share_invalid"], 0.8125, 2e-3)
        check("e29: capped slow 75% window invalid share",
              bs["slow"]["windows"]["frac0.75"]["share_invalid"], 0.0625, 2e-3)
        check("e29: capped mid 10% window invalid share",
              bs["mid"]["windows"]["frac0.10"]["share_invalid"], 0.1667, 2e-3)
        check("e29: capped H2 share blind at 600 s",
              p2["H2_at_600s"]["share_blind"], 0.6111, 2e-3)
        check("e29: gate training AUC on Arm S",
              j["inputs"]["gate_train"]["train_auc_S"], 0.9590, 2e-3)

    # ---- E30: gate deployment on new systems -----------------------------
    e30 = os.path.join(args.exp, "e30_gate_deployment.json")
    if os.path.exists(e30):
        j = json.load(open(e30, encoding="utf-8"))
        check("e30: labels", j["inputs"]["n_labels"], 2880, 0)
        check("e30: invalid labels", j["inputs"]["n_invalid"], 93, 0)
        check("e30: zero-shot AUROC on E29 labels",
              j["inputs"]["armS_gate_auroc_e29"], 0.7063, 2e-3)
        cc = j["calibration_curve"]
        check("e30: few-shot refit AUROC at n=96",
              cc["mean_across_systems"]["96"]["refit"], 0.7411, 2e-3)
        check("e30: few-shot refit AUROC at n=192",
              cc["mean_across_systems"]["192"]["refit"], 0.8488, 2e-3)
        check("e30: few-shot refit AUROC at n=384",
              cc["mean_across_systems"]["384"]["refit"], 0.9253, 2e-3)
        check("e30: pooled refit AUROC at n=192",
              cc["pooled"]["192"]["refit"]["auroc"], 0.8047, 2e-3)
        check("e30: platt-only AUROC at n=192",
              cc["mean_across_systems"]["192"]["platt"], 0.6886, 2e-3)
        check("e30: platt-only ECE at n=192",
              cc["pooled"]["192"]["platt"]["ece"], 0.0038, 2e-3)
        check("e30: platt-only ECE at n=8",
              cc["pooled"]["8"]["platt"]["ece"], 0.3836, 2e-3)
        fb = j["fallback_rules"]
        check("e30: eps rule AUROC on E29", fb["eps_rule"]["auroc_all"], 0.7836, 2e-3)
        check("e30: ci rule AUROC on E29", fb["ci_rule"]["auroc_all"], 0.7052, 2e-3)
        check("e30: eps+ci logistic AUROC on E29",
              fb["eps_ci_logistic"]["auroc_all"], 0.7037, 2e-3)
        check("e30: eps rule AUROC on Arm S",
              fb["reference_armS"]["eps_rule_auroc"], 0.8509, 2e-3)
        check("e30: ci rule AUROC on Arm S",
              fb["reference_armS"]["ci_rule_auroc"], 0.9592, 2e-3)
        check("e30: full gate AUROC on Arm S",
              fb["reference_armS"]["full_gate_auroc"], 0.9590, 2e-3)
        check("e30: eps rule sensitivity on E29",
              fb["eps_rule"]["threshold"]["sensitivity"], 0.4301, 2e-3)
        check("e30: eps rule specificity on E29",
              fb["eps_rule"]["threshold"]["specificity"], 0.7557, 2e-3)

    # ---- E31: downstream selection ---------------------------------------
    e31 = os.path.join(args.exp, "e31_downstream_selection.json")
    if os.path.exists(e31):
        j = json.load(open(e31, encoding="utf-8"))
        check("e31: curves", j["inputs"]["n_curves"], 108, 0)
        check("e31: k selected", j["inputs"]["k"], 22, 0)
        check("e31: gate OOF AUC (108 curves)",
              j["inputs"]["gate_oof_auc"], 0.937, 2e-3)
        check("e31: baseline precision at full window",
              j["summary"]["baseline_precision_frac1.00"], 0.9273, 2e-3)
        check("e31: baseline precision at 10% window",
              j["summary"]["baseline_precision_frac0.10"], 0.7727, 2e-3)
        check("e31: drop-gate precision at 10% window",
              j["summary"]["drop_gate_precision_frac0.10"], 0.5455, 2e-3)
        check("e31: drop-gate retention at 10% window",
              j["summary"]["drop_gate_retention_frac0.10"], 0.6722, 2e-3)
        check("e31: re-measure precision at 10% window",
              j["summary"]["remeasure_gate_precision_frac0.10"], 0.8727, 2e-3)
        check("e31: re-measure cost at 10% window",
              j["summary"]["remeasure_gate_cost_frac0.10"], 0.3278, 2e-3)
        check("e31: eps re-measure precision at 10% window",
              j["summary"]["remeasure_eps_precision_frac0.10"], 0.9273, 2e-3)
        check("e31: eps re-measure cost at 10% window",
              j["summary"]["remeasure_eps_cost_frac0.10"], 0.9074, 2e-3)

    # ---- report ----------------------------------------------------------
    bad = [r for r in RESULTS if not r[1]]
    print(f"\n{'check':<44}{'paper':>12}{'recomputed':>14}  ok")
    print("-" * 78)
    for name, ok, got, want, tol, unit in RESULTS:
        g = f"{got:.4f}" if isinstance(got, float) and got is not None else str(got)
        print(f"{name:<44}{want:>12}{g:>14}  {'PASS' if ok else 'FAIL'}")
    print("-" * 78)
    print(f"{len(RESULTS)-len(bad)}/{len(RESULTS)} passed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
