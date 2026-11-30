#!/usr/bin/env python3
"""
Hydrological-assumption sensitivity checks (read-only on baseline Pillar 1/2/3 inputs):
  1. Transient leaching-requirement scaling (s_lr = 1.0 baseline, 0.7, 0.5 of steady-state LR)
     across Pillar 1 baseline closure + salt debt and Pillar 3 dual-scenario closure.
  2. Actual-consumption-bounded irrigation demand (basin-level and cell-level scaling of
     unconstrained potential pirruse / pirrww to non-negative actual consumptive use atotuse).
  3. ET-denominator-only WUE gain estimation in Eq. (8) (excluding supply-based IWUE studies;
     evaluating sodicity-stratified and pooled REML gains across verified-ET [A+B] and direct-ET [A] subsets).

Outputs (never mutates locked baseline tables):
  - outputs/tables/pillar3_hydrological_assumption_sensitivity_current.csv
  - outputs/tables/pillar3_hydrological_assumption_sensitivity_current.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config import HARMONIZED, OUT_TABLES, table_input, grid_input, prepare_outputs

import pillar2_armB_hydraulic_model as p2b_mod
import pillar3_safe_windows_and_zoning as p3mod

P1_GRID = grid_input("pillar1_grid05_baseline_current.parquet")
P1_BASIN = table_input("pillar1_basin_leaching_closure_current.csv")
PUB_VAL_GRID = grid_input("public_validation_soil_aquifer_grid05_current.parquet")
P2A_JSON = table_input("pillar2_armB_hydraulic_results_current.json")
P2B_JSON = table_input("pillar2_armA_ecw_results_current.json")
ARMB_MERGED_CSV = grid_input("pillar2_armB_merged_current.csv")
ARMB_ET_AUDIT_CSV = HARMONIZED / "armB_wue_et_64families_audit_current.csv"

OUT_CSV = OUT_TABLES / "pillar3_hydrological_assumption_sensitivity_current.csv"
OUT_JSON = OUT_TABLES / "pillar3_hydrological_assumption_sensitivity_current.json"


def recompute_pillar1_state(
    grid_in: pd.DataFrame,
    basins_base: pd.DataFrame,
    lr_scale: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Recompute LR_0, baseline V_leach, basin closure, and baseline S_debt for a modified grid / LR scale."""
    g = grid_in.copy()
    irr_mask = g["irrig_active"].values.astype(bool)
    c_km3 = np.maximum(g["pirruse_km3_yr"].values, 0.0)
    c_mm = np.maximum(g["pirruse_mm_yr"].values, 0.0)
    peff_mm = np.maximum(g["peff_mm_yr"].values, 0.0)
    ece_max = np.where(np.isfinite(g["crop_ece90_dsm"].values), g["crop_ece90_dsm"].values, 3.5)
    ec_amb = np.nan_to_num(g["ecw_ambient_dsm"].values, nan=0.70)

    lr0_raw = np.where(
        irr_mask,
        p3mod.calc_lr_vec(ec_amb, c_mm, peff_mm, ece_max),
        np.nan,
    )
    lr0_scaled = np.where(irr_mask, np.clip(lr0_raw * lr_scale, 0.0, 0.80), np.nan)
    g["lr_ambient"] = lr0_scaled
    vl_amb = np.where(irr_mask & np.isfinite(lr0_scaled), c_km3 * (lr0_scaled / np.maximum(1.0 - lr0_scaled, 0.05)), 0.0)
    g["vleach_amb_km3_yr"] = vl_amb

    b_vl = (
        g[g["aware_basin_idx"] >= 0]
        .groupby("aware_basin_idx", as_index=False)["vleach_amb_km3_yr"]
        .sum()
        .rename(columns={"vleach_amb_km3_yr": "vleach_amb_new"})
    )
    b = basins_base.merge(b_vl, on="aware_basin_idx", how="left")
    b["vleach_amb_km3_yr"] = b["vleach_amb_new"].fillna(0.0)
    b = b.drop(columns=["vleach_amb_new"])
    atot_pos = np.maximum(b["atotuse_km3_yr"].values, 0.0)
    b["blue_water_exceeded_amb"] = (atot_pos + b["vleach_amb_km3_yr"].values) > b["sbwa_efr60_km3_yr"].values

    sb = b[b["salt_irrig_ha"] >= 10000.0].copy()
    sb_atot = np.maximum(sb["atotuse_km3_yr"].values, 0.0)
    sb_vl = sb["vleach_amb_km3_yr"].values
    sb_sbwa = sb["sbwa_efr60_km3_yr"].values
    u_pre = np.where(
        sb_vl > 1e-6,
        1.0 - np.clip((sb_sbwa - sb_atot) / sb_vl, 0.0, 1.0),
        np.where(sb_atot > sb_sbwa, 1.0, 0.0),
    )
    sb["u_pre"] = u_pre

    salt_cells = g[g["salt_affected"] & (g["aware_basin_idx"] >= 0)].copy()
    lr0_s = np.nan_to_num(salt_cells["lr_ambient"].values, nan=0.0)
    a0_s = np.maximum(salt_cells["pirruse_km3_yr"].values, 0.0) / np.maximum(1.0 - lr0_s, 0.05)
    tds0_s = p3mod.ec_to_tds_gl(np.nan_to_num(salt_cells["ecw_ambient_dsm"].values, nan=0.70))
    salt_cells["s_in_mt_yr"] = a0_s * tds0_s
    u_map = sb.set_index("aware_basin_idx")["u_pre"].to_dict()
    salt_cells["salt_debt_mt_yr"] = salt_cells["aware_basin_idx"].map(lambda idx: u_map.get(idx, 0.0)) * salt_cells["s_in_mt_yr"]

    p1_metrics = {
        "vleach_all_irrig_km3_yr": round(float(g["vleach_amb_km3_yr"].sum()), 2),
        "vleach_salt_cells_km3_yr": round(float(g.loc[g["salt_affected"], "vleach_amb_km3_yr"].sum()), 2),
        "baseline_exceeded_basins": int(sb["blue_water_exceeded_amb"].sum()),
        "leaching_flipped_basins": int(((sb_atot <= sb_sbwa) & sb["blue_water_exceeded_amb"].values).sum()),
        "baseline_salt_debt_mt_yr": round(float(salt_cells["salt_debt_mt_yr"].sum()), 2),
        "baseline_salt_input_major_mt_yr": round(float(salt_cells["s_in_mt_yr"].sum()), 2),
    }
    return g, b, p1_metrics


def evaluate_case_with_lr_scale(
    case_id: str,
    label: str,
    grid_mod: pd.DataFrame,
    basins_base: pd.DataFrame,
    ecw_star: float,
    ece90_ref: float,
    mu_sod: float,
    mu_sal: float,
    et_obs: float,
    lr_scale: float = 1.0,
) -> Dict[str, Any]:
    """Run Pillar 1 + Pillar 3 dual-scenario closure with optional LR scaling."""
    g_p1, b_p1, p1_m = recompute_pillar1_state(grid_mod, basins_base, lr_scale=lr_scale)

    orig_calc_lr = p3mod.calc_lr_vec
    try:
        if lr_scale != 1.0:
            p3mod.calc_lr_vec = lambda ecw, c_mm, peff_mm, ece_max: np.clip(
                orig_calc_lr(ecw, c_mm, peff_mm, ece_max) * lr_scale, 0.0, 0.80
            )
        _, _, snap = p3mod.evaluate_zoning_snapshot(
            g_p1,
            b_p1,
            ecw_star,
            ece90_ref,
            mu_sod,
            mu_sal,
            et_obs,
            ece_fut_col="hassani_ssp245_2020",
            scenario_tag=case_id,
            rho_hyd=0.75,
        )
    finally:
        p3mod.calc_lr_vec = orig_calc_lr

    zp = snap["zone_partitioning"]
    z3_cap = zp.get("Zone_III_Water_Salt_Dual_Redline", {}).get("salt_irrig_mha", 0.0)
    z3_et = snap["risk_intersection_actual_et_mha"]["zone3_at_least_one_risk_total_mha"]
    return {
        "case_id": case_id,
        "label": label,
        "lr_scale": lr_scale,
        "et_ratio_used": round(float(et_obs), 4),
        "mu_sodic_used": round(float(mu_sod), 4),
        "mu_saline_used": round(float(mu_sal), 4),
        **p1_m,
        "B_gross_km3_yr": snap["gross_brackish_substitution_km3_yr"],
        "P_penalty_km3_yr": snap["leaching_penalty_P_km3_yr"],
        "deltaF_km3_yr": snap["net_brackish_fresh_saving_deltaF_km3_yr"],
        "delta_vleach_km3_yr": snap["delta_vleach_km3_yr"],
        "H_cons_km3_yr": snap["hydraulic_recovery_cons_km3_yr"],
        "H_wd_km3_yr": snap["hydraulic_recovery_wd_km3_yr"],
        "H_obs_km3_yr": snap["hydraulic_observed_et_saving_km3_yr"],
        "net_relief_cap_km3_yr": snap["basin_net_depletion_relief_km3_yr"],
        "net_relief_et_km3_yr": snap["basin_net_depletion_relief_actual_km3_yr"],
        "rescued_cap": snap["paradox_basins_relieved_to_blue_feasible"],
        "still_exceeded_cap": snap["paradox_still_exceeded_post_basins"],
        "rescued_et": snap["paradox_basins_relieved_actual"],
        "still_exceeded_et": snap["paradox_still_exceeded_actual_basins"],
        "zone1_cap_mha": zp.get("Zone_I_Safe_Brackish_Substitution_Window", {}).get("salt_irrig_mha", 0.0),
        "zone2_cap_mha": zp.get("Zone_II_Hydraulic_Recovery_Priority", {}).get("salt_irrig_mha", 0.0),
        "zone3_cap_mha": z3_cap,
        "zone3_et_mha": z3_et,
        "salt_debt_post_cap_mt_yr": snap["salt_debt_post_mt_yr"],
        "salt_debt_post_et_mt_yr": snap["salt_debt_post_actual_mt_yr"],
    }


def compute_et_denominator_only_wue_models() -> Dict[str, Any]:
    """Fit three-level REML WUE models restricted strictly to denominator-verified ET studies (excluding supply IWUE)."""
    df_b = pd.read_csv(ARMB_MERGED_CSV, low_memory=False)
    audit = pd.read_csv(ARMB_ET_AUDIT_CSV, low_memory=False)
    wue_df = df_b[df_b["metric_bucket"] == "wue_or_iwue"].copy()

    def norm_doi(s: object) -> str:
        if pd.isna(s) or s is None:
            return ""
        v = str(s).strip().lower()
        v = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", v)
        v = re.sub(r"^doi\s*:\s*", "", v)
        return v.strip().rstrip(".")

    wue_df["doi_n"] = wue_df["doi_norm"].map(norm_doi)
    audit["doi_n"] = audit["doi"].map(norm_doi)

    doi_to_aud_fam: Dict[str, str] = {}
    fam_to_aud_fam: Dict[str, str] = {}
    for _, r in audit.iterrows():
        af = str(r["family_id"])
        dn = r["doi_n"]
        if dn:
            doi_to_aud_fam[dn] = af
        fam_to_aud_fam[af] = af
        if af.startswith("DOI_"):
            fam_to_aud_fam[norm_doi(af[4:])] = af

    wue_df["aud_fam"] = [
        doi_to_aud_fam.get(dn) or fam_to_aud_fam.get(str(fid)) or str(fid)
        for dn, fid in zip(wue_df["doi_n"], wue_df["family_id"])
    ]

    ab_fams = set(audit.loc[audit["category"].isin(["A_direct_reported_ET", "B_inferred_Y_over_WUE_ET"]), "family_id"].astype(str))
    a_fams = set(audit.loc[audit["category"] == "A_direct_reported_ET", "family_id"].astype(str))
    c_fams = set(audit.loc[audit["category"] == "C_IWUE_irrigation_supply", "family_id"].astype(str))

    def fit_subset(fset: set[str]) -> Dict[str, Any]:
        sub = wue_df[wue_df["aud_fam"].isin(fset)].copy()
        r_all = p2b_mod.fit_reml_multilevel_1d(
            sub["lnRR"].values, sub["vi_imputed"].values, sub["aud_fam"].values, sub["control_arm_id"].values
        )
        sub_sod = sub[sub["soil_sodicity_regime"] == "sodic_or_saline_sodic_high_esp"]
        sub_sal = sub[sub["soil_sodicity_regime"] == "saline_or_unspecified"]
        r_sod = (
            p2b_mod.fit_reml_multilevel_1d(
                sub_sod["lnRR"].values, sub_sod["vi_imputed"].values, sub_sod["aud_fam"].values, sub_sod["control_arm_id"].values
            )
            if len(sub_sod) >= 2
            else {"k": int(len(sub_sod)), "status": "INSUFFICIENT_K"}
        )
        r_sal = (
            p2b_mod.fit_reml_multilevel_1d(
                sub_sal["lnRR"].values, sub_sal["vi_imputed"].values, sub_sal["aud_fam"].values, sub_sal["control_arm_id"].values
            )
            if len(sub_sal) >= 2
            else {"k": int(len(sub_sal)), "status": "INSUFFICIENT_K"}
        )
        return {"all": r_all, "sodic": r_sod, "saline": r_sal}

    return {
        "verified_et_combined_AB": fit_subset(ab_fams),
        "direct_et_only_A": fit_subset(a_fams),
        "supply_iwue_only_C": fit_subset(c_fams),
        "note": "Of 28 verified-ET families (A+B), 27 report paired WUE contrasts in pillar2_armB_merged_current.csv (10.1016/j.still.2026.107425 reports ET in mm without WUE).",
    }


def main() -> None:
    grid = pd.read_parquet(P1_GRID)
    if PUB_VAL_GRID.is_file():
        pub_v = pd.read_parquet(PUB_VAL_GRID)
        dup_cols = [c for c in pub_v.columns if c in grid.columns and c not in {"r", "c"}]
        pub_v = pub_v.drop(columns=dup_cols, errors="ignore")
        grid = grid.merge(pub_v, on=["r", "c"], how="left")
    basins = pd.read_csv(P1_BASIN, low_memory=False)
    p2a = json.loads(P2A_JSON.read_text(encoding="utf-8"))
    p2b = json.loads(P2B_JSON.read_text(encoding="utf-8"))

    ece90_ref = float(p2b["ece90_ref_sites"])
    ecw_star = float(p2b["dose_response_absolute"]["continuous"]["ecw_star_90pct_dsm"])
    mu_sod = float(p2a["wue_by_sodicity"]["sodic"]["mu_lnrr"])
    mu_sal = float(p2a["wue_by_sodicity"]["saline"]["mu_lnrr"])
    et_obs = float(p2a["comeasured_et_ratio"]["et_ratio_median"])
    et_direct = float(p2a["comeasured_et_ratio"]["stratification"]["A_direct_reported_ET"]["ratio_median"])

    et_wue_models = compute_et_denominator_only_wue_models()
    ab_wue = et_wue_models["verified_et_combined_AB"]
    a_wue = et_wue_models["direct_et_only_A"]

    rows: List[Dict[str, Any]] = []

    # 1. Baseline & Transient LR scaling (1.0, 0.7, 0.5)
    for s_lr, cid, lbl in [
        (1.0, "baseline_steady_lr", "Baseline steady-state LR (1.0x)"),
        (0.7, "transient_lr_070", "Transient LR scaling (0.7x steady-state)"),
        (0.5, "transient_lr_050", "Transient LR scaling (0.5x steady-state)"),
    ]:
        rows.append(
            evaluate_case_with_lr_scale(
                cid, lbl, grid, basins, ecw_star, ece90_ref, mu_sod, mu_sal, et_obs, lr_scale=s_lr
            )
        )

    # 2a. Basin-level actual-consumption cap on potential irrigation demand
    g_bas = grid.copy()
    sum_pirr_b = (
        g_bas[g_bas["aware_basin_idx"] >= 0]
        .groupby("aware_basin_idx")["pirruse_km3_yr"]
        .sum()
        .to_dict()
    )
    atot_b = basins.set_index("aware_basin_idx")["atotuse_km3_yr"].to_dict()
    alpha_b_map = {
        bidx: min(1.0, max(float(atot_b.get(bidx, 0.0)), 0.0) / max(float(sp), 1e-9))
        for bidx, sp in sum_pirr_b.items()
    }
    alpha_vec_b = g_bas["aware_basin_idx"].map(lambda x: alpha_b_map.get(x, 1.0)).values
    for col in ["pirruse_km3_yr", "pirruse_mm_yr", "pirrww_km3_yr"]:
        g_bas[col] = np.maximum(g_bas[col].values, 0.0) * alpha_vec_b
    rows.append(
        evaluate_case_with_lr_scale(
            "actual_c_basin_cap",
            "Actual-consumption cap (basin-level C_act <= max[atotuse, 0])",
            g_bas,
            basins,
            ecw_star,
            ece90_ref,
            mu_sod,
            mu_sal,
            et_obs,
            lr_scale=1.0,
        )
    )

    # 2b. Cell-level actual-consumption cap on potential irrigation demand
    g_cell = grid.copy()
    alpha_vec_c = np.where(
        g_cell["pirruse_km3_yr"].values > 1e-9,
        np.minimum(1.0, np.maximum(g_cell["atotuse_km3_yr"].values, 0.0) / np.maximum(g_cell["pirruse_km3_yr"].values, 1e-9)),
        1.0,
    )
    for col in ["pirruse_km3_yr", "pirruse_mm_yr", "pirrww_km3_yr"]:
        g_cell[col] = np.maximum(g_cell[col].values, 0.0) * alpha_vec_c
    rows.append(
        evaluate_case_with_lr_scale(
            "actual_c_cell_cap",
            "Actual-consumption cap (cell-level C_act <= max[atotuse, 0])",
            g_cell,
            basins,
            ecw_star,
            ece90_ref,
            mu_sod,
            mu_sal,
            et_obs,
            lr_scale=1.0,
        )
    )

    # 3. ET-denominator-only WUE gain estimation in Eq. (8) (excluding supply-based IWUE)
    rows.append(
        evaluate_case_with_lr_scale(
            "verified_et_wue_split",
            "Verified-ET-only WUE gain in Eq. (8) (sodicity-stratified, k=225, 27 families)",
            grid,
            basins,
            ecw_star,
            ece90_ref,
            float(ab_wue["sodic"]["mu_lnrr"]),
            float(ab_wue["saline"]["mu_lnrr"]),
            et_obs,
            lr_scale=1.0,
        )
    )
    rows.append(
        evaluate_case_with_lr_scale(
            "verified_et_wue_pooled",
            "Verified-ET-only WUE gain in Eq. (8) (pooled uniform +21.2%, k=225, 27 families)",
            grid,
            basins,
            ecw_star,
            ece90_ref,
            float(ab_wue["all"]["mu_lnrr"]),
            float(ab_wue["all"]["mu_lnrr"]),
            et_obs,
            lr_scale=1.0,
        )
    )
    rows.append(
        evaluate_case_with_lr_scale(
            "direct_et_wue_split",
            "Direct-ET-only WUE gain in Eq. (8) (sodicity-stratified, k=148, 20 families)",
            grid,
            basins,
            ecw_star,
            ece90_ref,
            float(a_wue["sodic"]["mu_lnrr"]),
            float(a_wue["saline"]["mu_lnrr"]),
            et_direct,
            lr_scale=1.0,
        )
    )

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    payload = {
        "script": "hydrological_assumption_sensitivity.py",
        "alpha_basin_median_on_salt_cells": round(float(np.median(alpha_vec_b[grid["salt_affected"].values])), 4),
        "alpha_cell_median_on_salt_cells": round(float(np.median(alpha_vec_c[grid["salt_affected"].values])), 4),
        "et_denominator_only_wue_models": et_wue_models,
        "cases": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(df[["case_id", "vleach_all_irrig_km3_yr", "baseline_exceeded_basins", "leaching_flipped_basins", "baseline_salt_debt_mt_yr", "deltaF_km3_yr", "H_cons_km3_yr", "net_relief_cap_km3_yr", "net_relief_et_km3_yr", "rescued_cap", "rescued_et", "zone3_cap_mha", "zone3_et_mha"]].to_string(index=False))


if __name__ == "__main__":
    prepare_outputs()
    main()
