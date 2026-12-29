"""
Step 1 (v4.0 — Frontiers in Public Health Competing-Risk Fixed 4-Year Revision):
Unified Cross-National Cohort Harmonization & Table 1 Generator Across CHARLS, HRS, and ELSA.

Key Methodological Upgrades Addressing Independent Statistical Audit:
  1. Unified earliest-eligible entry rule (keep="first") across ALL three cohorts (fixing HRS keep="last").
  2. Strict measurement equivalence for primary outcome & baseline reserve:
       - Common 5-item BADL (dressing, bathing, eating, getting in/out of bed, toileting), derived via
         exact algebraic identities verified 100.0% across all non-missing survey rows:
         CHARLS: adlab_c - urina; HRS: adl6a - walkra; ELSA: adltot6 - walkra (preserving ELSA Wave 4).
       - Common 4-item IADL (medications, managing money, shopping, preparing meals; 0-4 scale, min_count=4),
         eliminating ELSA's 9-item clip-to-5 error and US phone vs China housework mismatch.
  3. Exact continuous-time follow-up (fractional years from interview year & month across ALL subsequent waves)
     paired with competing all-cause mortality linkage (radyear/radmonth in CHARLS & HRS; h_elsa_g3 radyear +
     r5iwstat/r6iwstat mortality in ELSA), supporting IPCW / Aalen-Johansen / Cause-Specific Cox fixed 4.0-year
     absolute cumulative incidence estimation plus midpoint interval-censoring sensitivity.
  4. Transparent STROBE flow separating prevalent baseline BADL >= 2 from missing baseline BADL, and explicitly
     accounting for zero-follow-up attrition vs competing mortality prior to first follow-up interview.
  5. Clean handling of marital status edge cases (CHARLS cohabiting=partnered; HRS code 9=missing),
     comorbidity all-missing preservation + pre-computed non_arthritis_comorb_count, household/community cluster IDs,
     CHARLS fasting status (bl_fasting), and dynamic chi-square calculation for education in Table 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat
import yaml
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IADL4_COLS = ["medsa", "moneya", "shopa", "mealsa"]
NON_ARTH_COMORB_COLS = ["hibpe", "diabe", "hearte", "stroke", "lunge", "psyche"]
ALL_COMORB_COLS = NON_ARTH_COMORB_COLS + ["arthre"]


def clean_range(s: pd.Series, low: float, high: float) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").astype(float)
    return x.where((x >= low) & (x <= high), np.nan)


def compute_km_censoring_and_ipcw(
    times: np.ndarray, status: np.ndarray, tau: float = 4.0
) -> dict[str, Any]:
    """
    Compute Kaplan-Meier censoring survival G(t) (treating status == 0 as censoring event)
    and exact IPCW weights for competing-risk cumulative incidence at fixed horizon tau:
      - status == 1 and time <= tau: Y(tau) = 1, w = 1 / G(time-)
      - status == 2 and time <= tau: Y(tau) = 0 (competing death), w = 1 / G(time-)
      - time > tau (any status):     Y(tau) = 0 (event-free at tau), w = 1 / G(tau)
      - status == 0 and time <= tau: Y(tau) = NaN (censored before tau), w = 0
    """
    t = np.asarray(times, dtype=float)
    st = np.asarray(status, dtype=int)
    n = len(t)

    order = np.argsort(t)
    t_s, st_s = t[order], st[order]
    uniq_cens = np.unique(t_s[st_s == 0])

    s_val = 1.0
    knots_t: list[float] = [0.0]
    knots_g: list[float] = [1.0]
    for ut in uniq_cens:
        at_risk = int(np.sum(t_s >= ut))
        d_c = int(np.sum((t_s == ut) & (st_s == 0)))
        if at_risk > 0:
            s_val *= 1.0 - d_c / at_risk
        knots_t.append(float(ut))
        knots_g.append(float(s_val))

    kt = np.asarray(knots_t)
    kg = np.asarray(knots_g)

    def eval_g(q: float) -> float:
        idx = int(np.searchsorted(kt, q, side="right")) - 1
        return float(kg[max(0, idx)])

    g_tau = max(eval_g(tau), 0.05)
    y_tau = np.full(n, np.nan, dtype=float)
    w_tau = np.zeros(n, dtype=float)

    for i in range(n):
        if st[i] == 1 and t[i] <= tau:
            y_tau[i] = 1.0
            w_tau[i] = 1.0 / max(eval_g(t[i] - 1e-6), 0.05)
        elif st[i] == 2 and t[i] <= tau:
            y_tau[i] = 0.0
            w_tau[i] = 1.0 / max(eval_g(t[i] - 1e-6), 0.05)
        elif t[i] > tau:
            y_tau[i] = 0.0
            w_tau[i] = 1.0 / g_tau
        else:
            y_tau[i] = np.nan
            w_tau[i] = 0.0

    valid_w = w_tau > 0
    cif_tau = float(np.sum(w_tau[valid_w] * y_tau[valid_w]) / np.sum(w_tau[valid_w]))
    # Competing death 4-year CIF
    d_ind = ((st == 2) & (t <= tau)).astype(float)
    death_cif_tau = float(np.sum(w_tau[valid_w] * d_ind[valid_w]) / np.sum(w_tau[valid_w]))

    return {
        "y_tau": y_tau,
        "w_tau": w_tau,
        "g_tau": round(float(eval_g(tau)), 4),
        "ipcw_badl_cif_pct": round(100.0 * cif_tau, 2),
        "ipcw_death_cif_pct": round(100.0 * death_cif_tau, 2),
        "n_badl_events_le_tau": int(np.sum((st == 1) & (t <= tau))),
        "n_competing_deaths_le_tau": int(np.sum((st == 2) & (t <= tau))),
        "n_known_event_free_gt_tau": int(np.sum(t > tau)),
        "n_censored_le_tau": int(np.sum((st == 0) & (t <= tau))),
    }


def aggregate_competing_risk_outcomes(
    panel_df: pd.DataFrame,
    elig_df: pd.DataFrame,
    id_col: str,
    b5_col: str,
    b6_col: str,
    death_override_dt: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Track ALL post-baseline waves (fractional years from exact interview year/month) + competing mortality.
    Produces:
      - event_status (0=censored, 1=common 5-item BADL >= 2, 2=competing death before BADL >= 2)
      - time_years (observed right-endpoint time in years)
      - time_years_midpoint (midpoint between last negative visit and first positive visit for interval-censoring sensitivity)
      - event_status_sev3 / time_years_sev3 (common 5-item BADL >= 3)
      - event_status_any1 / time_years_any1 (common 5-item BADL >= 1)
      - legacy_2w_badl5 / legacy_2w_badl6 (2-wave binary outcomes for direct comparison with legacy protocol)
    """
    bm = elig_df[[id_col, "wave", "t_date", "d_date"]].rename(
        columns={"wave": "bw", "t_date": "bt", "d_date": "dd"}
    )
    fu_all = panel_df.merge(bm[[id_col, "bw", "bt"]], on=id_col, how="inner")
    fu_all = fu_all[fu_all["wave"] > fu_all["bw"]].sort_values([id_col, "wave"]).copy()

    raw_dt = fu_all["t_date"] - fu_all["bt"]
    wave_dt = (fu_all["wave"] - fu_all["bw"]) * 2.0
    fu_all["dt"] = raw_dt.where((raw_dt > 0.1) & (raw_dt <= 14.0), wave_dt)

    # Primary common 5-item BADL follow-up
    fu5 = fu_all[fu_all[b5_col].notna()].copy()
    fu5["b5_val"] = pd.to_numeric(fu5[b5_col], errors="coerce")

    # Legacy 2-wave binary comparisons
    fu5_2w = fu5[fu5["wave"] <= fu5["bw"] + 2]
    leg5_max = fu5_2w.groupby(id_col)["b5_val"].max()
    fu6_2w = fu_all[(fu_all["wave"] <= fu_all["bw"] + 2) & fu_all[b6_col].notna()]
    leg6_max = fu6_2w.groupby(id_col)[b6_col].apply(lambda s: pd.to_numeric(s, errors="coerce").max())

    # Helper to derive competing-risk (status, time, midpoint_time) for any threshold k
    def build_threshold_tte(thresh: int) -> pd.DataFrame:
        pos = fu5[fu5["b5_val"] >= thresh].groupby(id_col)["dt"].min()
        last_obs = fu5.groupby(id_col)["dt"].max()
        # Last negative visit strictly before first positive visit (for midpoint interval censoring)
        pos_df = pos.rename("t_pos").reset_index()
        fu_with_pos = fu5.merge(pos_df, on=id_col, how="inner")
        prev_neg = fu_with_pos[fu_with_pos["dt"] < fu_with_pos["t_pos"]].groupby(id_col)["dt"].max()

        out_df = bm.set_index(id_col).copy()
        out_df["t_pos"] = pos
        out_df["t_prev_neg"] = prev_neg.fillna(0.0)
        out_df["t_last"] = last_obs
        out_df["t_death"] = (out_df["dd"] - out_df["bt"]).where(
            out_df["dd"].notna() & (out_df["dd"] >= out_df["bt"] - 0.25), np.nan
        )
        if death_override_dt is not None:
            out_df["t_death"] = out_df["t_death"].fillna(death_override_dt)

        status = np.full(len(out_df), -1, dtype=int)
        t_obs = np.full(len(out_df), np.nan, dtype=float)
        t_mid = np.full(len(out_df), np.nan, dtype=float)

        for idx_i, (_, r) in enumerate(out_df.iterrows()):
            t1 = r["t_pos"]
            td = r["t_death"]
            tl = r["t_last"]
            tprev = r["t_prev_neg"]
            if pd.notna(t1) and (pd.isna(td) or float(t1) <= float(td)):
                status[idx_i] = 1
                t_obs[idx_i] = max(0.05, float(t1))
                t_mid[idx_i] = max(0.05, 0.5 * (float(tprev) + float(t1)))
            elif pd.notna(td):
                status[idx_i] = 2
                td_cl = max(0.05, float(td))
                t_obs[idx_i] = td_cl
                t_mid[idx_i] = td_cl
            elif pd.notna(tl):
                status[idx_i] = 0
                t_obs[idx_i] = max(0.05, float(tl))
                t_mid[idx_i] = max(0.05, float(tl))

        return pd.DataFrame(
            {id_col: out_df.index, f"st_{thresh}": status, f"t_{thresh}": t_obs, f"tmid_{thresh}": t_mid}
        )

    tte2 = build_threshold_tte(2).rename(
        columns={"st_2": "event_status", "t_2": "time_years", "tmid_2": "time_years_midpoint"}
    )
    tte3 = build_threshold_tte(3).rename(
        columns={"st_3": "event_status_sev3", "t_3": "time_years_sev3"}
    )[[id_col, "event_status_sev3", "time_years_sev3"]]
    tte1 = build_threshold_tte(1).rename(
        columns={"st_1": "event_status_any1", "t_1": "time_years_any1"}
    )[[id_col, "event_status_any1", "time_years_any1"]]

    res = tte2.merge(tte3, on=id_col, how="left").merge(tte1, on=id_col, how="left")
    res["legacy_2w_badl5"] = res[id_col].map(leg5_max).ge(2).where(res[id_col].map(leg5_max).notna(), np.nan)
    res["legacy_2w_badl6"] = res[id_col].map(leg6_max).ge(2).where(res[id_col].map(leg6_max).notna(), np.nan)
    return res


def compute_comorbidities(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute chronic comorbidity count (0-7), non-arthritis comorbidity count (0-6), and arthritis (0/1)
    WITHOUT silently coding all-missing respondents as 0 and WITHOUT subtracting imputed arthritis from non-arthritis count.
    """
    non_arth_mat = df_in[NON_ARTH_COMORB_COLS].apply(pd.to_numeric, errors="coerce").clip(0, 1)
    arth_ser = pd.to_numeric(df_in["arthre"], errors="coerce").clip(0, 1)
    all_mat = pd.concat([non_arth_mat, arth_ser.rename("arthre")], axis=1)

    all_missing = all_mat.isna().all(axis=1)
    non_arth_all_missing = non_arth_mat.isna().all(axis=1)

    comorb_tot = all_mat.fillna(0.0).sum(axis=1).where(~all_missing, np.nan)
    non_arth_tot = non_arth_mat.fillna(0.0).sum(axis=1).where(~non_arth_all_missing, np.nan)
    return comorb_tot.to_numpy(dtype=float), non_arth_tot.to_numpy(dtype=float), arth_ser.to_numpy(dtype=float)


def extract_charls(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    ccfg = cfg["cohorts"]["charls"]
    min_age = float(cfg["project"]["min_baseline_age"])

    use_cols = [
        "ID", "householdID", "communityID", "wave", "iwy", "iwm", "radyear", "radmonth", "wtcomp",
        "age", "ragender", "raeducl", "marry", "family_size",
        "srh", "bmi", "lgrip", "rgrip",
        "stoopa", "lifta", "chaira", "climsa", "walk100a", "armsa", "dimea", "urina",
        "adlab_c", "medsa", "moneya", "shopa", "mealsa", "iadl",
        "cesd10", "imrc", "dlrc",
        "hibpe", "diabe", "hearte", "stroke", "lunge", "arthre", "psyche",
        "eyesight_distance", "eyesight_close", "hear",
        "da042s8", "da042s9", "bl_crp", "bl_hbalc", "bl_hgb", "bl_cysc", "bl_fasting",
    ]
    cdf, _ = pyreadstat.read_dta(str(PROJECT_ROOT / ccfg["working_dta"]), usecols=use_cols)
    cdf["ID"] = cdf["ID"].astype(str).str.strip()
    cdf["badl5"] = pd.to_numeric(cdf["adlab_c"], errors="coerce") - pd.to_numeric(cdf["urina"], errors="coerce")
    cdf["badl6"] = pd.to_numeric(cdf["adlab_c"], errors="coerce")
    cdf["iadl4"] = cdf[IADL4_COLS].apply(pd.to_numeric, errors="coerce").clip(0, 1).sum(axis=1, min_count=4)

    wy = pd.to_numeric(cdf["iwy"], errors="coerce").fillna(cdf["wave"].map({1: 2011, 2: 2013, 3: 2015, 4: 2018, 5: 2020}))
    wm = pd.to_numeric(cdf["iwm"], errors="coerce").fillna(7.0).clip(1, 12)
    cdf["t_date"] = wy + (wm - 0.5) / 12.0
    ry = pd.to_numeric(cdf["radyear"], errors="coerce")
    rm = pd.to_numeric(cdf["radmonth"], errors="coerce").fillna(6.5).clip(1, 12)
    cdf["d_date"] = ry + (rm - 0.5) / 12.0

    entry_pool = cdf[cdf["wave"].isin(ccfg["entry_waves"])].sort_values(["ID", "wave"])
    n_surveyed = int(entry_pool["ID"].nunique())
    age_pool = entry_pool[pd.to_numeric(entry_pool["age"], errors="coerce") >= min_age]
    n_age = int(age_pool["ID"].nunique())
    pain_pool = age_pool[(age_pool["da042s8"] == 1) | (age_pool["da042s9"] == 1)]
    n_pain = int(pain_pool["ID"].nunique())

    # Transparent separation of baseline BADL <= 1 vs prevalent >= 2 vs missing
    clean_pool = pain_pool[pain_pool["badl5"].notna() & (pain_pool["badl5"] <= 1)].drop_duplicates("ID", keep="first")
    excluded_ids = set(pain_pool["ID"]) - set(clean_pool["ID"])
    excl_sub = pain_pool[pain_pool["ID"].isin(excluded_ids)]
    excl_has_ge2 = int(excl_sub.groupby("ID")["badl5"].apply(lambda s: (s >= 2).any()).sum())
    excl_all_missing = len(excluded_ids) - excl_has_ge2

    out_y = aggregate_competing_risk_outcomes(cdf, clean_pool, "ID", "badl5", "badl6")
    m_all = clean_pool.merge(out_y, on="ID", how="inner")
    n_zero_fu = int((m_all["event_status"] < 0).sum())
    m = m_all[m_all["event_status"] >= 0].copy()

    # Exact IPCW weights at tau = 4.0 and sensitivity tau = 4.5
    ipcw4 = compute_km_censoring_and_ipcw(m["time_years"].to_numpy(), m["event_status"].to_numpy(), tau=4.0)
    ipcw45 = compute_km_censoring_and_ipcw(m["time_years"].to_numpy(), m["event_status"].to_numpy(), tau=4.5)
    ipcw4_mid = compute_km_censoring_and_ipcw(m["time_years_midpoint"].to_numpy(), m["event_status"].to_numpy(), tau=4.0)

    female = (1.0 - pd.to_numeric(m["ragender"], errors="coerce")).round()
    max_grip = clean_range(pd.concat([m["lgrip"], m["rgrip"]], axis=1).max(axis=1), 3.0, 65.0)
    low_grip = np.where(
        max_grip.isna() | female.isna(),
        np.nan,
        np.where(female == 1, (max_grip < ccfg["low_grip_cutoff_female_kg"]).astype(float), (max_grip < ccfg["low_grip_cutoff_male_kg"]).astype(float)),
    )
    comorb_tot, non_arth_tot, arth_arr = compute_comorbidities(m)
    mem = (clean_range(m["imrc"], 0, 10) + clean_range(m["dlrc"], 0, 10)) / 20.0
    vis_min = pd.concat([pd.to_numeric(m["eyesight_distance"], errors="coerce"), pd.to_numeric(m["eyesight_close"], errors="coerce")], axis=1).min(axis=1)
    marry_num = pd.to_numeric(m["marry"], errors="coerce")
    # CHARLS: 1=married, 2=married apart, 3=cohabiting -> partnered (0); 4,5,7,8 -> unmarried/widowed (1)
    unmar = np.where(marry_num.isin([1, 2, 3]), 0.0, np.where(marry_num.isin([4, 5, 7, 8]), 1.0, np.nan))

    out = pd.DataFrame(
        {
            "participant_id": m["ID"].values,
            "household_id": m["householdID"].astype(str).str.strip().values,
            "community_id": m["communityID"].astype(str).str.strip().values,
            "survey_weight": pd.to_numeric(m["wtcomp"], errors="coerce").values,
            "cohort": "charls",
            "country": "China",
            "baseline_wave": m["wave"].astype(int).values,
            "is_2011_2012_single_wave": (m["wave"] == ccfg["single_wave_sync"]).astype(int).values,
            "age_years": clean_range(m["age"], 50.0, 105.0).values,
            "female": female.values,
            "bmi_kg_m2": clean_range(m["bmi"], 12.0, 55.0).values,
            "unmarried_or_widowed": unmar,
            "living_alone": np.where(m["family_size"].isna(), np.nan, (pd.to_numeric(m["family_size"], errors="coerce") <= 1).astype(float)),
            "edu_tier": (pd.to_numeric(m["raeducl"], errors="coerce") - 1.0).clip(0, 2).values,
            "mild_baseline_badl": (m["badl5"] == 1).astype(int).values,
            "baseline_badl6": m["badl6"].values,
            "max_grip_kg": max_grip.values,
            "low_grip_sarcopenia": low_grip,
            "difficulty_stooping": pd.to_numeric(m["stoopa"], errors="coerce").clip(0, 1).values,
            "difficulty_chair_rise": pd.to_numeric(m["chaira"], errors="coerce").clip(0, 1).values,
            "difficulty_lifting": pd.to_numeric(m["lifta"], errors="coerce").clip(0, 1).values,
            "difficulty_climbing": pd.to_numeric(m["climsa"], errors="coerce").clip(0, 1).values,
            "difficulty_walking_100m": pd.to_numeric(m["walk100a"], errors="coerce").clip(0, 1).values,
            "difficulty_arm_reach": pd.to_numeric(m["armsa"], errors="coerce").clip(0, 1).values,
            "difficulty_coin_pickup": pd.to_numeric(m["dimea"], errors="coerce").clip(0, 1).values,
            "urinary_incontinence": pd.to_numeric(m["urina"], errors="coerce").clip(0, 1).values,
            "baseline_iadl_count": m["iadl4"].values,
            "arthritis": arth_arr,
            "comorbidity_count": comorb_tot,
            "non_arthritis_comorb_count": non_arth_tot,
            "cesd_prop": (clean_range(m["cesd10"], 0.0, 30.0) / 30.0).values,
            "episodic_memory_prop": mem.values,
            "srh_raw_1to5": pd.to_numeric(m["srh"], errors="coerce").values,
            "poor_or_fair_srh": np.where(m["srh"].isna(), np.nan, (pd.to_numeric(m["srh"], errors="coerce") <= 2).astype(float)),
            "vision_impairment": np.where(vis_min.isna(), np.nan, (vis_min <= 1).astype(float)),
            "hearing_impairment": np.where(m["hear"].isna(), np.nan, (pd.to_numeric(m["hear"], errors="coerce") <= 1).astype(float)),
            "bl_crp": clean_range(m["bl_crp"], 0.01, 150.0).values,
            "bl_hbalc": clean_range(m["bl_hbalc"], 3.0, 18.0).values,
            "bl_hgb": clean_range(m["bl_hgb"], 5.0, 22.0).values,
            "bl_cysc": clean_range(m["bl_cysc"], 0.2, 8.0).values,
            "bl_fasting": pd.to_numeric(m["bl_fasting"], errors="coerce").values,
            "event_status": m["event_status"].astype(int).values,
            "time_years": m["time_years"].values,
            "time_years_midpoint": m["time_years_midpoint"].values,
            "y_4yr": ipcw4["y_tau"],
            "ipcw_w_4yr": ipcw4["w_tau"],
            "y_45yr": ipcw45["y_tau"],
            "ipcw_w_45yr": ipcw45["w_tau"],
            "y_4yr_midpoint": ipcw4_mid["y_tau"],
            "ipcw_w_4yr_midpoint": ipcw4_mid["w_tau"],
            "event_status_sev3": m["event_status_sev3"].values,
            "time_years_sev3": m["time_years_sev3"].values,
            "event_status_any1": m["event_status_any1"].values,
            "time_years_any1": m["time_years_any1"].values,
            "legacy_2w_badl5": m["legacy_2w_badl5"].values,
            "legacy_2w_badl6": m["legacy_2w_badl6"].values,
        }
    )

    flow = {
        "1_unique_respondents_in_entry_waves": n_surveyed,
        "2_aged_50_and_older": n_age,
        "3_baseline_back_or_waist_pain": n_pain,
        "4a_excluded_prevalent_badl5_ge2": excl_has_ge2,
        "4b_excluded_baseline_badl5_missing": excl_all_missing,
        "4_eligible_baseline_badl5_le1": int(len(clean_pool)),
        "5a_excluded_zero_followup_and_no_death": n_zero_fu,
        "5_final_analytic_cohort": int(len(out)),
        "n_unique_households": int(out["household_id"].nunique()),
        "n_unique_communities": int(out["community_id"].nunique()),
        "horizon_4yr": {k: v for k, v in ipcw4.items() if k not in ("y_tau", "w_tau")},
        "horizon_45yr": {k: v for k, v in ipcw45.items() if k not in ("y_tau", "w_tau")},
        "horizon_4yr_midpoint": {k: v for k, v in ipcw4_mid.items() if k not in ("y_tau", "w_tau")},
        "legacy_2w_badl5_n": int(out["legacy_2w_badl5"].notna().sum()),
        "legacy_2w_badl5_events": int(out["legacy_2w_badl5"].sum()),
        "legacy_2w_badl5_pct": round(100.0 * float(out["legacy_2w_badl5"].mean()), 2),
    }
    return out, flow


def extract_hrs(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    hcfg = cfg["cohorts"]["hrs"]
    min_age = float(cfg["project"]["min_baseline_age"])

    use_cols = [
        "hhidpn", "wave", "iwendy", "iwendm", "radyear", "radmonth", "wtresp",
        "ragey_b", "ragender", "raeducl", "mstath", "hhres",
        "shlt", "bmi", "mbmi", "lgrip", "rgrip",
        "stoopa", "lifta", "chaira", "climsa", "walk1a", "armsa", "dimea", "urinai",
        "adl6a", "walkra", "medsa", "moneya", "shopa", "mealsa", "iadl5a",
        "cesd", "imrc", "dlrc",
        "hibpe", "diabe", "hearte", "stroke", "lunge", "arthre", "psyche",
        "back", "backp", "sight", "hearing",
    ]
    hdf, _ = pyreadstat.read_dta(str(PROJECT_ROOT / hcfg["working_dta"]), usecols=use_cols)
    hdf = hdf.sort_values(["hhidpn", "wave"]).copy()
    # Carry forward alternating half-sample EFTF physical measurements within 1 wave (2 years)
    for pm in ["lgrip", "rgrip", "mbmi"]:
        hdf[pm] = hdf.groupby("hhidpn")[pm].ffill(limit=1)

    hdf["badl5"] = pd.to_numeric(hdf["adl6a"], errors="coerce") - pd.to_numeric(hdf["walkra"], errors="coerce")
    hdf["badl6"] = pd.to_numeric(hdf["adl6a"], errors="coerce")
    hdf["iadl4"] = hdf[IADL4_COLS].apply(pd.to_numeric, errors="coerce").clip(0, 1).sum(axis=1, min_count=4)

    hy = pd.to_numeric(hdf["iwendy"], errors="coerce").fillna(
        hdf["wave"].map({9: 2008, 10: 2010, 11: 2012, 12: 2014, 13: 2016, 14: 2018, 15: 2020})
    )
    hm = pd.to_numeric(hdf["iwendm"], errors="coerce").fillna(6.5).clip(1, 12)
    hdf["t_date"] = hy + (hm - 0.5) / 12.0
    hry = pd.to_numeric(hdf["radyear"], errors="coerce")
    hrm = pd.to_numeric(hdf["radmonth"], errors="coerce").fillna(6.5).clip(1, 12)
    hdf["d_date"] = hry + (hrm - 0.5) / 12.0

    entry_pool = hdf[hdf["wave"].isin(hcfg["entry_waves"])].sort_values(["hhidpn", "wave"])
    n_surveyed = int(entry_pool["hhidpn"].nunique())
    age_pool = entry_pool[pd.to_numeric(entry_pool["ragey_b"], errors="coerce") >= min_age]
    n_age = int(age_pool["hhidpn"].nunique())
    pain_pool = age_pool[(age_pool["back"] == 1) | (age_pool["backp"] == 1)]
    n_pain = int(pain_pool["hhidpn"].nunique())

    # FIXED: Unified keep="first" matching CHARLS and ELSA!
    clean_pool = pain_pool[pain_pool["badl5"].notna() & (pain_pool["badl5"] <= 1)].drop_duplicates("hhidpn", keep="first")
    excluded_ids = set(pain_pool["hhidpn"]) - set(clean_pool["hhidpn"])
    excl_sub = pain_pool[pain_pool["hhidpn"].isin(excluded_ids)]
    excl_has_ge2 = int(excl_sub.groupby("hhidpn")["badl5"].apply(lambda s: (s >= 2).any()).sum())
    excl_all_missing = len(excluded_ids) - excl_has_ge2

    out_y = aggregate_competing_risk_outcomes(hdf, clean_pool, "hhidpn", "badl5", "badl6")
    m_all = clean_pool.merge(out_y, on="hhidpn", how="inner")
    n_zero_fu = int((m_all["event_status"] < 0).sum())
    m = m_all[m_all["event_status"] >= 0].copy()

    ipcw4 = compute_km_censoring_and_ipcw(m["time_years"].to_numpy(), m["event_status"].to_numpy(), tau=4.0)
    ipcw45 = compute_km_censoring_and_ipcw(m["time_years"].to_numpy(), m["event_status"].to_numpy(), tau=4.5)
    ipcw4_mid = compute_km_censoring_and_ipcw(m["time_years_midpoint"].to_numpy(), m["event_status"].to_numpy(), tau=4.0)

    female = (1.0 - pd.to_numeric(m["ragender"], errors="coerce")).round()
    max_grip = clean_range(pd.concat([m["lgrip"], m["rgrip"]], axis=1).max(axis=1), 3.0, 65.0)
    low_grip = np.where(
        max_grip.isna() | female.isna(),
        np.nan,
        np.where(female == 1, (max_grip < hcfg["low_grip_cutoff_female_kg"]).astype(float), (max_grip < hcfg["low_grip_cutoff_male_kg"]).astype(float)),
    )
    bmi_comb = clean_range(m["mbmi"], 12.0, 55.0).fillna(clean_range(m["bmi"], 12.0, 55.0))
    comorb_tot, non_arth_tot, arth_arr = compute_comorbidities(m)
    mem = (clean_range(m["imrc"], 0, 10) + clean_range(m["dlrc"], 0, 10)) / 20.0
    mstath_num = pd.to_numeric(m["mstath"], errors="coerce")
    # HRS: 1,2=partnered (0); 4,5,6,7,8=unmarried/widowed (1); 9=unknown -> NaN
    unmar = np.where(mstath_num.isin([1, 2]), 0.0, np.where(mstath_num.isin([4, 5, 6, 7, 8]), 1.0, np.nan))
    hh_id = (m["hhidpn"].astype(np.int64) // 1000).astype(str)

    out = pd.DataFrame(
        {
            "participant_id": m["hhidpn"].astype(np.int64).astype(str).values,
            "household_id": hh_id.values,
            "community_id": hh_id.values,
            "survey_weight": pd.to_numeric(m["wtresp"], errors="coerce").values,
            "cohort": "hrs",
            "country": "United States",
            "baseline_wave": m["wave"].astype(int).values,
            "is_2011_2012_single_wave": (m["wave"] == hcfg["single_wave_sync"]).astype(int).values,
            "age_years": clean_range(m["ragey_b"], 50.0, 105.0).values,
            "female": female.values,
            "bmi_kg_m2": bmi_comb.values,
            "unmarried_or_widowed": unmar,
            "living_alone": np.where(m["hhres"].isna(), np.nan, (pd.to_numeric(m["hhres"], errors="coerce") <= 1).astype(float)),
            "edu_tier": (pd.to_numeric(m["raeducl"], errors="coerce") - 1.0).clip(0, 2).values,
            "mild_baseline_badl": (m["badl5"] == 1).astype(int).values,
            "baseline_badl6": m["badl6"].values,
            "max_grip_kg": max_grip.values,
            "low_grip_sarcopenia": low_grip,
            "difficulty_stooping": pd.to_numeric(m["stoopa"], errors="coerce").clip(0, 1).values,
            "difficulty_chair_rise": pd.to_numeric(m["chaira"], errors="coerce").clip(0, 1).values,
            "difficulty_lifting": pd.to_numeric(m["lifta"], errors="coerce").clip(0, 1).values,
            "difficulty_climbing": pd.to_numeric(m["climsa"], errors="coerce").clip(0, 1).values,
            "difficulty_walking_100m": pd.to_numeric(m["walk1a"], errors="coerce").clip(0, 1).values,
            "difficulty_arm_reach": pd.to_numeric(m["armsa"], errors="coerce").clip(0, 1).values,
            "difficulty_coin_pickup": pd.to_numeric(m["dimea"], errors="coerce").clip(0, 1).values,
            "urinary_incontinence": pd.to_numeric(m["urinai"], errors="coerce").clip(0, 1).values,
            "baseline_iadl_count": m["iadl4"].values,
            "arthritis": arth_arr,
            "comorbidity_count": comorb_tot,
            "non_arthritis_comorb_count": non_arth_tot,
            "cesd_prop": (clean_range(m["cesd"], 0.0, 8.0) / 8.0).values,
            "episodic_memory_prop": mem.values,
            "srh_raw_1to5": pd.to_numeric(m["shlt"], errors="coerce").values,
            "poor_or_fair_srh": np.where(m["shlt"].isna(), np.nan, (pd.to_numeric(m["shlt"], errors="coerce") <= 2).astype(float)),
            "vision_impairment": np.where(m["sight"].isna(), np.nan, (pd.to_numeric(m["sight"], errors="coerce") <= 1).astype(float)),
            "hearing_impairment": np.where(m["hearing"].isna(), np.nan, (pd.to_numeric(m["hearing"], errors="coerce") <= 1).astype(float)),
            "bl_crp": np.nan,
            "bl_hbalc": np.nan,
            "bl_hgb": np.nan,
            "bl_cysc": np.nan,
            "bl_fasting": np.nan,
            "event_status": m["event_status"].astype(int).values,
            "time_years": m["time_years"].values,
            "time_years_midpoint": m["time_years_midpoint"].values,
            "y_4yr": ipcw4["y_tau"],
            "ipcw_w_4yr": ipcw4["w_tau"],
            "y_45yr": ipcw45["y_tau"],
            "ipcw_w_45yr": ipcw45["w_tau"],
            "y_4yr_midpoint": ipcw4_mid["y_tau"],
            "ipcw_w_4yr_midpoint": ipcw4_mid["w_tau"],
            "event_status_sev3": m["event_status_sev3"].values,
            "time_years_sev3": m["time_years_sev3"].values,
            "event_status_any1": m["event_status_any1"].values,
            "time_years_any1": m["time_years_any1"].values,
            "legacy_2w_badl5": m["legacy_2w_badl5"].values,
            "legacy_2w_badl6": m["legacy_2w_badl6"].values,
        }
    )

    flow = {
        "1_unique_respondents_in_entry_waves": n_surveyed,
        "2_aged_50_and_older": n_age,
        "3_baseline_back_or_waist_pain": n_pain,
        "4a_excluded_prevalent_badl5_ge2": excl_has_ge2,
        "4b_excluded_baseline_badl5_missing": excl_all_missing,
        "4_eligible_baseline_badl5_le1": int(len(clean_pool)),
        "5a_excluded_zero_followup_and_no_death": n_zero_fu,
        "5_final_analytic_cohort": int(len(out)),
        "n_unique_households": int(out["household_id"].nunique()),
        "horizon_4yr": {k: v for k, v in ipcw4.items() if k not in ("y_tau", "w_tau")},
        "horizon_45yr": {k: v for k, v in ipcw45.items() if k not in ("y_tau", "w_tau")},
        "horizon_4yr_midpoint": {k: v for k, v in ipcw4_mid.items() if k not in ("y_tau", "w_tau")},
        "legacy_2w_badl5_n": int(out["legacy_2w_badl5"].notna().sum()),
        "legacy_2w_badl5_events": int(out["legacy_2w_badl5"].sum()),
        "legacy_2w_badl5_pct": round(100.0 * float(out["legacy_2w_badl5"].mean()), 2),
    }
    return out, flow


def extract_elsa(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    ecfg = cfg["cohorts"]["elsa"]
    min_age = float(cfg["project"]["min_baseline_age"])

    use_cols = [
        "idauniqc", "wave", "iwindy", "iwindm", "radyear", "wtcomp",
        "agey", "ragender", "raeducl", "mstath", "hhhres",
        "shlt", "mbmi", "lgrip", "rgrip",
        "stoopa", "lifta", "chaira", "climsa", "walk100a", "armsa", "dimea", "urinai",
        "adltot6", "walkra", "medsa", "moneya", "shopa", "mealsa", "iadltot2_e",
        "cesd", "imrc", "dlrc",
        "hibpe", "diabe", "hearte", "stroke", "lunge", "arthre", "psyche",
        "sight", "hearing",
    ]
    edf, _ = pyreadstat.read_dta(str(PROJECT_ROOT / ecfg["working_dta"]), usecols=use_cols)
    edf["idauniq"] = pd.to_numeric(edf["idauniqc"], errors="coerce")
    edf = edf.dropna(subset=["idauniq"]).copy()
    edf["idauniq"] = edf["idauniq"].astype(np.int64)
    edf = edf.sort_values(["idauniq", "wave"]).copy()
    for pm in ["mbmi", "lgrip", "rgrip"]:
        edf[pm] = edf.groupby("idauniq")[pm].ffill(limit=2)

    ew4, _ = pyreadstat.read_dta(str(PROJECT_ROOT / ecfg["raw_w4_dta"]), usecols=["idauniq", "hepawba"])
    ew4["wave"] = 4
    ew6, _ = pyreadstat.read_dta(str(PROJECT_ROOT / ecfg["raw_w6_dta"]), usecols=["idauniq", "hepawba"])
    ew6["wave"] = 6
    ew_bp = pd.concat([ew4, ew6], ignore_index=True)
    ew_bp["idauniq"] = pd.to_numeric(ew_bp["idauniq"], errors="coerce").astype(np.int64)
    edf = edf.merge(ew_bp, on=["idauniq", "wave"], how="left")

    # Merge Harmonized ELSA G3 ONS mortality linkage (covers Waves 4->6 through 2012)
    g3, _ = pyreadstat.read_dta(
        str(PROJECT_ROOT / ecfg["harmonized_g3_dta"]),
        usecols=["idauniq", "radyear", "r5iwstat", "r6iwstat"],
    )
    g3["idauniq"] = pd.to_numeric(g3["idauniq"], errors="coerce").astype(np.int64)
    g3 = g3.rename(columns={"radyear": "g3_radyear"})
    edf = edf.merge(g3, on="idauniq", how="left")

    # Common 5-item BADL via exact identity adltot6 - walkra (verified 78,799/78,799 exact)
    edf["badl5"] = pd.to_numeric(edf["adltot6"], errors="coerce") - pd.to_numeric(edf["walkra"], errors="coerce")
    edf["badl6"] = pd.to_numeric(edf["adltot6"], errors="coerce")
    # FIXED: Strict common 4-item IADL instead of clipped 9-item iadltot2_e!
    edf["iadl4"] = edf[IADL4_COLS].apply(pd.to_numeric, errors="coerce").clip(0, 1).sum(axis=1, min_count=4)

    ey = pd.to_numeric(edf["iwindy"], errors="coerce").fillna(
        edf["wave"].map({4: 2008, 5: 2010, 6: 2012, 7: 2014, 8: 2016, 9: 2018})
    )
    em = pd.to_numeric(edf["iwindm"], errors="coerce").fillna(6.5).clip(1, 12)
    edf["t_date"] = ey + (em - 0.5) / 12.0
    ery = pd.to_numeric(edf["radyear"], errors="coerce").fillna(pd.to_numeric(edf["g3_radyear"], errors="coerce"))
    edf["d_date"] = ery + 0.5

    entry_pool = edf[edf["wave"].isin(ecfg["entry_waves"])].sort_values(["idauniq", "wave"])
    n_surveyed = int(entry_pool["idauniq"].nunique())
    age_pool = entry_pool[pd.to_numeric(entry_pool["agey"], errors="coerce") >= min_age]
    n_age = int(age_pool["idauniq"].nunique())
    pain_pool = age_pool[age_pool["hepawba"] == 1]
    n_pain = int(pain_pool["idauniq"].nunique())

    clean_pool = pain_pool[pain_pool["badl5"].notna() & (pain_pool["badl5"] <= 1)].drop_duplicates("idauniq", keep="first")
    excluded_ids = set(pain_pool["idauniq"]) - set(clean_pool["idauniq"])
    excl_sub = pain_pool[pain_pool["idauniq"].isin(excluded_ids)]
    excl_has_ge2 = int(excl_sub.groupby("idauniq")["badl5"].apply(lambda s: (s >= 2).any()).sum())
    excl_all_missing = len(excluded_ids) - excl_has_ge2

    # Supplement ELSA Wave 4 deaths indicated by r5iwstat==5 / r6iwstat==5 when radyear missing
    d_override = pd.Series(np.nan, index=clean_pool["idauniq"])
    w4_mask = clean_pool["wave"] == 4
    d_override.loc[clean_pool.loc[w4_mask & (clean_pool["r5iwstat"] == 5), "idauniq"]] = 1.5
    d_override.loc[clean_pool.loc[w4_mask & (clean_pool["r5iwstat"] != 5) & (clean_pool["r6iwstat"] == 5), "idauniq"]] = 3.5

    out_y = aggregate_competing_risk_outcomes(edf, clean_pool, "idauniq", "badl5", "badl6", death_override_dt=d_override)
    m_all = clean_pool.merge(out_y, on="idauniq", how="inner")
    n_zero_fu = int((m_all["event_status"] < 0).sum())
    m = m_all[m_all["event_status"] >= 0].copy()

    ipcw4 = compute_km_censoring_and_ipcw(m["time_years"].to_numpy(), m["event_status"].to_numpy(), tau=4.0)
    ipcw45 = compute_km_censoring_and_ipcw(m["time_years"].to_numpy(), m["event_status"].to_numpy(), tau=4.5)
    ipcw4_mid = compute_km_censoring_and_ipcw(m["time_years_midpoint"].to_numpy(), m["event_status"].to_numpy(), tau=4.0)

    female = (1.0 - pd.to_numeric(m["ragender"], errors="coerce")).round()
    max_grip = clean_range(pd.concat([m["lgrip"], m["rgrip"]], axis=1).max(axis=1), 3.0, 65.0)
    low_grip = np.where(
        max_grip.isna() | female.isna(),
        np.nan,
        np.where(female == 1, (max_grip < ecfg["low_grip_cutoff_female_kg"]).astype(float), (max_grip < ecfg["low_grip_cutoff_male_kg"]).astype(float)),
    )
    comorb_tot, non_arth_tot, arth_arr = compute_comorbidities(m)
    mem = (clean_range(m["imrc"], 0, 10) + clean_range(m["dlrc"], 0, 10)) / 20.0
    mstath_num = pd.to_numeric(m["mstath"], errors="coerce")
    unmar = np.where(mstath_num.isin([1, 2]), 0.0, np.where(mstath_num.isin([4, 5, 7, 8]), 1.0, np.nan))

    out = pd.DataFrame(
        {
            "participant_id": m["idauniq"].astype(str).values,
            "household_id": m["idauniq"].astype(str).values,
            "community_id": m["idauniq"].astype(str).values,
            "survey_weight": pd.to_numeric(m["wtcomp"], errors="coerce").values,
            "cohort": "elsa",
            "country": "England",
            "baseline_wave": m["wave"].astype(int).values,
            "is_2011_2012_single_wave": (m["wave"] == ecfg["single_wave_sync"]).astype(int).values,
            "age_years": clean_range(m["agey"], 50.0, 105.0).values,
            "female": female.values,
            "bmi_kg_m2": clean_range(m["mbmi"], 12.0, 55.0).values,
            "unmarried_or_widowed": unmar,
            "living_alone": np.where(m["hhhres"].isna(), np.nan, (pd.to_numeric(m["hhhres"], errors="coerce") <= 1).astype(float)),
            "edu_tier": (pd.to_numeric(m["raeducl"], errors="coerce") - 1.0).clip(0, 2).values,
            "mild_baseline_badl": (m["badl5"] == 1).astype(int).values,
            "baseline_badl6": m["badl6"].values,
            "max_grip_kg": max_grip.values,
            "low_grip_sarcopenia": low_grip,
            "difficulty_stooping": pd.to_numeric(m["stoopa"], errors="coerce").clip(0, 1).values,
            "difficulty_chair_rise": pd.to_numeric(m["chaira"], errors="coerce").clip(0, 1).values,
            "difficulty_lifting": pd.to_numeric(m["lifta"], errors="coerce").clip(0, 1).values,
            "difficulty_climbing": pd.to_numeric(m["climsa"], errors="coerce").clip(0, 1).values,
            "difficulty_walking_100m": pd.to_numeric(m["walk100a"], errors="coerce").clip(0, 1).values,
            "difficulty_arm_reach": pd.to_numeric(m["armsa"], errors="coerce").clip(0, 1).values,
            "difficulty_coin_pickup": pd.to_numeric(m["dimea"], errors="coerce").clip(0, 1).values,
            "urinary_incontinence": pd.to_numeric(m["urinai"], errors="coerce").clip(0, 1).values,
            "baseline_iadl_count": m["iadl4"].values,
            "arthritis": arth_arr,
            "comorbidity_count": comorb_tot,
            "non_arthritis_comorb_count": non_arth_tot,
            "cesd_prop": (clean_range(m["cesd"], 0.0, 8.0) / 8.0).values,
            "episodic_memory_prop": mem.values,
            "srh_raw_1to5": pd.to_numeric(m["shlt"], errors="coerce").values,
            "poor_or_fair_srh": np.where(m["shlt"].isna(), np.nan, (pd.to_numeric(m["shlt"], errors="coerce") <= 2).astype(float)),
            "vision_impairment": np.where(m["sight"].isna(), np.nan, (pd.to_numeric(m["sight"], errors="coerce") <= 1).astype(float)),
            "hearing_impairment": np.where(m["hearing"].isna(), np.nan, (pd.to_numeric(m["hearing"], errors="coerce") <= 1).astype(float)),
            "bl_crp": np.nan,
            "bl_hbalc": np.nan,
            "bl_hgb": np.nan,
            "bl_cysc": np.nan,
            "bl_fasting": np.nan,
            "event_status": m["event_status"].astype(int).values,
            "time_years": m["time_years"].values,
            "time_years_midpoint": m["time_years_midpoint"].values,
            "y_4yr": ipcw4["y_tau"],
            "ipcw_w_4yr": ipcw4["w_tau"],
            "y_45yr": ipcw45["y_tau"],
            "ipcw_w_45yr": ipcw45["w_tau"],
            "y_4yr_midpoint": ipcw4_mid["y_tau"],
            "ipcw_w_4yr_midpoint": ipcw4_mid["w_tau"],
            "event_status_sev3": m["event_status_sev3"].values,
            "time_years_sev3": m["time_years_sev3"].values,
            "event_status_any1": m["event_status_any1"].values,
            "time_years_any1": m["time_years_any1"].values,
            "legacy_2w_badl5": m["legacy_2w_badl5"].values,
            "legacy_2w_badl6": m["legacy_2w_badl6"].values,
        }
    )

    # Also compute Wave 4-only mortality-linked ELSA 4-year CIF
    m_w4 = out[out["baseline_wave"] == 4]
    ipcw4_w4 = compute_km_censoring_and_ipcw(m_w4["time_years"].to_numpy(), m_w4["event_status"].to_numpy(), tau=4.0)

    flow = {
        "1_unique_respondents_in_entry_waves": n_surveyed,
        "2_aged_50_and_older": n_age,
        "3_baseline_back_or_waist_pain": n_pain,
        "4a_excluded_prevalent_badl5_ge2": excl_has_ge2,
        "4b_excluded_baseline_badl5_missing": excl_all_missing,
        "4_eligible_baseline_badl5_le1": int(len(clean_pool)),
        "5a_excluded_zero_followup_and_no_death": n_zero_fu,
        "5_final_analytic_cohort": int(len(out)),
        "horizon_4yr": {k: v for k, v in ipcw4.items() if k not in ("y_tau", "w_tau")},
        "horizon_4yr_wave4_ons_linked": {k: v for k, v in ipcw4_w4.items() if k not in ("y_tau", "w_tau")},
        "horizon_45yr": {k: v for k, v in ipcw45.items() if k not in ("y_tau", "w_tau")},
        "horizon_4yr_midpoint": {k: v for k, v in ipcw4_mid.items() if k not in ("y_tau", "w_tau")},
        "legacy_2w_badl5_n": int(out["legacy_2w_badl5"].notna().sum()),
        "legacy_2w_badl5_events": int(out["legacy_2w_badl5"].sum()),
        "legacy_2w_badl5_pct": round(100.0 * float(out["legacy_2w_badl5"].mean()), 2),
    }
    return out, flow


def build_table1(dfs: dict[str, pd.DataFrame], flows: dict[str, dict[str, Any]], cfg: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cohort_keys = ["charls", "hrs", "elsa"]
    headers = {
        "charls": f"CHARLS - China (n={len(dfs['charls']):,})",
        "hrs": f"HRS - USA (n={len(dfs['hrs']):,})",
        "elsa": f"ELSA - England (n={len(dfs['elsa']):,})",
    }

    for var in cfg["features"]["continuous"] + ["time_years"]:
        rec: dict[str, Any] = {"Variable": var, "Format": "Mean ± SD (Missing %)"}
        groups = []
        for k in cohort_keys:
            col = dfs[k][var]
            miss_pct = 100.0 * float(col.isna().mean())
            s = col.dropna()
            groups.append(s.values)
            rec[headers[k]] = f"{s.mean():.2f} ± {s.std():.2f} ({miss_pct:.1f}%)"
        _, pval = stats.f_oneway(*groups)
        rec["P_value"] = "<0.001" if pval < 0.001 else f"{pval:.3f}"
        rows.append(rec)

    for var in cfg["features"]["binary_or_ordinal"]:
        if var == "edu_tier":
            # Dynamically compute Pearson chi-square across full 3x3 contingency table!
            ct = np.array(
                [
                    [int((dfs[k][var].dropna() == lvl).sum()) for lvl in (0, 1, 2)]
                    for k in cohort_keys
                ]
            )
            _, edu_pval, _, _ = stats.chi2_contingency(ct)
            edu_p_str = "<0.001" if edu_pval < 0.001 else f"{edu_pval:.3f}"
            for level, label in [(0, "Less than upper secondary"), (1, "Upper secondary / vocational"), (2, "Tertiary")]:
                rec = {"Variable": f"edu_tier: {label}", "Format": "n (%) [Missing %]"}
                for k in cohort_keys:
                    col = dfs[k][var]
                    miss_pct = 100.0 * float(col.isna().mean())
                    s = col.dropna()
                    cnt = int((s == level).sum())
                    if level == 0:
                        rec[headers[k]] = f"{cnt} ({100.0 * cnt / len(s):.1f}%) [{miss_pct:.1f}%]"
                    else:
                        rec[headers[k]] = f"{cnt} ({100.0 * cnt / len(s):.1f}%)"
                rec["P_value"] = edu_p_str if level == 0 else "-"
                rows.append(rec)
            continue

        rec = {"Variable": var, "Format": "n (%) [Missing %]"}
        table = []
        for k in cohort_keys:
            col = dfs[k][var]
            miss_pct = 100.0 * float(col.isna().mean())
            s = col.dropna()
            cnt = int((s == 1).sum())
            tot = len(s)
            table.append([cnt, tot - cnt])
            rec[headers[k]] = f"{cnt} ({100.0 * cnt / tot:.1f}%) [{miss_pct:.1f}%]"
        _, pval, _, _ = stats.chi2_contingency(np.array(table))
        rec["P_value"] = "<0.001" if pval < 0.001 else f"{pval:.3f}"
        rows.append(rec)

    # Outcome summary rows: Exact 4-year IPCW CIF, competing death CIF, censoring rate, and observed counts
    rec_cif = {"Variable": "4-year common 5-item BADL disability CIF (IPCW)", "Format": "n events (IPCW CIF %)"}
    rec_death = {"Variable": "4-year competing all-cause mortality CIF (IPCW)", "Format": "n deaths (IPCW CIF %)"}
    rec_cens = {"Variable": "Right-censored prior to 4.0 years", "Format": "n (1 - G[4.0] %)"}
    rec_leg = {"Variable": "Legacy 2-wave binary common 5-item BADL >= 2", "Format": "n / N (%)"}
    for k in cohort_keys:
        h4 = flows[k]["horizon_4yr"]
        rec_cif[headers[k]] = f"{h4['n_badl_events_le_tau']} ({h4['ipcw_badl_cif_pct']:.2f}%)"
        rec_death[headers[k]] = f"{h4['n_competing_deaths_le_tau']} ({h4['ipcw_death_cif_pct']:.2f}%)"
        rec_cens[headers[k]] = f"{h4['n_censored_le_tau']} ({100.0 * (1.0 - h4['g_tau']):.1f}%)"
        rec_leg[headers[k]] = f"{flows[k]['legacy_2w_badl5_events']} / {flows[k]['legacy_2w_badl5_n']} ({flows[k]['legacy_2w_badl5_pct']:.2f}%)"
    # Chi-square on uncensored 4-year observed BADL events vs remaining
    ct_ev = np.array(
        [
            [flows[k]["horizon_4yr"]["n_badl_events_le_tau"], len(dfs[k]) - flows[k]["horizon_4yr"]["n_badl_events_le_tau"]]
            for k in cohort_keys
        ]
    )
    _, p_ev, _, _ = stats.chi2_contingency(ct_ev)
    rec_cif["P_value"] = "<0.001" if p_ev < 0.001 else f"{p_ev:.3f}"
    rec_death["P_value"] = "-"
    rec_cens["P_value"] = "-"
    rec_leg["P_value"] = "-"
    rows.extend([rec_cif, rec_death, rec_cens, rec_leg])
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmonize unified CHARLS, HRS, and ELSA 4-year competing-risk cohorts.")
    parser.add_argument("--config", type=str, default="configs/study_config.yaml")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = PROJECT_ROOT / "data" / "processed"
    tab_dir = PROJECT_ROOT / "results" / "tables"
    proc_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    df_c, fl_c = extract_charls(cfg)
    df_h, fl_h = extract_hrs(cfg)
    df_e, fl_e = extract_elsa(cfg)

    dfs = {"charls": df_c, "hrs": df_h, "elsa": df_e}
    flows = {"charls": fl_c, "hrs": fl_h, "elsa": fl_e}

    for k in ["charls", "hrs", "elsa"]:
        dfs[k].to_parquet(proc_dir / f"{k}_analytic.parquet", index=False)

    with open(tab_dir / "STROBE_Flow_Counts.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": cfg["project"]["version"],
                "total_n": sum(len(d) for d in dfs.values()),
                "cohorts": flows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    t1 = build_table1(dfs, flows, cfg)
    t1.to_csv(tab_dir / "Table1_Baseline_Characteristics_Across_3_Cohorts.csv", index=False, encoding="utf-8-sig")

    print(f"=== Unified 4-Year Competing-Risk Harmonization Completed (Total N = {sum(len(d) for d in dfs.values()):,}) ===")
    for k, fl in flows.items():
        h4 = fl["horizon_4yr"]
        print(
            f"  [{k.upper()}] N = {fl['5_final_analytic_cohort']:,} | "
            f"4yr BADL = {h4['n_badl_events_le_tau']} (IPCW CIF = {h4['ipcw_badl_cif_pct']:.2f}%) | "
            f"4yr Death = {h4['n_competing_deaths_le_tau']} (CIF = {h4['ipcw_death_cif_pct']:.2f}%) | "
            f"Cens <=4y = {h4['n_censored_le_tau']} (G[4.0]={h4['g_tau']:.3f})"
        )


if __name__ == "__main__":
    main()
