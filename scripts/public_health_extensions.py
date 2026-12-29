"""
Public Health Extensions (v4.0 — Fixed 4.0-Year Competing-Risk IPCW, MI-Nested Cluster Bootstrap PAF,
Strictly CHARLS-Train-Selected Top-10 Model, Explicit SDoH Trade-Off Audit, and 3x3 Bidirectional Matrix):
  Module A: Counterfactual IPCW 4-year PAFs mapped to WHO ICOPE domains (MI nested inside household-cluster
            bootstrap + direct non_arthritis_comorb_count + joint-zero support + VIF + survey-weight check)
            -> results/tables/Table4_CrossNational_PAF_Modifiable_Factors.csv
  Module B: Algorithmic Fairness & Health Equity Audit across SDoH (merged strictly on participant_id,
            reporting pre- and post-recalibration Brier, intercept, FNR, FPR, and missingness per axis)
            -> results/tables/Table5_Algorithmic_Fairness_SDoH_Audit.csv
  Module C: IPCW 4-year Community Screening Efficiency per 1,000 Screened & Strictly CHARLS-Train-Selected
            Top-10 Parsimonious Model (raw-vs-raw discrimination comparison + complete Table S4B weights)
            -> results/tables/Table6_Community_Screening_Yield_and_Top10_Model.csv
            -> results/tables/TableS4B_Top10_Model_Coefficients.csv
  Module D: 3x3 Bidirectional Cross-Continental IPCW 4-Year External Validation & Mirror Drift Matrix
            -> results/tables/Table7_Bidirectional_3x3_CrossNational_Matrix.csv
  Summary JSON: results/tables/Public_Health_Extensions_Summary.json
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_utils import (  # noqa: E402
    ALL_FEATURES,
    BIN_COLS,
    CONT_COLS,
    STUDY_SEED,
    CohortAwarePreprocessor,
    cluster_bootstrap_ipcw_metrics,
    compute_ipcw_weights_for_subset,
    ipcw_calibration_intercept_slope,
    ipcw_oof_logistic_recalibrate,
    ipcw_point_metrics,
    paired_cluster_bootstrap_delta_auc,
    stratified_group_split_70_30,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROC_DIR = PROJECT_ROOT / "data" / "processed"
PRED_DIR = PROJECT_ROOT / "results" / "predictions"
MOD_DIR = PROJECT_ROOT / "results" / "models"
TAB_DIR = PROJECT_ROOT / "results" / "tables"


# ==============================================================================
# MODULE A: Counterfactual IPCW 4-Year PAFs (MI Nested in Cluster Bootstrap)
# ==============================================================================
def _build_paf_design_matrix(df: pd.DataFrame, ck: str, rng_seed: int, stochastic: bool = True) -> pd.DataFrame:
    """Impute continuous predictors (optionally stochastic MICE posterior draw) and build PAF design matrix."""
    paf_cont = [
        "age_years",
        "bmi_kg_m2",
        "max_grip_kg",
        "cesd_prop",
        "episodic_memory_prop",
        "non_arthritis_comorb_count",
        "baseline_iadl_count",
    ]
    imp = IterativeImputer(
        max_iter=10 if not stochastic else 8,
        sample_posterior=stochastic,
        random_state=rng_seed,
    )
    arr = imp.fit_transform(df[paf_cont].to_numpy(dtype=float))
    df_imp = df.copy()
    for j, col in enumerate(paf_cont):
        df_imp[col] = arr[:, j]
    # Clip physiologically bounded continuous variables after stochastic draws
    df_imp["age_years"] = np.clip(df_imp["age_years"], 50.0, 105.0)
    df_imp["bmi_kg_m2"] = np.clip(df_imp["bmi_kg_m2"], 12.0, 65.0)
    df_imp["max_grip_kg"] = np.clip(df_imp["max_grip_kg"], 1.0, 80.0)
    df_imp["cesd_prop"] = np.clip(df_imp["cesd_prop"], 0.0, 1.0)
    df_imp["episodic_memory_prop"] = np.clip(df_imp["episodic_memory_prop"], 0.0, 1.0)
    df_imp["non_arthritis_comorb_count"] = np.clip(df_imp["non_arthritis_comorb_count"], 0.0, 6.0)
    df_imp["baseline_iadl_count"] = np.clip(df_imp["baseline_iadl_count"], 0.0, 4.0)

    rng = np.random.default_rng(rng_seed)
    for col in BIN_COLS:
        if col == "low_grip_sarcopenia":
            continue
        ser = df_imp[col]
        if ser.isna().any():
            if stochastic:
                obs = ser.dropna().to_numpy(dtype=float)
                df_imp.loc[ser.isna(), col] = rng.choice(obs, size=int(ser.isna().sum()), replace=True)
            else:
                df_imp[col] = ser.fillna(float(ser.mode(dropna=True).iloc[0]))

    work = pd.DataFrame(index=df_imp.index)
    work["age_std"] = (df_imp["age_years"] - df_imp["age_years"].mean()) / max(float(df_imp["age_years"].std()), 1e-6)
    work["female"] = df_imp["female"].astype(float)
    work["mild_baseline_badl"] = df_imp["mild_baseline_badl"].astype(float)
    work["baseline_iadl_any"] = (df_imp["baseline_iadl_count"] >= 0.5).astype(float)
    work["non_arthritis_comorb_count"] = df_imp["non_arthritis_comorb_count"].astype(float)
    work["poor_or_fair_srh"] = df_imp["poor_or_fair_srh"].astype(float)
    work["episodic_memory_std"] = (
        df_imp["episodic_memory_prop"] - df_imp["episodic_memory_prop"].mean()
    ) / max(float(df_imp["episodic_memory_prop"].std()), 1e-6)
    work["urinary_incontinence"] = df_imp["urinary_incontinence"].astype(float)

    work["kinematic_stoop_chair"] = (
        (df_imp["difficulty_stooping"] >= 0.5) | (df_imp["difficulty_chair_rise"] >= 0.5)
    ).astype(float)
    work["kinematic_lift_climb"] = (
        (df_imp["difficulty_lifting"] >= 0.5) | (df_imp["difficulty_climbing"] >= 0.5)
    ).astype(float)
    if ck == "charls":
        work["low_grip_sarcopenia_imp"] = (
            ((df_imp["female"] < 0.5) & (df_imp["max_grip_kg"] < 28.0))
            | ((df_imp["female"] >= 0.5) & (df_imp["max_grip_kg"] < 18.0))
        ).astype(float)
        work["depressive_elevated"] = (df_imp["cesd_prop"] >= (10.0 / 30.0) - 1e-6).astype(float)
        work["obesity_ethnic"] = (df_imp["bmi_kg_m2"] >= 28.0).astype(float)
    else:
        work["low_grip_sarcopenia_imp"] = (
            ((df_imp["female"] < 0.5) & (df_imp["max_grip_kg"] < 27.0))
            | ((df_imp["female"] >= 0.5) & (df_imp["max_grip_kg"] < 16.0))
        ).astype(float)
        work["depressive_elevated"] = (df_imp["cesd_prop"] >= (3.0 / 8.0) - 1e-6).astype(float)
        work["obesity_ethnic"] = (df_imp["bmi_kg_m2"] >= 30.0).astype(float)

    work["sensory_impairment"] = (
        (df_imp["vision_impairment"] >= 0.5) | (df_imp["hearing_impairment"] >= 0.5)
    ).astype(float)
    work["arthritis_imp"] = df_imp["arthritis"].astype(float)
    work["low_education"] = (df_imp["edu_tier"] < 0.5).astype(float)
    work["living_alone_imp"] = df_imp["living_alone"].astype(float)
    return work


def _compute_pafs_from_matrix(
    X_mat: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    model_cols: list[str],
    target_keys: list[str],
    modifiable_icope_cols: list[str],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    clf = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1500)
    clf.fit(X_mat, y.astype(int), sample_weight=w)
    p_obs = clf.predict_proba(X_mat)[:, 1]
    sum_obs = float(np.sum(w * p_obs))
    w_tot = float(np.sum(w))

    pafs: dict[str, float] = {}
    aors: dict[str, float] = {}
    prevs: dict[str, float] = {}
    for col_name in target_keys:
        j = model_cols.index(col_name)
        prevs[col_name] = 100.0 * float(np.sum(w * X_mat[:, j]) / w_tot)
        aors[col_name] = float(np.exp(clf.coef_[0, j]))
        Xcf = X_mat.copy()
        Xcf[:, j] = 0.0
        pcf = clf.predict_proba(Xcf)[:, 1]
        pafs[col_name] = 100.0 * (1.0 - float(np.sum(w * pcf)) / max(sum_obs, 1e-9))

    Xcf_all = X_mat.copy()
    for col_name in modifiable_icope_cols:
        Xcf_all[:, model_cols.index(col_name)] = 0.0
    pcf_all = clf.predict_proba(Xcf_all)[:, 1]
    pafs["combined_icope"] = 100.0 * (1.0 - float(np.sum(w * pcf_all)) / max(sum_obs, 1e-9))
    return pafs, aors, prevs


def run_module_a_paf(dfs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[Module A] Computing MI-nested household-cluster IPCW 4-year counterfactual PAFs...")
    rows = []
    summary: dict[str, Any] = {}

    target_factors = [
        ("kinematic_stoop_chair", "Trunk/lower-limb kinematic deficit (stooping or chair-rise difficulty)", "Locomotion (WHO ICOPE)"),
        ("kinematic_lift_climb", "Heavy lifting or stair-climbing difficulty", "Locomotion (WHO ICOPE)"),
        ("low_grip_sarcopenia_imp", "Low handgrip strength (possible/probable sarcopenia)", "Locomotion / Vitality (WHO ICOPE)"),
        ("depressive_elevated", "Clinically elevated depressive symptoms (CES-D cutoff)", "Psychological (WHO ICOPE)"),
        ("sensory_impairment", "Self-rated poor vision or hearing", "Sensory (WHO ICOPE)"),
        ("obesity_ethnic", "Obesity (BMI >=28 China / >=30 USA & England)", "Vitality / Metabolic"),
        ("arthritis_imp", "Comorbid arthritis or rheumatism", "Musculoskeletal Comorbidity"),
        ("low_education", "Low educational attainment (< upper secondary)", "Social Determinant (SDoH)"),
        ("living_alone_imp", "Living alone", "Social Determinant (SDoH)"),
    ]
    target_keys = [k for k, _, _ in target_factors]
    modifiable_icope_cols = [
        "kinematic_stoop_chair",
        "kinematic_lift_climb",
        "low_grip_sarcopenia_imp",
        "depressive_elevated",
        "sensory_impairment",
        "obesity_ethnic",
    ]

    n_mi = 5
    n_boot = 200

    for ck, cname in [("charls", "CHARLS (China)"), ("hrs", "HRS (USA)"), ("elsa", "ELSA (England)")]:
        df_full = dfs[ck].copy()
        valid = np.isfinite(df_full["y_4yr"].to_numpy(dtype=float)) & (df_full["ipcw_w_4yr"].to_numpy(dtype=float) > 0)
        df_v = df_full.iloc[np.where(valid)[0]].copy().reset_index(drop=True)
        y_v = df_v["y_4yr"].to_numpy(dtype=int)
        w_v = df_v["ipcw_w_4yr"].to_numpy(dtype=float)
        c_v = df_v["household_id"].astype(str).to_numpy()

        # 1. Pooled Multiple Imputation (m=5 stochastic MICE draws) point estimates + VIF + joint-zero support
        mi_pafs: dict[str, list[float]] = {k: [] for k in target_keys + ["combined_icope"]}
        mi_aors: dict[str, list[float]] = {k: [] for k in target_keys}
        mi_prevs: dict[str, list[float]] = {k: [] for k in target_keys}
        max_vifs = []
        joint_zero_counts = []
        joint_zero_events = []

        # Also check survey-weighted sensitivity on valid survey weights
        sw_raw = pd.to_numeric(df_v["survey_weight"], errors="coerce").to_numpy(dtype=float)
        sw_mask = np.isfinite(sw_raw) & (sw_raw > 0)
        sw_combined_pafs = []

        for m_idx in range(n_mi):
            work_m = _build_paf_design_matrix(df_v, ck, rng_seed=STUDY_SEED + 100 * m_idx, stochastic=True)
            model_cols = list(work_m.columns)
            X_m = work_m[model_cols].to_numpy(dtype=float)
            p_m, a_m, pr_m = _compute_pafs_from_matrix(X_m, y_v, w_v, model_cols, target_keys, modifiable_icope_cols)
            for k in target_keys + ["combined_icope"]:
                mi_pafs[k].append(p_m[k])
            for k in target_keys:
                mi_aors[k].append(a_m[k])
                mi_prevs[k].append(pr_m[k])

            # Exact VIF via correlation matrix inverse
            corr_m = np.corrcoef(X_m, rowvar=False)
            max_vifs.append(float(np.max(np.diag(np.linalg.inv(corr_m)))))

            # Observational support for simultaneous zero across all 6 ICOPE modifiable factors
            icope_idx = [model_cols.index(c) for c in modifiable_icope_cols]
            jz_mask = np.all(X_m[:, icope_idx] < 0.5, axis=1)
            joint_zero_counts.append(int(jz_mask.sum()))
            joint_zero_events.append(int(y_v[jz_mask].sum()))

            # Survey-weighted sensitivity (IPCW * normalized survey weight)
            if sw_mask.sum() >= 500:
                w_sw = w_v[sw_mask] * (sw_raw[sw_mask] / np.mean(sw_raw[sw_mask]))
                p_sw, _, _ = _compute_pafs_from_matrix(X_m[sw_mask], y_v[sw_mask], w_sw, model_cols, target_keys, modifiable_icope_cols)
                sw_combined_pafs.append(p_sw["combined_icope"])

        # 2. MI-nested household-cluster bootstrap (200 draws; stochastic MICE inside each cluster resample)
        _, inv = np.unique(c_v, return_inverse=True)
        n_cl = int(inv.max()) + 1
        cl_to_idx = [np.where(inv == g)[0] for g in range(n_cl)]
        rng_b = np.random.default_rng(STUDY_SEED + 777)

        boot_pafs: dict[str, list[float]] = {k: [] for k in target_keys + ["combined_icope"]}
        for b in range(n_boot):
            draw_cl = rng_b.integers(0, n_cl, size=n_cl)
            idx = np.concatenate([cl_to_idx[g] for g in draw_cl])
            yb = y_v[idx]
            if yb.min() == yb.max():
                continue
            dfb = df_v.iloc[idx].reset_index(drop=True)
            wb = w_v[idx]
            work_b = _build_paf_design_matrix(dfb, ck, rng_seed=STUDY_SEED + 1000 + b, stochastic=True)
            mcols_b = list(work_b.columns)
            Xb = work_b[mcols_b].to_numpy(dtype=float)
            pb, _, _ = _compute_pafs_from_matrix(Xb, yb, wb, mcols_b, target_keys, modifiable_icope_cols)
            for k in target_keys + ["combined_icope"]:
                boot_pafs[k].append(pb[k])

        summary[ck] = {
            "n_uncensored_weighted": int(len(df_v)),
            "max_vif": round(float(np.mean(max_vifs)), 2),
            "joint_zero_icope_n": int(round(float(np.mean(joint_zero_counts)))),
            "joint_zero_icope_pct": round(100.0 * float(np.mean(joint_zero_counts)) / len(df_v), 1),
            "joint_zero_icope_events": int(round(float(np.mean(joint_zero_events)))),
            "survey_weighted_n": int(sw_mask.sum()),
            "survey_weighted_combined_icope_paf_pct": round(float(np.mean(sw_combined_pafs)), 1) if sw_combined_pafs else None,
        }

        for col_name, label, domain in target_factors:
            prev_pt = float(np.mean(mi_prevs[col_name]))
            aor_pt = float(np.exp(np.mean(np.log(mi_aors[col_name]))))
            paf_pt = float(np.mean(mi_pafs[col_name]))
            ci_lo, ci_hi = np.percentile(boot_pafs[col_name], [2.5, 97.5])
            rows.append(
                {
                    "Cohort": cname,
                    "WHO_ICOPE_Domain": domain,
                    "Factor_Key": col_name,
                    "Modifiable_Factor": label,
                    "Prevalence_Pct": round(prev_pt, 1),
                    "Adjusted_OR": round(aor_pt, 3),
                    "PAF_Pct": round(paf_pt, 1),
                    "PAF_CI_Low": round(float(ci_lo), 1),
                    "PAF_CI_High": round(float(ci_hi), 1),
                    "PAF_Formatted": f"{paf_pt:.1f}% ({ci_lo:.1f}% to {ci_hi:.1f}%)",
                }
            )
            summary[ck][col_name] = {
                "prev": round(prev_pt, 1),
                "aOR": round(aor_pt, 3),
                "paf": round(paf_pt, 1),
                "ci": [round(float(ci_lo), 1), round(float(ci_hi), 1)],
            }

        comb_pt = float(np.mean(mi_pafs["combined_icope"]))
        comb_lo, comb_hi = np.percentile(boot_pafs["combined_icope"], [2.5, 97.5])
        rows.append(
            {
                "Cohort": cname,
                "WHO_ICOPE_Domain": "Combined WHO ICOPE Core Targets",
                "Factor_Key": "combined_icope",
                "Modifiable_Factor": "Model-based counterfactual simultaneous elimination of 6 modifiable WHO ICOPE exposures",
                "Prevalence_Pct": np.nan,
                "Adjusted_OR": np.nan,
                "PAF_Pct": round(comb_pt, 1),
                "PAF_CI_Low": round(float(comb_lo), 1),
                "PAF_CI_High": round(float(comb_hi), 1),
                "PAF_Formatted": f"{comb_pt:.1f}% ({comb_lo:.1f}% to {comb_hi:.1f}%)",
            }
        )
        summary[ck]["combined_icope"] = {
            "paf": round(comb_pt, 1),
            "ci": [round(float(comb_lo), 1), round(float(comb_hi), 1)],
        }
        print(
            f"  [PAF] {cname}: Combined 6-exposure counterfactual 4-yr PAF = {comb_pt:.1f}% "
            f"({comb_lo:.1f}% to {comb_hi:.1f}%) | Max VIF = {summary[ck]['max_vif']} | "
            f"Joint-zero support = {summary[ck]['joint_zero_icope_n']} ({summary[ck]['joint_zero_icope_pct']}%) | "
            f"Survey-weighted = {summary[ck]['survey_weighted_combined_icope_paf_pct']}%"
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TAB_DIR / "Table4_CrossNational_PAF_Modifiable_Factors.csv", index=False, encoding="utf-8-sig")
    return df_out, summary


# ==============================================================================
# MODULE B: Algorithmic Fairness & Health Equity Audit Across SDoH
# ==============================================================================
def run_module_b_fairness(
    dfs_eval: dict[str, pd.DataFrame],
    preds: dict[str, pd.DataFrame],
    best_model_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[Module B] Running IPCW 4-year SDoH fairness audit (strict participant_id merge, pre & post FNR/FPR)...")
    rows = []
    summary: dict[str, Any] = {}
    tau = 4.0
    eval_threshold = 0.20

    for ck, cname, p_col_pre, p_col_post in [
        ("charls_test", "CHARLS Internal Test (China)", best_model_name, best_model_name),
        ("hrs", "HRS External (USA)", best_model_name, f"{best_model_name}_Recalibrated"),
        ("elsa", "ELSA External (England)", best_model_name, f"{best_model_name}_Recalibrated"),
    ]:
        # Strict 1:1 merge on participant_id (eliminating positional misalignment risk)
        df_m = pd.merge(
            dfs_eval[ck].assign(participant_id=lambda d: d["participant_id"].astype(str)),
            preds[ck][["participant_id", p_col_pre] + ([p_col_post] if p_col_post != p_col_pre else [])].assign(
                participant_id=lambda d: d["participant_id"].astype(str)
            ),
            on="participant_id",
            how="inner",
            validate="one_to_one",
        )
        assert len(df_m) == len(dfs_eval[ck]), f"Merge mismatch on {ck}: {len(df_m)} != {len(dfs_eval[ck])}"

        missing_by_axis = {
            "Sex": int(df_m["female"].isna().sum()),
            "Age Group": int(df_m["age_years"].isna().sum()),
            "Education (SDoH)": int(df_m["edu_tier"].isna().sum()),
            "Living Arrangement (SDoH)": int(df_m["living_alone"].isna().sum()),
            "Marital Status (SDoH)": int(df_m["unmarried_or_widowed"].isna().sum()),
        }

        strata_defs = [
            ("Sex", "Female", df_m["female"] == 1),
            ("Sex", "Male", df_m["female"] == 0),
            ("Age Group", "Middle-aged (50-64 years)", (df_m["age_years"] >= 50) & (df_m["age_years"] < 65)),
            ("Age Group", "Older adults (>=65 years)", df_m["age_years"] >= 65),
            ("Education (SDoH)", "Less than upper secondary", df_m["edu_tier"] == 0),
            ("Education (SDoH)", "Upper secondary or tertiary", df_m["edu_tier"] >= 1),
            ("Living Arrangement (SDoH)", "Living alone", df_m["living_alone"] == 1),
            ("Living Arrangement (SDoH)", "Living with others", df_m["living_alone"] == 0),
            ("Marital Status (SDoH)", "Unmarried or widowed", df_m["unmarried_or_widowed"] == 1),
            ("Marital Status (SDoH)", "Married or partnered", df_m["unmarried_or_widowed"] == 0),
        ]

        summary[ck] = {"missing_by_axis": missing_by_axis, "strata": {}, "age_gaps_at_20pct": {}}
        for axis, sname, mask_ser in strata_defs:
            mask = mask_ser.fillna(False).to_numpy(dtype=bool)
            sub = df_m.iloc[np.where(mask)[0]]
            n_sub = len(sub)
            if n_sub < 40:
                continue
            ys, ws, _ = compute_ipcw_weights_for_subset(
                sub["time_years"].to_numpy(dtype=float), sub["event_status"].to_numpy(dtype=int), tau=tau
            )
            mv = np.isfinite(ys) & (ws > 0)
            ev_sub = int(np.nansum(ys[mv]))
            if ev_sub < 5 or ev_sub == int(mv.sum()):
                continue
            n_deaths = int(((sub["event_status"] == 2) & (sub["time_years"] <= tau)).sum())
            cif_pct = 100.0 * float(np.sum(ws[mv] * ys[mv]) / np.sum(ws[mv]))

            ppre = sub[p_col_pre].to_numpy(dtype=float)
            ppost = sub[p_col_post].to_numpy(dtype=float)
            c_sub = sub["household_id"].to_numpy()

            m_pre = ipcw_point_metrics(ys, ppre, ws, locked_threshold=eval_threshold)
            m_post_ci = cluster_bootstrap_ipcw_metrics(
                ys, ppost, ws, c_sub, locked_threshold=eval_threshold, n_boot=300, seed=STUDY_SEED
            )
            m_post_15 = ipcw_point_metrics(ys, ppost, ws, locked_threshold=0.15)
            m_pre_15 = ipcw_point_metrics(ys, ppre, ws, locked_threshold=0.15)

            pre_fnr = 1.0 - m_pre["Sensitivity"]
            pre_fpr = 1.0 - m_pre["Specificity"]
            post_fnr = 1.0 - m_post_ci["Sensitivity"]
            post_fpr = 1.0 - m_post_ci["Specificity"]

            rows.append(
                {
                    "Cohort": cname,
                    "SDoH_Axis": axis,
                    "Subgroup": sname,
                    "N": n_sub,
                    "Events_4yr": ev_sub,
                    "Competing_Deaths_4yr": n_deaths,
                    "IPCW_CIF_Pct": round(cif_pct, 2),
                    "AUROC": m_post_ci["AUROC"],
                    "AUROC_95CI": m_post_ci["AUROC_95CI"],
                    "Pre_Recal_Brier": round(m_pre["Brier_Score"], 4),
                    "Post_Recal_Brier": m_post_ci["Brier_Score"],
                    "Pre_Recal_Intercept": round(m_pre["Cal_Intercept"], 3),
                    "Post_Recal_Intercept": m_post_ci["Cal_Intercept"],
                    "Post_Recal_Slope": m_post_ci["Cal_Slope"],
                    "Pre_FNR_at_20pct": round(pre_fnr, 3),
                    "Post_FNR_at_20pct": round(post_fnr, 3),
                    "Pre_FPR_at_20pct": round(pre_fpr, 3),
                    "Post_FPR_at_20pct": round(post_fpr, 3),
                    "Sensitivity_at_20pct": m_post_ci["Sensitivity"],
                }
            )
            summary[ck]["strata"][f"{axis}:{sname}"] = {
                "n": n_sub,
                "events_4yr": ev_sub,
                "cif_pct": round(cif_pct, 2),
                "auroc": m_post_ci["AUROC"],
                "auroc_95ci": m_post_ci["AUROC_95CI"],
                "brier_pre": round(m_pre["Brier_Score"], 4),
                "brier_post": m_post_ci["Brier_Score"],
                "int_pre": round(m_pre["Cal_Intercept"], 3),
                "int_post": m_post_ci["Cal_Intercept"],
                "slp_post": m_post_ci["Cal_Slope"],
                "pre_fnr_20": round(pre_fnr, 3),
                "post_fnr_20": round(post_fnr, 3),
                "pre_fpr_20": round(pre_fpr, 3),
                "post_fpr_20": round(post_fpr, 3),
                "pre_fnr_15": round(1.0 - m_pre_15["Sensitivity"], 3),
                "post_fnr_15": round(1.0 - m_post_15["Sensitivity"], 3),
                "pre_fpr_15": round(1.0 - m_pre_15["Specificity"], 3),
                "post_fpr_15": round(1.0 - m_post_15["Specificity"], 3),
            }

        # Explicitly compute age-group FNR & FPR gaps pre vs post recalibration (transparent fairness trade-off)
        st_m = summary[ck]["strata"]
        yng = st_m.get("Age Group:Middle-aged (50-64 years)")
        old = st_m.get("Age Group:Older adults (>=65 years)")
        if yng and old:
            summary[ck]["age_gaps_at_20pct"] = {
                "pre_fnr_gap_pp": round(100.0 * (yng["pre_fnr_20"] - old["pre_fnr_20"]), 1),
                "post_fnr_gap_pp": round(100.0 * (yng["post_fnr_20"] - old["post_fnr_20"]), 1),
                "pre_fpr_gap_pp": round(100.0 * (old["pre_fpr_20"] - yng["pre_fpr_20"]), 1),
                "post_fpr_gap_pp": round(100.0 * (old["post_fpr_20"] - yng["post_fpr_20"]), 1),
            }

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TAB_DIR / "Table5_Algorithmic_Fairness_SDoH_Audit.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved Table5_Algorithmic_Fairness_SDoH_Audit.csv ({len(df_out)} rows)")
    return df_out, summary


# ==============================================================================
# MODULE C: IPCW 4-Year Screening Yield per 1,000 & Strictly CHARLS-Train Top-10
# ==============================================================================
def _ipcw_screening_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray, pt: float) -> dict[str, float]:
    m = np.isfinite(y) & (w > 0)
    ym, pm, wm = y[m].astype(int), p[m], w[m]
    wtot = float(np.sum(wm))
    pred = (pm >= pt).astype(int)
    tp = float(np.sum(wm[(pred == 1) & (ym == 1)]))
    fp = float(np.sum(wm[(pred == 1) & (ym == 0)]))
    fn = float(np.sum(wm[(pred == 0) & (ym == 1)]))
    tn = float(np.sum(wm[(pred == 0) & (ym == 0)]))
    ref_1000 = 1000.0 * (tp + fp) / wtot
    tp_1000 = 1000.0 * tp / wtot
    ef_unref_1000 = 1000.0 * tn / wtot
    sens = 100.0 * tp / max(tp + fn, 1e-9)
    spec = 100.0 * tn / max(tn + fp, 1e-9)
    ppv = 100.0 * tp / max(tp + fp, 1e-9)
    npv = 100.0 * tn / max(tn + fn, 1e-9)
    nne = 100.0 / max(ppv, 1e-6)
    nns = wtot / max(tp, 1e-9)
    nb_1000 = 1000.0 * ((tp / wtot) - (fp / wtot) * (pt / (1.0 - pt)))
    return {
        "Referred_Per_1000": round(ref_1000, 1),
        "True_Cases_Captured_Per_1000": round(tp_1000, 1),
        "Case_Capture_Sensitivity_Pct": round(sens, 1),
        "Specificity_Pct": round(spec, 1),
        "PPV_Pct": round(ppv, 1),
        "NPV_Pct": round(npv, 1),
        "NNE_Referrals_Per_Case": round(nne, 2),
        "NNS_Screened_Per_Case": round(nns, 2),
        "Event_Free_Unreferred_Per_1000": round(ef_unref_1000, 1),
        "Net_Benefit_Per_1000": round(nb_1000, 1),
    }


def run_module_c_screening_and_top10(
    df_train: pd.DataFrame,
    dfs_eval: dict[str, pd.DataFrame],
    preds: dict[str, pd.DataFrame],
    bundle: dict[str, Any],
    best_l2_C: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[Module C] Computing IPCW 4-year screening yield & strictly CHARLS-train-selected Top-10 model...")
    rows = []
    best_name = bundle["best_model_name"]
    full_pipe: Pipeline = bundle["pipeline"]
    feature_cols: list[str] = bundle["feature_cols"]

    # 1. Select Top-10 predictors STRICTLY from CHARLS_train IPCW-weighted linear SHAP (ZERO external/test covariates!)
    y_tr = df_train["y_4yr"].to_numpy(dtype=float)
    w_tr = df_train["ipcw_w_4yr"].to_numpy(dtype=float)
    m_tr = np.isfinite(y_tr) & (w_tr > 0)

    prep_full: CohortAwarePreprocessor = full_pipe.named_steps["prep"]
    clf_full: LogisticRegression = full_pipe.named_steps["clf"]
    X_tr_trans = prep_full.transform(df_train.iloc[m_tr][feature_cols + ["cohort"]])
    w_tr_m = w_tr[m_tr]
    mu_tr = np.average(X_tr_trans, axis=0, weights=w_tr_m, keepdims=True)
    shap_tr = (X_tr_trans - mu_tr) * clf_full.coef_[0].reshape(1, -1)
    mean_abs_shap = np.average(np.abs(shap_tr), axis=0, weights=w_tr_m)
    ranked_pairs = sorted(zip(feature_cols, mean_abs_shap.tolist()), key=lambda x: x[1], reverse=True)
    top10_features = [f for f, _ in ranked_pairs[:10]]
    top10_cont = [c for c in CONT_COLS if c in top10_features]
    top10_bin = [c for c in BIN_COLS if c in top10_features]
    top10_ordered = top10_cont + top10_bin

    print(f"  [Top-10 strictly from CHARLS_train SHAP]: {[(f, round(v, 4)) for f, v in ranked_pairs[:10]]}")

    summary: dict[str, Any] = {
        "screening_yield": {},
        "top10_selection_source": "CHARLS_train IPCW-weighted mean(|linear SHAP|) only (zero test/external covariates)",
        "top10_ranked_shap_train": [{"feature": f, "mean_abs_shap_train": round(v, 5)} for f, v in ranked_pairs[:10]],
        "top10_features_ordered": top10_ordered,
        "top10_model": {},
    }

    # 2. Part 1: IPCW 4-year screening yield per 1,000 screened across 10%-30% thresholds
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30]
    for ck, cname, p_col in [
        ("charls_test", "CHARLS Internal Test (China)", best_name),
        ("hrs", "HRS External Recalibrated (USA)", f"{best_name}_Recalibrated"),
        ("elsa", "ELSA External Recalibrated (England)", f"{best_name}_Recalibrated"),
    ]:
        pr = preds[ck]
        y_e = pr["y_4yr"].to_numpy(dtype=float)
        w_e = pr["ipcw_w_4yr"].to_numpy(dtype=float)
        p_e = pr[p_col].to_numpy(dtype=float)
        summary["screening_yield"][ck] = {}
        for pt in thresholds:
            sc = _ipcw_screening_metrics(y_e, p_e, w_e, pt)
            rows.append(
                {
                    "Analysis_Type": "Community_Screening_Yield_Per_1000",
                    "Cohort": cname,
                    "Threshold_or_Model": f"Threshold >= {int(pt * 100)}%",
                    **sc,
                    "Brier_Score": np.nan,
                    "AUROC_95CI_Raw": "",
                    "Delta_AUROC_vs_Full25_Raw": "",
                }
            )
            summary["screening_yield"][ck][f"{int(pt * 100)}pct"] = sc

    # 3. Part 2: Fit Top-10 L2 Logistic Regression strictly on CHARLS_train with IPCW weights
    pipe_top10 = Pipeline(
        [
            ("prep", CohortAwarePreprocessor(top10_cont, top10_bin, seed=STUDY_SEED, default_region="charls")),
            ("clf", LogisticRegression(C=best_l2_C, solver="lbfgs", max_iter=1200, random_state=STUDY_SEED)),
        ]
    )
    pipe_top10.fit(df_train.iloc[m_tr][top10_ordered + ["cohort"]], y_tr[m_tr].astype(int), clf__sample_weight=w_tr_m)

    # Export complete Table S4B (Top-10 weights, intercept, scalers, medians/modes) for direct reproducibility
    prep10: CohortAwarePreprocessor = pipe_top10.named_steps["prep"]
    clf10: LogisticRegression = pipe_top10.named_steps["clf"]
    s4b_rows = []
    for idx, feat in enumerate(top10_ordered):
        beta = float(clf10.coef_[0, idx])
        if feat in top10_cont:
            ci = top10_cont.index(feat)
            mu = float(prep10.cont_scaler_.mean_[ci])
            sd = float(prep10.cont_scaler_.scale_[ci])
            ref_v: Any = round(float(df_train[feat].median()), 4)
            imp_m = f"IterativeImputer (MICE, {prep10.actual_mice_iters_} iter)"
            unstd_b = beta / max(sd, 1e-9)
            scale_d = f"Per 1-SD ({sd:.2f} units)"
        elif feat == "low_grip_sarcopenia":
            mu, sd, unstd_b = 0.0, 1.0, beta
            ref_v = "Derived post-imputation (<28M/<18F CN; <27M/<16F US/UK)"
            imp_m = "Derived dynamically from imputed handgrip & sex"
            scale_d = "Binary (1 vs 0)"
        else:
            bi = prep10.non_derived_bin_cols_.index(feat)
            mu, sd, unstd_b = 0.0, 1.0, beta
            ref_v = round(float(prep10.bin_imputer_.statistics_[bi]), 4)
            imp_m = "SimpleImputer (CHARLS Train Mode)"
            scale_d = "Binary (1 vs 0) or +1 Tier"
        s4b_rows.append(
            {
                "Feature": feat,
                "Variable_Type": "Continuous (Standardized)" if feat in top10_cont else "Binary / Ordinal",
                "Imputation_Method": imp_m,
                "CHARLS_Train_Median_or_Mode": ref_v,
                "StandardScaler_Mean": round(mu, 4),
                "StandardScaler_SD": round(sd, 4),
                "Model_LogOdds_Beta": round(beta, 4),
                "Unstandardized_LogOdds_Beta": round(unstd_b, 4),
                "Adjusted_Odds_Ratio": round(float(np.exp(beta)), 3),
                "OR_Scale": scale_d,
            }
        )
    pd.DataFrame(s4b_rows).to_csv(TAB_DIR / "TableS4B_Top10_Model_Coefficients.csv", index=False, encoding="utf-8-sig")
    summary["top10_intercept_beta0"] = round(float(clf10.intercept_[0]), 4)

    top10_recal_params: dict[str, dict[str, float]] = {"charls": {"recal_intercept_alpha": 0.0, "recal_slope_beta": 1.0}}

    for ck, cname in [
        ("charls_test", "CHARLS Internal Test (China)"),
        ("hrs", "HRS External Recalibrated (USA)"),
        ("elsa", "ELSA External Recalibrated (England)"),
    ]:
        df_ev = dfs_eval[ck]
        pr = preds[ck]
        # Verify exact participant alignment
        assert (df_ev["participant_id"].astype(str).to_numpy() == pr["participant_id"].astype(str).to_numpy()).all()
        y_e = pr["y_4yr"].to_numpy(dtype=float)
        w_e = pr["ipcw_w_4yr"].to_numpy(dtype=float)
        c_e = pr["household_id"].to_numpy()

        p_t10_raw = pipe_top10.predict_proba(df_ev[top10_ordered + ["cohort"]])[:, 1]
        p_full_raw = pr[best_name].to_numpy(dtype=float)
        p_5v_raw = pr["Enriched_5Var_Baseline"].to_numpy(dtype=float)

        # Strictly RAW vs RAW discrimination comparison (eliminating OOF-recal vs raw mixing!)
        raw_metrics = cluster_bootstrap_ipcw_metrics(y_e, p_t10_raw, w_e, c_e, locked_threshold=0.20, n_boot=500, seed=STUDY_SEED)
        delta_vs_full_raw = paired_cluster_bootstrap_delta_auc(y_e, p_t10_raw, p_full_raw, w_e, c_e, n_boot=800, seed=STUDY_SEED)
        delta_vs_5v_raw = paired_cluster_bootstrap_delta_auc(y_e, p_t10_raw, p_5v_raw, w_e, c_e, n_boot=800, seed=STUDY_SEED)

        if ck == "charls_test":
            p_t10_cal = p_t10_raw
            rpar = {"recal_intercept_alpha": 0.0, "recal_slope_beta": 1.0}
        else:
            p_t10_cal, rpar = ipcw_oof_logistic_recalibrate(y_e, p_t10_raw, w_e, c_e, seed=STUDY_SEED)
            top10_recal_params[ck] = rpar

        cal_metrics = ipcw_point_metrics(y_e, p_t10_cal, w_e, locked_threshold=0.20)
        sc10 = _ipcw_screening_metrics(y_e, p_t10_cal, w_e, 0.20)

        rows.append(
            {
                "Analysis_Type": "Parsimonious_Top10_Model_at_20pct",
                "Cohort": cname,
                "Threshold_or_Model": "Parsimonious 10-Feature Model (CHARLS-Train SHAP; Threshold >= 20%)",
                **sc10,
                "Brier_Score": round(cal_metrics["Brier_Score"], 4),
                "AUROC_95CI_Raw": raw_metrics["AUROC_95CI"],
                "Delta_AUROC_vs_Full25_Raw": f"{delta_vs_full_raw['delta_95ci']}; P={delta_vs_full_raw['p_value']}",
            }
        )
        summary["top10_model"][ck] = {
            "auroc_raw": raw_metrics["AUROC"],
            "auroc_raw_95ci": raw_metrics["AUROC_95CI"],
            "brier_post": round(cal_metrics["Brier_Score"], 4),
            "cal_intercept_post": round(cal_metrics["Cal_Intercept"], 3),
            "cal_slope_post": round(cal_metrics["Cal_Slope"], 3),
            "recal_alpha": rpar["recal_intercept_alpha"],
            "recal_beta": rpar["recal_slope_beta"],
            "screening_at_20pct": sc10,
            "delta_vs_full25_raw": delta_vs_full_raw,
            "delta_vs_5var_raw": delta_vs_5v_raw,
        }

    # Update model bundle with Top-10 pipeline & recalibration parameters so Streamlit calculator supports both
    bundle["top10_pipeline"] = pipe_top10
    bundle["top10_features"] = top10_ordered
    bundle["top10_cont_cols"] = top10_cont
    bundle["top10_bin_cols"] = top10_bin
    bundle["top10_recalibration_params"] = top10_recal_params
    joblib.dump(bundle, MOD_DIR / "best_spine_fall_fx_model_bundle.joblib")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TAB_DIR / "Table6_Community_Screening_Yield_and_Top10_Model.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved Table6_Community_Screening_Yield_and_Top10_Model.csv ({len(df_out)} rows) & TableS4B_Top10_Model_Coefficients.csv")
    return df_out, summary


# ==============================================================================
# MODULE D: 3x3 Bidirectional Cross-Continental IPCW 4-Year Validation Matrix
# ==============================================================================
def run_module_d_bidirectional_3x3(
    dfs_full: dict[str, pd.DataFrame],
    charls_train: pd.DataFrame,
    charls_test: pd.DataFrame,
    best_l2_C: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("[Module D] Running 3x3 bidirectional cross-continental IPCW 4-year validation & calibration drift matrix...")
    tau = 4.0
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {"charls": (charls_train, charls_test)}
    for ck in ["hrs", "elsa"]:
        tr, te = stratified_group_split_70_30(dfs_full[ck], y_col="y_4yr", group_col="household_id", seed=STUDY_SEED)
        for sp_df in (tr, te):
            y4, w4, _ = compute_ipcw_weights_for_subset(
                sp_df["time_years"].to_numpy(dtype=float), sp_df["event_status"].to_numpy(dtype=int), tau=tau
            )
            sp_df["y_4yr"] = y4
            sp_df["ipcw_w_4yr"] = w4
        splits[ck] = (tr, te)

    cohort_labels = {
        "charls": "China (CHARLS)",
        "hrs": "United States (HRS)",
        "elsa": "England (ELSA)",
    }

    rows = []
    matrix_summary: dict[str, Any] = {}
    x_cols = ALL_FEATURES + ["cohort"]

    for src_ck in ["charls", "hrs", "elsa"]:
        df_tr, _ = splits[src_ck]
        y_tr = df_tr["y_4yr"].to_numpy(dtype=float)
        w_tr = df_tr["ipcw_w_4yr"].to_numpy(dtype=float)
        m_tr = np.isfinite(y_tr) & (w_tr > 0)

        pipe = Pipeline(
            [
                ("prep", CohortAwarePreprocessor(CONT_COLS, BIN_COLS, seed=STUDY_SEED, default_region=src_ck)),
                ("clf", LogisticRegression(C=best_l2_C, solver="lbfgs", max_iter=1200, random_state=STUDY_SEED)),
            ]
        )
        pipe.fit(df_tr.iloc[m_tr][x_cols], y_tr[m_tr].astype(int), clf__sample_weight=w_tr[m_tr])

        matrix_summary[src_ck] = {}
        for tgt_ck in ["charls", "hrs", "elsa"]:
            is_internal = src_ck == tgt_ck
            df_ev = splits[tgt_ck][1] if is_internal else dfs_full[tgt_ck]
            y_ev = df_ev["y_4yr"].to_numpy(dtype=float)
            w_ev = df_ev["ipcw_w_4yr"].to_numpy(dtype=float)
            c_ev = df_ev["household_id"].to_numpy()
            mv = np.isfinite(y_ev) & (w_ev > 0)

            p_pre = pipe.predict_proba(df_ev[x_cols])[:, 1]
            m_pre_ci = cluster_bootstrap_ipcw_metrics(y_ev, p_pre, w_ev, c_ev, locked_threshold=0.20, n_boot=500, seed=STUDY_SEED)
            cif_ev = 100.0 * float(np.sum(w_ev[mv] * y_ev[mv]) / np.sum(w_ev[mv]))

            if is_internal:
                brier_post = m_pre_ci["Brier_Score"]
                int_post = m_pre_ci["Cal_Intercept"]
                slp_post = m_pre_ci["Cal_Slope"]
                alpha_dep, beta_dep = 0.0, 1.0
                val_type = "Internal Hold-Out (30%)"
            else:
                p_post, rpar = ipcw_oof_logistic_recalibrate(y_ev, p_pre, w_ev, c_ev, seed=STUDY_SEED)
                m_post = ipcw_point_metrics(y_ev, p_post, w_ev, locked_threshold=0.20)
                brier_post = round(m_post["Brier_Score"], 4)
                int_post = round(m_post["Cal_Intercept"], 3)
                slp_post = round(m_post["Cal_Slope"], 3)
                alpha_dep = rpar["recal_intercept_alpha"]
                beta_dep = rpar["recal_slope_beta"]
                val_type = "External Cross-National (100%)"

            rows.append(
                {
                    "Derivation_Cohort": cohort_labels[src_ck],
                    "Train_N": len(df_tr),
                    "Evaluation_Cohort": cohort_labels[tgt_ck],
                    "Eval_N": len(df_ev),
                    "Eval_Events_4yr": int(np.nansum(y_ev[mv])),
                    "Eval_IPCW_CIF_Pct": round(cif_ev, 2),
                    "Validation_Type": val_type,
                    "AUROC": m_pre_ci["AUROC"],
                    "AUROC_95CI": m_pre_ci["AUROC_95CI"],
                    "AUPRC": m_pre_ci["AUPRC"],
                    "Pre_Recal_Brier": m_pre_ci["Brier_Score"],
                    "Pre_Recal_Intercept": m_pre_ci["Cal_Intercept"],
                    "Pre_Recal_Slope": m_pre_ci["Cal_Slope"],
                    "Post_Recal_Brier": brier_post,
                    "Post_Recal_Intercept": int_post,
                    "Post_Recal_Slope": slp_post,
                    "Deploy_Alpha": alpha_dep,
                    "Deploy_Beta": beta_dep,
                }
            )
            matrix_summary[src_ck][tgt_ck] = {
                "type": val_type,
                "n_train": len(df_tr),
                "n_eval": len(df_ev),
                "events_4yr": int(np.nansum(y_ev[mv])),
                "cif_pct": round(cif_ev, 2),
                "auroc": m_pre_ci["AUROC"],
                "auroc_95ci": m_pre_ci["AUROC_95CI"],
                "brier_pre": m_pre_ci["Brier_Score"],
                "int_pre": m_pre_ci["Cal_Intercept"],
                "slp_pre": m_pre_ci["Cal_Slope"],
                "brier_post": brier_post,
                "int_post": int_post,
                "slp_post": slp_post,
                "alpha": alpha_dep,
                "beta": beta_dep,
            }

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TAB_DIR / "Table7_Bidirectional_3x3_CrossNational_Matrix.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved Table7_Bidirectional_3x3_CrossNational_Matrix.csv ({len(df_out)} rows)")
    return df_out, matrix_summary


def main() -> None:
    dfs_full = {
        "charls": pd.read_parquet(PROC_DIR / "charls_analytic.parquet"),
        "hrs": pd.read_parquet(PROC_DIR / "hrs_analytic.parquet"),
        "elsa": pd.read_parquet(PROC_DIR / "elsa_analytic.parquet"),
    }
    charls_train = pd.read_parquet(PROC_DIR / "charls_train_split.parquet")
    charls_test = pd.read_parquet(PROC_DIR / "charls_test_split.parquet")
    dfs_eval = {"charls_test": charls_test, "hrs": dfs_full["hrs"], "elsa": dfs_full["elsa"]}
    preds = {
        "charls_test": pd.read_parquet(PRED_DIR / "preds_charls_test.parquet"),
        "hrs": pd.read_parquet(PRED_DIR / "preds_hrs.parquet"),
        "elsa": pd.read_parquet(PRED_DIR / "preds_elsa.parquet"),
    }
    bundle = joblib.load(MOD_DIR / "best_spine_fall_fx_model_bundle.joblib")
    meta = json.loads((MOD_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    best_l2_C = float(meta["selected_hyperparams"]["Logistic_Regression"]["best_params"]["clf__C"])

    _, paf_sum = run_module_a_paf(dfs_full)
    _, fair_sum = run_module_b_fairness(dfs_eval, preds, bundle["best_model_name"])
    _, scr_sum = run_module_c_screening_and_top10(charls_train, dfs_eval, preds, bundle, best_l2_C)
    _, mat_sum = run_module_d_bidirectional_3x3(dfs_full, charls_train, charls_test, best_l2_C)

    full_summary = {
        "version": meta["version"],
        "module_a_paf": paf_sum,
        "module_b_fairness": fair_sum,
        "module_c_screening_and_top10": scr_sum,
        "module_d_bidirectional_3x3": mat_sum,
    }
    out_json = TAB_DIR / "Public_Health_Extensions_Summary.json"
    out_json.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] v4.0 Public Health Extensions completed -> {out_json.name}")


if __name__ == "__main__":
    main()
