"""
Step 2 (v4.0 — Fixed 4.0-Year Competing-Risk IPCW, Household-Clustered Splits & Complete Sensitivity Suite):
  - Stratified household-grouped 70:30 split on CHARLS (zero shared households between train & test).
  - Independent subset-specific Kaplan-Meier IPCW weights at fixed horizon tau = 4.0 years under
    competing all-cause mortality (event_status == 2).
  - Leak-free CohortAwarePreprocessor with post-imputation ethnic low-handgrip derivation (0 inconsistencies).
  - 5-fold household-grouped CV tuning of 6 ML architectures + 3-var & 5-var clinical baselines using
    fold-internal IPCW weights and IPCW-weighted AUROC scoring.
  - All-model paired household-cluster bootstrap Delta-AUROC tests vs 3-var and 5-var baselines.
  - Dual-protocol external logistic recalibration in HRS & ELSA (5-fold household-grouped OOF & strict 50:50 split).
  - Full Table 3 sensitivity suite: subgroups, 24-feature no-SRH, 24-feature no-incontinence,
    tau = 4.5 yr, midpoint interval-censoring, ELSA Wave 4 ONS-mortality-linked subset,
    Cause-Specific Cox competing-risk CIF, legacy 2-wave binary 5-BADL & 6-BADL, secondary severity
    thresholds, and same-sample same-penalty venous blood biomarker tests (all-blood & strict fasting-only).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from lifelines import CoxPHFitter
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_utils import (  # noqa: E402
    STUDY_SEED,
    CohortAwarePreprocessor,
    clip_prob,
    cluster_bootstrap_ipcw_metrics,
    compute_ipcw_weights_for_subset,
    ipcw_oof_logistic_recalibrate,
    ipcw_point_metrics,
    ipcw_split_50_50_logistic_recalibrate,
    paired_cluster_bootstrap_delta_auc,
    stratified_group_split_70_30,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def get_candidate_models(seed: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "Logistic_Regression": (
            LogisticRegression(max_iter=1200, random_state=seed),
            {"clf__C": [0.05, 0.2, 1.0, 5.0]},
        ),
        "ElasticNet": (
            LogisticRegression(solver="saga", max_iter=2000, random_state=seed),
            {"clf__C": [0.05, 0.2, 1.0], "clf__l1_ratio": [0.2, 0.5, 0.8]},
        ),
        "Random_Forest": (
            RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1),
            {"clf__max_depth": [5, 7, 9], "clf__min_samples_leaf": [15, 30]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=seed),
            {"clf__max_depth": [3, 4], "clf__learning_rate": [0.03, 0.05], "clf__min_samples_leaf": [25, 45]},
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=250,
                eval_metric="logloss",
                subsample=0.8,
                colsample_bytree=0.75,
                random_state=seed,
                n_jobs=-1,
            ),
            {"clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.02, 0.04], "clf__reg_lambda": [2.0, 8.0]},
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=250,
                subsample=0.8,
                colsample_bytree=0.75,
                random_state=seed,
                verbose=-1,
                n_jobs=-1,
            ),
            {"clf__num_leaves": [7, 15, 23], "clf__learning_rate": [0.02, 0.04], "clf__min_child_samples": [30, 50]},
        ),
    }


def tune_ipcw_pipeline(
    train_df: pd.DataFrame,
    cont_cols: list[str],
    bin_cols: list[str],
    estimator: Any,
    param_grid: dict[str, list[Any]],
    n_splits: int = 5,
    tau: float = 4.0,
    seed: int = STUDY_SEED,
) -> tuple[Pipeline, dict[str, Any], float, np.ndarray]:
    """
    Leakage-free 5-fold stratified household-grouped CV tuning with fold-internal KM IPCW weights
    and IPCW-weighted AUROC selection. Returns (refitted_pipe, best_params, best_cv_auc, oof_probs).
    """
    feat_cols = cont_cols + bin_cols
    X_all = train_df[feat_cols + ["cohort"]].copy()
    times = train_df["time_years"].to_numpy(dtype=float)
    status = train_df["event_status"].to_numpy(dtype=int)
    groups = train_df["household_id"].astype(str).to_numpy()
    strat = train_df["y_4yr"].fillna(2).astype(int).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(X_all, strat, groups=groups))

    # Precompute strictly fold-internal KM IPCW weights once per fold
    fold_weights = []
    for tr_i, va_i in folds:
        y_ftr, w_ftr, _ = compute_ipcw_weights_for_subset(times[tr_i], status[tr_i], tau=tau)
        y_fva, w_fva, _ = compute_ipcw_weights_for_subset(times[va_i], status[va_i], tau=tau)
        fold_weights.append((tr_i, va_i, y_ftr, w_ftr, y_fva, w_fva))

    keys = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(param_grid[k] for k in keys))]

    best_score = -1.0
    best_params: dict[str, Any] = {}
    best_oof = np.full(len(train_df), np.nan, dtype=float)

    for params in combos:
        fold_aucs = []
        oof_tmp = np.full(len(train_df), np.nan, dtype=float)
        for tr_i, va_i, y_ftr, w_ftr, y_fva, w_fva in fold_weights:
            pipe = Pipeline(
                [
                    ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
                    ("clf", clone(estimator)),
                ]
            )
            pipe.set_params(**params)
            m_tr = np.isfinite(y_ftr) & (w_ftr > 0)
            pipe.fit(X_all.iloc[tr_i].iloc[m_tr], y_ftr[m_tr].astype(int), clf__sample_weight=w_ftr[m_tr])
            p_va = pipe.predict_proba(X_all.iloc[va_i])[:, 1]
            oof_tmp[va_i] = p_va
            m_va = np.isfinite(y_fva) & (w_fva > 0)
            fold_aucs.append(float(roc_auc_score(y_fva[m_va].astype(int), p_va[m_va], sample_weight=w_fva[m_va])))

        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_score:
            best_score = mean_auc
            best_params = dict(params)
            best_oof = oof_tmp

    # Refit best hyperparameters on all uncensored training rows using train-split IPCW weights
    y_tr = train_df["y_4yr"].to_numpy(dtype=float)
    w_tr = train_df["ipcw_w_4yr"].to_numpy(dtype=float)
    m_all = np.isfinite(y_tr) & (w_tr > 0)
    final_pipe = Pipeline(
        [
            ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
            ("clf", clone(estimator)),
        ]
    )
    final_pipe.set_params(**best_params)
    final_pipe.fit(X_all.iloc[m_all], y_tr[m_all].astype(int), clf__sample_weight=w_tr[m_all])
    return final_pipe, best_params, best_score, best_oof


def verify_post_imputation_grip_consistency(
    prep: CohortAwarePreprocessor,
    dfs: dict[str, pd.DataFrame],
    feat_cols: list[str],
) -> dict[str, int]:
    """Verify ZERO inconsistencies between imputed continuous handgrip strength and derived low_grip_sarcopenia."""
    out = {}
    idx_grip = prep.feature_names_out_.index("max_grip_kg")
    idx_fem = prep.feature_names_out_.index("female")
    idx_low = prep.feature_names_out_.index("low_grip_sarcopenia")
    grip_mean = float(prep.cont_scaler_.mean_[prep.cont_cols.index("max_grip_kg")])
    grip_sd = float(prep.cont_scaler_.scale_[prep.cont_cols.index("max_grip_kg")])

    for name, df in dfs.items():
        mat = prep.transform(df[feat_cols + ["cohort"]])
        grip_kg = mat[:, idx_grip] * grip_sd + grip_mean
        fem = mat[:, idx_fem]
        low = mat[:, idx_low]
        is_cn = (df["cohort"].astype(str).str.lower() == "charls").to_numpy()
        cut = np.where(fem >= 0.5, np.where(is_cn, 18.0, 16.0), np.where(is_cn, 28.0, 27.0))
        expected = (grip_kg < cut).astype(float)
        out[name] = int(np.sum(np.abs(low - expected) > 1e-9))
    return out


def export_table_s4_coefficients(
    best_pipe: Pipeline,
    train_df: pd.DataFrame,
    cont_cols: list[str],
    bin_cols: list[str],
    tab_dir: Path,
) -> dict[str, Any]:
    """Export complete Table S4 of CHARLS training reference values, scaler means/SDs, actual MICE iters, and L2 weights."""
    prep: CohortAwarePreprocessor = best_pipe.named_steps["prep"]
    clf: LogisticRegression = best_pipe.named_steps["clf"]
    scaler: StandardScaler = prep.cont_scaler_
    bin_imputer: SimpleImputer = prep.bin_imputer_
    actual_iters = int(prep.actual_mice_iters_)

    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    feature_order = cont_cols + bin_cols

    rows = []
    for idx, feat in enumerate(feature_order):
        beta = float(coefs[idx])
        if feat in cont_cols:
            c_idx = cont_cols.index(feat)
            mu = float(scaler.mean_[c_idx])
            sd = float(scaler.scale_[c_idx])
            ref_val: Any = round(float(train_df[feat].median()), 4)
            imp_type = f"IterativeImputer (MICE, converged in {actual_iters} iter, max 12)"
            unstd_beta = beta / max(sd, 1e-9)
            unit_desc = f"Per 1-SD ({sd:.2f} units)"
        elif feat == "low_grip_sarcopenia":
            mu = 0.0
            sd = 1.0
            ref_val = "Derived post-imputation (<28M/<18F CN; <27M/<16F US/UK)"
            imp_type = "Derived dynamically from imputed handgrip & sex (0 inconsistencies)"
            unstd_beta = beta
            unit_desc = "Binary (1 vs 0)"
        else:
            b_idx = prep.non_derived_bin_cols_.index(feat)
            mu = 0.0
            sd = 1.0
            ref_val = round(float(bin_imputer.statistics_[b_idx]), 4)
            imp_type = "SimpleImputer (CHARLS Train Mode)"
            unstd_beta = beta
            unit_desc = "Binary (1 vs 0) or +1 Tier"

        rows.append(
            {
                "Feature": feat,
                "Variable_Type": "Continuous (Standardized)" if feat in cont_cols else "Binary / Ordinal",
                "Imputation_Method": imp_type,
                "CHARLS_Train_Median_or_Mode": ref_val,
                "StandardScaler_Mean": round(mu, 4),
                "StandardScaler_SD": round(sd, 4),
                "Model_LogOdds_Beta": round(beta, 4),
                "Unstandardized_LogOdds_Beta": round(unstd_beta, 4),
                "Adjusted_Odds_Ratio": round(float(np.exp(beta)), 3),
                "OR_Scale": unit_desc,
            }
        )

    df_s4 = pd.DataFrame(rows)
    df_s4.to_csv(tab_dir / "TableS4_Logistic_Regression_Coefficients_and_Scalers.csv", index=False, encoding="utf-8-sig")
    return {"intercept_beta0": round(intercept, 4), "actual_mice_iters": actual_iters, "coefficients": rows}


def fit_and_predict_cause_specific_cox_cif(
    prep: CohortAwarePreprocessor,
    train_df: pd.DataFrame,
    eval_dfs: dict[str, pd.DataFrame],
    feat_cols: list[str],
    tau: float = 4.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """
    Fit two Cause-Specific Cox PH models (j=1: BADL disability; j=2: competing all-cause mortality)
    on CHARLS_train and integrate exact competing-risk cumulative incidence CIF_1(tau | x_i):
      CIF_1(tau | x_i) = sum_{t_k <= tau} S_all(t_k^- | x_i) * dLambda_01(t_k) * exp(eta_1i)
    """
    X_tr = pd.DataFrame(prep.transform(train_df[feat_cols + ["cohort"]]), columns=feat_cols)
    t_tr = np.maximum(train_df["time_years"].to_numpy(dtype=float), 1e-3)
    st_tr = train_df["event_status"].to_numpy(dtype=int)

    df_badl = X_tr.copy()
    df_badl["time"] = t_tr
    df_badl["event"] = (st_tr == 1).astype(int)
    cph_badl = CoxPHFitter(penalizer=0.1)
    cph_badl.fit(df_badl, duration_col="time", event_col="event")

    df_death = X_tr.copy()
    df_death["time"] = t_tr
    df_death["event"] = (st_tr == 2).astype(int)
    cph_death = CoxPHFitter(penalizer=0.1)
    cph_death.fit(df_death, duration_col="time", event_col="event")

    H01 = cph_badl.baseline_cumulative_hazard_.iloc[:, 0]
    H02 = cph_death.baseline_cumulative_hazard_.iloc[:, 0]
    t_grid = np.sort(np.unique(np.concatenate([H01.index.to_numpy(dtype=float), H02.index.to_numpy(dtype=float)])))
    t_grid = t_grid[t_grid <= tau]

    # Evaluate right-continuous step functions H01(t), H02(t) and increments dH01(t) on unified event grid
    def eval_step(ser: pd.Series, grid: np.ndarray) -> np.ndarray:
        idx_t = ser.index.to_numpy(dtype=float)
        vals = ser.to_numpy(dtype=float)
        pos = np.searchsorted(idx_t, grid, side="right") - 1
        return np.where(pos >= 0, vals[np.maximum(pos, 0)], 0.0)

    h1_grid = eval_step(H01, t_grid)
    h2_grid = eval_step(H02, t_grid)
    dh1 = np.diff(np.concatenate([[0.0], h1_grid]))
    h1_prev = np.concatenate([[0.0], h1_grid[:-1]])
    h2_prev = np.concatenate([[0.0], h2_grid[:-1]])

    cif_preds: dict[str, np.ndarray] = {}
    c_indices: dict[str, float] = {}
    for name, df_ev in eval_dfs.items():
        X_ev = pd.DataFrame(prep.transform(df_ev[feat_cols + ["cohort"]]), columns=feat_cols)
        hr1 = cph_badl.predict_partial_hazard(X_ev).to_numpy(dtype=float)
        hr2 = cph_death.predict_partial_hazard(X_ev).to_numpy(dtype=float)

        # Vectorized competing-risk integration: (n, len(t_grid))
        surv_prev = np.exp(-(np.outer(hr1, h1_prev) + np.outer(hr2, h2_prev)))
        cif = np.sum(surv_prev * np.outer(hr1, dh1), axis=1)
        cif_preds[name] = clip_prob(cif)

        # Cause-specific Harrell C-index for BADL
        df_c = X_ev.copy()
        df_c["time"] = np.maximum(df_ev["time_years"].to_numpy(dtype=float), 1e-3)
        df_c["event"] = (df_ev["event_status"].to_numpy(dtype=int) == 1).astype(int)
        c_indices[f"CSC_BADL_Harrell_C_{name}"] = round(float(cph_badl.score(df_c, scoring_method="concordance_index")), 3)

    return cif_preds, c_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="v4.0 Fixed 4-Year Competing-Risk IPCW ML Training & Validation.")
    parser.add_argument("--config", type=str, default="configs/study_config.yaml")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["random_seed"])
    tau = float(cfg["project"]["fixed_horizon_years"])
    tau_sens = float(cfg["project"]["sensitivity_horizon_years"])
    n_boot = int(cfg["modeling"]["bootstrap_iterations"])
    n_folds = int(cfg["modeling"]["cv_folds"])
    locked_public_thr = 0.20

    proc_dir = PROJECT_ROOT / "data" / "processed"
    tab_dir = PROJECT_ROOT / "results" / "tables"
    mod_dir = PROJECT_ROOT / "results" / "models"
    pred_dir = PROJECT_ROOT / "results" / "predictions"
    for d in [tab_dir, mod_dir, pred_dir]:
        d.mkdir(parents=True, exist_ok=True)

    df_charls = pd.read_parquet(proc_dir / "charls_analytic.parquet")
    df_hrs = pd.read_parquet(proc_dir / "hrs_analytic.parquet")
    df_elsa = pd.read_parquet(proc_dir / "elsa_analytic.parquet")

    # 1. Stratified household-grouped 70:30 split on CHARLS (zero shared households)
    train_df, test_df = stratified_group_split_70_30(df_charls, y_col="y_4yr", group_col="household_id", seed=seed)
    shared_hh = len(set(train_df["household_id"].astype(str)) & set(test_df["household_id"].astype(str)))
    assert shared_hh == 0, f"Household leakage detected: {shared_hh} shared households!"

    # Recompute strictly split-internal KM IPCW weights on train_df and test_df (zero censoring leakage)
    for split_df in [train_df, test_df]:
        y4, w4, _ = compute_ipcw_weights_for_subset(
            split_df["time_years"].to_numpy(dtype=float), split_df["event_status"].to_numpy(dtype=int), tau=tau
        )
        y45, w45, _ = compute_ipcw_weights_for_subset(
            split_df["time_years"].to_numpy(dtype=float), split_df["event_status"].to_numpy(dtype=int), tau=tau_sens
        )
        ym, wm, _ = compute_ipcw_weights_for_subset(
            split_df["time_years_midpoint"].to_numpy(dtype=float), split_df["event_status"].to_numpy(dtype=int), tau=tau
        )
        split_df["y_4yr"] = y4
        split_df["ipcw_w_4yr"] = w4
        split_df["y_45yr"] = y45
        split_df["ipcw_w_45yr"] = w45
        split_df["y_4yr_midpoint"] = ym
        split_df["ipcw_w_4yr_midpoint"] = wm

    max_miss = float(cfg["modeling"]["max_missing_rate_per_feature"])
    cont_cols = [c for c in cfg["features"]["continuous"] if train_df[c].isna().mean() <= max_miss]
    bin_cols = [c for c in cfg["features"]["binary_or_ordinal"] if train_df[c].isna().mean() <= max_miss]
    feature_cols = cont_cols + bin_cols
    x_cols = feature_cols + ["cohort"]

    y_tr = train_df["y_4yr"].to_numpy(dtype=float)
    w_tr = train_df["ipcw_w_4yr"].to_numpy(dtype=float)
    m_tr_valid = np.isfinite(y_tr) & (w_tr > 0)

    eval_sets = [
        (
            "charls_test",
            f"CHARLS Internal Test (China, n={len(test_df):,})",
            test_df,
        ),
        (
            "hrs",
            f"HRS External Pre-Recalibration (USA, n={len(df_hrs):,})",
            df_hrs,
        ),
        (
            "elsa",
            f"ELSA External Pre-Recalibration (England, n={len(df_elsa):,})",
            df_elsa,
        ),
    ]

    # 2. Clinical baseline comparators (fitted with CHARLS_train IPCW weights)
    simple_cols = ["age_years", "female", "mild_baseline_badl"]
    simple_rule = Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=seed))]
    )
    simple_rule.fit(train_df.iloc[m_tr_valid][simple_cols], y_tr[m_tr_valid].astype(int), clf__sample_weight=w_tr[m_tr_valid])

    enriched_cols = ["age_years", "female", "mild_baseline_badl", "baseline_iadl_count", "comorbidity_count"]
    enriched_rule = Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=seed))]
    )
    enriched_rule.fit(train_df.iloc[m_tr_valid][enriched_cols], y_tr[m_tr_valid].astype(int), clf__sample_weight=w_tr[m_tr_valid])

    predictions_store: dict[str, dict[str, Any]] = {}
    for ds_key, _, df_ev in eval_sets:
        predictions_store[ds_key] = {
            "participant_id": df_ev["participant_id"].astype(str).to_numpy(),
            "household_id": df_ev["household_id"].astype(str).to_numpy(),
            "event_status": df_ev["event_status"].to_numpy(dtype=int),
            "time_years": df_ev["time_years"].to_numpy(dtype=float),
            "y_4yr": df_ev["y_4yr"].to_numpy(dtype=float),
            "ipcw_w_4yr": df_ev["ipcw_w_4yr"].to_numpy(dtype=float),
            "Simple_Clinical_Baseline": simple_rule.predict_proba(df_ev[simple_cols])[:, 1],
            "Enriched_5Var_Baseline": enriched_rule.predict_proba(df_ev[enriched_cols])[:, 1],
        }

    # 3. Tune all 6 ML architectures via household-grouped IPCW 5-fold CV
    candidates = get_candidate_models(seed)
    perf_rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    selected_hyperparams: dict[str, Any] = {}
    oof_store: dict[str, np.ndarray] = {}

    best_raw_name = ""
    best_raw_cv_auc = -1.0
    best_tree_name = ""
    best_tree_cv_auc = -1.0

    for name, (estimator, grid) in candidates.items():
        best_pipe_m, bparams, bscore, oof_p = tune_ipcw_pipeline(
            train_df, cont_cols, bin_cols, estimator, grid, n_splits=n_folds, tau=tau, seed=seed
        )
        fitted_pipelines[name] = best_pipe_m
        oof_store[name] = oof_p
        selected_hyperparams[name] = {
            "best_params": bparams,
            "cv_mean_ipcw_auroc": round(float(bscore), 5),
        }
        print(f"  [CV] {name:22s}: IPCW 5-fold AUROC = {bscore:.5f} | params = {bparams}")

        if bscore > best_raw_cv_auc:
            best_raw_cv_auc = float(bscore)
            best_raw_name = name
        if name in {"XGBoost", "LightGBM", "HistGradientBoosting", "Random_Forest"} and bscore > best_tree_cv_auc:
            best_tree_cv_auc = float(bscore)
            best_tree_name = name

        for ds_key, ds_label, df_ev in eval_sets:
            prob = best_pipe_m.predict_proba(df_ev[x_cols])[:, 1]
            predictions_store[ds_key][name] = prob
            metrics = cluster_bootstrap_ipcw_metrics(
                df_ev["y_4yr"].to_numpy(),
                prob,
                df_ev["ipcw_w_4yr"].to_numpy(),
                df_ev["household_id"].to_numpy(),
                locked_threshold=locked_public_thr,
                n_boot=n_boot,
                seed=seed,
            )
            perf_rows.append(
                {
                    "Model": name,
                    "Cohort_Evaluation": ds_label,
                    "CV_Train_AUROC": round(float(bscore), 3),
                    **metrics,
                }
            )

    # Pre-specified TRIPOD+AI parsimony tie-breaking rule:
    # Select L2 Logistic Regression as primary deployment model unless a nonlinear algorithm exceeds its
    # 5-fold CV IPCW AUROC by >= 0.005 (Christodoulou et al. 2019; Van Calster et al. 2019).
    lr_cv_auc = float(selected_hyperparams["Logistic_Regression"]["cv_mean_ipcw_auroc"])
    if (best_raw_cv_auc - lr_cv_auc) < 0.005:
        best_model_name = "Logistic_Regression"
        best_cv_auc = lr_cv_auc
    else:
        best_model_name = best_raw_name
        best_cv_auc = best_raw_cv_auc
    print(
        f"  [Selection] Highest raw CV model = {best_raw_name} ({best_raw_cv_auc:.5f}); "
        f"L2 Logistic = {lr_cv_auc:.5f} (delta = {best_raw_cv_auc - lr_cv_auc:+.5f}) -> "
        f"Primary model selected = {best_model_name}"
    )

    # Lock CHARLS-train OOF Youden threshold (recorded cleanly for reporting, zero test/external optimization)
    best_oof = oof_store[best_model_name]
    fpr_tr, tpr_tr, thr_tr = roc_curve(y_tr[m_tr_valid].astype(int), best_oof[m_tr_valid], sample_weight=w_tr[m_tr_valid])
    locked_youden_thr = float(thr_tr[int(np.argmax(tpr_tr - fpr_tr))])

    # Evaluate baselines at exact same locked threshold
    for base_name, base_col in [
        ("Simple_Age_Sex_BADL_Baseline", "Simple_Clinical_Baseline"),
        ("Enriched_5Var_Clinical_Baseline", "Enriched_5Var_Baseline"),
    ]:
        for ds_key, ds_label, df_ev in eval_sets:
            m_rule = cluster_bootstrap_ipcw_metrics(
                df_ev["y_4yr"].to_numpy(),
                predictions_store[ds_key][base_col],
                df_ev["ipcw_w_4yr"].to_numpy(),
                df_ev["household_id"].to_numpy(),
                locked_threshold=locked_public_thr,
                n_boot=n_boot,
                seed=seed,
            )
            perf_rows.append({"Model": base_name, "Cohort_Evaluation": ds_label, "CV_Train_AUROC": "-", **m_rule})

    # Recalibrate baselines on HRS & ELSA via household-grouped 5-fold OOF for fair DCA comparison
    for ds_key, df_ev in [("hrs", df_hrs), ("elsa", df_elsa)]:
        for base_col in ["Simple_Clinical_Baseline", "Enriched_5Var_Baseline"]:
            rec_b, _ = ipcw_oof_logistic_recalibrate(
                df_ev["y_4yr"].to_numpy(),
                predictions_store[ds_key][base_col],
                df_ev["ipcw_w_4yr"].to_numpy(),
                df_ev["household_id"].to_numpy(),
                seed=seed,
            )
            predictions_store[ds_key][f"{base_col}_Recalibrated"] = rec_b

    # Paired household-cluster bootstrap Delta-AUROC tests for ALL 6 ML models vs 3-var & 5-var baselines
    all_model_delta_comparisons: dict[str, dict[str, Any]] = {}
    for ds_key, _, df_ev in eval_sets:
        all_model_delta_comparisons[ds_key] = {}
        y_e = df_ev["y_4yr"].to_numpy()
        w_e = df_ev["ipcw_w_4yr"].to_numpy()
        c_e = df_ev["household_id"].to_numpy()
        p_3v = predictions_store[ds_key]["Simple_Clinical_Baseline"]
        p_5v = predictions_store[ds_key]["Enriched_5Var_Baseline"]
        for mname in candidates.keys():
            pm = predictions_store[ds_key][mname]
            all_model_delta_comparisons[ds_key][mname] = {
                "vs_Simple_3Var": paired_cluster_bootstrap_delta_auc(y_e, pm, p_3v, w_e, c_e, n_boot=800, seed=seed),
                "vs_Enriched_5Var": paired_cluster_bootstrap_delta_auc(y_e, pm, p_5v, w_e, c_e, n_boot=800, seed=seed),
            }
    delta_comparisons = {ds_key: all_model_delta_comparisons[ds_key][best_model_name] for ds_key in ["charls_test", "hrs", "elsa"]}

    # 4. Dual-Protocol External Logistic Recalibration of Best Model in HRS & ELSA
    recal_params_all: dict[str, dict[str, Any]] = {"charls": {"recal_intercept_alpha": 0.0, "recal_slope_beta": 1.0}}
    for ds_key, cname, df_ev in [("hrs", "USA", df_hrs), ("elsa", "England", df_elsa)]:
        raw_prob = predictions_store[ds_key][best_model_name]
        y_e = df_ev["y_4yr"].to_numpy()
        w_e = df_ev["ipcw_w_4yr"].to_numpy()
        c_e = df_ev["household_id"].to_numpy()

        # Protocol A: 5-Fold Household-Grouped OOF IPCW Recalibration
        recal_prob, rparams = ipcw_oof_logistic_recalibrate(y_e, raw_prob, w_e, c_e, seed=seed)
        predictions_store[ds_key][f"{best_model_name}_Recalibrated"] = recal_prob
        metrics_oof = cluster_bootstrap_ipcw_metrics(
            y_e, recal_prob, w_e, c_e, locked_threshold=locked_public_thr, n_boot=n_boot, seed=seed
        )
        perf_rows.append(
            {
                "Model": f"{best_model_name} (5-Fold OOF Recalibrated)",
                "Cohort_Evaluation": f"{ds_key.upper()} External Post-Recalibration (5-Fold OOF, {cname}, n={len(df_ev):,})",
                "CV_Train_AUROC": round(best_cv_auc, 3),
                **metrics_oof,
            }
        )

        # Protocol B: Strict 50:50 Stratified Household-Grouped Out-of-Sample Recalibration
        sp_res = ipcw_split_50_50_logistic_recalibrate(
            y_e,
            raw_prob,
            df_ev["time_years"].to_numpy(dtype=float),
            df_ev["event_status"].to_numpy(dtype=int),
            c_e,
            tau=tau,
            seed=seed,
        )
        m_sp_pre = cluster_bootstrap_ipcw_metrics(
            sp_res["y_eval"],
            sp_res["prob_eval_pre"],
            sp_res["w_eval"],
            sp_res["clusters_eval"],
            locked_threshold=locked_public_thr,
            n_boot=n_boot,
            seed=seed,
        )
        m_sp_post = cluster_bootstrap_ipcw_metrics(
            sp_res["y_eval"],
            sp_res["prob_eval_post"],
            sp_res["w_eval"],
            sp_res["clusters_eval"],
            locked_threshold=locked_public_thr,
            n_boot=n_boot,
            seed=seed,
        )
        perf_rows.append(
            {
                "Model": f"{best_model_name} (50% Split Pre-Recalibration)",
                "Cohort_Evaluation": f"{ds_key.upper()} External 50% Eval Split Pre-Recalibration ({cname}, n={sp_res['n_eval']:,})",
                "CV_Train_AUROC": round(best_cv_auc, 3),
                **m_sp_pre,
            }
        )
        perf_rows.append(
            {
                "Model": f"{best_model_name} (50% Split Post-Recalibration)",
                "Cohort_Evaluation": f"{ds_key.upper()} External 50% Eval Split Post-Recalibration ({cname}, n={sp_res['n_eval']:,})",
                "CV_Train_AUROC": round(best_cv_auc, 3),
                **m_sp_post,
            }
        )
        recal_params_all[ds_key] = {
            **rparams,
            "split_50_50_n_fit": sp_res["n_fit"],
            "split_50_50_events_fit": sp_res["events_fit"],
            "split_50_50_n_eval": sp_res["n_eval"],
            "split_50_50_events_eval": sp_res["events_eval"],
            "split_50_50_alpha": sp_res["split_alpha"],
            "split_50_50_beta": sp_res["split_beta"],
        }

    pd.DataFrame(perf_rows).to_csv(tab_dir / "Table2_Model_Performance_3Cohorts.csv", index=False, encoding="utf-8-sig")

    # 5. Export Table S4 & verify 0 post-imputation handgrip inconsistencies
    best_pipe = fitted_pipelines[best_model_name]
    grip_checks = verify_post_imputation_grip_consistency(
        best_pipe.named_steps["prep"],
        {"charls_train": train_df, "charls_test": test_df, "hrs": df_hrs, "elsa": df_elsa},
        feature_cols,
    )
    assert all(v == 0 for v in grip_checks.values()), f"Grip inconsistencies found: {grip_checks}"
    s4_meta = export_table_s4_coefficients(fitted_pipelines["Logistic_Regression"], train_df, cont_cols, bin_cols, tab_dir)
    # Also export Logistic_Regression coefficients if best_model_name happens not to be Logistic_Regression
    best_l2_C = float(selected_hyperparams["Logistic_Regression"]["best_params"]["clf__C"])

    # 6. Comprehensive v4.0 Sensitivity & Competing-Risk Suite (Table 3)
    sub_rows: list[dict[str, Any]] = []

    def append_t3(
        cat: str,
        cohort: str,
        label: str,
        y_arr: np.ndarray,
        p_arr: np.ndarray,
        w_arr: np.ndarray,
        c_arr: np.ndarray,
        n_total: int,
        n_deaths: int | str = "-",
        n_boot_s: int = 300,
    ) -> None:
        m_v = np.isfinite(y_arr) & (w_arr > 0)
        if int(m_v.sum()) < 40 or np.nanmin(y_arr[m_v]) == np.nanmax(y_arr[m_v]):
            return
        mm = cluster_bootstrap_ipcw_metrics(y_arr, p_arr, w_arr, c_arr, locked_threshold=locked_public_thr, n_boot=n_boot_s, seed=seed)
        cif_pct = float(np.sum(w_arr[m_v] * y_arr[m_v]) / np.sum(w_arr[m_v]) * 100.0)
        sub_rows.append(
            {
                "Analysis_Category": cat,
                "Cohort": cohort,
                "Stratum_or_Outcome": label,
                "N": int(n_total),
                "Events": int(np.nansum(y_arr[m_v])),
                "IPCW_CIF_Pct": round(cif_pct, 2),
                "Competing_Deaths": n_deaths,
                "AUROC_95CI": mm["AUROC_95CI"],
                "AUPRC_95CI": mm["AUPRC_95CI"],
                "Brier_Score": mm["Brier_Score"],
                "Cal_Intercept": mm["Cal_Intercept"],
                "Cal_Slope": mm["Cal_Slope"],
            }
        )

    # 6A. Subgroups & Entry-Wave / ONS-Linked Mortality Sensitivity
    zero_badl_denominators = {
        "charls_all": int((df_charls["mild_baseline_badl"] == 0).sum()),
        "charls_train": int((train_df["mild_baseline_badl"] == 0).sum()),
        "charls_test": int((test_df["mild_baseline_badl"] == 0).sum()),
        "hrs": int((df_hrs["mild_baseline_badl"] == 0).sum()),
        "elsa": int((df_elsa["mild_baseline_badl"] == 0).sum()),
        "total_3_cohorts": int(
            (df_charls["mild_baseline_badl"] == 0).sum()
            + (df_hrs["mild_baseline_badl"] == 0).sum()
            + (df_elsa["mild_baseline_badl"] == 0).sum()
        ),
        "total_3_eval_sets": int(
            (test_df["mild_baseline_badl"] == 0).sum()
            + (df_hrs["mild_baseline_badl"] == 0).sum()
            + (df_elsa["mild_baseline_badl"] == 0).sum()
        ),
    }

    for ds_name, df_sub, ds_id, prob_key in [
        ("CHARLS Internal Test (China)", test_df, "charls_test", best_model_name),
        ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, "hrs", f"{best_model_name}_Recalibrated"),
        ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, "elsa", f"{best_model_name}_Recalibrated"),
    ]:
        probs = predictions_store[ds_id][prob_key]
        cc_mask = df_sub[feature_cols].notna().all(axis=1).to_numpy()
        strata = [
            ("Strict Zero-Baseline-BADL5 Subset (BADL5 == 0)", (df_sub["mild_baseline_badl"] == 0).to_numpy()),
            ("Complete-Case Subset (Zero Missing Across All 25 Features)", cc_mask),
            ("Fixed 2011/2012 Single-Wave Entry Subset", (df_sub["is_2011_2012_single_wave"] == 1).to_numpy()),
            ("Middle-Aged (50-64 years)", (df_sub["age_years"] < 65).to_numpy()),
            ("Older Adults (>= 65 years)", (df_sub["age_years"] >= 65).to_numpy()),
            ("Female", (df_sub["female"] == 1).to_numpy()),
            ("Male", (df_sub["female"] == 0).to_numpy()),
            ("Low Handgrip Strength Present", (df_sub["low_grip_sarcopenia"] == 1).to_numpy()),
        ]
        if ds_id == "elsa":
            strata.insert(3, ("Wave 4 ONS-Mortality-Linked Subset (2008-2012)", (df_sub["baseline_wave"] == 4).to_numpy()))

        for grp_label, mask in strata:
            if int(mask.sum()) < 40:
                continue
            sub_df_m = df_sub.iloc[np.where(mask)[0]]
            # Recompute stratum-specific KM IPCW weights so stratum censoring is handled accurately
            ys, ws, _ = compute_ipcw_weights_for_subset(
                sub_df_m["time_years"].to_numpy(dtype=float), sub_df_m["event_status"].to_numpy(dtype=int), tau=tau
            )
            n_d = int(((sub_df_m["event_status"] == 2) & (sub_df_m["time_years"] <= tau)).sum())
            append_t3(
                "Subgroup & Entry Sensitivity",
                ds_name,
                grp_label,
                ys,
                probs[mask],
                ws,
                sub_df_m["household_id"].to_numpy(),
                len(sub_df_m),
                n_d,
            )

    # 6B. Measurement-Equivalence Feature-Removal Sensitivities (No-SRH & No-Urinary-Incontinence)
    for drop_feat, s_label in [
        ("poor_or_fair_srh", "24-Feature Model Excluding Self-Rated Health (Scale-Shift Check)"),
        ("urinary_incontinence", "24-Feature Model Excluding Urinary Incontinence"),
    ]:
        bin_24 = [c for c in bin_cols if c != drop_feat]
        f_24 = cont_cols + bin_24
        pipe_24 = Pipeline(
            [
                ("prep", CohortAwarePreprocessor(cont_cols, bin_24, seed=seed, default_region="charls")),
                ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
            ]
        )
        pipe_24.fit(train_df.iloc[m_tr_valid][f_24 + ["cohort"]], y_tr[m_tr_valid].astype(int), clf__sample_weight=w_tr[m_tr_valid])
        for ds_name, df_ev, is_ext in [
            ("CHARLS Internal Test (China)", test_df, False),
            ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
            ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
        ]:
            p_24 = pipe_24.predict_proba(df_ev[f_24 + ["cohort"]])[:, 1]
            y_e = df_ev["y_4yr"].to_numpy()
            w_e = df_ev["ipcw_w_4yr"].to_numpy()
            c_e = df_ev["household_id"].to_numpy()
            if is_ext:
                p_24, _ = ipcw_oof_logistic_recalibrate(y_e, p_24, w_e, c_e, seed=seed)
            n_d = int(((df_ev["event_status"] == 2) & (df_ev["time_years"] <= tau)).sum())
            append_t3("Measurement-Equivalence Sensitivity", ds_name, s_label, y_e, p_24, w_e, c_e, len(df_ev), n_d)

    # 6C. Estimand, Horizon & Competing-Risk Sensitivities
    # (1) Extended Fixed Horizon tau = 4.5 yr (refitted with 4.5y IPCW weights on CHARLS_train)
    y_tr45 = train_df["y_45yr"].to_numpy(dtype=float)
    w_tr45 = train_df["ipcw_w_45yr"].to_numpy(dtype=float)
    m_tr45 = np.isfinite(y_tr45) & (w_tr45 > 0)
    pipe_45 = Pipeline(
        [
            ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
            ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
        ]
    )
    pipe_45.fit(train_df.iloc[m_tr45][x_cols], y_tr45[m_tr45].astype(int), clf__sample_weight=w_tr45[m_tr45])
    for ds_name, df_ev, is_ext in [
        ("CHARLS Internal Test (China)", test_df, False),
        ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
        ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
    ]:
        p45 = pipe_45.predict_proba(df_ev[x_cols])[:, 1]
        y45 = df_ev["y_45yr"].to_numpy()
        w45 = df_ev["ipcw_w_45yr"].to_numpy()
        c_e = df_ev["household_id"].to_numpy()
        if is_ext:
            p45, _ = ipcw_oof_logistic_recalibrate(y45, p45, w45, c_e, seed=seed)
        n_d = int(((df_ev["event_status"] == 2) & (df_ev["time_years"] <= tau_sens)).sum())
        append_t3("Horizon & Competing-Risk Sensitivity", ds_name, "Extended Fixed Horizon (tau = 4.5 years, IPCW)", y45, p45, w45, c_e, len(df_ev), n_d)

    # (2) Midpoint Interval-Censoring Sensitivity at tau = 4.0 yr
    y_trm = train_df["y_4yr_midpoint"].to_numpy(dtype=float)
    w_trm = train_df["ipcw_w_4yr_midpoint"].to_numpy(dtype=float)
    m_trm = np.isfinite(y_trm) & (w_trm > 0)
    pipe_mid = Pipeline(
        [
            ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
            ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
        ]
    )
    pipe_mid.fit(train_df.iloc[m_trm][x_cols], y_trm[m_trm].astype(int), clf__sample_weight=w_trm[m_trm])
    for ds_name, df_ev, is_ext in [
        ("CHARLS Internal Test (China)", test_df, False),
        ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
        ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
    ]:
        pm = pipe_mid.predict_proba(df_ev[x_cols])[:, 1]
        ym = df_ev["y_4yr_midpoint"].to_numpy()
        wm = df_ev["ipcw_w_4yr_midpoint"].to_numpy()
        c_e = df_ev["household_id"].to_numpy()
        if is_ext:
            pm, _ = ipcw_oof_logistic_recalibrate(ym, pm, wm, c_e, seed=seed)
        n_d = int(((df_ev["event_status"] == 2) & (df_ev["time_years_midpoint"] <= tau)).sum())
        append_t3("Horizon & Competing-Risk Sensitivity", ds_name, "Midpoint Interval-Censoring Sensitivity (tau = 4.0 years, IPCW)", ym, pm, wm, c_e, len(df_ev), n_d)

    # (3) Cause-Specific Cox Competing-Risk Model (CSC) Integrated 4.0-Year CIF
    csc_cifs, csc_c_indices = fit_and_predict_cause_specific_cox_cif(
        best_pipe.named_steps["prep"],
        train_df,
        {"CHARLS_Test": test_df, "HRS_USA": df_hrs, "ELSA_England": df_elsa},
        feature_cols,
        tau=tau,
    )
    csc_summary: dict[str, Any] = {**csc_c_indices}
    for key, ds_name, df_ev, is_ext in [
        ("CHARLS_Test", "CHARLS Internal Test (China)", test_df, False),
        ("HRS_USA", "HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
        ("ELSA_England", "ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
    ]:
        p_csc_raw = csc_cifs[key]
        y_e = df_ev["y_4yr"].to_numpy()
        w_e = df_ev["ipcw_w_4yr"].to_numpy()
        c_e = df_ev["household_id"].to_numpy()
        m_raw = ipcw_point_metrics(y_e, p_csc_raw, w_e, locked_threshold=locked_public_thr)
        csc_summary[f"CSC_4yr_Raw_AUROC_{key}"] = round(m_raw["AUROC"], 3)
        csc_summary[f"CSC_4yr_Raw_Brier_{key}"] = round(m_raw["Brier_Score"], 4)
        p_csc_eval = p_csc_raw
        if is_ext:
            p_csc_eval, _ = ipcw_oof_logistic_recalibrate(y_e, p_csc_raw, w_e, c_e, seed=seed)
        n_d = int(((df_ev["event_status"] == 2) & (df_ev["time_years"] <= tau)).sum())
        append_t3(
            "Horizon & Competing-Risk Sensitivity",
            ds_name,
            "Cause-Specific Cox Competing-Risk Integrated 4.0-Yr CIF",
            y_e,
            p_csc_eval,
            w_e,
            c_e,
            len(df_ev),
            n_d,
        )

    # (4) Legacy 2-Wave Binary Common 5-Item BADL & Cohort-Specific 6-Item BADL Sensitivity
    for leg_col, leg_label in [
        ("legacy_2w_badl5", "Legacy 2-Wave Binary Outcome (Common 5-Item BADL >= 2)"),
        ("legacy_2w_badl6", "Legacy 2-Wave Binary Outcome (Cohort-Specific 6-Item BADL >= 2)"),
    ]:
        tr_leg = train_df[train_df[leg_col].notna()].copy()
        pipe_leg = Pipeline(
            [
                ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
                ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
            ]
        )
        pipe_leg.fit(tr_leg[x_cols], tr_leg[leg_col].astype(int).to_numpy())
        for ds_name, df_ev, is_ext in [
            ("CHARLS Internal Test (China)", test_df, False),
            ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
            ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
        ]:
            ev_leg = df_ev[df_ev[leg_col].notna()].copy()
            y_l = ev_leg[leg_col].to_numpy(dtype=float)
            w_l = np.ones(len(ev_leg), dtype=float)
            c_l = ev_leg["household_id"].to_numpy()
            p_l = pipe_leg.predict_proba(ev_leg[x_cols])[:, 1]
            if is_ext:
                p_l, _ = ipcw_oof_logistic_recalibrate(y_l, p_l, w_l, c_l, seed=seed)
            append_t3("Legacy 2-Wave Outcome Comparison", ds_name, leg_label, y_l, p_l, w_l, c_l, len(ev_leg), "-")

    # (5) Secondary 4-Year Severity Thresholds (Severe BADL >= 3; Any BADL >= 1 among baseline 0-BADL)
    y_tr_s3, w_tr_s3, _ = compute_ipcw_weights_for_subset(
        train_df["time_years_sev3"].to_numpy(dtype=float), train_df["event_status_sev3"].to_numpy(dtype=int), tau=tau
    )
    m_s3 = np.isfinite(y_tr_s3) & (w_tr_s3 > 0)
    sev3_pipe = Pipeline(
        [
            ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
            ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
        ]
    )
    sev3_pipe.fit(train_df.iloc[m_s3][x_cols], y_tr_s3[m_s3].astype(int), clf__sample_weight=w_tr_s3[m_s3])
    for ds_name, df_ev, is_ext in [
        ("CHARLS Internal Test (China)", test_df, False),
        ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
        ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
    ]:
        ys3, ws3, _ = compute_ipcw_weights_for_subset(
            df_ev["time_years_sev3"].to_numpy(dtype=float), df_ev["event_status_sev3"].to_numpy(dtype=int), tau=tau
        )
        ps3 = sev3_pipe.predict_proba(df_ev[x_cols])[:, 1]
        if is_ext:
            ps3, _ = ipcw_oof_logistic_recalibrate(ys3, ps3, ws3, df_ev["household_id"].to_numpy(), seed=seed)
        n_d = int(((df_ev["event_status_sev3"] == 2) & (df_ev["time_years_sev3"] <= tau)).sum())
        append_t3("Secondary 4-Year Severity", ds_name, "4-Yr Incident Severe Functional Collapse (BADL5 >= 3 items)", ys3, ps3, ws3, df_ev["household_id"].to_numpy(), len(df_ev), n_d)

    bin_no_badl = [c for c in bin_cols if c != "mild_baseline_badl"]
    any_cols = cont_cols + bin_no_badl
    tr0 = train_df[train_df["mild_baseline_badl"] == 0].copy()
    y_tr_a1, w_tr_a1, _ = compute_ipcw_weights_for_subset(
        tr0["time_years_any1"].to_numpy(dtype=float), tr0["event_status_any1"].to_numpy(dtype=int), tau=tau
    )
    m_a1 = np.isfinite(y_tr_a1) & (w_tr_a1 > 0)
    any_pipe = Pipeline(
        [
            ("prep", CohortAwarePreprocessor(cont_cols, bin_no_badl, seed=seed, default_region="charls")),
            ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
        ]
    )
    any_pipe.fit(tr0.iloc[m_a1][any_cols + ["cohort"]], y_tr_a1[m_a1].astype(int), clf__sample_weight=w_tr_a1[m_a1])
    for ds_name, df_ev, is_ext in [
        ("CHARLS Internal Test (China)", test_df, False),
        ("HRS External (USA, 5-Fold OOF Recalibrated)", df_hrs, True),
        ("ELSA External (England, 5-Fold OOF Recalibrated)", df_elsa, True),
    ]:
        ev0 = df_ev[df_ev["mild_baseline_badl"] == 0].copy()
        ya1, wa1, _ = compute_ipcw_weights_for_subset(
            ev0["time_years_any1"].to_numpy(dtype=float), ev0["event_status_any1"].to_numpy(dtype=int), tau=tau
        )
        pa1 = any_pipe.predict_proba(ev0[any_cols + ["cohort"]])[:, 1]
        if is_ext:
            pa1, _ = ipcw_oof_logistic_recalibrate(ya1, pa1, wa1, ev0["household_id"].to_numpy(), seed=seed)
        n_d = int(((ev0["event_status_any1"] == 2) & (ev0["time_years_any1"] <= tau)).sum())
        append_t3("Secondary 4-Year Severity", ds_name, "4-Yr Incident Any BADL (>= 1 item, Baseline BADL5 == 0)", ya1, pa1, wa1, ev0["household_id"].to_numpy(), len(ev0), n_d)

    # 6D. Same-Sample, Same-Penalty Venous Blood Biomarker Incremental Tests (CHARLS All-Blood & Fasting-Only)
    bio_cols = ["bl_crp", "bl_hbalc", "bl_hgb", "bl_cysc"]
    tr_b = train_df[train_df[bio_cols].notna().any(axis=1)].copy()
    te_b = test_df[test_df[bio_cols].notna().any(axis=1)].copy()
    all_b = df_charls[df_charls[bio_cols].notna().any(axis=1)]
    blood_meta: dict[str, Any] = {
        "n_total_blood": int(len(all_b)),
        "n_train_blood": int(len(tr_b)),
        "n_test_blood": int(len(te_b)),
        "n_fasting_yes": int((all_b["bl_fasting"] == 1).sum()),
        "n_fasting_no": int((all_b["bl_fasting"] == 2).sum()),
        "n_fasting_missing": int(all_b["bl_fasting"].isna().sum()),
        "bl_hgb_unit": "g/dL",
        "bl_hgb_median_g_dL": round(float(all_b["bl_hgb"].median()), 2),
        "penalty_used": f"Identical L2 LogisticRegression(C={best_l2_C})",
    }

    blood_delta_test: dict[str, Any] = {}
    blood_fasting_delta_test: dict[str, Any] = {}

    for sub_tag, tr_sub, te_sub, cat_lbl in [
        ("all_blood", tr_b, te_b, "Venous Blood Biomarker Sub-cohort (All Assayed, Same-Sample L2)"),
        (
            "fasting_only",
            tr_b[tr_b["bl_fasting"] == 1].copy(),
            te_b[te_b["bl_fasting"] == 1].copy(),
            "Venous Blood Biomarker Sub-cohort (Confirmed Fasting-Only, Same-Sample L2)",
        ),
    ]:
        if len(tr_sub) < 300 or len(te_sub) < 100:
            continue
        yb_tr, wb_tr, _ = compute_ipcw_weights_for_subset(
            tr_sub["time_years"].to_numpy(dtype=float), tr_sub["event_status"].to_numpy(dtype=int), tau=tau
        )
        yb_te, wb_te, _ = compute_ipcw_weights_for_subset(
            te_sub["time_years"].to_numpy(dtype=float), te_sub["event_status"].to_numpy(dtype=int), tau=tau
        )
        mb_tr = np.isfinite(yb_tr) & (wb_tr > 0)

        pipe_25_same = Pipeline(
            [
                ("prep", CohortAwarePreprocessor(cont_cols, bin_cols, seed=seed, default_region="charls")),
                ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
            ]
        )
        pipe_25_same.fit(tr_sub.iloc[mb_tr][x_cols], yb_tr[mb_tr].astype(int), clf__sample_weight=wb_tr[mb_tr])

        pipe_29_same = Pipeline(
            [
                ("prep", CohortAwarePreprocessor(cont_cols + bio_cols, bin_cols, seed=seed, default_region="charls")),
                ("clf", LogisticRegression(C=best_l2_C, max_iter=1200, random_state=seed)),
            ]
        )
        pipe_29_same.fit(
            tr_sub.iloc[mb_tr][feature_cols + bio_cols + ["cohort"]],
            yb_tr[mb_tr].astype(int),
            clf__sample_weight=wb_tr[mb_tr],
        )

        p25 = pipe_25_same.predict_proba(te_sub[x_cols])[:, 1]
        p29 = pipe_29_same.predict_proba(te_sub[feature_cols + bio_cols + ["cohort"]])[:, 1]
        d_res = paired_cluster_bootstrap_delta_auc(
            yb_te, p29, p25, wb_te, te_sub["household_id"].to_numpy(), n_boot=800, seed=seed
        )
        if sub_tag == "all_blood":
            blood_delta_test = d_res
        else:
            blood_fasting_delta_test = {
                "n_train": int(len(tr_sub)),
                "n_test": int(len(te_sub)),
                **d_res,
            }
        n_d = int(((te_sub["event_status"] == 2) & (te_sub["time_years"] <= tau)).sum())
        append_t3(
            cat_lbl,
            f"CHARLS Blood Test ({sub_tag})",
            "Core Non-Invasive Model (25 features, Same-Sample L2)",
            yb_te,
            p25,
            wb_te,
            te_sub["household_id"].to_numpy(),
            len(te_sub),
            n_d,
        )
        append_t3(
            cat_lbl,
            f"CHARLS Blood Test ({sub_tag})",
            "Core + Venous Blood Biomarkers (29 features: +CRP, HbA1c, Hgb [g/dL], Cystatin C)",
            yb_te,
            p29,
            wb_te,
            te_sub["household_id"].to_numpy(),
            len(te_sub),
            n_d,
        )

    pd.DataFrame(sub_rows).to_csv(tab_dir / "Table3_Subgroup_Sensitivity_Analysis.csv", index=False, encoding="utf-8-sig")

    # 7. Save predictions & splits (strictly keyed by participant_id and household_id)
    for ds_key, pdict in predictions_store.items():
        pd.DataFrame(pdict).to_parquet(pred_dir / f"preds_{ds_key}.parquet", index=False)

    train_df.to_parquet(proc_dir / "charls_train_split.parquet", index=False)
    test_df.to_parquet(proc_dir / "charls_test_split.parquet", index=False)

    pkg_versions = {}
    for pkg in ["scikit-learn", "xgboost", "lightgbm", "lifelines", "shap", "pandas", "numpy", "scipy", "matplotlib"]:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkg_versions[pkg] = "unknown"

    bundle = {
        "version": cfg["project"]["version"],
        "best_model_name": best_model_name,
        "best_cv_auc": round(best_cv_auc, 4),
        "best_tree_name": best_tree_name,
        "best_tree_cv_auc": round(best_tree_cv_auc, 4),
        "pipeline": best_pipe,
        "best_tree_pipeline": fitted_pipelines[best_tree_name],
        "logistic_baseline": fitted_pipelines["Logistic_Regression"],
        "cont_cols": cont_cols,
        "bin_cols": bin_cols,
        "feature_cols": feature_cols,
        "recalibration_params": recal_params_all,
        "locked_public_threshold": locked_public_thr,
        "locked_train_youden_threshold": round(locked_youden_thr, 4),
        "csc_competing_risk_summary": csc_summary,
    }
    joblib.dump(bundle, mod_dir / "best_spine_fall_fx_model_bundle.joblib")

    meta_out = {
        "version": cfg["project"]["version"],
        "fixed_horizon_years": tau,
        "n_charls_train": int(len(train_df)),
        "n_charls_test": int(len(test_df)),
        "shared_households_train_test": int(shared_hh),
        "n_hrs": int(len(df_hrs)),
        "n_elsa": int(len(df_elsa)),
        "n_total": int(len(df_charls) + len(df_hrs) + len(df_elsa)),
        "best_model_name": best_model_name,
        "best_cv_auc": round(best_cv_auc, 4),
        "best_tree_name": best_tree_name,
        "best_tree_cv_auc": round(best_tree_cv_auc, 4),
        "locked_public_threshold": locked_public_thr,
        "locked_train_youden_threshold": round(locked_youden_thr, 4),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "actual_mice_iters": s4_meta["actual_mice_iters"],
        "post_imputation_grip_inconsistencies": grip_checks,
        "zero_badl_denominators": zero_badl_denominators,
        "selected_hyperparams": selected_hyperparams,
        "recalibration_params": recal_params_all,
        "delta_auroc_comparisons": delta_comparisons,
        "all_model_delta_comparisons": all_model_delta_comparisons,
        "blood_biomarker_metadata": blood_meta,
        "blood_biomarker_delta_test": blood_delta_test,
        "blood_fasting_delta_test": blood_fasting_delta_test,
        "csc_competing_risk_summary": csc_summary,
        "intercept_beta0": s4_meta["intercept_beta0"],
        "package_versions": pkg_versions,
    }
    with open(mod_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    print(
        f"\nv4.0 IPCW 4-year training, dual recalibration & sensitivity suite completed!\n"
        f"  Split: CHARLS train={len(train_df):,} / test={len(test_df):,} (shared_hh={shared_hh}) | HRS={len(df_hrs):,} | ELSA={len(df_elsa):,}\n"
        f"  Best model: {best_model_name} (IPCW 5-fold CV AUROC = {best_cv_auc:.4f}) | Best tree: {best_tree_name} ({best_tree_cv_auc:.4f})\n"
        f"  Post-imputation grip inconsistencies: {grip_checks}\n"
        f"  Locked CHARLS-train OOF Youden thr: {locked_youden_thr:.4f} | Public screening thr: {locked_public_thr:.2f}\n"
        f"  Delta-AUROC (best vs baselines): {json.dumps(delta_comparisons)}\n"
        f"  Blood biomarker (all): {json.dumps(blood_delta_test)}\n"
        f"  Blood biomarker (fasting): {json.dumps(blood_fasting_delta_test)}\n"
        f"  CSC Competing-Risk Summary: {json.dumps(csc_summary)}"
    )


if __name__ == "__main__":
    main()
