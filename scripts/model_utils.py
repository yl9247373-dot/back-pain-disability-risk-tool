"""
Shared Biostatistical Utilities (v4.0 — Fixed 4-Year Competing-Risk IPCW & Cluster Bootstrap):
Used identically across train_validate_recalibrate.py, public_health_extensions.py,
plot_publication_figures.py, plot_public_health_figures.py, and app_streamlit_calculator.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

STUDY_SEED = 20261128

CONT_COLS = [
    "age_years",
    "bmi_kg_m2",
    "max_grip_kg",
    "cesd_prop",
    "episodic_memory_prop",
    "comorbidity_count",
    "baseline_iadl_count",
]

BIN_COLS = [
    "female",
    "unmarried_or_widowed",
    "living_alone",
    "edu_tier",
    "mild_baseline_badl",
    "low_grip_sarcopenia",
    "difficulty_stooping",
    "difficulty_chair_rise",
    "difficulty_lifting",
    "difficulty_climbing",
    "difficulty_walking_100m",
    "difficulty_arm_reach",
    "difficulty_coin_pickup",
    "urinary_incontinence",
    "arthritis",
    "poor_or_fair_srh",
    "vision_impairment",
    "hearing_impairment",
]

ALL_FEATURES = CONT_COLS + BIN_COLS


def clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


class CohortAwarePreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-free preprocessing pipeline that:
      1. Imputes continuous predictors via IterativeImputer (MICE, max_iter=12) fitted ONLY on training split
         and standardizes them with StandardScaler.
      2. Imputes binary/ordinal predictors (EXCEPT low_grip_sarcopenia) via training-set mode.
      3. Dynamically derives low_grip_sarcopenia AFTER imputing max_grip_kg & female using ethnic cutoffs
         (AWGS 2019: <28M/<18F for China; EWGSOP2: <27M/<16F for USA/England), guaranteeing ZERO
         inconsistencies between imputed handgrip strength and low handgrip classification.
    """

    def __init__(
        self,
        cont_cols: list[str],
        bin_cols: list[str],
        seed: int = STUDY_SEED,
        default_region: str = "charls",
    ) -> None:
        self.cont_cols = list(cont_cols)
        self.bin_cols = list(bin_cols)
        self.seed = seed
        self.default_region = default_region

    def fit(self, X: pd.DataFrame, y: Any = None, sample_weight: Any = None) -> "CohortAwarePreprocessor":
        self.has_low_grip_ = "low_grip_sarcopenia" in self.bin_cols
        self.non_derived_bin_cols_ = [c for c in self.bin_cols if c != "low_grip_sarcopenia"]
        self.feature_names_out_ = self.cont_cols + self.bin_cols

        self.cont_imputer_ = IterativeImputer(max_iter=12, random_state=self.seed)
        self.cont_scaler_ = StandardScaler()
        if self.cont_cols:
            Xc_imp = self.cont_imputer_.fit_transform(X[self.cont_cols].to_numpy(dtype=float))
            self.cont_scaler_.fit(Xc_imp)
            self.actual_mice_iters_ = int(getattr(self.cont_imputer_, "n_iter_", 1))
        else:
            self.actual_mice_iters_ = 0

        self.bin_imputer_ = SimpleImputer(strategy="most_frequent")
        if self.non_derived_bin_cols_:
            self.bin_imputer_.fit(X[self.non_derived_bin_cols_].to_numpy(dtype=float))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        if self.cont_cols:
            Xc_raw = X[self.cont_cols].to_numpy(dtype=float)
            Xc_imp = self.cont_imputer_.transform(Xc_raw)
            Xc_std = self.cont_scaler_.transform(Xc_imp)
        else:
            Xc_imp = np.empty((n, 0), dtype=float)
            Xc_std = np.empty((n, 0), dtype=float)

        if self.non_derived_bin_cols_:
            Xb_non = self.bin_imputer_.transform(X[self.non_derived_bin_cols_].to_numpy(dtype=float))
        else:
            Xb_non = np.empty((n, 0), dtype=float)

        # Assemble binary columns in exact self.bin_cols order, deriving low_grip_sarcopenia post-imputation
        if self.has_low_grip_:
            if "max_grip_kg" in self.cont_cols:
                grip_imp = Xc_imp[:, self.cont_cols.index("max_grip_kg")]
            else:
                grip_imp = pd.to_numeric(X["max_grip_kg"], errors="coerce").to_numpy(dtype=float)
            if "female" in self.non_derived_bin_cols_:
                fem_imp = Xb_non[:, self.non_derived_bin_cols_.index("female")]
            elif "female" in X.columns:
                fem_imp = pd.to_numeric(X["female"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
            else:
                fem_imp = np.ones(n, dtype=float)

            if "cohort" in X.columns:
                is_cn = (X["cohort"].astype(str).str.lower() == "charls").to_numpy()
            else:
                is_cn = np.full(n, self.default_region == "charls", dtype=bool)
            cut_m = np.where(is_cn, 28.0, 27.0)
            cut_f = np.where(is_cn, 18.0, 16.0)
            cut = np.where(fem_imp >= 0.5, cut_f, cut_m)
            low_grip_derived = (grip_imp < cut).astype(float)

            b_cols_out = []
            non_ptr = 0
            for col in self.bin_cols:
                if col == "low_grip_sarcopenia":
                    b_cols_out.append(low_grip_derived.reshape(-1, 1))
                else:
                    b_cols_out.append(Xb_non[:, non_ptr : non_ptr + 1])
                    non_ptr += 1
            Xb_out = np.hstack(b_cols_out)
        else:
            Xb_out = Xb_non

        return np.hstack([Xc_std, Xb_out])


def compute_ipcw_weights_for_subset(
    times: np.ndarray, status: np.ndarray, tau: float = 4.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute subset-specific KM censoring survival G(t) and IPCW weights for fixed horizon tau:
      - status == 1 and time <= tau: Y=1, w=1/G(time-)
      - status == 2 and time <= tau: Y=0, w=1/G(time-)  (competing death)
      - time > tau:                  Y=0, w=1/G(tau)
      - status == 0 and time <= tau: Y=NaN, w=0        (right-censored before tau)
    """
    t = np.asarray(times, dtype=float)
    st = np.asarray(status, dtype=int)
    n = len(t)
    order = np.argsort(t)
    t_s, st_s = t[order], st[order]
    uniq_cens = np.unique(t_s[st_s == 0])

    s_val = 1.0
    kt = [0.0]
    kg = [1.0]
    for ut in uniq_cens:
        at_risk = int(np.sum(t_s >= ut))
        d_c = int(np.sum((t_s == ut) & (st_s == 0)))
        if at_risk > 0:
            s_val *= 1.0 - d_c / at_risk
        kt.append(float(ut))
        kg.append(float(s_val))
    kt_arr = np.asarray(kt)
    kg_arr = np.asarray(kg)

    def eval_g(q: float) -> float:
        idx = int(np.searchsorted(kt_arr, q, side="right")) - 1
        return float(kg_arr[max(0, idx)])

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
    return y_tau, w_tau, float(eval_g(tau))


def ipcw_calibration_intercept_slope(
    y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None
) -> tuple[float, float]:
    """Weighted calibration-in-the-large intercept (offset slope=1) and calibration slope."""
    y_a = np.asarray(y, dtype=float)
    p_a = clip_prob(p)
    if w is None:
        w_a = np.ones(len(y_a), dtype=float)
    else:
        w_a = np.asarray(w, dtype=float)
    m = np.isfinite(y_a) & (w_a > 0)
    y_m, p_m, w_m = y_a[m], p_a[m], w_a[m]
    lp = logit(p_m)

    # Calibration slope via weighted unpenalized logistic regression
    clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    clf.fit(lp.reshape(-1, 1), y_m.astype(int), sample_weight=w_m)
    slope = float(clf.coef_[0, 0])

    # Calibration-in-the-large intercept (fixed slope = 1) via Newton-Raphson
    alpha = 0.0
    for _ in range(35):
        mu = expit(alpha + lp)
        grad = float(np.sum(w_m * (y_m - mu)))
        hess = float(np.sum(w_m * mu * (1.0 - mu))) + 1e-9
        step = grad / hess
        alpha += step
        if abs(step) < 1e-7:
            break
    return float(alpha), slope


def ipcw_point_metrics(
    y: np.ndarray,
    p: np.ndarray,
    w: np.ndarray | None = None,
    locked_threshold: float = 0.20,
) -> dict[str, float]:
    y_a = np.asarray(y, dtype=float)
    p_a = clip_prob(p)
    w_a = np.ones(len(y_a), dtype=float) if w is None else np.asarray(w, dtype=float)
    m = np.isfinite(y_a) & (w_a > 0)
    y_m, p_m, w_m = y_a[m].astype(int), p_a[m], w_a[m]

    auc = float(roc_auc_score(y_m, p_m, sample_weight=w_m))
    auprc = float(average_precision_score(y_m, p_m, sample_weight=w_m))
    brier = float(brier_score_loss(y_m, p_m, sample_weight=w_m))
    cal_int, cal_slp = ipcw_calibration_intercept_slope(y_m, p_m, w_m)

    pred_pos = (p_m >= locked_threshold).astype(int)
    tp = float(np.sum(w_m[(pred_pos == 1) & (y_m == 1)]))
    fn = float(np.sum(w_m[(pred_pos == 0) & (y_m == 1)]))
    fp = float(np.sum(w_m[(pred_pos == 1) & (y_m == 0)]))
    tn = float(np.sum(w_m[(pred_pos == 0) & (y_m == 0)]))
    sens = tp / max(tp + fn, 1e-9)
    spec = tn / max(tn + fp, 1e-9)
    return {
        "AUROC": auc,
        "AUPRC": auprc,
        "Brier_Score": brier,
        "Cal_Intercept": cal_int,
        "Cal_Slope": cal_slp,
        "Sensitivity": sens,
        "Specificity": spec,
    }


def cluster_bootstrap_ipcw_metrics(
    y: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray,
    locked_threshold: float = 0.20,
    n_boot: int = 500,
    seed: int = STUDY_SEED,
) -> dict[str, Any]:
    """Household-cluster nonparametric bootstrap for IPCW AUROC, AUPRC, Brier, calibration intercept/slope."""
    y_a = np.asarray(y, dtype=float)
    p_a = clip_prob(p)
    w_a = np.asarray(w, dtype=float)
    c_a = np.asarray(clusters, dtype=str)
    m = np.isfinite(y_a) & (w_a > 0)
    y_m, p_m, w_m, c_m = y_a[m].astype(int), p_a[m], w_a[m], c_a[m]

    pt = ipcw_point_metrics(y_m, p_m, w_m, locked_threshold=locked_threshold)

    # Group indices by cluster for fast vectorized household-cluster resampling
    _, inv = np.unique(c_m, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cl_to_idx: list[np.ndarray] = [np.where(inv == g)[0] for g in range(n_cl)]

    rng = np.random.default_rng(seed)
    aucs, auprcs, briers = [], [], []
    for _ in range(n_boot):
        draw_cl = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_to_idx[g] for g in draw_cl])
        yb = y_m[idx]
        if yb.min() == yb.max():
            continue
        pb, wb = p_m[idx], w_m[idx]
        aucs.append(float(roc_auc_score(yb, pb, sample_weight=wb)))
        auprcs.append(float(average_precision_score(yb, pb, sample_weight=wb)))
        briers.append(float(brier_score_loss(yb, pb, sample_weight=wb)))

    a_lo, a_hi = np.percentile(aucs, [2.5, 97.5])
    pr_lo, pr_hi = np.percentile(auprcs, [2.5, 97.5])
    br_lo, br_hi = np.percentile(briers, [2.5, 97.5])

    return {
        "AUROC": round(pt["AUROC"], 3),
        "AUROC_95CI": f"{pt['AUROC']:.3f} ({a_lo:.3f}-{a_hi:.3f})",
        "AUPRC": round(pt["AUPRC"], 3),
        "AUPRC_95CI": f"{pt['AUPRC']:.3f} ({pr_lo:.3f}-{pr_hi:.3f})",
        "Brier_Score": round(pt["Brier_Score"], 4),
        "Brier_95CI": f"{pt['Brier_Score']:.4f} ({br_lo:.4f}-{br_hi:.4f})",
        "Cal_Intercept": round(pt["Cal_Intercept"], 3),
        "Cal_Slope": round(pt["Cal_Slope"], 3),
        "Locked_Threshold": round(locked_threshold, 3),
        "Sensitivity": round(pt["Sensitivity"], 3),
        "Specificity": round(pt["Specificity"], 3),
    }


def paired_cluster_bootstrap_delta_auc(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 800,
    seed: int = STUDY_SEED,
) -> dict[str, Any]:
    y_a = np.asarray(y, dtype=float)
    pa = clip_prob(p_a)
    pb = clip_prob(p_b)
    w_a = np.asarray(w, dtype=float)
    c_a = np.asarray(clusters, dtype=str)
    m = np.isfinite(y_a) & (w_a > 0)
    y_m, pa_m, pb_m, w_m, c_m = y_a[m].astype(int), pa[m], pb[m], w_a[m], c_a[m]

    pt = float(roc_auc_score(y_m, pa_m, sample_weight=w_m) - roc_auc_score(y_m, pb_m, sample_weight=w_m))
    _, inv = np.unique(c_m, return_inverse=True)
    n_cl = int(inv.max()) + 1
    cl_to_idx = [np.where(inv == g)[0] for g in range(n_cl)]

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        draw_cl = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_to_idx[g] for g in draw_cl])
        yb = y_m[idx]
        if yb.min() == yb.max():
            continue
        wb = w_m[idx]
        deltas.append(float(roc_auc_score(yb, pa_m[idx], sample_weight=wb) - roc_auc_score(yb, pb_m[idx], sample_weight=wb)))
    arr = np.asarray(deltas)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    se = float(np.std(arr, ddof=1))
    pval = float(2.0 * (1.0 - norm.cdf(abs(pt) / max(se, 1e-9))))
    return {
        "delta_auroc": round(pt, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "delta_95ci": f"{pt:+.3f} ({lo:+.3f} to {hi:+.3f})",
        "p_value_raw": round(pval, 6),
        "p_value": "<0.001" if pval < 0.001 else f"{pval:.3f}",
    }


def ipcw_oof_logistic_recalibrate(
    y: np.ndarray,
    p_raw: np.ndarray,
    w: np.ndarray,
    clusters: np.ndarray,
    seed: int = STUDY_SEED,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Household-grouped 5-fold out-of-fold IPCW logistic recalibration (Protocol A).
    Applies each fold's fitted (alpha, beta) to held-out fold rows (including censored rows so full-cohort
    arrays remain aligned by participant_id), plus fits full-cohort deployment (alpha, beta).
    """
    y_a = np.asarray(y, dtype=float)
    p_a = clip_prob(p_raw)
    w_a = np.asarray(w, dtype=float)
    c_a = np.asarray(clusters, dtype=str)
    lp = logit(p_a)

    valid = np.isfinite(y_a) & (w_a > 0)
    y_v = y_a[valid].astype(int)
    lp_v = lp[valid].reshape(-1, 1)
    w_v = w_a[valid]
    c_v = c_a[valid]

    # Full-cohort deployment parameters
    full_clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    full_clf.fit(lp_v, y_v, sample_weight=w_v)
    alpha_full = float(full_clf.intercept_[0])
    beta_full = float(full_clf.coef_[0, 0])

    # Default to full deployment recalibration for rows censored before tau (they have w=0 in evaluation),
    # and strictly OOF recalibration for every uncensored row (w > 0)
    p_oof = expit(alpha_full + beta_full * lp)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    valid_indices = np.where(valid)[0]
    for tr_i, te_i in sgkf.split(lp_v, y_v, groups=c_v):
        fold_clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
        fold_clf.fit(lp_v[tr_i], y_v[tr_i], sample_weight=w_v[tr_i])
        a_f = float(fold_clf.intercept_[0])
        b_f = float(fold_clf.coef_[0, 0])
        p_oof[valid_indices[te_i]] = expit(a_f + b_f * lp_v[te_i, 0])

    return p_oof, {
        "recal_intercept_alpha": round(alpha_full, 4),
        "recal_slope_beta": round(beta_full, 4),
    }


def stratified_group_split_70_30(
    df: pd.DataFrame,
    y_col: str = "y_4yr",
    group_col: str = "household_id",
    seed: int = STUDY_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deterministic stratified household-grouped 70:30 split using StratifiedGroupKFold(n_splits=10).
    Guarantees zero household overlap between training and internal test sets while matching
    4-year event and censoring rates across splits.
    """
    strat = df[y_col].fillna(2).astype(int).to_numpy()
    groups = df[group_col].astype(str).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.arange(len(df)), strat, groups=groups))
    te_idx = np.sort(np.concatenate([folds[i][1] for i in range(3)]))
    tr_idx = np.setdiff1d(np.arange(len(df)), te_idx)
    return df.iloc[tr_idx].copy().reset_index(drop=True), df.iloc[te_idx].copy().reset_index(drop=True)


def ipcw_split_50_50_logistic_recalibrate(
    y: np.ndarray,
    p_raw: np.ndarray,
    times: np.ndarray,
    status: np.ndarray,
    clusters: np.ndarray,
    tau: float = 4.0,
    seed: int = STUDY_SEED,
) -> dict[str, Any]:
    """
    Protocol B: Strict 50:50 stratified household-grouped out-of-sample logistic recalibration.
    Computes KM censoring weights independently inside the 50% fitting half and 50% evaluation half!
    """
    y_a = np.asarray(y, dtype=float)
    p_a = clip_prob(p_raw)
    c_a = np.asarray(clusters, dtype=str)
    t_a = np.asarray(times, dtype=float)
    s_a = np.asarray(status, dtype=int)

    strat = np.where(np.isfinite(y_a), y_a, 2.0).astype(int)
    sgkf2 = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    idx_fit, idx_eval = next(sgkf2.split(np.arange(len(y_a)), strat, groups=c_a))

    yf, wf, _ = compute_ipcw_weights_for_subset(t_a[idx_fit], s_a[idx_fit], tau=tau)
    ye, we, _ = compute_ipcw_weights_for_subset(t_a[idx_eval], s_a[idx_eval], tau=tau)

    mf = np.isfinite(yf) & (wf > 0)
    clf = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    clf.fit(logit(p_a[idx_fit][mf]).reshape(-1, 1), yf[mf].astype(int), sample_weight=wf[mf])
    a_sp = float(clf.intercept_[0])
    b_sp = float(clf.coef_[0, 0])

    p_eval_pre = p_a[idx_eval]
    p_eval_post = expit(a_sp + b_sp * logit(p_eval_pre))

    return {
        "n_fit": int(len(idx_fit)),
        "events_fit": int(np.nansum(yf)),
        "n_eval": int(len(idx_eval)),
        "events_eval": int(np.nansum(ye)),
        "split_alpha": round(a_sp, 4),
        "split_beta": round(b_sp, 4),
        "y_eval": ye,
        "w_eval": we,
        "clusters_eval": c_a[idx_eval],
        "prob_eval_pre": p_eval_pre,
        "prob_eval_post": p_eval_post,
    }
