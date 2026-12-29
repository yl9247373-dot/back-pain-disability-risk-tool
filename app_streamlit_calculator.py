"""
Open-Source Non-Invasive Digital Risk Calculator for 4-Year Functional Disability
in Middle-Aged and Older Adults with Back or Waist Pain

Zero-patient-data standalone implementation parameterized directly from closed-form JSON weights
(`model_parameters.json`) validated across N = 14,990 adults in China (CHARLS), the United States (HRS),
and England (ELSA).

Features:
  - Toggle between Rapid 10-Feature Digital Screen (2-3 min) and Full 25-Feature Model.
  - Country-specific 2-parameter logistic recalibration for fixed 4.0-year competing-risk BADL CIF.
  - Real-time individual linear SHAP log-odds contribution bar chart.
  - Built-in digital equity safeguard alert recommending 15% action review for US adults aged 50-64 yr
    and English men when recalibrated risk falls between 15.0% and 19.9%.

Run locally:
  pip install -r requirements.txt
  streamlit run app_streamlit_calculator.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

PARAM_PATH = Path(__file__).resolve().parent / "model_parameters.json"

PRETTY_NAMES = {
    "age_years": "Age (years)",
    "female": "Female sex",
    "bmi_kg_m2": "BMI (kg/m²)",
    "unmarried_or_widowed": "Unmarried / widowed",
    "living_alone": "Living alone",
    "edu_tier": "Education tier",
    "mild_baseline_badl": "Mild baseline BADL (1 of 5 items)",
    "max_grip_kg": "Max handgrip strength (kg)",
    "low_grip_sarcopenia": "Low handgrip strength",
    "difficulty_stooping": "Stooping / kneeling difficulty",
    "difficulty_chair_rise": "Chair-rise difficulty",
    "difficulty_lifting": "Heavy lifting difficulty",
    "difficulty_climbing": "Stair-climbing difficulty",
    "difficulty_walking_100m": "Walking 100 m / 1 block difficulty",
    "difficulty_arm_reach": "Overhead reaching difficulty",
    "difficulty_coin_pickup": "Small coin pickup difficulty",
    "urinary_incontinence": "Urinary incontinence",
    "baseline_iadl_count": "Common 4-item IADL count (0-4)",
    "arthritis": "Comorbid arthritis / rheumatism",
    "comorbidity_count": "Chronic comorbidity count (0-7)",
    "cesd_prop": "Depressive symptom burden (CES-D)",
    "episodic_memory_prop": "Episodic memory recall score",
    "poor_or_fair_srh": "Poor or fair self-rated health",
    "vision_impairment": "Poor vision",
    "hearing_impairment": "Poor hearing",
}


def expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


@st.cache_resource
def load_params() -> dict:
    return json.loads(PARAM_PATH.read_text(encoding="utf-8"))


def compute_prediction(spec: dict, patient: dict, region: str) -> tuple[float, float, dict[str, float]]:
    vals = {}
    raw_grip = patient.get("max_grip_kg", spec["default_continuous_median"]["max_grip_kg"])
    for c in spec["continuous_features"]:
        v = patient.get(c, spec["default_continuous_median"][c])
        vals[c] = (float(v) - spec["scaler_mean"][c]) / spec["scaler_sd"][c]

    female = int(patient.get("female", 1))
    low_cut = (18.0 if female else 28.0) if region == "charls" else (16.0 if female else 27.0)
    for c in spec["categorical_features"]:
        if c == "low_grip_sarcopenia":
            vals[c] = float(int(float(raw_grip) < low_cut))
        else:
            v = patient.get(c, spec["default_categorical_mode"][c])
            vals[c] = float(v)

    eta_orig = spec["intercept"] + sum(spec["coefficients"][c] * vals[c] for c in spec["feature_order"])
    p_orig = min(max(expit(eta_orig), 1e-6), 1.0 - 1e-6)
    alpha = spec["country_recalibration"][region]["alpha"]
    beta = spec["country_recalibration"][region]["beta"]
    p_cal = expit(alpha + beta * logit(p_orig))

    shap_contrib = {
        c: (vals[c] - spec["charls_training_transformed_mean_for_shap"][c]) * spec["coefficients"][c] * beta
        for c in spec["feature_order"]
    }
    return p_orig, p_cal, shap_contrib


st.set_page_config(page_title="4-Year Back Pain Disability Digital Risk Tool", layout="wide")
params = load_params()

st.title("Non-Invasive Digital Risk Tool for 4-Year Functional Disability in Back Pain")
st.caption(
    "Fixed 4.0-Year Competing-Risk Cumulative Incidence of Common 5-Item BADL Disability (>=2 of 5 items) | "
    "Derived in CHARLS (China, n=5,357) and Externally Validated & Recalibrated in HRS (USA, n=7,282) and ELSA (England, n=2,351)"
)

mode = st.radio(
    "Select Digital Intake Mode",
    ["Rapid 10-Feature Digital Screen (2-3 min)", "Full 25-Feature Comprehensive Assessment"],
    horizontal=True,
)
use_rapid = mode.startswith("Rapid")
active_spec = params["rapid_10_model"] if use_rapid else params["full_25_model"]

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("1. Country & Core Demographics")
    region = st.selectbox(
        "Target Country Recalibration",
        options=[
            ("charls", "China / East Asia (CHARLS Native)"),
            ("hrs", "United States / North America (HRS Recalibrated)"),
            ("elsa", "England / Western Europe (ELSA Recalibrated)"),
        ],
        format_func=lambda x: x[1],
    )[0]
    age_years = st.slider("Age (years)", min_value=50, max_value=98, value=62)
    female = 1 if st.radio("Sex", ["Female", "Male"], horizontal=True) == "Female" else 0
    max_grip_kg = st.number_input("Maximum bilateral handgrip strength (kg)", min_value=4.0, max_value=60.0, value=24.0, step=0.5)
    if not use_rapid:
        bmi_kg_m2 = st.number_input("BMI (kg/m²)", min_value=13.0, max_value=50.0, value=26.0, step=0.2)
        edu_tier = st.selectbox(
            "Education attainment",
            options=[(0, "Less than upper secondary"), (1, "Upper secondary / vocational"), (2, "Tertiary")],
            format_func=lambda x: x[1],
        )[0]
        unmarried_or_widowed = int(st.checkbox("Unmarried, divorced, or widowed", value=False))
        living_alone = int(st.checkbox("Living alone", value=False))

with c2:
    st.subheader("2. Functional Reserve & Mobility")
    mild_baseline_badl = int(st.checkbox("Mild baseline BADL limitation (1 of 5 core items)", value=False))
    baseline_iadl_count = st.slider("Common 4-item IADL count (medications, finances, shopping, hot meals)", 0, 4, 1)
    difficulty_chair_rise = int(st.checkbox("Difficulty rising from chair after sitting", value=True))
    difficulty_climbing = int(st.checkbox("Difficulty climbing flights of stairs", value=True))
    if not use_rapid:
        difficulty_stooping = int(st.checkbox("Difficulty stooping, kneeling, or crouching", value=True))
        difficulty_walking_100m = int(st.checkbox("Difficulty walking 100 m / 1 block", value=False))
        difficulty_lifting = int(st.checkbox("Difficulty lifting 4.5-5 kg", value=False))
        difficulty_arm_reach = int(st.checkbox("Difficulty reaching overhead", value=False))
        difficulty_coin_pickup = int(st.checkbox("Difficulty picking up a small coin", value=False))

with c3:
    st.subheader("3. Clinical & Psychological Profile")
    arthritis = int(st.checkbox("Physician-diagnosed arthritis or rheumatism", value=True))
    comorbidity_count = st.slider("Chronic systemic comorbidities (0-7)", 0, 7, 2)
    cesd_prop = st.slider("Depressive symptom burden (normalized CES-D, 0.0-1.0)", 0.0, 1.0, 0.35, 0.05)
    poor_or_fair_srh = int(st.checkbox("Poor or fair self-rated general health", value=True))
    if not use_rapid:
        episodic_memory_prop = st.slider("Episodic word-recall score (0.0-1.0)", 0.0, 1.0, 0.45, 0.05)
        urinary_incontinence = int(st.checkbox("Urinary incontinence", value=False))
        vision_impairment = int(st.checkbox("Poor vision", value=False))
        hearing_impairment = int(st.checkbox("Poor hearing", value=False))

patient = {
    "age_years": age_years,
    "female": female,
    "max_grip_kg": max_grip_kg,
    "mild_baseline_badl": mild_baseline_badl,
    "baseline_iadl_count": baseline_iadl_count,
    "difficulty_chair_rise": difficulty_chair_rise,
    "difficulty_climbing": difficulty_climbing,
    "arthritis": arthritis,
    "comorbidity_count": comorbidity_count,
    "cesd_prop": cesd_prop,
    "poor_or_fair_srh": poor_or_fair_srh,
}
if not use_rapid:
    patient.update(
        {
            "bmi_kg_m2": bmi_kg_m2,
            "edu_tier": edu_tier,
            "unmarried_or_widowed": unmarried_or_widowed,
            "living_alone": living_alone,
            "difficulty_stooping": difficulty_stooping,
            "difficulty_walking_100m": difficulty_walking_100m,
            "difficulty_lifting": difficulty_lifting,
            "difficulty_arm_reach": difficulty_arm_reach,
            "difficulty_coin_pickup": difficulty_coin_pickup,
            "episodic_memory_prop": episodic_memory_prop,
            "urinary_incontinence": urinary_incontinence,
            "vision_impairment": vision_impairment,
            "hearing_impairment": hearing_impairment,
        }
    )

p_orig, p_cal, shap_map = compute_prediction(active_spec, patient, region)
alpha = active_spec["country_recalibration"][region]["alpha"]
beta = active_spec["country_recalibration"][region]["beta"]
low_cut = (18.0 if female else 28.0) if region == "charls" else (16.0 if female else 27.0)

# Built-in SDoH equity safeguard detection
is_us_mid = (region == "hrs") and (50 <= age_years <= 64)
is_uk_male = (region == "elsa") and (female == 0)
equity_trigger = (0.15 <= p_cal < 0.20) and (is_us_mid or is_uk_male)

st.divider()
m1, m2 = st.columns([1.08, 1.92])
with m1:
    st.metric("Recalibrated 4-Year BADL Disability Risk", f"{100.0 * p_cal:.1f}%")
    if p_cal >= 0.20:
        st.error("**High Risk (>= 20% Primary Referral Cutoff)**")
        st.markdown(
            "- Priority multidisciplinary WHO ICOPE referral (supervised lower-limb strength & balance rehabilitation, integrated mood care, assistive device/home-hazard review)."
        )
    elif equity_trigger:
        stratum_lbl = "US adults aged 50-64 years (FNR drops 76.5% -> 60.1%, FPR 8.9%)" if is_us_mid else "English men (FNR drops 68.8% -> 53.0%, FPR 16.8%)"
        st.warning("**Equity Safeguard Triggered (15.0% - 19.9% in Underestimated Stratum)**")
        st.markdown(
            f"- Global recalibration mildly underestimates risk in **{stratum_lbl}**.
"
            "- Consider early preventive referral under the **15% equity-adjusted action cutoff** alongside red-flag clinical screening."
        )
    elif p_cal >= 0.10:
        st.warning("**Moderate Risk (10.0% - 19.9%)**")
        st.markdown(
            "- Primary care prevention: progressive lower-limb resistance & sit-to-stand training, arthritis control, brief mood follow-up, and 1- to 2-year re-screening."
        )
    else:
        st.success("**Low Risk (< 10.0%)**")
        st.markdown(
            "- Reassurance, active self-care advice, home walking/stretching maintenance, and routine review; avoid low-value spinal MRI or premature specialist referral."
        )

    st.caption(
        f"Mode: {'Rapid 10-Feature' if use_rapid else 'Full 25-Feature'} L2 Logistic | "
        f"Uncalibrated p={100*p_orig:.1f}% | Recalibration: alpha={alpha:+.4f}, beta={beta:.4f} | "
        f"Low grip cutoff: <{low_cut:.0f} kg ({'AWGS 2019' if region == 'charls' else 'EWGSOP2'})."
    )

with m2:
    st.subheader("Individual Linear SHAP Contribution Profile (Recalibrated Log-Odds)")
    ranked = sorted(shap_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
    labels = [PRETTY_NAMES.get(k, k) for k, _ in ranked]
    vals_plot = [v for _, v in ranked]
    colors = ["#D55E00" if v > 0 else "#0072B2" for v in vals_plot]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.barh(range(len(labels)), vals_plot, color=colors, alpha=0.88, height=0.66)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlabel("Log-Odds Contribution vs CHARLS Training Reference Mean", fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for i, val in enumerate(vals_plot):
        pad = 0.015 if val >= 0 else -0.015
        ax.text(val + pad, i, f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.4)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Orange bars raise predicted 4-year BADL disability risk; blue bars lower risk relative to CHARLS reference means. "
        "For research and clinical decision-support illustration only; pair with mandatory clinical red-flag assessment."
    )
