# Non-Invasive Digital Risk Tool for 4-Year Functional Disability in Older Adults with Back Pain

Official open-source code, closed-form model parameters, and standalone interactive Streamlit calculator accompanying the manuscript submitted to *DIGITAL HEALTH* (SAGE Publishing):

> **A Recalibratable Non-Invasive Digital Risk Tool for 4-Year Functional Disability in Older Adults with Back Pain: Cross-National Validation and Fairness Audit**  
> Yuxiang Lan, MD; Yufan Chen, MD; Jinglai Xue, MD; Boling Liu, MD; Changkun Zheng, MD*

## Key Features
- **Zero Individual Patient Data Required**: The interactive calculator (`app_streamlit_calculator.py`) runs directly off closed-form JSON parameters (`model_parameters.json`), preserving full compliance with CHARLS, HRS, and ELSA data use agreements.
- **Two Intake Modes**: Toggle between the **Rapid 10-Feature Digital Screen** (2–3 min intake; raw IPCW AUROCs 0.716–0.750) and the **Full 25-Feature Assessment** (IPCW AUROCs 0.718–0.763).
- **Country-Specific Two-Parameter Logistic Recalibration**: Supports China (CHARLS native), the United States (HRS recalibrated), and England (ELSA recalibrated) for fixed 4.0-year competing-risk cumulative incidence of common 5-item BADL disability (≥2 of 5 items).
- **Real-Time Individual Linear SHAP Explanations**: Displays patient-level modifiable log-odds drivers relative to CHARLS training reference means.
- **Built-In Digital Equity Safeguard**: Automatically flags recalibrated probabilities between 15.0% and 19.9% in US adults aged 50–64 years and English men, recommending preventive review under the 15% fairness-adjusted cutoff.

## Quick Start (Run Calculator Locally)
```bash
git clone https://github.com/yl9247373-dot/back-pain-disability-risk-tool.git
cd back-pain-disability-risk-tool
pip install -r requirements.txt
streamlit run app_streamlit_calculator.py
```

## Deploy Free Live Demo (Streamlit Community Cloud)
1. Confirm this repository is public at https://github.com/yl9247373-dot/back-pain-disability-risk-tool.
2. Visit [share.streamlit.io](https://share.streamlit.io/), select `yl9247373-dot/back-pain-disability-risk-tool`, and set the main file path to `app_streamlit_calculator.py`.
3. Optionally link a GitHub release tag with [Zenodo](https://zenodo.org/) to mint a permanent DOI.

## Data Access & Full Cohort Reproduction
Individual-level respondent data are **not** included in this repository under cohort data use agreements. Registered researchers may obtain harmonized cohort files directly from:
- **CHARLS (China)**: https://charls.pku.edu.cn/
- **HRS (United States)**: https://hrs.isr.umich.edu/
- **ELSA (England)**: UK Data Service (https://ukdataservice.ac.uk/, Series SN 200011)
- **Gateway to Global Aging Data**: https://g2aging.org/

After placing downloaded cohort files into `data/raw/` and updating paths in `configs/study_config.yaml` (from `configs/study_config.example.yaml`), run:
```bash
python scripts/harmonize_cohorts.py
python scripts/train_validate_recalibrate.py
python scripts/public_health_extensions.py
python scripts/plot_digital_health_figures.py
```

## License & Disclaimer
Released under the MIT License (see `LICENSE`). This software is intended for academic research and educational decision-support illustration only and is not an approved clinical medical device.
