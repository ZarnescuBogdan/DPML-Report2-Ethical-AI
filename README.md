# DPML Report 2 — Ethical AI Implementation & Evaluation

**Author:** Zărnescu Bogdan-Gabriel  
**Course:** Declarative Programming in Machine Learning (DPML) — Master in Applied Computational Intelligence  

## Overview
This repository implements an end-to-end **Automated Financial Eligibility Screening System** trained on the **UCI Adult Income** dataset using **LightGBM**, evaluating and mitigating two core ethical AI challenges:

1. **Feature 1 — Intersectional Bias Audit & Post-Processing Mitigation (`Fairness & Non-Discrimination`)**
   - Audits disaggregated approval rates across intersectional subgroups (`Sex × Age Group`) using **Fairlearn** (`MetricFrame`), revealing strong proxy bias even when `sex` and `race` are excluded from model training.
   - Applies `ThresholdOptimizer` with an **`equalized_odds`** constraint, reducing the Equalized Odds Difference from **0.181** to **0.043** (-76.2%) and Demographic Parity Difference from **0.326** to **0.212** while retaining **79.9%** overall accuracy.

2. **Feature 2 — Local SHAP Explanations & Declarative-Constrained Counterfactual Recourse (`Explainability & Human Oversight`)**
   - Uses **SHAP (`TreeExplainer`)** to generate instance-level waterfall explanations for rejected applicants, comparing two distinct recourse outcomes:
     - **Applicant `#27048`** (`prob = 0.4066`, `REJECTED`): Already works `65h/week` (exceeding the ethical `≤ 60h/week` cap) with no feasible single-step recourse $\rightarrow$ automatically escalated to a human loan officer (**Human-in-the-loop**).
     - **Applicant `#27645`** (`prob = 0.3221`, `REJECTED`): Increasing education from `13` to `14` years and weekly hours from `40h` to `44h` within declarative bounds raises approval probability to **`0.5118` (`APPROVED`)**.

## Repository Structure
- `DPML_Report2_Experiments.ipynb` — Complete reproducible Jupyter Notebook with preprocessing, training, fairness auditing, mitigation, SHAP explanations, and counterfactual search.
- `fig1_fairness_comparison.png` — Intersectional approval rates and Fairness–Accuracy trade-off visualization.
- `fig2_shap_explanation.png` — Local SHAP waterfall plot for rejected Applicant `#27048`.
- `fig3_shap_applicant27645.png` — Local SHAP waterfall plot for rejected Applicant `#27645`.
- `R2ZarnescuBogdan-Gabriel.docx` — Final structured Report 2 document.

## How to Run
```bash
pip install fairlearn shap scikit-learn lightgbm matplotlib seaborn pandas numpy
jupyter notebook DPML_Report2_Experiments.ipynb
```
