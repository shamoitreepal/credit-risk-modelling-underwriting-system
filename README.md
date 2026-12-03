# Credit Risk Modelling & Intelligent Loan Underwriting System

An end-to-end credit risk modelling and loan underwriting decision-support system built using Python, DuckDB, LightGBM, SHAP, FastAPI and Streamlit.

The project develops an applicant-level credit risk modelling pipeline using historical loan application and repayment data. It combines data engineering, predictive modelling, probability calibration, explainable AI, portfolio analysis and an illustrative underwriting engine.

**Repository:** [GitHub](https://github.com/shamoitreepal/credit-risk-modelling-underwriting-system)

---

## 1. Project Overview

Credit risk assessment requires more than predicting whether a borrower may experience payment difficulties. A practical underwriting workflow also needs reliable data preparation, probability estimation, model validation, interpretable risk drivers and decision-support mechanisms.

This project builds a modular system to:

- Integrate multiple sources of historical applicant and credit behaviour data.
- Engineer applicant-level credit risk features.
- Compare statistical and machine learning models.
- Estimate and calibrate applicant-level default probabilities.
- Explain model predictions using SHAP.
- Translate predicted risk into illustrative underwriting decisions.
- Examine portfolio-level risk, model stability and demographic performance.
- Expose predictions through a REST API and interactive dashboard.

## 2. Dataset

**Home Credit Default Risk Dataset**

Source: [Kaggle – Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The project uses the competition's historical application and credit behaviour datasets, including:

- Application train and test
- Bureau and bureau balance
- Previous applications
- Instalment payment history
- POS cash balance
- Credit card balance

The target variable is `TARGET`:

- `0`: No payment difficulty recorded
- `1`: Payment difficulty recorded

The original training dataset contains 307,511 applicants, with a payment-difficulty rate of approximately 8.07%.

Raw data and processed datasets are excluded from this repository. Users must obtain the dataset from Kaggle and place the files in the project data directory.

## 3. Technical Architecture

```text
                 RAW DATA
                     |
                     v
          DATA AUDITING & VALIDATION
                     |
                     v
           DATA ENGINEERING
          (Python + DuckDB)
                     |
                     v
        APPLICANT-LEVEL AGGREGATION
                     |
                     v
           FEATURE ENGINEERING
                     |
                     v
          PREPROCESSING PIPELINE
                     |
                     v
             MODEL TRAINING
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Logistic   Random     LightGBM
       Regression Forest
          |          |          |
          +----------+----------+
                     |
                     v
            MODEL COMPARISON
                     |
                     v
          LIGHTGBM HYPERPARAMETER
                 TUNING
                     |
                     v
           PROBABILITY CALIBRATION
                     |
             +-------+-------+
             |               |
             v               v
          SHAP          GOVERNANCE
       EXPLANATIONS       AUDIT
             |               |
             +-------+-------+
                     |
                     v
           UNDERWRITING ENGINE
                     |
                     v
                FASTAPI
                     |
                     v
               STREAMLIT
                DASHBOARD
```

## 4. Data Engineering

The project integrates multiple relational datasets at the applicant level using DuckDB and Python.

Key activities include:

- Data quality and relational integrity audits.
- Primary and foreign key validation.
- Duplicate and payment-event diagnostics.
- Historical account-level aggregation.
- Bureau, instalment, POS cash, previous application and credit card feature construction.
- Missingness classification and feature-level missingness analysis.
- Structural missingness indicators.
- Train-validation separation and preprocessing.

The integrated training dataset contains 307,511 applicants and 326 predictors before preprocessing.

The final transformed modelling matrix contains 716 features.

## 5. Predictive Modelling

Three model families were evaluated:

1. Logistic Regression
2. Random Forest
3. LightGBM

LightGBM was selected for further tuning based on validation performance.

### Final tuned LightGBM configuration

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 713 |
| Learning rate | 0.03 |
| Number of leaves | 31 |
| Maximum depth | 8 |
| Minimum child samples | 200 |
| L1 regularisation | 0.1 |
| L2 regularisation | 5.0 |

### Validation performance

| Metric | Tuned LightGBM |
|---|---:|
| ROC-AUC | 0.7937 |
| PR-AUC (Average Precision) | 0.2823 |
| KS Statistic | 0.4421 |
| Gini | 0.5873 |
| Brier Score | 0.0657 |
| Log Loss | 0.2356 |

The validation set contains 61,503 applicants and was held out from model fitting and hyperparameter selection.

The dataset is imbalanced, so model evaluation considers ranking, precision-recall performance and probability quality rather than accuracy alone.

## 6. Probability Calibration

Out-of-fold predictions from five-fold stratified cross-validation were used to fit:

- Sigmoid calibration
- Isotonic calibration

The calibrators were evaluated on the untouched validation set.

Isotonic calibration achieved:

- Brier Score: 0.065698
- Log Loss: 0.235382
- Expected Calibration Error: 0.002430

Isotonic calibration is used in the underwriting workflow.

## 7. Explainable AI

SHAP (SHapley Additive exPlanations) is used to examine the model's predictions.

The explainability module provides:

- Global feature importance
- SHAP summary and beeswarm plots
- Individual applicant explanations
- High-risk and low-risk applicant waterfall plots
- Applicant-level risk-increasing and risk-reducing reason codes

Important predictive features include external risk scores, credit amount, loan annuity, instalment payment behaviour and historical repayment patterns.

SHAP values describe model attribution, not causal effects.

## 8. Underwriting Decision Engine

The underwriting engine converts calibrated probability estimates into illustrative risk categories and decisions.

| Calibrated PD | Illustrative decision |
|---|---|
| 0%–5% | Approve |
| Above 5%–20% | Manual review |
| Above 20% | Decline |

The system also calculates an illustrative expected credit loss proxy:

`ECL = PD × LGD × EAD`

Assumptions:

- LGD: 45%
- EAD proxy: Applicant's requested credit amount (`AMT_CREDIT`)

These are demonstration assumptions, not validated lending parameters.

Policy sensitivity analysis examines how different approval and decline thresholds affect approval rates, manual-review volumes and observed defaults.

## 9. Model Governance and Stability

The project includes additional validation beyond predictive performance:

- Population Stability Index (PSI)
- Segment-level model performance
- Demographic performance comparisons
- Approval, review and decline rate comparisons
- True positive and false positive rates
- Calibration differences across groups
- Governance limitations and documentation

The validation PSI between training out-of-fold scores and validation scores was approximately 0.000254.

This measures score-distribution similarity under the random split. It does not establish stability over time.

The fairness analysis is exploratory and does not constitute regulatory certification or proof of non-discrimination.

## 10. Application and Deployment

### FastAPI

The REST API provides:

- `/health` – Artifact and service health
- `/schema` – Applicant input schema
- `/predict` – Applicant-level risk assessment
- `/model-info` – Model information

The prediction workflow returns calibrated PD, risk grade, illustrative underwriting decision, EAD proxy, ECL proxy and SHAP-based explanations.

### Streamlit

The dashboard contains three main sections:

1. **Applicant Assessment:** Individual risk assessment, SHAP explanations and AI-generated narrative.
2. **Portfolio Analytics:** Underwriting decision distribution, portfolio risk and observed default rates.
3. **Model Performance:** Model comparison, validation metrics and governance results.

Gemini is used to generate a natural-language explanation from existing model outputs. It does not modify the model prediction or underwriting decision.

## 11. Project Structure

```text
credit-risk-modelling-underwriting-system/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── dashboard.py
│   └── gemini_explainer.py
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── models/
│
├── reports/
│   ├── model_comparison/
│   ├── model_governance/
│   ├── model_stability/
│   ├── shap_explainability/
│   └── underwriting/
│
├── src/
│   ├── data/
│   └── models/
│
├── .gitignore
├── README.md
└── requirements.txt
```

Raw data, processed datasets, trained model artifacts and applicant-level outputs are excluded from GitHub.

## 12. Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Data engineering | DuckDB, PyArrow |
| Statistical modelling | Scikit-learn, Statsmodels |
| Machine learning | LightGBM |
| Explainability | SHAP |
| API development | FastAPI |
| Interactive dashboard | Streamlit, Plotly |
| Visualisation | Matplotlib, Seaborn |
| AI-generated explanations | Google Gemini API |
| Version control | Git, GitHub |

## 13. Limitations and Responsible Use

This is an academic and portfolio-oriented decision-support project using a historical competition dataset.

- The target is the dataset's payment-difficulty indicator, not a universally defined regulatory default event.
- LGD and EAD are illustrative assumptions or proxies.
- Underwriting thresholds are demonstration rules, not optimised lending policy.
- Random-split validation does not establish out-of-time performance.
- Historical applicant data can contain selection effects and demographic disparities.
- SHAP explanations do not establish causality or automatically qualify as legally valid adverse-action reasons.
- The model is not approved or validated for real-world lending decisions.

## 14. Future Improvements

- Out-of-time validation using suitable temporal data.
- More rigorous probability calibration and monitoring.
- Cost-sensitive decision optimisation.
- Fairness and proxy-variable investigation.
- Automated data-quality and model-monitoring tests.
- Containerisation and cloud deployment.
- Reproducible end-to-end setup for new users.

---

**Author:** Shamoitree Pal

**Project:** Credit Risk Modelling & Intelligent Loan Underwriting System

**Purpose:** Machine learning, credit risk analytics and intelligent underwriting decision support.
