
import json
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

API_URL = "http://127.0.0.1:8000"

INTEGRATED_DATA = (
    ROOT_DIR / "data/processed/application_train_integrated.parquet"
)

VALIDATION_DATA = (
    ROOT_DIR / "data/processed/model_splits/validation_model.parquet"
)

UNDERWRITING_DIR = ROOT_DIR / "reports/underwriting"

MODEL_COMPARISON_DIR = ROOT_DIR / "reports/model_comparison"

GOVERNANCE_DIR = ROOT_DIR / "reports/model_governance"


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Credit Risk Underwriting System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #151922;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    [data-testid="stMetric"] {
        background-color: #20242d;
        border: 1px solid #3b4250;
        padding: 20px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"] {
        color: #f8fafc !important;
    }

    .section-heading {
        font-size: 22px;
        font-weight: 650;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #3b4250;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] {
        background-color: #1d222c;
    }

    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
    }

    .small-note {
        color: #94a3b8;
        font-size: 13px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def api_health():

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:
        return None


def safe_json_value(value):

    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):

        if not np.isfinite(value):
            return None

        return float(value)

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def clean_record(record):

    return {
        str(key): safe_json_value(value)
        for key, value in record.items()
    }


def format_percentage(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:.2%}"


def find_column(data, candidates):

    lookup = {
        str(column).lower(): column
        for column in data.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    for column in data.columns:

        column_lower = str(column).lower()

        for candidate in candidates:

            if candidate.lower() in column_lower:
                return column

    return None


def normalise_decision(value):

    value = str(value).upper().strip()

    value = value.replace(" - ILLUSTRATIVE", "")

    if value.startswith("APPROVE"):
        return "APPROVE"

    if value.startswith("MANUAL REVIEW"):
        return "MANUAL REVIEW"

    if value.startswith("DECLINE"):
        return "DECLINE"

    return value


# ============================================================
# 5. DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_validation_ids():

    data = pd.read_parquet(
        VALIDATION_DATA,
        columns=["SK_ID_CURR"]
    )

    return sorted(
        data["SK_ID_CURR"].dropna().astype(int).tolist()
    )


@st.cache_data(show_spinner=False)
def load_applicant(applicant_id):

    data = pd.read_parquet(
        INTEGRATED_DATA,
        filters=[
            ("SK_ID_CURR", "==", int(applicant_id))
        ]
    )

    return data


@st.cache_data(show_spinner=False)
def load_csv(path):

    path = Path(path)

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


# ============================================================
# 6. HEADER
# ============================================================

st.title(
    "Credit Risk Modelling & Intelligent Loan Underwriting"
)

st.markdown(
    """
    An integrated credit risk platform combining machine learning,
    probability calibration, explainable AI and intelligent underwriting.
    """
)

st.divider()


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("Underwriting System")

    st.caption("Model-powered credit risk assessment")

    st.divider()

    st.subheader("System Status")

    health = api_health()

    if health:

        st.success("API Connected")

        st.caption("LightGBM: Loaded")
        st.caption("Preprocessor: Loaded")
        st.caption("Isotonic Calibration: Loaded")

    else:

        st.error("API Offline")

        st.info(
            "Start FastAPI in another terminal using "
            "`uvicorn app.main:app --reload`."
        )

    st.divider()

    st.subheader("Model Configuration")

    st.caption("Prediction: Tuned LightGBM")
    st.caption("Calibration: Isotonic Regression")
    st.caption("Explainability: TreeSHAP")
    st.caption("AI Explanation: Gemini")

    st.divider()

    st.caption(
        "Research and portfolio demonstration. "
        "Not a production-validated lending system."
    )


# ============================================================
# 8. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "Applicant Assessment",
        "Portfolio Analytics",
        "Model Performance"
    ]
)


# ============================================================
# TAB 1: APPLICANT ASSESSMENT
# ============================================================

with tab1:

    st.subheader("Individual Applicant Risk Assessment")

    st.markdown(
        """
        Select an applicant from the held-out validation dataset.
        The system will generate an individual prediction using the
        trained model and its existing preprocessing pipeline.
        """
    )

    if not health:

        st.warning(
            "Applicant assessment requires the FastAPI backend."
        )

    else:

        try:

            applicant_ids = load_validation_ids()

            col1, col2 = st.columns([2, 1])

            with col1:

                selected_id = st.selectbox(
                    "Select Applicant ID",
                    applicant_ids,
                    index=0
                )

            with col2:

                include_explanation = st.checkbox(
                    "Generate Gemini explanation",
                    value=True
                )

            if st.button(
                "Run Credit Risk Assessment",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Retrieving applicant data and generating prediction..."
                ):

                    applicant_data = load_applicant(selected_id)

                    if applicant_data.empty:

                        st.error("Applicant record not found.")

                    else:

                        features = applicant_data.drop(
                            columns=[
                                "SK_ID_CURR",
                                "TARGET"
                            ],
                            errors="ignore"
                        ).iloc[0].to_dict()

                        features = clean_record(features)

                        payload = {
                            "applicant_id": int(selected_id),
                            "features": features,
                            "include_explanation": include_explanation
                        }

                        response = requests.post(
                            f"{API_URL}/predict",
                            json=payload,
                            timeout=180
                        )

                        response.raise_for_status()

                        result = response.json()

                        st.session_state[
                            "last_prediction"
                        ] = result

                        st.session_state[
                            "last_applicant_id"
                        ] = int(selected_id)

            # Display latest prediction.

            if "last_prediction" in st.session_state:

                result = st.session_state["last_prediction"]

                applicant_id = result["applicant_id"]

                st.divider()

                st.subheader(
                    f"Assessment Results — Applicant {applicant_id}"
                )

                decision = result["underwriting_decision"]

                if decision == "APPROVE":

                    st.success("UNDERWRITING DECISION: APPROVE")

                elif decision == "MANUAL_REVIEW":

                    st.warning(
                        "UNDERWRITING DECISION: MANUAL REVIEW"
                    )

                else:

                    st.error("UNDERWRITING DECISION: DECLINE")

                # KEY METRICS

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Probability of Default",
                    format_percentage(
                        result["probability_of_default"]
                    )
                )

                c2.metric(
                    "Risk Grade",
                    result["risk_grade"]
                )

                c3.metric(
                    "EAD Proxy",
                    (
                        f"₹{result['ead_proxy']:,.2f}"
                        if result["ead_proxy"] is not None
                        else "N/A"
                    )
                )

                c4.metric(
                    "Illustrative ECL",
                    (
                        f"₹{result['ecl_estimate']:,.2f}"
                        if result["ecl_estimate"] is not None
                        else "N/A"
                    )
                )

                st.caption(
                    f"Raw PD: {result['raw_probability_of_default']:.4%} "
                    f"| LGD assumption: {result['lgd_assumption']:.0%}"
                )

                # PD VISUALIZATION

                st.markdown(
                    '<div class="section-heading">Risk Assessment</div>',
                    unsafe_allow_html=True
                )

                pd_value = result["probability_of_default"]

                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=pd_value * 100,
                        number={
                            "suffix": "%",
                            "valueformat": ".2f"
                        },
                        title={
                            "text": "Calibrated Probability of Default"
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100]
                            },
                            "bar": {
                                "color": "#3b82f6"
                            },
                            "steps": [
                                {
                                    "range": [0, 5],
                                    "color": "#d9f0e2"
                                },
                                {
                                    "range": [5, 20],
                                    "color": "#fff0c7"
                                },
                                {
                                    "range": [20, 100],
                                    "color": "#f6d9d9"
                                }
                            ]
                        }
                    )
                )

                fig_gauge.update_layout(
                    height=300,
                    margin=dict(
                        l=20,
                        r=20,
                        t=60,
                        b=20
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#f8fafc"
                )

                st.plotly_chart(
                    fig_gauge,
                    use_container_width=True
                )

                # SHAP EXPLANATIONS

                st.divider()

                st.subheader(
                    "Explainable AI — SHAP Analysis"
                )

                st.caption(
                    "Contributions are measured on the raw model-score "
                    "(log-odds) scale, not as percentage-point changes "
                    "in calibrated PD."
                )

                increasing = pd.DataFrame(
                    result["risk_increasing_reasons"]
                )

                reducing = pd.DataFrame(
                    result["risk_reducing_reasons"]
                )

                left, right = st.columns(2)

                with left:

                    st.markdown("**Risk-increasing factors**")

                    if not increasing.empty:

                        st.dataframe(
                            increasing[
                                ["feature", "contribution"]
                            ].rename(
                                columns={
                                    "feature": "Feature",
                                    "contribution": "Contribution"
                                }
                            ),
                            hide_index=True,
                            use_container_width=True
                        )

                        fig_inc = px.bar(
                            increasing.sort_values(
                                "contribution",
                                ascending=True
                            ),
                            x="contribution",
                            y="feature",
                            orientation="h",
                            title="Factors increasing modelled risk"
                        )

                        fig_inc.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#f8fafc"
                        )

                        st.plotly_chart(
                            fig_inc,
                            use_container_width=True
                        )

                with right:

                    st.markdown("**Risk-reducing factors**")

                    if not reducing.empty:

                        st.dataframe(
                            reducing[
                                ["feature", "contribution"]
                            ].rename(
                                columns={
                                    "feature": "Feature",
                                    "contribution": "Contribution"
                                }
                            ),
                            hide_index=True,
                            use_container_width=True
                        )

                        fig_red = px.bar(
                            reducing.sort_values(
                                "contribution",
                                ascending=True
                            ),
                            x="contribution",
                            y="feature",
                            orientation="h",
                            title="Factors reducing modelled risk"
                        )

                        fig_red.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#f8fafc"
                        )

                        st.plotly_chart(
                            fig_red,
                            use_container_width=True
                        )

                # GEMINI EXPLANATION

                st.divider()

                st.subheader(
                    "AI-Generated Credit Assessment"
                )

                explanation = result.get("explanation")

                if explanation:

                    st.markdown("**Risk Summary**")

                    st.write(
                        explanation["risk_summary"]
                    )

                    left, right = st.columns(2)

                    with left:

                        st.markdown(
                            "**Risk-increasing factors**"
                        )

                        for item in explanation[
                            "positive_risk_factors"
                        ]:

                            st.markdown(f"- {item}")

                    with right:

                        st.markdown(
                            "**Mitigating factors**"
                        )

                        for item in explanation[
                            "mitigating_factors"
                        ]:

                            st.markdown(f"- {item}")

                    st.markdown("**Decision Explanation**")

                    st.write(
                        explanation["decision_explanation"]
                    )

                    st.info(
                        explanation["limitations"]
                    )

                else:

                    st.info(
                        "Gemini explanation was not requested."
                    )

                # DOWNLOAD REPORT

                st.divider()

                report_json = json.dumps(
                    result,
                    indent=4,
                    default=str
                )

                st.download_button(
                    "Download Applicant Assessment (JSON)",
                    data=report_json,
                    file_name=(
                        f"applicant_{applicant_id}_assessment.json"
                    ),
                    mime="application/json"
                )

        except requests.RequestException as error:

            st.error(
                f"API request failed: {error}"
            )

        except Exception as error:

            st.error(
                f"Applicant assessment failed: {error}"
            )


# ============================================================
# TAB 2: PORTFOLIO ANALYTICS
# ============================================================

with tab2:

    st.subheader("Underwriting Portfolio Analytics")

    decisions = load_csv(
        UNDERWRITING_DIR / "underwriting_decisions.csv"
    )

    if decisions.empty:

        st.warning(
            "Underwriting portfolio output not found."
        )

    else:

        # --------------------------------------------
        # VALIDATE REQUIRED COLUMNS
        # --------------------------------------------

        required_columns = [
            "UNDERWRITING_DECISION",
            "CALIBRATED_PD",
            "EAD_PROXY",
            "EXPECTED_CREDIT_LOSS_PROXY",
            "TARGET_ACTUAL"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in decisions.columns
        ]

        if missing_columns:

            st.error(
                f"Missing portfolio columns: {missing_columns}"
            )

        else:

            # --------------------------------------------
            # NORMALISE DECISION LABELS
            # --------------------------------------------

            decisions["DECISION_CATEGORY"] = (
                decisions["UNDERWRITING_DECISION"]
                .apply(normalise_decision)
            )

            decision_order = [
                "APPROVE",
                "MANUAL REVIEW",
                "DECLINE"
            ]

            total = len(decisions)

            decision_counts = (
                decisions["DECISION_CATEGORY"]
                .value_counts()
                .reindex(decision_order, fill_value=0)
            )

            # --------------------------------------------
            # PORTFOLIO SUMMARY METRICS
            # --------------------------------------------

            c1, c2, c3 = st.columns(3)

            for col, category in zip(
                [c1, c2, c3],
                decision_order
            ):

                count = int(decision_counts[category])

                share = count / total if total else 0

                col.metric(
                    category.title(),
                    f"{count:,}",
                    f"{share:.2%} of portfolio"
                )

            st.divider()

            # --------------------------------------------
            # ADDITIONAL PORTFOLIO METRICS
            # --------------------------------------------

            total_ead = pd.to_numeric(
                decisions["EAD_PROXY"],
                errors="coerce"
            ).sum()

            total_ecl = pd.to_numeric(
                decisions["EXPECTED_CREDIT_LOSS_PROXY"],
                errors="coerce"
            ).sum()

            average_pd = pd.to_numeric(
                decisions["CALIBRATED_PD"],
                errors="coerce"
            ).mean()

            observed_default_rate = pd.to_numeric(
                decisions["TARGET_ACTUAL"],
                errors="coerce"
            ).mean()

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Total Applicants",
                f"{total:,}"
            )

            m2.metric(
                "Average Calibrated PD",
                f"{average_pd:.2%}"
                if pd.notna(average_pd) else "N/A"
            )

            m3.metric(
                "Observed Default Rate",
                f"{observed_default_rate:.2%}"
                if pd.notna(observed_default_rate) else "N/A"
            )

            m4.metric(
                "Illustrative Portfolio ECL",
                f"₹{total_ecl:,.0f}"
            )

            st.caption(
                f"Total EAD proxy: ₹{total_ead:,.0f} | "
                "ECL uses the illustrative LGD assumption."
            )

            st.divider()

            # --------------------------------------------
            # DECISION DISTRIBUTION
            # --------------------------------------------

            st.markdown(
                "**Underwriting Decision Distribution**"
            )

            decision_chart_data = pd.DataFrame({
                "Decision": decision_counts.index,
                "Applicants": decision_counts.values
            })

            fig_decisions = px.pie(
                decision_chart_data,
                names="Decision",
                values="Applicants",
                hole=0.55
            )

            fig_decisions.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#f8fafc"
            )

            st.plotly_chart(
                fig_decisions,
                use_container_width=True
            )

            st.divider()

            # --------------------------------------------
            # PD DISTRIBUTION
            # --------------------------------------------

            st.markdown(
                "**Applicant Probability of Default Distribution**"
            )

            pd_values = pd.to_numeric(
                decisions["CALIBRATED_PD"],
                errors="coerce"
            ).dropna()

            fig_pd = px.histogram(
                x=pd_values * 100,
                nbins=40,
                labels={
                    "x": "Probability of Default (%)",
                    "y": "Number of Applicants"
                }
            )

            fig_pd.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#f8fafc"
            )

            st.plotly_chart(
                fig_pd,
                use_container_width=True
            )

            st.divider()

            # --------------------------------------------
            # OBSERVED DEFAULT RATE BY DECISION
            # --------------------------------------------

            st.markdown(
                "**Observed Default Rate by Underwriting Decision**"
            )

            segment_summary = (
                decisions.groupby("DECISION_CATEGORY")
                .agg(
                    Applicants=("TARGET_ACTUAL", "count"),
                    Observed_Default_Rate=("TARGET_ACTUAL", "mean"),
                    Average_PD=("CALIBRATED_PD", "mean"),
                    Average_EAD=("EAD_PROXY", "mean"),
                    Total_ECL=("EXPECTED_CREDIT_LOSS_PROXY", "sum")
                )
                .reindex(decision_order)
                .reset_index()
            )

            segment_summary["Observed_Default_Rate"] *= 100
            segment_summary["Average_PD"] *= 100

            st.dataframe(
                segment_summary,
                hide_index=True,
                use_container_width=True
            )

            st.divider()

            # --------------------------------------------
            # PORTFOLIO DATA PREVIEW
            # --------------------------------------------

            st.markdown(
                "**Underwriting Portfolio Records**"
            )

            st.dataframe(
                decisions.drop(
                    columns=["DECISION_CATEGORY"]
                ).head(20),
                hide_index=True,
                use_container_width=True
            )

            # --------------------------------------------
            # DOWNLOAD PORTFOLIO REPORT
            # --------------------------------------------

            st.download_button(
                "Download Portfolio Underwriting Data",
                data=decisions.drop(
                    columns=["DECISION_CATEGORY"]
                ).to_csv(index=False),
                file_name="portfolio_underwriting_report.csv",
                mime="text/csv"
            )


# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================

with tab3:

    st.subheader("Model Validation Performance")

    performance = load_csv(
        MODEL_COMPARISON_DIR / "validation_performance_comparison.csv"
    )

    if performance.empty:

        performance = load_csv(
            MODEL_COMPARISON_DIR / "complete_model_comparison.csv"
        )

    if performance.empty:

        st.warning(
            "Model comparison results could not be found."
        )

    else:

        st.markdown(
            "**Model comparison results**"
        )

        st.dataframe(
            performance,
            hide_index=True,
            use_container_width=True
        )

        metric_col = find_column(
            performance,
            [
                "ROC_AUC",
                "ROC AUC",
                "roc_auc"
            ]
        )

        model_col = find_column(
            performance,
            [
                "MODEL",
                "MODEL_NAME",
                "model_name"
            ]
        )

        if metric_col:

            performance[metric_col] = pd.to_numeric(
                performance[metric_col],
                errors="coerce"
            )

            if model_col:

                fig_models = px.bar(
                    performance,
                    x=model_col,
                    y=metric_col,
                    title="Validation ROC-AUC Comparison"
                )

                fig_models.update_yaxes(
                    range=[0, 1]
                )

                fig_models.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#f8fafc"
                )

                st.plotly_chart(
                    fig_models,
                    use_container_width=True
                )

        st.divider()

        # GOVERNANCE SUMMARY

        governance_path = (
            GOVERNANCE_DIR / "overall_governance_metrics.json"
        )

        if governance_path.exists():

            with open(
                governance_path,
                "r",
                encoding="utf-8"
            ) as file:

                governance = json.load(file)

            st.markdown(
                "**Model Governance Summary**"
            )

            st.json(governance)

        fairness = load_csv(
            GOVERNANCE_DIR / "demographic_fairness_audit.csv"
        )

        if not fairness.empty:

            st.markdown(
                "**Demographic Fairness Audit**"
            )

            st.dataframe(
                fairness,
                hide_index=True,
                use_container_width=True
            )


# ============================================================
# 9. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94a3b8;
        font-size:12px;
        padding:15px;
    ">

    Credit Risk Modelling and Intelligent Loan Underwriting System

    <br>

    LightGBM | Isotonic Calibration | TreeSHAP | Gemini AI | FastAPI

    <br><br>

    Research and portfolio demonstration. Model outputs and underwriting
    thresholds are illustrative and are not production-validated.

    </div>
    """,
    unsafe_allow_html=True
)
