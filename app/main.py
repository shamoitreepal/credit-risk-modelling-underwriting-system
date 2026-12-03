
import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.gemini_explainer import generate_underwriting_explanation


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT_DIR / "models/lightgbm_tuned/lightgbm_tuned_model.joblib"
)

PREPROCESSOR_PATH = (
    ROOT_DIR / "data/processed/model_ready/preprocessor.joblib"
)

CALIBRATOR_PATH = (
    ROOT_DIR / "models/lightgbm_tuned/calibration/isotonic_calibrator.joblib"
)

FEATURE_NAMES_PATH = (
    ROOT_DIR / "data/processed/model_ready/transformed_feature_names.csv"
)

LGD_ASSUMPTION = 0.45

APPROVAL_THRESHOLD = 0.05
DECLINE_THRESHOLD = 0.20

EXCLUDED_REASON_FEATURES = [
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_FAMILY_STATUS",
]


# ============================================================
# 2. LOAD TRAINED MODEL ARTIFACTS
# ============================================================

print("Loading credit risk model artifacts...")

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)
calibrator = joblib.load(CALIBRATOR_PATH)

RAW_FEATURES = list(preprocessor.feature_names_in_)

feature_df = pd.read_csv(FEATURE_NAMES_PATH)
TRANSFORMED_FEATURES = feature_df.iloc[:, 0].astype(str).tolist()

print("Model loaded successfully.")
print("Raw input features:", len(RAW_FEATURES))
print("Transformed features:", len(TRANSFORMED_FEATURES))


# Validate feature dimensions without loading the training dataset.
if len(TRANSFORMED_FEATURES) != model.n_features_in_:
    raise RuntimeError(
        "Feature-name count does not match the trained model."
    )


# ============================================================
# 3. INITIALISE FASTAPI
# ============================================================

app = FastAPI(
    title="Credit Risk Modelling and Intelligent Loan Underwriting System",
    description=(
        "An integrated credit risk platform using LightGBM, "
        "isotonic calibration, SHAP explanations and Gemini AI."
    ),
    version="1.0.0",
)


# ============================================================
# 4. REQUEST SCHEMA
# ============================================================

class ApplicantRequest(BaseModel):

    applicant_id: int | None = None

    features: dict[str, Any] = Field(
        ...,
        description="Applicant-level model input features."
    )

    include_explanation: bool = True


# ============================================================
# 5. UNDERWRITING DECISION ENGINE
# ============================================================

def assign_decision(pd_value: float):

    if pd_value <= APPROVAL_THRESHOLD:

        return "APPROVE", "LOW"

    elif pd_value <= DECLINE_THRESHOLD:

        return "MANUAL_REVIEW", "MEDIUM"

    else:

        return "DECLINE", "HIGH"


# ============================================================
# 6. SHAP FEATURE NAME CLEANING
# ============================================================

def clean_feature_name(feature_name: str) -> str:

    name = str(feature_name)

    # Remove preprocessing prefixes.
    name = re.sub(
        r"^(numeric|categorical|num|cat)__",
        "",
        name,
        flags=re.IGNORECASE
    )

    # Identify missingness indicators.
    name = re.sub(
        r"^missingindicator_",
        "Missing data indicator: ",
        name,
        flags=re.IGNORECASE
    )

    # Remove excessive spaces and improve readability.
    name = name.replace("_", " ")
    name = re.sub(r"\s+", " ", name).strip()

    return name.title()


# ============================================================
# 7. GENERATE APPLICANT-LEVEL SHAP REASONS
# ============================================================

def generate_shap_reasons(transformed_data):

    dense_data = transformed_data.toarray()

    # Native LightGBM TreeSHAP contributions.
    contributions = model.booster_.predict(
        dense_data,
        pred_contrib=True
    )[0]

    # Last element represents the expected model score.
    contributions = contributions[:-1]

    if len(contributions) != len(TRANSFORMED_FEATURES):

        raise RuntimeError(
            "SHAP contributions do not match transformed features."
        )

    reason_data = []

    for feature, contribution in zip(
        TRANSFORMED_FEATURES,
        contributions
    ):

        upper_name = feature.upper()

        # Exclude direct sensitive attributes from customer-facing reasons.
        if any(
            excluded in upper_name
            for excluded in EXCLUDED_REASON_FEATURES
        ):
            continue

        contribution = float(contribution)

        reason_data.append({

            "feature": clean_feature_name(feature),

            "contribution": contribution,

            "interpretation": (
                "Increases modelled risk"
                if contribution > 0
                else "Reduces modelled risk"
            ),

            "contribution_scale": "Raw model score (log-odds)"

        })

    # Top five risk-increasing factors.
    increasing = sorted(
        [
            item for item in reason_data
            if item["contribution"] > 0
        ],
        key=lambda item: item["contribution"],
        reverse=True
    )[:5]

    # Top three risk-reducing factors.
    reducing = sorted(
        [
            item for item in reason_data
            if item["contribution"] < 0
        ],
        key=lambda item: item["contribution"]
    )[:3]

    return increasing, reducing


# ============================================================
# 8. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {

        "status": "healthy",

        "model_loaded": model is not None,

        "preprocessor_loaded": preprocessor is not None,

        "calibrator_loaded": calibrator is not None,

        "raw_features": len(RAW_FEATURES),

        "transformed_features": len(TRANSFORMED_FEATURES)

    }


# ============================================================
# 9. INPUT FEATURE SCHEMA
# ============================================================

@app.get("/schema")
def get_input_schema():

    return {

        "number_of_features": len(RAW_FEATURES),

        "features": RAW_FEATURES,

        "required_for_ecl": "AMT_CREDIT",

        "missing_values": (
            "Missing values are handled by the saved preprocessing pipeline."
        ),

        "note": (
            "Provide applicant-level features generated using "
            "the project's historical data aggregation pipeline."
        )

    }


# ============================================================
# 10. MAIN PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict_applicant(request: ApplicantRequest):

    try:

        # ----------------------------------------------------
        # STEP 1: VALIDATE INPUT FEATURES
        # ----------------------------------------------------

        unknown_features = (
            set(request.features.keys()) - set(RAW_FEATURES)
        )

        if unknown_features:

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Unknown applicant features supplied.",
                    "unknown_features": sorted(unknown_features)
                }
            )

        # Construct applicant DataFrame in training feature order.
        applicant_data = pd.DataFrame(
            [request.features],
            columns=RAW_FEATURES
        )

        # ----------------------------------------------------
        # STEP 2: PREPROCESS APPLICANT DATA
        # ----------------------------------------------------

        transformed_data = preprocessor.transform(
            applicant_data
        )

        # ----------------------------------------------------
        # STEP 3: GENERATE RAW PD
        # ----------------------------------------------------

        raw_pd = float(
            model.predict_proba(transformed_data)[0, 1]
        )

        # ----------------------------------------------------
        # STEP 4: CALIBRATE PD
        # ----------------------------------------------------

        calibrated_pd = float(
            calibrator.predict([raw_pd])[0]
        )

        calibrated_pd = float(
            np.clip(calibrated_pd, 0, 1)
        )

        # ----------------------------------------------------
        # STEP 5: UNDERWRITING DECISION
        # ----------------------------------------------------

        decision, risk_grade = assign_decision(
            calibrated_pd
        )

        # ----------------------------------------------------
        # STEP 6: EAD AND ECL ESTIMATION
        # ----------------------------------------------------

        credit_amount = pd.to_numeric(
            applicant_data["AMT_CREDIT"].iloc[0],
            errors="coerce"
        )

        if pd.notna(credit_amount) and credit_amount > 0:

            ead = float(credit_amount)

            ecl = (
                calibrated_pd
                * LGD_ASSUMPTION
                * ead
            )

        else:

            ead = None
            ecl = None

        # ----------------------------------------------------
        # STEP 7: SHAP REASON CODES
        # ----------------------------------------------------

        increasing_reasons, reducing_reasons = (
            generate_shap_reasons(transformed_data)
        )

        # ----------------------------------------------------
        # STEP 8: BUILD PREDICTION RESPONSE
        # ----------------------------------------------------

        result = {

            "applicant_id": request.applicant_id,

            "raw_probability_of_default": raw_pd,

            "probability_of_default": calibrated_pd,

            "risk_grade": risk_grade,

            "underwriting_decision": decision,

            "ead_proxy": ead,

            "lgd_assumption": LGD_ASSUMPTION,

            "ecl_estimate": ecl,

            "risk_increasing_reasons": increasing_reasons,

            "risk_reducing_reasons": reducing_reasons,

            "explanation": None

        }

        # ----------------------------------------------------
        # STEP 9: GEMINI EXPLANATION
        # ----------------------------------------------------

        if request.include_explanation:

            explanation = generate_underwriting_explanation(

                applicant_id=request.applicant_id or 0,

                probability_of_default=calibrated_pd,

                risk_grade=risk_grade,

                decision=decision,

                ecl_estimate=ecl,

                increasing_reasons=increasing_reasons,

                reducing_reasons=reducing_reasons

            )

            result["explanation"] = explanation

        return result

    except HTTPException:

        raise

    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=f"Prediction failed: {str(error)}"

        )


# ============================================================
# 11. MODEL INFORMATION
# ============================================================

@app.get("/model-info")
def model_information():

    return {

        "model": "Tuned LightGBM",

        "calibration": "Isotonic Regression",

        "explainability": "LightGBM TreeSHAP",

        "language_model": "Gemini 3.5 Flash Lite",

        "approval_threshold": APPROVAL_THRESHOLD,

        "decline_threshold": DECLINE_THRESHOLD,

        "lgd_assumption": LGD_ASSUMPTION,

        "number_of_raw_features": len(RAW_FEATURES),

        "number_of_transformed_features": len(
            TRANSFORMED_FEATURES
        ),

        "decision_policy": {

            "approve": "PD <= 5%",

            "manual_review": "5% < PD <= 20%",

            "decline": "PD > 20%"

        },

        "disclaimer": (
            "Illustrative research and portfolio project. "
            "Not a production-validated lending policy."
        )

    }
