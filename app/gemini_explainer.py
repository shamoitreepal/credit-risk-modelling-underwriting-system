
import os
import json
from typing import Any

from dotenv import load_dotenv
from google import genai


# Load environment variables
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=API_KEY)


def generate_underwriting_explanation(
    applicant_id: int,
    probability_of_default: float,
    risk_grade: str,
    decision: str,
    ecl_estimate: float | None,
    increasing_reasons: list[dict[str, Any]],
    reducing_reasons: list[dict[str, Any]],
) -> dict:

    """
    Generate an applicant-level credit risk explanation.

    Gemini explains existing model outputs.
    It does not determine or modify the underwriting decision.
    """

    if not 0 <= probability_of_default <= 1:
        raise ValueError("Probability of default must be between 0 and 1.")

    if decision not in {"APPROVE", "MANUAL_REVIEW", "DECLINE"}:
        raise ValueError("Invalid underwriting decision.")

    prompt = f"""
You are an AI assistant supporting a credit risk underwriting team.

Your task is to explain an existing machine learning model's output
in clear, professional language.

IMPORTANT RULES:
1. Do not change or recommend changing the supplied decision.
2. Do not calculate or invent a probability of default.
3. Use only the supplied information.
4. Explain SHAP reasons as model associations, not causal effects.
5. Do not invent applicant characteristics.
6. Do not make claims about regulatory compliance or fairness.
7. Clearly state that this is a model-generated explanation.
8. Do not infer missing information.

APPLICANT MODEL OUTPUT:

Applicant ID: {applicant_id}
Calibrated Probability of Default: {probability_of_default:.4%}
Risk Grade: {risk_grade}
Existing Underwriting Decision: {decision}
Illustrative Expected Credit Loss: {
    f"{ecl_estimate:,.2f}" if ecl_estimate is not None else "Not available"
}

RISK-INCREASING SHAP REASONS:
{json.dumps(increasing_reasons, indent=2, default=str)}

RISK-REDUCING SHAP REASONS:
{json.dumps(reducing_reasons, indent=2, default=str)}

Return ONLY valid JSON with the following structure:

{{
    "risk_summary": "A concise explanation of the applicant's modelled risk.",
    "positive_risk_factors": [
        "Risk-increasing factor 1",
        "Risk-increasing factor 2"
    ],
    "mitigating_factors": [
        "Risk-reducing factor 1",
        "Risk-reducing factor 2"
    ],
    "decision_explanation": "Explain the supplied decision without changing it.",
    "limitations": "Mention that this is a model-based assessment, not a guarantee."
}}

Keep the language professional, concise and suitable for a credit analyst.
"""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "temperature": 0.2,
            },
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        explanation = json.loads(response.text)

        required_keys = {
            "risk_summary",
            "positive_risk_factors",
            "mitigating_factors",
            "decision_explanation",
            "limitations",
        }

        if not required_keys.issubset(explanation):
            raise ValueError("Gemini response is missing required fields.")

        # Preserve the original model decision and PD.
        explanation["applicant_id"] = applicant_id
        explanation["probability_of_default"] = probability_of_default
        explanation["risk_grade"] = risk_grade
        explanation["underwriting_decision"] = decision

        return explanation

    except Exception as error:
        raise RuntimeError(
            f"Could not generate underwriting explanation: {error}"
        ) from error
