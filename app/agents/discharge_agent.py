"""
Discharge Summary Agent Node

Processes pages classified as:
  - discharge_summary
  - prescription
  - investigation_report

Extracts: diagnosis, admit/discharge dates, physician details,
          medications, lab findings.
"""

from __future__ import annotations

from app.llm_client import call_llm_json
from app.pdf_utils import extract_page_text
from app.state import ClaimState

RELEVANT_TYPES = {"discharge_summary", "prescription", "investigation_report"}

SYSTEM_PROMPT = """You are a medical document extraction specialist for insurance claims.

Extract clinical information from the provided medical document pages.
If a field is not present, use null.

Return ONLY a valid JSON object with this exact schema:
{
  "discharge_summary": {
    "hospital_name": "Name of the hospital",
    "hospital_address": "Hospital address",
    "admission_date": "Date of admission (YYYY-MM-DD if possible)",
    "discharge_date": "Date of discharge (YYYY-MM-DD if possible)",
    "length_of_stay_days": "Number of days admitted (integer)",
    "ward_type": "General/Semi-private/Private/ICU",
    "primary_diagnosis": "Primary diagnosis / ICD code",
    "secondary_diagnoses": ["List of secondary diagnoses"],
    "presenting_complaints": "Chief complaints at admission",
    "treatment_summary": "Summary of treatment given",
    "procedures_performed": ["List of surgical or medical procedures"],
    "discharge_condition": "Condition at discharge",
    "discharge_instructions": "Instructions given at discharge",
    "follow_up": "Follow-up plan"
  },
  "physician_details": {
    "treating_doctor": "Name of treating physician",
    "designation": "Specialty / designation",
    "registration_number": "Medical council reg. number"
  },
  "prescriptions": [
    {
      "medicine_name": "Name of drug",
      "dosage": "Dose strength",
      "frequency": "How often",
      "duration": "For how long",
      "route": "Oral/IV/etc."
    }
  ],
  "investigation_reports": [
    {
      "test_name": "Name of test",
      "result": "Result value",
      "unit": "Unit of measurement",
      "reference_range": "Normal range",
      "date": "Date of test",
      "interpretation": "Normal/Abnormal/Critical"
    }
  ]
}

Do not include any explanation or markdown. Return only the JSON."""


async def discharge_summary_agent(state: ClaimState) -> ClaimState:
    """
    LangGraph node: extract medical/clinical information from relevant pages.
    """
    pdf_path = state["pdf_path"]
    classifications = state.get("page_classifications", {})
    extracted_data = dict(state.get("extracted_data", {}))
    errors = list(state.get("errors", []))

    relevant_pages = [
        int(page_num)
        for page_num, doc_type in classifications.items()
        if doc_type in RELEVANT_TYPES
    ]

    if not relevant_pages:
        extracted_data["medical"] = {"note": "No medical document pages found"}
        return {**state, "extracted_data": extracted_data, "errors": errors}

    try:
        text = extract_page_text(pdf_path, relevant_pages)
        user_message = (
            f"Extract clinical and medical information from the following insurance document pages "
            f"(pages {sorted(relevant_pages)}):\n\n{text}"
        )
        result = call_llm_json(SYSTEM_PROMPT, user_message, max_tokens=2048)
        result["source_pages"] = sorted(relevant_pages)
        extracted_data["medical"] = result

    except Exception as exc:
        errors.append(f"Discharge summary agent error on pages {relevant_pages}: {exc}")
        extracted_data["medical"] = {"error": str(exc), "source_pages": relevant_pages}

    return {**state, "extracted_data": extracted_data, "errors": errors}
