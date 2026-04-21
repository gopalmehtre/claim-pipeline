"""
ID Agent Node

Processes pages classified as:
  - identity_document
  - claim_forms

Extracts: patient name, date of birth, ID numbers, policy details,
          insurer name, contact info.
"""

from __future__ import annotations

from app.llm_client import call_llm_json
from app.pdf_utils import extract_page_text
from app.state import ClaimState

RELEVANT_TYPES = {"identity_document", "claim_forms"}

SYSTEM_PROMPT = """You are an expert at extracting identity and policy information from insurance claim documents.

Extract the following fields from the provided document text. If a field is not present, use null.

Return ONLY a valid JSON object with this exact schema:
{
  "patient_name": "Full name of the patient",
  "date_of_birth": "DOB in YYYY-MM-DD format if possible, else as found",
  "age": "Age if stated",
  "gender": "Male/Female/Other",
  "id_numbers": {
    "aadhaar": "12-digit Aadhaar number or null",
    "pan": "PAN card number or null",
    "passport": "Passport number or null",
    "driving_license": "DL number or null",
    "other": "Any other ID number or null"
  },
  "policy_details": {
    "policy_number": "Insurance policy number",
    "insurer_name": "Name of the insurance company",
    "plan_name": "Name of the insurance plan",
    "sum_insured": "Sum insured amount",
    "policy_start_date": "Policy start date",
    "policy_end_date": "Policy expiry date"
  },
  "contact_info": {
    "address": "Full address",
    "phone": "Phone number",
    "email": "Email address"
  },
  "nominee": "Nominee name if present",
  "relationship_to_insured": "Relationship if patient differs from insured"
}

Do not include any explanation or markdown. Return only the JSON."""


async def id_agent(state: ClaimState) -> ClaimState:
    """
    LangGraph node: extract identity information from relevant pages.
    """
    pdf_path = state["pdf_path"]
    classifications = state.get("page_classifications", {})
    extracted_data = dict(state.get("extracted_data", {}))
    errors = list(state.get("errors", []))

    # Find pages assigned to this agent
    relevant_pages = [
        int(page_num)
        for page_num, doc_type in classifications.items()
        if doc_type in RELEVANT_TYPES
    ]

    if not relevant_pages:
        extracted_data["identity"] = {"note": "No identity/claim form pages found"}
        return {**state, "extracted_data": extracted_data, "errors": errors}

    try:
        text = extract_page_text(pdf_path, relevant_pages)
        user_message = (
            f"Extract identity and policy details from the following insurance document pages "
            f"(pages {sorted(relevant_pages)}):\n\n{text}"
        )
        result = call_llm_json(SYSTEM_PROMPT, user_message, max_tokens=1500)
        result["source_pages"] = sorted(relevant_pages)
        extracted_data["identity"] = result

    except Exception as exc:
        errors.append(f"ID agent error on pages {relevant_pages}: {exc}")
        extracted_data["identity"] = {"error": str(exc), "source_pages": relevant_pages}

    return {**state, "extracted_data": extracted_data, "errors": errors}
