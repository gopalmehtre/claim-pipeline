"""
Segregator Agent Node

Analyzes every page of the PDF using the LLM and classifies each page
into one of the 9 supported document types. The classification result
is stored in state["page_classifications"] as:

    {"1": "identity_document", "2": "itemized_bill", ...}
"""

from __future__ import annotations

import json

from app.llm_client import call_llm_json
from app.pdf_utils import extract_page_text, get_page_count, pdf_page_to_base64_png
from app.state import ClaimState

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DOCUMENT_TYPES = [
    "claim_forms",
    "cheque_or_bank_details",
    "identity_document",
    "itemized_bill",
    "discharge_summary",
    "prescription",
    "investigation_report",
    "cash_receipt",
    "other",
]

SYSTEM_PROMPT = """You are an expert insurance document classifier.

Your job is to analyze each page of an insurance claim PDF and classify it into exactly one of these document types:
- claim_forms           : Standard claim submission forms
- cheque_or_bank_details: Cheque images, bank account info, NEFT details
- identity_document     : Aadhaar, PAN, passport, driving license, policy card, insurance ID
- itemized_bill         : Hospital bills listing medical services, room charges, procedures with costs
- discharge_summary     : Medical discharge summaries with diagnosis, treatment, dates
- prescription          : Doctor prescriptions listing medications
- investigation_report  : Lab reports, radiology reports, pathology results
- cash_receipt          : Payment receipts, cash memos
- other                 : Anything that does not fit the above categories

You will receive the extracted text content of each page, numbered.

Respond with ONLY a valid JSON object mapping page number (as a string) to document type.
Example:
{
  "1": "claim_forms",
  "2": "identity_document",
  "3": "itemized_bill",
  "4": "discharge_summary"
}

Do not include any explanation or markdown fences. Return only the JSON."""


# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------

async def segregator_agent(state: ClaimState) -> ClaimState:
    """
    LangGraph node: classify every page of the PDF.
    """
    pdf_path = state["pdf_path"]
    errors = list(state.get("errors", []))

    try:
        total_pages = get_page_count(pdf_path)
        all_page_numbers = list(range(1, total_pages + 1))

        # Build a combined text prompt with all pages
        combined_text = extract_page_text(pdf_path, all_page_numbers)

        # If the PDF has no extractable text (scanned), use vision (base64)
        if not combined_text.strip():
            classifications = await _classify_with_vision(pdf_path, total_pages)
        else:
            user_message = (
                f"Below is the extracted text content of a {total_pages}-page insurance claim PDF.\n"
                f"Classify EACH page into one of the allowed document types.\n\n"
                f"{combined_text}"
            )
            classifications = call_llm_json(SYSTEM_PROMPT, user_message, max_tokens=1024)

        # Validate / normalise
        validated: dict[str, str] = {}
        for page_num in all_page_numbers:
            key = str(page_num)
            doc_type = classifications.get(key, "other")
            if doc_type not in DOCUMENT_TYPES:
                doc_type = "other"
            validated[key] = doc_type

        return {
            **state,
            "page_classifications": validated,
            "errors": errors,
        }

    except Exception as exc:
        errors.append(f"Segregator agent error: {exc}")
        # Fallback: mark all pages as "other"
        total_pages = get_page_count(pdf_path)
        fallback = {str(i): "other" for i in range(1, total_pages + 1)}
        return {
            **state,
            "page_classifications": fallback,
            "errors": errors,
        }


async def _classify_with_vision(pdf_path: str, total_pages: int) -> dict[str, str]:
    """
    Fallback: render each page as a PNG image and send to the vision model.
    Used when text extraction yields nothing (scanned PDFs).
    """
    from app.llm_client import call_llm_json

    classifications: dict[str, str] = {}

    for page_num in range(1, total_pages + 1):
        b64_png = pdf_page_to_base64_png(pdf_path, page_num)
        user_content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{b64_png}",
                },
            },
            {
                "type": "text",
                "text": (
                    f"This is page {page_num} of an insurance claim PDF. "
                    f"Classify it. Respond with ONLY a JSON object: "
                    f'{{"{page_num}": "<document_type>"}}'
                ),
            },
        ]
        result = call_llm_json(SYSTEM_PROMPT, user_content, max_tokens=256)
        classifications.update(result)

    return classifications
