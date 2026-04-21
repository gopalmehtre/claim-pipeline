"""
Itemized Bill Agent Node

Processes pages classified as:
  - itemized_bill
  - cash_receipt
  - cheque_or_bank_details

Extracts: every line item with costs, subtotals, grand total,
          bank / payment details.
"""

from __future__ import annotations

from app.llm_client import call_llm_json
from app.pdf_utils import extract_page_text
from app.state import ClaimState

RELEVANT_TYPES = {"itemized_bill", "cash_receipt", "cheque_or_bank_details"}

SYSTEM_PROMPT = """You are a financial document extraction specialist for insurance claims.

Extract all billing and payment information from the provided document pages.
Calculate the total_amount by summing all line items if the grand total is not explicitly stated.
If a field is not present, use null.

Return ONLY a valid JSON object with this exact schema:
{
  "billing_entity": {
    "hospital_name": "Name of the hospital/clinic",
    "address": "Billing address",
    "gstin": "GST registration number",
    "phone": "Phone number"
  },
  "bill_details": {
    "bill_number": "Invoice / bill number",
    "bill_date": "Date of the bill (YYYY-MM-DD if possible)",
    "patient_name": "Patient name on bill",
    "uhid": "Unique Hospital ID",
    "ip_op_number": "IP/OP number"
  },
  "line_items": [
    {
      "description": "Description of service/item",
      "category": "Room Rent/ICU/Surgery/Pharmacy/Lab/Radiology/Consultation/Other",
      "quantity": 1,
      "unit_price": 0.00,
      "amount": 0.00,
      "date": "Date of service or null"
    }
  ],
  "subtotals": {
    "room_charges": 0.00,
    "icu_charges": 0.00,
    "surgery_charges": 0.00,
    "pharmacy": 0.00,
    "lab_investigations": 0.00,
    "radiology": 0.00,
    "consultation_fees": 0.00,
    "other_charges": 0.00
  },
  "taxes_and_discounts": {
    "discount": 0.00,
    "gst": 0.00,
    "other_deductions": 0.00
  },
  "total_amount": 0.00,
  "amount_paid": 0.00,
  "amount_due": 0.00,
  "payment_details": [
    {
      "mode": "Cash/Cheque/UPI/NEFT/Card",
      "amount": 0.00,
      "reference_number": "Cheque/UTR/transaction ref",
      "date": "Payment date",
      "bank_name": "Bank name if applicable"
    }
  ],
  "currency": "INR"
}

IMPORTANT: total_amount must be the sum of all line item amounts minus discounts plus taxes.
Do not include any explanation or markdown. Return only the JSON."""


async def itemized_bill_agent(state: ClaimState) -> ClaimState:
    """
    LangGraph node: extract billing and payment information from relevant pages.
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
        extracted_data["billing"] = {"note": "No billing/receipt pages found"}
        return {**state, "extracted_data": extracted_data, "errors": errors}

    try:
        text = extract_page_text(pdf_path, relevant_pages)
        user_message = (
            f"Extract complete billing and payment information from the following insurance document pages "
            f"(pages {sorted(relevant_pages)}):\n\n{text}"
        )
        result = call_llm_json(SYSTEM_PROMPT, user_message, max_tokens=3000)
        result["source_pages"] = sorted(relevant_pages)

        # Ensure total_amount is computed if missing
        if result.get("total_amount") in (None, 0, 0.0):
            items = result.get("line_items") or []
            computed_total = sum(
                float(item.get("amount") or 0) for item in items
            )
            taxes = result.get("taxes_and_discounts") or {}
            computed_total += float(taxes.get("gst") or 0)
            computed_total -= float(taxes.get("discount") or 0)
            result["total_amount"] = round(computed_total, 2)

        extracted_data["billing"] = result

    except Exception as exc:
        errors.append(f"Itemized bill agent error on pages {relevant_pages}: {exc}")
        extracted_data["billing"] = {"error": str(exc), "source_pages": relevant_pages}

    return {**state, "extracted_data": extracted_data, "errors": errors}
