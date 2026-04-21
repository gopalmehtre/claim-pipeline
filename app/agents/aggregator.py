"""
Aggregator Node

Final node in the pipeline. Combines all extracted data from the three
extraction agents into a single coherent output, computes a claim summary,
and surfaces any unclassified ("other") pages.
"""

from __future__ import annotations

from datetime import datetime

from app.state import ClaimState


async def aggregator(state: ClaimState) -> ClaimState:
    """
    LangGraph node: merge all agent outputs into the final extracted_data.
    """
    claim_id = state["claim_id"]
    classifications = state.get("page_classifications", {})
    extracted = dict(state.get("extracted_data", {}))
    errors = list(state.get("errors", []))

    # Tally document types found
    type_counts: dict[str, int] = {}
    for doc_type in classifications.values():
        type_counts[doc_type] = type_counts.get(doc_type, 0) + 1

    # Gather "other" pages for transparency
    other_pages = [
        int(p) for p, t in classifications.items() if t == "other"
    ]

    # Build claim summary
    identity = extracted.get("identity") or {}
    billing = extracted.get("billing") or {}
    medical = extracted.get("medical") or {}

    discharge_info = medical.get("discharge_summary") or {}

    summary = {
        "claim_id": claim_id,
        "processed_at": datetime.utcnow().isoformat() + "Z",
        "total_pages": len(classifications),
        "document_types_found": type_counts,
        "unclassified_pages": other_pages,
        "patient_name": identity.get("patient_name"),
        "policy_number": (identity.get("policy_details") or {}).get("policy_number"),
        "insurer": (identity.get("policy_details") or {}).get("insurer_name"),
        "admission_date": discharge_info.get("admission_date"),
        "discharge_date": discharge_info.get("discharge_date"),
        "primary_diagnosis": discharge_info.get("primary_diagnosis"),
        "claimed_amount": billing.get("total_amount"),
        "processing_errors": errors,
    }

    extracted["_summary"] = summary

    return {**state, "extracted_data": extracted, "errors": errors}
