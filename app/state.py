"""
Shared state schema for the LangGraph claim processing pipeline.
"""

from typing import Any
from typing_extensions import TypedDict


class ClaimState(TypedDict):
    """
    State passed between all nodes in the LangGraph pipeline.

    Attributes:
        claim_id:             Unique claim identifier from the API request.
        pdf_path:             Absolute path to the uploaded PDF on disk.
        page_classifications: Map of page_number (1-indexed str) → document type.
                              Populated by the Segregator Agent.
        extracted_data:       Map of extraction category → extracted fields dict.
                              Built up by ID, Discharge, and Itemized Bill agents,
                              then finalised by the Aggregator.
        errors:               List of non-fatal error messages collected during
                              processing (e.g. a page that failed to OCR).
    """

    claim_id: str
    pdf_path: str
    page_classifications: dict[str, str]   # {"1": "identity_document", "2": "itemized_bill", ...}
    extracted_data: dict[str, Any]         # {"identity": {...}, "discharge_summary": {...}, ...}
    errors: list[str]
