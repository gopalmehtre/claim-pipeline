"""
PDF utility helpers shared across extraction agents.
"""

from __future__ import annotations

import base64
import io
import tempfile
from typing import List

import pdfplumber
from pypdf import PdfReader, PdfWriter


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_page_text(pdf_path: str, page_numbers: List[int]) -> str:
    """
    Extract plain text from the given 1-indexed page numbers of a PDF.
    Returns a single concatenated string.
    """
    texts: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num in page_numbers:
            idx = page_num - 1  # pdfplumber is 0-indexed
            if 0 <= idx < len(pdf.pages):
                page = pdf.pages[idx]
                text = page.extract_text() or ""
                tables = page.extract_tables() or []
                table_text = "\n".join(
                    "\t".join(str(cell) if cell else "" for cell in row)
                    for table in tables
                    for row in table
                )
                texts.append(f"--- Page {page_num} ---\n{text}\n{table_text}")
    return "\n\n".join(texts)


def get_page_count(pdf_path: str) -> int:
    """Return the total number of pages in the PDF."""
    reader = PdfReader(pdf_path)
    return len(reader.pages)


# ---------------------------------------------------------------------------
# Sub-PDF creation (pass only relevant pages to each agent)
# ---------------------------------------------------------------------------

def extract_pages_as_bytes(pdf_path: str, page_numbers: List[int]) -> bytes:
    """
    Create an in-memory PDF containing only the specified 1-indexed pages.
    Returns raw bytes of the sub-PDF.
    """
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for page_num in page_numbers:
        idx = page_num - 1
        if 0 <= idx < len(reader.pages):
            writer.add_page(reader.pages[idx])
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def save_pages_to_temp(pdf_path: str, page_numbers: List[int]) -> str:
    """
    Save the specified pages to a temporary PDF file.
    Returns the temp file path (caller is responsible for cleanup).
    """
    pdf_bytes = extract_pages_as_bytes(pdf_path, page_numbers)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        return tmp.name


def pdf_to_base64(pdf_path: str, page_numbers: List[int] | None = None) -> str:
    """
    Encode pages (or full PDF if page_numbers is None) to base64 for vision APIs.
    """
    if page_numbers:
        data = extract_pages_as_bytes(pdf_path, page_numbers)
    else:
        with open(pdf_path, "rb") as f:
            data = f.read()
    return base64.standard_b64encode(data).decode("utf-8")


def pdf_page_to_base64_png(pdf_path: str, page_number: int) -> str:
    """
    Render a single 1-indexed PDF page to a base64-encoded PNG image.
    Used for vision-based classification of scanned PDFs.
    """
    with pdfplumber.open(pdf_path) as pdf:
        idx = page_number - 1
        if 0 <= idx < len(pdf.pages):
            page = pdf.pages[idx]
            img = page.to_image(resolution=150)
            buffer = io.BytesIO()
            img.original.save(buffer, format="PNG")
            return base64.standard_b64encode(buffer.getvalue()).decode("utf-8")
    raise ValueError(f"Page {page_number} not found in {pdf_path}")
