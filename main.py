"""
Claim Processing Pipeline
FastAPI + LangGraph multi-agent PDF extraction service
"""

import os
import tempfile
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from app.graph.pipeline import build_pipeline

load_dotenv()

app = FastAPI(
    title="Claim Processing Pipeline",
    description="Processes insurance claim PDFs using LangGraph multi-agent extraction",
    version="1.0.0",
)


@app.get("/")
async def root():
    return {"status": "running", "message": "Claim Processing Pipeline API"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/process")
async def process_claim(
    claim_id: str = Form(...),
    file: UploadFile = File(...),
):
    """
    Process an insurance claim PDF.

    - **claim_id**: Unique identifier for the claim
    - **file**: PDF file containing claim documents

    Returns extracted data from all document types found in the PDF.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Save uploaded file to a temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pipeline = build_pipeline()

        initial_state = {
            "claim_id": claim_id,
            "pdf_path": tmp_path,
            "page_classifications": {},
            "extracted_data": {},
            "errors": [],
        }

        result = await pipeline.ainvoke(initial_state)

        return JSONResponse(
            content={
                "claim_id": claim_id,
                "status": "success",
                "data": result.get("extracted_data", {}),
                "page_classifications": result.get("page_classifications", {}),
                "errors": result.get("errors", []),
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        os.unlink(tmp_path)
