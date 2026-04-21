# Claim Processing Pipeline

A **FastAPI + LangGraph** service that processes insurance claim PDFs using a multi-agent extraction pipeline powered by **Google Gemini** via the OpenAI-compatible SDK.

---

## Architecture

```
START
  │
  ▼
[Segregator Agent]   ← Uses Gemini to classify every page into 1 of 9 doc types
  │
  ├──────────────────┬──────────────────┐
  ▼                  ▼                  ▼
[ID Agent]   [Discharge Summary]  [Itemized Bill]    ← Parallel fan-out
  │                  │                  │
  └──────────────────┴──────────────────┘
                     │
                     ▼
               [Aggregator]   ← Merges results + builds claim summary
                     │
                     ▼
                    END
```

### Document Types (9)
| Type | Description |
|------|-------------|
| `claim_forms` | Standard claim submission forms |
| `cheque_or_bank_details` | Cheque images, NEFT / bank account info |
| `identity_document` | Aadhaar, PAN, passport, insurance ID card |
| `itemized_bill` | Hospital bills with per-item costs |
| `discharge_summary` | Medical discharge summary |
| `prescription` | Doctor prescriptions |
| `investigation_report` | Lab / radiology / pathology reports |
| `cash_receipt` | Payment receipts, cash memos |
| `other` | Anything else |

### Extraction Agents
| Agent | Handles | Extracts |
|-------|---------|----------|
| **ID Agent** | `identity_document`, `claim_forms` | Patient name, DOB, ID numbers, policy details |
| **Discharge Summary Agent** | `discharge_summary`, `prescription`, `investigation_report` | Diagnosis, admit/discharge dates, physician, medications, lab results |
| **Itemized Bill Agent** | `itemized_bill`, `cash_receipt`, `cheque_or_bank_details` | Line items, subtotals, grand total, payment details |

---

## Setup

### Prerequisites
- Python 3.11+
- A **Google Gemini API key** — get one free at [https://aistudio.google.com](https://aistudio.google.com)
- `poppler-utils` system package (required by `pdfplumber` for scanned PDF vision fallback)
  ```bash
  # Ubuntu/Debian
  sudo apt-get install poppler-utils
  # macOS
  brew install poppler
  # Windows — install from https://github.com/oschwartz10612/poppler-windows/releases
  ```

### Installation

```bash
git clone <repo>
cd claim_pipeline

# Create and activate virtual environment
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Environment Variables

Copy `.env.example` to `.env` and fill in your key:

```env
GEMINI_API_KEY=your-gemini-api-key-here
```

### Run locally

```bash
uvicorn main:app --reload --port 8000
```

API docs (Swagger UI) available at: http://localhost:8000/docs

---

## API Reference

### `GET /health`

Health check.

```json
{ "status": "healthy" }
```

### `POST /api/process`

Process a claim PDF.

**Request** (multipart/form-data)

| Field | Type | Description |
|-------|------|-------------|
| `claim_id` | string | Unique claim identifier |
| `file` | PDF file | The claim PDF |

**Response** (JSON)

```json
{
  "claim_id": "CLM-001",
  "status": "success",
  "page_classifications": {
    "1": "claim_forms",
    "2": "identity_document",
    "3": "discharge_summary",
    "4": "itemized_bill"
  },
  "data": {
    "_summary": {
      "claim_id": "CLM-001",
      "processed_at": "2025-01-01T10:00:00Z",
      "total_pages": 4,
      "document_types_found": { "claim_forms": 1, "identity_document": 1 },
      "patient_name": "John Doe",
      "policy_number": "POL-123456",
      "claimed_amount": 45000.00
    },
    "identity": { "..." : "..." },
    "medical": { "..." : "..." },
    "billing": { "..." : "..." }
  },
  "errors": []
}
```

**Example — Windows PowerShell (curl.exe)**

```powershell
curl.exe -X POST http://localhost:8000/api/process `
  -F "claim_id=CLM-001" `
  -F "file=@C:/path/to/claim.pdf"
```

**Example — Linux / macOS (bash)**

```bash
curl -X POST http://localhost:8000/api/process \
  -F "claim_id=CLM-001" \
  -F "file=@/path/to/claim.pdf"
```

**Example — Python**

```python
import requests

with open("claim.pdf", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/api/process",
        data={"claim_id": "CLM-001"},
        files={"file": ("claim.pdf", f, "application/pdf")},
    )
print(resp.json())
```

---

## Deployment

### Docker

```bash
docker build -t claim-pipeline .
docker run -p 8000:8000 -e GEMINI_API_KEY=your-key-here claim-pipeline
```

### Render / Railway / Fly.io

1. Push to GitHub
2. Connect the repo on Render/Railway
3. Set env var `GEMINI_API_KEY`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

---

## Project Structure

```
claim_pipeline/
├── main.py                    # FastAPI app + /api/process endpoint
├── requirements.txt
├── Dockerfile
├── .env.example               # Template — copy to .env and fill in key
├── .gitignore
└── app/
    ├── state.py               # LangGraph ClaimState TypedDict
    ├── pdf_utils.py           # PDF text extraction + page-to-PNG rendering
    ├── llm_client.py          # Gemini API wrapper (OpenAI-compatible SDK)
    ├── graph/
    │   └── pipeline.py        # LangGraph graph definition
    └── agents/
        ├── segregator.py      # Page classification agent
        ├── id_agent.py        # Identity extraction agent
        ├── discharge_agent.py # Medical extraction agent
        ├── itemized_bill_agent.py # Billing extraction agent
        └── aggregator.py      # Results merger
```

---

## Tech Stack
- **FastAPI** — REST API framework
- **LangGraph** — Agent workflow orchestration
- **Google Gemini** (`gemini-1.5-flash`) — LLM for classification and extraction, via OpenAI-compatible SDK
- **openai** Python SDK — Used as the HTTP client pointed at Gemini's endpoint
- **pdfplumber** — PDF text, table extraction, and page-to-image rendering
- **pypdf** — PDF page manipulation
