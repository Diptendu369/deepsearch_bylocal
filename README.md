# Deep Researcher (Local)

A local, privacy-preserving deep research agent that ingests documents, generates local embeddings, retrieves relevant context, and synthesizes answers without using external web search APIs.

## Features
- Local embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`)
- Lightweight in-memory vector store using cosine similarity
- Robust PDF/DOCX/TXT ingestion with PyMuPDF fallback for tricky PDFs
- FastAPI API with interactive Swagger docs
- Endpoints to upload documents and query for answers
- Debug endpoint to inspect current embedding store

## Project structure
```
.
├─ app/
│  └─ routes.py                 # FastAPI routes (mounted under /query)
├─ services/
│  ├─ document_service.py       # Ingestion, chunking, embedding, storing
│  ├─ query_service.py          # Query -> embed -> retrieve -> synthesize
│  └─ vector_store.py           # In-memory cosine-similarity store
├─ data/                        # Local data (ignored by git)
├─ models/                      # Local models (ignored by git)
├─ output/                      # Exports (ignored by git)
├─ main.py                      # FastAPI app entrypoint
├─ requirements.txt             # Python dependencies
└─ README.md
```

## Setup (Windows)
1) Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies
```powershell
pip install -r requirements.txt
# Recommended for better PDF text extraction
pip install PyMuPDF
```

> Note: The first time you run, `sentence-transformers` will download a small embedding model.

## Run the API
```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
Open Swagger UI at:
```
http://127.0.0.1:8000/docs
```

## API Endpoints
All endpoints are mounted under the `/query` prefix via `main.py`.

- POST `/query/upload/`
  - Form-data: `file` (pdf/docx/txt)
  - Description: Upload and index a document. The file is stored under `data/` and chunked, embedded, and added to the vector store.

- POST `/query/query/`
  - Form-data: `query` (string), `top_k` (int, optional, default=3)
  - Description: Embed the query, retrieve top-k chunks, and return relevant excerpts.

- GET `/query/debug/state`
  - Description: Inspect the current number of embeddings and sample sources for quick verification after uploads.

### Example usage (Swagger UI)
1) Upload: `POST /query/upload/` and pick a file (`data/yourfile.pdf`).
2) Query: `POST /query/query/` with `query="List the skills from the resume"`, `top_k=3`.

### Example curl
```bash
# Upload
curl -X POST "http://127.0.0.1:8000/query/upload/" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data/diptendu_resume.pdf;type=application/pdf"

# Query
curl -X POST "http://127.0.0.1:8000/query/query/" \
  -H "accept: application/json" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "query=List the skills from the resume&top_k=3"

# Debug
curl -X GET "http://127.0.0.1:8000/query/debug/state"
```

## Troubleshooting
- "No relevant documents found."
  - Check GET `/query/debug/state` for `embedding_count`.
  - If 0, the upload likely extracted no text. For PDFs, install `PyMuPDF` and re-upload. If still 0, the PDF may be scanned; try `.docx` or `.txt`, or add OCR support.

- 422 Validation Error on `/query/query/`
  - Ensure you provide `query` and a valid integer `top_k`. In Swagger, turn OFF "Send empty value" for `top_k`.

- Slow first run
  - The embedding model downloads the first time. Subsequent runs are faster.

## Design notes
- No external web search APIs are used. All indexing, embeddings, and retrieval are local.
- The answer synthesis currently returns coherent excerpts for speed and minimal dependencies. You can add a lightweight local LLM later for more fluent answers.

## Optional enhancements
- OCR fallback for scanned PDFs (pytesseract + Tesseract)
- Local LLM-based synthesis for more natural answers
- Export endpoint to produce Markdown/PDF research reports
- Persistent vector store (e.g., FAISS) for large corpora

## Git & Ignore Policy
The repository includes a `.gitignore` that excludes:
- `models/`, `venv/`, `.venv/`, `.env`
- `data/`, `output/`
- caches and common Python artifacts

If you want to version control `data/` or `output/`, remove them from `.gitignore`.
