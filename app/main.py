"""FastAPI app for the Campus Placement AI Copilot.

Run locally:
    pip install -r requirements.txt
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000  (UI)  or  /docs  (API explorer).

No API key is required. Sample notices are seeded into SQLite on first
run so a recruiter can try the app immediately; set SEED_SAMPLES=0 to
start with an empty database.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.copilot import (
    Chunk,
    Copilot,
    check_eligibility,
    chunk_text,
    extract_deadlines,
    extract_eligibility_rules,
    mock_interview_questions,
)
from app.db import Store

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "sample_data"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class EligibilityRequest(BaseModel):
    batch: int
    cgpa: float = Field(ge=0, le=10)
    backlogs: int = Field(ge=0)
    document_id: int | None = None
    rule: dict | None = None  # explicit rule, used if document_id is absent


class MockInterviewRequest(BaseModel):
    jd_text: str = Field(min_length=1)


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for a PDF or plain-text file."""
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(data))
        return [(i, page.extract_text() or "")
                for i, page in enumerate(reader.pages, start=1)]
    return [(1, data.decode("utf-8", errors="ignore"))]


def ingest(store: Store, filename: str, data: bytes) -> dict:
    pages = extract_pages(filename, data)
    chunks: list[Chunk] = []
    full_text_parts: list[str] = []
    for page_no, text in pages:
        full_text_parts.append(text)
        chunks.extend(chunk_text(filename, text, page=page_no))
    if not chunks:
        raise HTTPException(status_code=400,
                            detail="No readable text found in the file.")
    deadlines = extract_deadlines(" ".join(full_text_parts))
    doc_id = store.add_document(filename, chunks, deadlines)
    return {"document_id": doc_id, "file": filename,
            "pages": len(pages), "chunks_added": len(chunks),
            "deadlines_found": len(deadlines), "deadlines": deadlines}


def seed_samples(store: Store) -> None:
    if store.list_documents():
        return
    for path in sorted(SAMPLE_DIR.glob("*.txt")):
        ingest(store, path.name, path.read_bytes())


def create_app(db_path: str | None = None,
               seed: bool | None = None) -> FastAPI:
    db_path = db_path or os.environ.get(
        "COPILOT_DB", str(BASE_DIR / "data" / "copilot.db"))
    if seed is None:
        seed = os.environ.get("SEED_SAMPLES", "1") != "0"
    store = Store(db_path)
    if seed:
        seed_samples(store)
    state = {"copilot": Copilot(store.all_chunks())}

    app = FastAPI(
        title="Campus Placement AI Copilot",
        description="Tamil + English placement notice assistant with "
                    "citations, eligibility checks and deadline tracking.",
        version="1.0.0",
    )
    app.state.store = store

    def refresh_index() -> None:
        state["copilot"] = Copilot(store.all_chunks())

    # -- UI and health ---------------------------------------------------
    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @app.get("/api/health")
    def health() -> dict:
        docs = store.list_documents()
        return {"status": "ok", "documents": len(docs),
                "chunks": sum(d["chunks"] for d in docs)}

    # -- documents -------------------------------------------------------
    @app.get("/api/documents")
    def documents() -> list[dict]:
        return store.list_documents()

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)) -> dict:
        if not file.filename or not file.filename.lower().endswith(
                (".pdf", ".txt", ".md")):
            raise HTTPException(status_code=400,
                                detail="Upload a PDF, .txt or .md file.")
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413,
                                detail="File is larger than 10 MB.")
        result = ingest(store, file.filename, data)
        refresh_index()
        return result

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: int) -> dict:
        if not store.delete_document(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        refresh_index()
        return {"deleted": document_id}

    # -- question answering ----------------------------------------------
    @app.post("/api/ask")
    def ask(body: AskRequest) -> dict:
        return state["copilot"].ask(body.question, top_k=body.top_k)

    # -- eligibility -----------------------------------------------------
    @app.post("/api/eligibility")
    def eligibility(body: EligibilityRequest) -> dict:
        if body.document_id is not None:
            if store.document_name(body.document_id) is None:
                raise HTTPException(status_code=404,
                                    detail="Document not found.")
            rule = extract_eligibility_rules(
                store.document_text(body.document_id))
        elif body.rule:
            rule = body.rule
        else:
            raise HTTPException(
                status_code=400,
                detail="Pass document_id or an explicit rule.")
        result = check_eligibility(body.batch, body.cgpa,
                                   body.backlogs, rule)
        result["rule"] = rule
        return result

    # -- deadlines -------------------------------------------------------
    @app.get("/api/deadlines")
    def deadlines(upcoming: bool = False) -> list[dict]:
        return store.list_deadlines(upcoming_only=upcoming)

    # -- mock interview --------------------------------------------------
    @app.post("/api/mock-interview")
    def mock_interview(body: MockInterviewRequest) -> dict:
        return mock_interview_questions(body.jd_text)

    # Legacy Week 1 paths, kept so old links keep working.
    app.post("/upload", include_in_schema=False)(upload)
    app.post("/ask", include_in_schema=False)(ask)
    app.post("/eligibility", include_in_schema=False)(eligibility)

    return app


app = create_app()
