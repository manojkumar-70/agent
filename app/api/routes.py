"""FastAPI routes for the helpdesk backend."""
from __future__ import annotations
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agents.graph import run_helpdesk
from app.core.document_processor import ingest_document, document_count
from app.core.database import init_db, save_query, get_history
from app.core.config import DOCUMENTS_DIR

logger = logging.getLogger(__name__)

app = FastAPI(title="Campus Policy Helpdesk API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    init_db()


class QueryRequest(BaseModel):
    question: str


@app.post("/query")
async def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is empty.")
    state = run_helpdesk(req.question)
    resp = state.get("response")
    if resp is None:
        raise HTTPException(status_code=500, detail="Pipeline returned no response.")

    qa = state.get("query_analysis")
    save_query(
        question=req.question,
        category=qa.category if qa else "Unknown",
        status=resp.status,
        answer=resp.final_answer,
        citations=resp.citations,
        confidence=resp.confidence,
    )

    verification = getattr(resp, "verification", None)
    return {
        "question": req.question,
        "category": qa.category if qa else "Unknown",
        "intent": qa.intent if qa else "",
        "answer": resp.final_answer,
        "status": resp.status,
        "confidence": resp.confidence,
        "citations": resp.citations,
        "conflicts": [c.dict() for c in state["policy_draft"].conflicts] if state.get("policy_draft") else [],
        "reviewer_notes": resp.reviewer_notes,
        "escalation_target": resp.escalation_target,
        "human_review_required": getattr(resp, "human_review_required", False),
        "verification": verification.model_dump(mode="json") if verification else None,
    }


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".docx", ".doc", ".txt"):
        raise HTTPException(status_code=400, detail="Unsupported file type.")
    dest = DOCUMENTS_DIR / file.filename
    dest.write_bytes(await file.read())
    count = ingest_document(dest)
    return {"filename": file.filename, "chunks_indexed": count}


@app.get("/status")
async def status():
    return {"document_chunks": document_count(), "status": "ok"}


@app.get("/history")
async def history(limit: int = 20):
    return get_history(limit)
