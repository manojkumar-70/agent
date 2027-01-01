"""Hardened FastAPI routes for the Campus Policy Helpdesk backend."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agents.graph import run_helpdesk
from app.core.config import DOCUMENTS_DIR
from app.core.database import get_history, init_db, save_query
from app.core.document_processor import document_count, ingest_document
from app.core.llm_provider import get_provider_status, redact_secrets
from app.core.migrations import run_migrations
from app.core.security import (
    RateLimiter,
    configure_structured_logging,
    detect_prompt_injection,
    validate_upload_file,
)

logger = logging.getLogger(__name__)
_rate_limiter = RateLimiter(
    max_requests=int(os.getenv("RATE_LIMIT_PER_MIN", "60")),
    window_seconds=60,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_structured_logging()
    run_migrations()
    init_db()
    yield


app = FastAPI(
    title="Campus Policy Helpdesk API",
    version="2.0.0",
    lifespan=lifespan,
)

_allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


def _check_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again shortly.")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


@app.get("/health")
async def health():
    """Liveness probe."""
    return {"status": "ok", "service": "campus-policy-helpdesk"}


@app.get("/ready")
async def ready():
    """Readiness probe checking SQLite migrations, vectorstore, and provider status."""
    try:
        chunks = document_count()
        provider = get_provider_status()
        return {
            "status": "ready",
            "document_chunks": chunks,
            "provider": provider["provider"],
            "model": provider["model"],
            "key_status": provider["key_status"],
        }
    except Exception as exc:
        logger.error("Readiness check failed: %s", redact_secrets(str(exc)))
        raise HTTPException(status_code=503, detail="Service not ready.")


@app.post("/query")
async def query(req: QueryRequest, request: Request):
    _check_rate_limit(request)
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")

    injection_hits = detect_prompt_injection(question)
    if injection_hits:
        raise HTTPException(
            status_code=400,
            detail="Query rejected by prompt-injection safeguard. Please ask a normal policy question.",
        )

    try:
        state = run_helpdesk(question)
    except Exception as exc:
        logger.error("Pipeline error: %s", redact_secrets(str(exc)))
        raise HTTPException(status_code=500, detail=redact_secrets(str(exc)))

    resp = state.get("response")
    if resp is None:
        raise HTTPException(status_code=500, detail="Pipeline returned no response.")

    qa = state.get("query_analysis")
    save_query(
        question=question,
        category=qa.category if qa else "Unknown",
        status=resp.status,
        answer=resp.final_answer,
        citations=resp.citations,
        confidence=resp.confidence,
    )

    verification = getattr(resp, "verification", None)
    return {
        "question": question,
        "category": qa.category if qa else "Unknown",
        "intent": qa.intent if qa else "",
        "answer": resp.final_answer,
        "status": resp.status,
        "confidence": resp.confidence,
        "confidence_basis": getattr(resp, "confidence_basis", "evidence_score (not a calibrated probability)"),
        "citations": resp.citations,
        "conflicts": [c.model_dump() for c in state["policy_draft"].conflicts] if state.get("policy_draft") else [],
        "reviewer_notes": resp.reviewer_notes,
        "escalation_target": resp.escalation_target,
        "human_review_required": getattr(resp, "human_review_required", False),
        "verification": verification.model_dump(mode="json") if verification else None,
    }


@app.post("/ingest")
async def ingest(request: Request, file: UploadFile = File(...)):
    _check_rate_limit(request)
    data = await file.read()
    ok, safe_name, err = validate_upload_file(file.filename or "", data)
    if not ok:
        raise HTTPException(status_code=400, detail=err)

    dest = (DOCUMENTS_DIR / safe_name).resolve()
    if dest.parent != DOCUMENTS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid upload path.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    try:
        count = ingest_document(dest)
    except Exception as exc:
        logger.error("Ingest failed for %s: %s", safe_name, redact_secrets(str(exc)))
        raise HTTPException(status_code=500, detail="Failed to index uploaded document.")
    return {"filename": safe_name, "chunks_indexed": count}


@app.get("/status")
async def status():
    return {"document_chunks": document_count(), "status": "ok"}


@app.get("/history")
async def history(limit: int = 20):
    bounded = max(1, min(limit, 200))
    return get_history(bounded)
