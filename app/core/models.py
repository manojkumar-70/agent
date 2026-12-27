"""Pydantic models shared across all agents."""
from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, Field


# ─── Query Agent output ───────────────────────────────────────────────────────

class QueryEntities(BaseModel):
    semester: Optional[str] = None
    attendance_percentage: Optional[float] = None
    examination_type: Optional[str] = None
    scholarship_category: Optional[str] = None
    subject: Optional[str] = None
    other: dict[str, Any] = Field(default_factory=dict)


class QueryAnalysis(BaseModel):
    original_query: str
    category: str          # Attendance | Examinations | Library | Scholarships | General
    intent: str
    entities: QueryEntities
    clarification_required: bool = False
    clarification_question: Optional[str] = None
    normalized_query: str
    confidence: float = 1.0
    is_policy_related: bool = True


# ─── Policy Agent output ──────────────────────────────────────────────────────

class DocumentChunk(BaseModel):
    doc_id: str
    doc_name: str
    page: Optional[int] = None
    section: Optional[str] = None
    text: str
    pub_date: Optional[str] = None
    effective_date: Optional[str] = None
    relevance_score: float = 0.0


class Conflict(BaseModel):
    doc_a: str
    doc_b: str
    description: str


class PolicyDraft(BaseModel):
    query_analysis: QueryAnalysis
    retrieved_chunks: list[DocumentChunk]
    draft_answer: str
    citations: list[str]
    conflicts: list[Conflict] = Field(default_factory=list)
    has_conflict: bool = False
    is_answerable: bool = True
    unanswerable_reason: Optional[str] = None


# ─── Review Agent output ──────────────────────────────────────────────────────

class ReviewedResponse(BaseModel):
    policy_draft: PolicyDraft
    final_answer: str
    status: str            # answered | conflict | escalated | needs_clarification
    confidence: float
    reviewer_notes: str
    citations: list[str]
    conflict_resolution: Optional[str] = None
    escalation_target: Optional[str] = None


# ─── LangGraph shared state ───────────────────────────────────────────────────

class HelpdeskState(BaseModel):
    question: str
    query_analysis: Optional[QueryAnalysis] = None
    policy_draft: Optional[PolicyDraft] = None
    response: Optional[ReviewedResponse] = None
    error: Optional[str] = None
