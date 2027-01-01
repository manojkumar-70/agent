"""Pydantic models shared across all agents."""
from __future__ import annotations
from enum import Enum
from typing import Any, Optional, TypedDict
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
    department: Optional[str] = None
    doc_type: Optional[str] = None
    academic_year: Optional[str] = None
    category: Optional[str] = None
    relevance_score: float = 0.0


class Conflict(BaseModel):
    doc_a: str
    doc_b: str
    description: str
    metric: Optional[str] = None
    value_a: Optional[str] = None
    value_b: Optional[str] = None
    date_a: Optional[str] = None
    date_b: Optional[str] = None
    resolved: bool = False
    governing_doc: Optional[str] = None
    resolution: Optional[str] = None


class PolicyDraft(BaseModel):
    query_analysis: QueryAnalysis
    retrieved_chunks: list[DocumentChunk]
    draft_answer: str
    citations: list[str]
    applicable_sections: list[str] = Field(default_factory=list)
    academic_years: list[str] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    has_conflict: bool = False
    is_answerable: bool = True
    unanswerable_reason: Optional[str] = None


# ─── Verification Agent output ────────────────────────────────────────────────

class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    CONFLICTING = "CONFLICTING"


class ClaimResult(BaseModel):
    claim: str
    supported: bool
    evidence_doc: Optional[str] = None
    evidence_page: Optional[int] = None
    evidence_quote: Optional[str] = None
    reason: str = ""


class CitationCheck(BaseModel):
    citation: str
    valid: bool
    doc_name: Optional[str] = None
    page: Optional[int] = None
    reason: str = ""


class VerificationResult(BaseModel):
    status: VerificationStatus
    confidence: float = 0.0
    confidence_basis: str = "evidence_score (not a calibrated probability)"
    claims: list[ClaimResult] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_checks: list[CitationCheck] = Field(default_factory=list)
    fabricated_citations: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    resolved_conflicts: list[str] = Field(default_factory=list)
    notes: str = ""
    attempts: int = 1
    requires_human_review: bool = False
    fallback_used: bool = False


# ─── Review Agent output ──────────────────────────────────────────────────────

class ReviewedResponse(BaseModel):
    policy_draft: PolicyDraft
    final_answer: str
    status: str            # answered | conflict | escalated | needs_clarification
    confidence: float
    confidence_basis: str = "evidence_score (not a calibrated probability)"
    reviewer_notes: str
    applicability_notes: str = ""
    exceptions_noted: list[str] = Field(default_factory=list)
    citations: list[str]
    conflict_resolution: Optional[str] = None
    escalation_target: Optional[str] = None
    verification: Optional[VerificationResult] = None
    human_review_required: bool = False


# ─── LangGraph shared state ───────────────────────────────────────────────────

class HelpdeskState(BaseModel):
    question: str
    query_analysis: Optional[QueryAnalysis] = None
    policy_draft: Optional[PolicyDraft] = None
    response: Optional[ReviewedResponse] = None
    error: Optional[str] = None


class HelpdeskGraphState(TypedDict, total=False):
    """Typed state passed between LangGraph nodes."""
    question: str
    query_analysis: QueryAnalysis
    policy_draft: PolicyDraft
    response: ReviewedResponse
    verification: VerificationResult
    verification_attempts: int
    retrieval_attempts: int
