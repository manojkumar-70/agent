"""Unit and integration tests for every routing condition in the 4-agent graph."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agents.graph import get_graph, run_helpdesk
from app.agents.query_agent import _rule_based_classify
from app.agents.policy_agent import policy_agent_node
from app.agents.review_agent import review_agent_node
from app.agents.verification_agent import route_after_verification
from app.core import llm_provider as lp
from app.core.models import (
    Conflict,
    DocumentChunk,
    PolicyDraft,
    QueryAnalysis,
    QueryEntities,
    VerificationResult,
    VerificationStatus,
)


def test_graph_singleton_is_cached():
    g1 = get_graph()
    g2 = get_graph()
    assert g1 is g2


def test_ambiguous_question_requests_clarification(monkeypatch):
    monkeypatch.setattr(lp, "LLM_PROVIDER", "demo")
    qa = _rule_based_classify("Am I eligible?")
    assert qa["clarification_required"] is True
    assert qa["clarification_question"]

    state = run_helpdesk("Am I eligible?")
    resp = state["response"]
    assert resp.status == "needs_clarification"
    assert resp.confidence == 0.0
    assert resp.citations == []
    assert resp.verification is not None
    assert resp.verification.status == VerificationStatus.VERIFIED
    assert "not a calibrated probability" in resp.confidence_basis


def test_review_agent_extracts_exceptions_and_applicability(monkeypatch):
    monkeypatch.setattr(lp, "LLM_PROVIDER", "demo")
    qa = QueryAnalysis(
        original_query="What is the attendance rule for 2023?",
        category="Attendance",
        intent="Check attendance policy",
        entities=QueryEntities(),
        normalized_query="attendance rule",
    )
    chunk = DocumentChunk(
        doc_id="a1",
        doc_name="Academic_Handbook_2025.pdf",
        page=12,
        section="1.1 Attendance",
        academic_year="2024-25",
        text=(
            "Students must maintain 75% attendance in all courses. "
            "Medical condonation may be granted for attendance between 65% and 75% subject to Principal approval."
        ),
        relevance_score=0.75,
    )
    draft = PolicyDraft(
        query_analysis=qa,
        retrieved_chunks=[chunk],
        draft_answer="[Offline Extractive Answer] Students must maintain 75% attendance in all courses.",
        citations=["Academic_Handbook_2025.pdf, p.12"],
        applicable_sections=["1.1 Attendance"],
        academic_years=["2024-25"],
        is_answerable=True,
    )
    resp = review_agent_node({"policy_draft": draft})["response"]
    assert resp.exceptions_noted
    assert "condonation" in resp.exceptions_noted[0].lower()
    assert "2024-25" in resp.applicability_notes
    assert "2023" in resp.applicability_notes


def test_policy_agent_filters_fabricated_citations(monkeypatch):
    class HallucinatingLLM:
        def invoke(self, messages):
            class R:
                content = (
                    "Students need 75% attendance.\n"
                    "CITATIONS: [Academic_Handbook_2025.pdf, Fake_Ghost_Policy.pdf]"
                )
            return R()

    real_chunk = {
        "doc_id": "a1",
        "doc_name": "Academic_Handbook_2025.pdf",
        "page": "12",
        "section": "1.1 Attendance",
        "academic_year": "2024-25",
        "text": "Students need 75% attendance for semester exams.",
        "relevance_score": 0.80,
    }
    monkeypatch.setattr("app.agents.policy_agent.retrieve", lambda *a, **k: [real_chunk])
    monkeypatch.setattr("app.agents.policy_agent.keyword_retrieve", lambda *a, **k: [real_chunk])
    monkeypatch.setattr("app.agents.policy_agent.get_llm", lambda *a, **k: HallucinatingLLM())

    qa = QueryAnalysis(
        original_query="What is the minimum attendance?",
        category="Attendance",
        intent="Check attendance",
        entities=QueryEntities(),
        normalized_query="minimum attendance",
    )
    draft = policy_agent_node({"query_analysis": qa})["policy_draft"]
    assert "Academic_Handbook_2025.pdf" in draft.citations
    assert all("Fake_Ghost_Policy" not in c for c in draft.citations)
    assert draft.applicable_sections == ["1.1 Attendance"]
    assert draft.academic_years == ["2024-25"]


def test_route_after_verification_all_conditions():
    # VERIFIED -> end
    assert route_after_verification({
        "verification": VerificationResult(status=VerificationStatus.VERIFIED),
        "verification_attempts": 1,
        "retrieval_attempts": 0,
    }) == "end"

    # CONFLICTING -> end
    assert route_after_verification({
        "verification": VerificationResult(status=VerificationStatus.CONFLICTING, requires_human_review=True),
        "verification_attempts": 1,
        "retrieval_attempts": 0,
    }) == "end"

    # UNVERIFIED with retries remaining -> retrieve
    assert route_after_verification({
        "verification": VerificationResult(status=VerificationStatus.UNVERIFIED),
        "verification_attempts": 1,
        "retrieval_attempts": 0,
    }) == "retrieve"

    # UNVERIFIED with retries exhausted -> end
    assert route_after_verification({
        "verification": VerificationResult(status=VerificationStatus.UNVERIFIED),
        "verification_attempts": 1,
        "retrieval_attempts": 5,
    }) == "end"

    # PARTIALLY_VERIFIED with attempts remaining -> correction
    assert route_after_verification({
        "verification": VerificationResult(status=VerificationStatus.PARTIALLY_VERIFIED),
        "verification_attempts": 1,
        "retrieval_attempts": 0,
    }) == "correction"

    # PARTIALLY_VERIFIED with attempts exhausted -> end
    assert route_after_verification({
        "verification": VerificationResult(status=VerificationStatus.PARTIALLY_VERIFIED),
        "verification_attempts": 5,
        "retrieval_attempts": 0,
    }) == "end"


def test_unresolved_conflict_triggers_consistent_human_escalation(monkeypatch):
    monkeypatch.setattr(lp, "LLM_PROVIDER", "demo")
    chunks = [
        {
            "doc_id": "c1",
            "doc_name": "Policy_A.txt",
            "page": "1",
            "pub_date": "",
            "effective_date": "",
            "text": "Students must maintain 75% attendance for semester exams.",
            "relevance_score": 0.78,
        },
        {
            "doc_id": "c2",
            "doc_name": "Policy_B.txt",
            "page": "1",
            "pub_date": "",
            "effective_date": "",
            "text": "Students must maintain 85% attendance for semester exams.",
            "relevance_score": 0.77,
        },
    ]
    monkeypatch.setattr("app.agents.policy_agent.retrieve", lambda *a, **k: chunks)
    monkeypatch.setattr("app.agents.policy_agent.keyword_retrieve", lambda *a, **k: chunks)

    resp = run_helpdesk("What is the minimum attendance for semester exams?")["response"]
    assert resp.status == "conflict"
    assert resp.human_review_required is True
    assert resp.confidence == 0.0
    assert resp.verification is not None
    assert resp.verification.status == VerificationStatus.CONFLICTING
    assert resp.verification.requires_human_review is True
    assert "human review" in resp.reviewer_notes.lower()
