"""Tests for date-aware conflict resolution (newer documents supersede older ones)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agents import policy_agent, review_agent, verification_agent as va  # noqa: E402
from app.core.document_processor import (  # noqa: E402
    derive_document_dates,
    infer_date_from_name,
    parse_date,
)
from app.core.models import (  # noqa: E402
    DocumentChunk,
    PolicyDraft,
    QueryAnalysis,
    QueryEntities,
    ReviewedResponse,
    VerificationStatus,
)


class FakeLLM:
    def __init__(self, content):
        self.content = content

    def invoke(self, messages):
        class R:
            content = self.content

        return R()


def _qa():
    return QueryAnalysis(
        original_query="What is the minimum attendance required?",
        category="Attendance",
        intent="Check eligibility",
        entities=QueryEntities(),
        normalized_query="minimum attendance requirement",
    )


def _raw_chunk(text, doc, pub_date="", effective_date="", score=0.7):
    return {
        "text": text,
        "doc_id": doc,
        "doc_name": doc,
        "page": "10",
        "pub_date": pub_date,
        "effective_date": effective_date,
        "relevance_score": score,
    }


def _model_chunk(text, doc, pub_date="", effective_date="", page=10, score=0.7):
    return DocumentChunk(
        doc_id=doc, doc_name=doc, page=page, text=text,
        pub_date=pub_date, effective_date=effective_date, relevance_score=score,
    )


def test_parse_and_infer_dates():
    assert parse_date("2025-07-15") == "2025-07-15"
    assert parse_date("15/07/2025") == "2025-07-15"
    assert parse_date("15 July 2025") == "2025-07-15"
    assert parse_date("July 2025") == "2025-07-01"
    assert parse_date("") is None
    assert infer_date_from_name("Circular_2025.pdf") == "2025-01-01"
    assert infer_date_from_name("Handbook_2024_25.pdf") == "2024-01-01"
    assert infer_date_from_name("Notice_15.07.2025.pdf") == "2025-07-15"


def test_derive_document_dates_from_filename_and_content():
    pub, eff = derive_document_dates(
        Path("Notice_15.07.2025.pdf"),
        [{"page": 1, "text": "Notice\nIssued on 15 July 2025\nEffective from 01/08/2025"}],
    )
    assert pub == "2025-07-15"
    assert eff == "2025-08-01"


def test_detect_conflicts_resolves_newer_dated_document():
    chunks = [
        _raw_chunk("A minimum of 75% attendance is mandatory.", "Handbook_2024.pdf", "2024-01-01"),
        _raw_chunk("A minimum of 60% attendance is mandatory.", "Circular_2025.pdf", "2025-01-01"),
    ]
    conflicts = policy_agent._detect_conflicts(chunks)
    assert len(conflicts) == 1
    c = conflicts[0]
    assert c.resolved is True
    assert c.governing_doc == "Circular_2025.pdf"
    assert {c.doc_a, c.doc_b} == {"Handbook_2024.pdf", "Circular_2025.pdf"}
    assert {c.value_a, c.value_b} == {"75", "60"}
    assert "supersed" in c.description.lower() or "supersed" in (c.resolution or "").lower()


def test_detect_conflicts_uses_effective_date_over_pub_date():
    chunks = [
        _raw_chunk("A minimum of 75% attendance is mandatory.", "Policy_A.pdf",
                   pub_date="2025-01-01", effective_date="2023-01-01"),
        _raw_chunk("A minimum of 60% attendance is mandatory.", "Policy_B.pdf",
                   pub_date="2024-01-01", effective_date="2025-06-01"),
    ]
    conflicts = policy_agent._detect_conflicts(chunks)
    assert len(conflicts) == 1
    assert conflicts[0].resolved is True
    assert conflicts[0].governing_doc == "Policy_B.pdf"


def test_detect_conflicts_infers_dates_from_document_names_when_metadata_missing():
    chunks = [
        _raw_chunk("A minimum of 75% attendance is mandatory.", "Handbook_2024.pdf"),
        _raw_chunk("A minimum of 60% attendance is mandatory.", "Circular_2025.pdf"),
    ]
    conflicts = policy_agent._detect_conflicts(chunks)
    assert len(conflicts) == 1
    assert conflicts[0].resolved is True
    assert conflicts[0].governing_doc == "Circular_2025.pdf"


def test_detect_conflicts_without_dates_remains_unresolved():
    chunks = [
        _raw_chunk("A minimum of 75% attendance is mandatory.", "Handbook.pdf"),
        _raw_chunk("A minimum of 60% attendance is mandatory.", "Circular.pdf"),
    ]
    conflicts = policy_agent._detect_conflicts(chunks)
    assert len(conflicts) == 1
    assert conflicts[0].resolved is False
    assert conflicts[0].governing_doc is None


def test_detect_conflicts_same_date_remains_unresolved():
    chunks = [
        _raw_chunk("A minimum of 75% attendance is mandatory.", "Rule_A.pdf", "2025-01-01"),
        _raw_chunk("A minimum of 60% attendance is mandatory.", "Rule_B.pdf", "2025-01-01"),
    ]
    conflicts = policy_agent._detect_conflicts(chunks)
    assert len(conflicts) == 1
    assert conflicts[0].resolved is False


def test_policy_agent_does_not_flag_resolved_conflict_as_unresolved(monkeypatch):
    chunks = [
        _raw_chunk("A minimum of 75% attendance is mandatory.", "Handbook_2024.pdf", "2024-01-01"),
        _raw_chunk("A minimum of 60% attendance is mandatory.", "Circular_2025.pdf", "2025-01-01", score=0.75),
    ]
    monkeypatch.setattr(policy_agent, "retrieve", lambda *a, **k: chunks)
    monkeypatch.setattr(
        policy_agent, "get_llm",
        lambda *a, **k: FakeLLM(
            "The 2025 circular sets the minimum attendance at 60%.\n"
            "CITATIONS: [Circular_2025.pdf]"
        ),
    )
    state = policy_agent.policy_agent_node({"query_analysis": _qa()})
    draft = state["policy_draft"]
    assert draft.is_answerable is True
    assert len(draft.conflicts) == 1
    assert draft.conflicts[0].resolved is True
    assert draft.has_conflict is False


def test_review_agent_answers_resolved_conflict_with_supersession_note(monkeypatch):
    chunks = [
        _model_chunk("A minimum of 75% attendance is mandatory.", "Handbook_2024.pdf", "2024-01-01"),
        _model_chunk("A minimum of 60% attendance is mandatory.", "Circular_2025.pdf", "2025-01-01"),
    ]
    conflicts = policy_agent._detect_conflicts([
        _raw_chunk(c.text, c.doc_name, c.pub_date, c.effective_date) for c in chunks
    ])
    draft = PolicyDraft(
        query_analysis=_qa(),
        retrieved_chunks=chunks,
        draft_answer="The 2025 circular sets the minimum attendance at 60%.",
        citations=["Circular_2025.pdf"],
        conflicts=conflicts,
        has_conflict=False,
        is_answerable=True,
    )
    monkeypatch.setattr(
        review_agent, "get_llm",
        lambda *a, **k: FakeLLM(
            "VERDICT: supported\nCONFIDENCE: 0.9\nREVIEWER_NOTES: Newer circular governs.\n"
            "FINAL_ANSWER: The 2025 circular sets the minimum attendance at 60%."
        ),
    )
    state = review_agent.review_agent_node({"policy_draft": draft})
    resp = state["response"]
    assert resp.status == "answered"
    assert resp.conflict_resolution
    assert "Circular_2025.pdf" in resp.conflict_resolution


def test_verification_allows_answer_supported_by_newer_document_after_resolved_conflict():
    chunks = [
        _model_chunk("A minimum of 75% attendance is mandatory.", "Handbook_2024.pdf", "2024-01-01", page=10),
        _model_chunk("A minimum of 60% attendance is mandatory.", "Circular_2025.pdf", "2025-01-01", page=2),
    ]
    answer = "The 2025 circular sets the minimum attendance at 60%."
    llm = FakeLLM(
        '{"claims":[{"claim":"The 2025 circular sets the minimum attendance at 60%.",'
        '"supported":true,"evidence_doc":"Circular_2025.pdf","evidence_page":2,'
        '"evidence_quote":"A minimum of 60% attendance is mandatory.","reason":""}],'
        '"conflicts":[],"notes":"newer circular governs"}'
    )
    result = va.verify_answer(answer, ["Circular_2025.pdf"], chunks, llm=llm)
    assert result.status == VerificationStatus.VERIFIED
    assert result.requires_human_review is False
    assert result.resolved_conflicts
    assert any("Circular_2025.pdf" in rc for rc in result.resolved_conflicts)


def test_verification_node_does_not_escalate_resolved_conflict(monkeypatch):
    chunks = [
        _model_chunk("A minimum of 75% attendance is mandatory.", "Handbook_2024.pdf", "2024-01-01", page=10),
        _model_chunk("A minimum of 60% attendance is mandatory.", "Circular_2025.pdf", "2025-01-01", page=2),
    ]
    conflicts = policy_agent._detect_conflicts([
        _raw_chunk(c.text, c.doc_name, c.pub_date, c.effective_date) for c in chunks
    ])
    answer = "The 2025 circular sets the minimum attendance at 60%."
    draft = PolicyDraft(
        query_analysis=_qa(),
        retrieved_chunks=chunks,
        draft_answer=answer,
        citations=["Circular_2025.pdf"],
        conflicts=conflicts,
        has_conflict=False,
        is_answerable=True,
    )
    resp = ReviewedResponse(
        policy_draft=draft,
        final_answer=answer,
        status="answered",
        confidence=0.9,
        reviewer_notes="reviewed",
        citations=["Circular_2025.pdf"],
    )
    monkeypatch.setattr(
        va, "get_llm",
        lambda *a, **k: FakeLLM(
            '{"claims":[{"claim":"The 2025 circular sets the minimum attendance at 60%.",'
            '"supported":true,"evidence_doc":"Circular_2025.pdf","evidence_page":2,'
            '"evidence_quote":"A minimum of 60% attendance is mandatory.","reason":""}],'
            '"conflicts":[]}'
        ),
    )
    out = va.verification_agent_node({
        "policy_draft": draft,
        "response": resp,
        "verification_attempts": 0,
        "retrieval_attempts": 0,
    })
    r = out["response"]
    assert r.status == "answered"
    assert r.human_review_required is False
    assert r.verification.status == VerificationStatus.VERIFIED
    assert r.verification.resolved_conflicts
