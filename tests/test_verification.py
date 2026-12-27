"""Tests for the independent evidence-based Verification Agent."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from app.agents import verification_agent as va  # noqa: E402
from app.core.models import (  # noqa: E402
    ClaimResult,
    DocumentChunk,
    PolicyDraft,
    QueryAnalysis,
    QueryEntities,
    ReviewedResponse,
    VerificationResult,
    VerificationStatus,
)


class FakeLLM:
    """Returns a fixed JSON payload (or raises / returns malformed text)."""

    def __init__(self, payload=None, text=None, exc=None):
        self.payload = payload
        self.text = text
        self.exc = exc
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        if self.exc:
            raise self.exc

        class R:
            content = self.text if self.text is not None else json.dumps(self.payload or {})

        return R()


def _chunk(text="A minimum of 75% attendance is mandatory for semester examinations.",
           doc="CMRIT_Handbook_2024_25.pdf", page=48, score=0.6):
    return DocumentChunk(doc_id="d1", doc_name=doc, page=page, text=text,
                         relevance_score=score, pub_date="2024-01-01", effective_date="")


def _draft(chunks, answer, citations, answerable=True, conflicts=None):
    return PolicyDraft(
        query_analysis=QueryAnalysis(
            original_query="What is the minimum attendance?",
            category="Attendance",
            intent="Check eligibility",
            entities=QueryEntities(),
            normalized_query="minimum attendance",
        ),
        retrieved_chunks=chunks,
        draft_answer=answer,
        citations=citations,
        conflicts=conflicts or [],
        has_conflict=bool(conflicts),
        is_answerable=answerable,
    )


def _response(draft, answer=None, status="answered", confidence=0.8, citations=None):
    return ReviewedResponse(
        policy_draft=draft,
        final_answer=answer if answer is not None else draft.draft_answer,
        status=status,
        confidence=confidence,
        reviewer_notes="reviewed",
        citations=citations if citations is not None else draft.citations,
    )


def _state(draft, response, attempts=0):
    return {
        "policy_draft": draft,
        "response": response,
        "verification_attempts": attempts,
        "question": draft.query_analysis.original_query,
    }


# ─── Direct verification logic ────────────────────────────────────────────────

def test_verified_answer_all_claims_supported():
    chunks = [_chunk()]
    draft = _draft(chunks, "A minimum of 75% attendance is mandatory.", ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    llm = FakeLLM({
        "claims": [
            {
                "claim": "A minimum of 75% attendance is mandatory.",
                "supported": True,
                "evidence_doc": "CMRIT_Handbook_2024_25.pdf",
                "evidence_page": 48,
                "evidence_quote": "A minimum of 75% attendance is mandatory",
                "reason": "stated verbatim",
            }
        ],
        "conflicts": [],
        "notes": "ok",
    })
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert res.status == VerificationStatus.VERIFIED
    assert res.confidence == 1.0
    assert not res.unsupported_claims
    assert not res.fabricated_citations
    assert res.claims[0].evidence_doc == "CMRIT_Handbook_2024_25.pdf"
    assert res.claims[0].evidence_page == 48


def test_unsupported_answer_is_unverified():
    chunks = [_chunk()]
    draft = _draft(chunks, "Hostel fees are Rs 5000 per semester.", ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    llm = FakeLLM({
        "claims": [
            {
                "claim": "Hostel fees are Rs 5000 per semester.",
                "supported": False,
                "evidence_doc": None,
                "evidence_page": None,
                "evidence_quote": None,
                "reason": "fees not mentioned in passages",
            }
        ],
        "conflicts": [],
        "notes": "",
    })
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert res.status == VerificationStatus.UNVERIFIED
    assert "Hostel fees are Rs 5000 per semester." in res.unsupported_claims


def test_fabricated_citation_is_detected():
    chunks = [_chunk()]
    draft = _draft(chunks, "Minimum attendance is 75%.", ["Fake_Policy_2025.pdf", "CMRIT_Handbook_2024_25.pdf p.99"])
    resp = _response(draft)
    llm = FakeLLM({
        "claims": [
            {
                "claim": "Minimum attendance is 75%.",
                "supported": True,
                "evidence_doc": "CMRIT_Handbook_2024_25.pdf",
                "evidence_page": 48,
                "evidence_quote": "75% attendance is mandatory",
                "reason": "",
            }
        ],
        "conflicts": [],
    })
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert "Fake_Policy_2025.pdf" in res.fabricated_citations
    assert any("p.99" in c for c in res.fabricated_citations)
    checks = {c.citation: c.valid for c in res.citation_checks}
    assert checks["Fake_Policy_2025.pdf"] is False
    assert checks["CMRIT_Handbook_2024_25.pdf p.99"] is False


def test_partial_support_is_partially_verified():
    chunks = [_chunk()]
    answer = (
        "A minimum of 75% attendance is mandatory for semester examinations. "
        "Students with 65% attendance can pay Rs 1000 to sit exams."
    )
    draft = _draft(chunks, answer, ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    llm = FakeLLM({
        "claims": [
            {"claim": "A minimum of 75% attendance is mandatory for semester examinations.",
             "supported": True, "evidence_doc": "CMRIT_Handbook_2024_25.pdf", "evidence_page": 48,
             "evidence_quote": "75% attendance is mandatory", "reason": ""},
            {"claim": "Students with 65% attendance can pay Rs 1000 to sit exams.",
             "supported": False, "evidence_doc": None, "evidence_page": None,
             "evidence_quote": None, "reason": "not in passages"},
        ],
        "conflicts": [],
    })
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert res.status == VerificationStatus.PARTIALLY_VERIFIED
    assert res.unsupported_claims == ["Students with 65% attendance can pay Rs 1000 to sit exams."]
    assert res.confidence == 0.5


def test_conflicting_documents_produce_conflicting_status():
    chunks = [
        _chunk("A minimum of 75% attendance is mandatory.", doc="Handbook_2024.pdf", page=10),
        _chunk("A minimum of 60% attendance is mandatory.", doc="Circular_2025.pdf", page=2),
    ]
    answer = "Attendance requirements differ between the handbook and the circular."
    draft = _draft(chunks, answer, ["Handbook_2024.pdf"])
    resp = _response(draft)
    llm = FakeLLM({"claims": [], "conflicts": ["Handbook says 75%, circular says 60%"]})
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert res.status == VerificationStatus.CONFLICTING
    assert res.requires_human_review is True
    assert res.conflicts


def test_missing_documents_is_unverified_without_llm_call():
    draft = _draft([], "Some answer.", [], answerable=True)
    resp = _response(draft)
    llm = FakeLLM(exc=AssertionError("LLM must not be called without evidence"))
    res = va.verify_answer(resp.final_answer, resp.citations, [], llm=llm)
    assert res.status == VerificationStatus.UNVERIFIED


def test_malformed_llm_response_falls_back_to_heuristics():
    chunks = [_chunk()]
    draft = _draft(chunks, "A minimum of 75% attendance is mandatory for semester examinations.",
                   ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    llm = FakeLLM(text="I am not JSON at all <<<")
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert res.status == VerificationStatus.VERIFIED
    assert res.claims


def test_heuristic_rejects_hallucinated_number():
    chunks = [_chunk()]
    draft = _draft(chunks, "A minimum of 95% attendance is mandatory for semester examinations.",
                   ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    llm = FakeLLM(text="garbage response")
    res = va.verify_answer(resp.final_answer, resp.citations, chunks, llm=llm)
    assert res.status == VerificationStatus.UNVERIFIED


# ─── Graph integration / routing ──────────────────────────────────────────────

def test_verification_node_applies_safe_fallback_when_unverified(monkeypatch):
    draft = _draft([_chunk()], "Hostel fees are Rs 5000 per semester.", ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    fake_llm = FakeLLM({
        "claims": [{"claim": "Hostel fees are Rs 5000 per semester.", "supported": False,
                    "evidence_doc": None, "evidence_page": None, "evidence_quote": None, "reason": "nope"}],
        "conflicts": [],
    })
    monkeypatch.setattr(va, "get_llm", lambda *a, **k: fake_llm)
    out = va.verification_agent_node(_state(draft, resp))
    r = out["response"]
    assert r.final_answer == va.SAFE_FALLBACK
    assert r.status == "escalated"
    assert r.confidence == 0.0
    assert r.citations == []
    assert r.verification.status == VerificationStatus.UNVERIFIED
    assert r.verification.fallback_used is True


def test_partial_answer_gets_corrected_then_reverified(monkeypatch):
    draft = _draft([_chunk()], (
        "A minimum of 75% attendance is mandatory for semester examinations. "
        "Students with 65% attendance can pay Rs 1000 to sit exams."
    ), ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)
    fake_llm = FakeLLM({
        "claims": [
            {"claim": "A minimum of 75% attendance is mandatory for semester examinations.",
             "supported": True, "evidence_doc": "CMRIT_Handbook_2024_25.pdf", "evidence_page": 48,
             "evidence_quote": "75% attendance is mandatory", "reason": ""},
            {"claim": "Students with 65% attendance can pay Rs 1000 to sit exams.",
             "supported": False, "evidence_doc": None, "evidence_page": None,
             "evidence_quote": None, "reason": "not in passages"},
        ],
        "conflicts": [],
    })
    monkeypatch.setattr(va, "get_llm", lambda *a, **k: fake_llm)

    out1 = va.verification_agent_node(_state(draft, resp))
    assert out1["verification"].status == VerificationStatus.PARTIALLY_VERIFIED
    assert out1["verification_attempts"] == 1
    assert va.route_after_verification(out1) == "correction"

    corrected = va.correct_answer_node(out1)["response"]
    assert "65% attendance" not in corrected.final_answer
    assert "75% attendance" in corrected.final_answer

    state2 = _state(draft, corrected, out1["verification_attempts"])
    out2 = va.verification_agent_node(state2)
    # Now the only remaining claim is supported -> VERIFIED
    assert out2["verification"].status == VerificationStatus.VERIFIED
    assert out2["verification_attempts"] == 2
    assert va.route_after_verification(out2) == "end"


def test_verification_retry_limit_forces_fallback(monkeypatch):
    """A correction that cannot remove the bad claim must not loop forever."""
    draft = _draft([_chunk()], "Students can pay Rs 1000 to sit exams.", ["CMRIT_Handbook_2024_25.pdf"])
    resp = _response(draft)

    # The claim matches the answer's words but ends with '!' instead of '.', so
    # the correction node's exact removal misses it and verification loops.
    fake_llm = FakeLLM({
        "claims": [
            {"claim": "Students can pay Rs 1000 to sit exams!", "supported": False,
             "evidence_doc": None, "evidence_page": None, "evidence_quote": None, "reason": "bad"},
        ],
        "conflicts": [],
    })
    monkeypatch.setattr(va, "get_llm", lambda *a, **k: fake_llm)

    state = _state(draft, resp)
    for attempt in range(1, va.MAX_VERIFICATION_ATTEMPTS + 1):
        out = va.verification_agent_node(state)
        state = {**state, **out}
        route = va.route_after_verification(state)
        if route == "correction":
            state["response"] = va.correct_answer_node(state)["response"]
        else:
            break

    assert state["verification_attempts"] <= va.MAX_VERIFICATION_ATTEMPTS
    assert route == "end"
    assert state["response"].verification.status == VerificationStatus.UNVERIFIED
    assert state["response"].final_answer == va.SAFE_FALLBACK


def test_conflicting_node_escalates_for_human_review(monkeypatch):
    chunks = [
        _chunk("A minimum of 75% attendance is mandatory.", doc="Handbook_2024.pdf", page=10),
        _chunk("A minimum of 60% attendance is mandatory.", doc="Circular_2025.pdf", page=2),
    ]
    draft = _draft(chunks, "Attendance rules conflict.", ["Handbook_2024.pdf"])
    resp = _response(draft, status="conflict")
    monkeypatch.setattr(va, "get_llm", lambda *a, **k: FakeLLM({}))
    out = va.verification_agent_node(_state(draft, resp))
    r = out["response"]
    assert r.verification.status == VerificationStatus.CONFLICTING
    assert r.human_review_required is True
    assert r.status == "conflict"
    assert r.escalation_target


def test_unanswerable_draft_short_circuits_to_fallback_without_llm(monkeypatch):
    draft = _draft([], "not answerable", [], answerable=False)
    resp = _response(draft, status="escalated", confidence=0.0, citations=[])
    monkeypatch.setattr(va, "get_llm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no LLM")))
    out = va.verification_agent_node(_state(draft, resp))
    r = out["response"]
    assert r.final_answer == va.SAFE_FALLBACK
    assert r.verification.status == VerificationStatus.UNVERIFIED
    assert r.status == "escalated"


def test_graph_still_runs_end_to_end_in_demo_mode(monkeypatch):
    import app.core.llm_provider as llm_provider
    import app.core.document_processor as dp
    from app.agents.graph import run_helpdesk

    monkeypatch.setattr(llm_provider, "LLM_PROVIDER", "demo")
    monkeypatch.setattr(dp, "retrieve", lambda *a, **k: [{
        "text": "A minimum of 75% attendance is mandatory for semester examinations.",
        "doc_id": "d1", "doc_name": "CMRIT_Handbook_2024_25.pdf", "page": "48",
        "pub_date": "", "effective_date": "", "relevance_score": 0.9,
    }])
    state = run_helpdesk("What is the minimum attendance required?")
    resp = state["response"]
    assert resp is not None
    assert resp.verification is not None
    assert resp.final_answer
