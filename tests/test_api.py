"""API contract tests: existing keys preserved, verification fields added."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.api import routes  # noqa: E402
from app.core.models import (  # noqa: E402
    CitationCheck,
    ClaimResult,
    DocumentChunk,
    PolicyDraft,
    QueryAnalysis,
    QueryEntities,
    ReviewedResponse,
    VerificationResult,
    VerificationStatus,
)


def _fake_state():
    qa = QueryAnalysis(
        original_query="What is the minimum attendance?",
        category="Attendance",
        intent="Check eligibility",
        entities=QueryEntities(),
        normalized_query="minimum attendance",
    )
    chunk = DocumentChunk(
        doc_id="d1", doc_name="CMRIT_Handbook_2024_25.pdf", page=48,
        text="A minimum of 75% attendance is mandatory.", relevance_score=0.8,
    )
    draft = PolicyDraft(
        query_analysis=qa, retrieved_chunks=[chunk],
        draft_answer="A minimum of 75% attendance is mandatory.",
        citations=["CMRIT_Handbook_2024_25.pdf"], is_answerable=True,
    )
    verification = VerificationResult(
        status=VerificationStatus.VERIFIED,
        confidence=1.0,
        claims=[ClaimResult(
            claim="A minimum of 75% attendance is mandatory.", supported=True,
            evidence_doc="CMRIT_Handbook_2024_25.pdf", evidence_page=48,
        )],
        citation_checks=[CitationCheck(
            citation="CMRIT_Handbook_2024_25.pdf", valid=True,
            doc_name="CMRIT_Handbook_2024_25.pdf",
        )],
        attempts=1,
    )
    resp = ReviewedResponse(
        policy_draft=draft,
        final_answer="A minimum of 75% attendance is mandatory.",
        status="answered",
        confidence=1.0,
        reviewer_notes="supported",
        citations=["CMRIT_Handbook_2024_25.pdf"],
        verification=verification,
    )
    return {
        "question": qa.original_query,
        "query_analysis": qa,
        "policy_draft": draft,
        "response": resp,
        "verification": verification,
        "verification_attempts": 1,
    }


def test_query_endpoint_preserves_contract_and_adds_verification(monkeypatch):
    monkeypatch.setattr(routes, "run_helpdesk", lambda q: _fake_state())
    monkeypatch.setattr(routes, "save_query", lambda **kwargs: None)

    client = TestClient(routes.app)
    r = client.post("/query", json={"question": "What is the minimum attendance?"})
    assert r.status_code == 200
    body = r.json()

    # Pre-existing contract keys still present
    for key in ("question", "category", "intent", "answer", "status", "confidence",
                "citations", "conflicts", "reviewer_notes", "escalation_target"):
        assert key in body, f"missing existing key: {key}"
    assert body["category"] == "Attendance"
    assert body["status"] == "answered"

    # New additive verification fields
    assert body["human_review_required"] is False
    ver = body["verification"]
    assert ver["status"] == "VERIFIED"
    assert ver["claims"][0]["evidence_page"] == 48
    assert ver["claims"][0]["evidence_doc"] == "CMRIT_Handbook_2024_25.pdf"
