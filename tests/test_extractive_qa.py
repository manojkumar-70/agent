"""Multi-document tests for the offline extractive QA engine and 4-agent integration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import extractive_qa as eqa
from app.core import document_processor as dp
from app.core import llm_provider as lp
from app.agents.graph import run_helpdesk


def test_dynamic_answers_change_across_different_documents():
    doc_alpha = [{
        "doc_id": "a1",
        "doc_name": "Alpha_Campus_2025.txt",
        "page": 3,
        "text": (
            "Students must maintain at least 80% attendance to appear in semester examinations. "
            "The library overdue fine is Rs 10 per day after the due date. "
            "Scholarship applications close on 15 September 2025."
        ),
        "relevance_score": 0.72,
    }]
    doc_beta = [{
        "doc_id": "b1",
        "doc_name": "Beta_Institute_2026.txt",
        "page": 7,
        "text": (
            "Students must maintain at least 65% attendance to appear in semester examinations. "
            "The library overdue fine is Rs 25 per day after the due date. "
            "Scholarship applications close on 30 November 2026."
        ),
        "relevance_score": 0.74,
    }]

    att_a = eqa.generate_extractive_answer(
        "What is the minimum attendance percentage for semester exams?",
        doc_alpha,
        use_embeddings=False,
    )
    att_b = eqa.generate_extractive_answer(
        "What is the minimum attendance percentage for semester exams?",
        doc_beta,
        use_embeddings=False,
    )
    assert att_a["sufficient_evidence"] is True
    assert att_b["sufficient_evidence"] is True
    assert "80%" in att_a["answer"] and "65%" not in att_a["answer"]
    assert "65%" in att_b["answer"] and "80%" not in att_b["answer"]
    assert att_a["answer"].startswith(f"[{eqa.OFFLINE_LABEL}]")
    assert att_b["answer"].startswith(f"[{eqa.OFFLINE_LABEL}]")
    assert att_a["citations"] == ["Alpha_Campus_2025.txt, p.3"]
    assert att_b["citations"] == ["Beta_Institute_2026.txt, p.7"]

    fine_a = eqa.generate_extractive_answer(
        "How much is the overdue library fine?",
        doc_alpha,
        use_embeddings=False,
    )
    fine_b = eqa.generate_extractive_answer(
        "How much is the overdue library fine?",
        doc_beta,
        use_embeddings=False,
    )
    assert "Rs 10" in fine_a["answer"]
    assert "Rs 25" in fine_b["answer"]


def test_numeric_question_without_number_returns_insufficient_evidence():
    chunks = [{
        "doc_id": "x1",
        "doc_name": "Project_Report.docx",
        "page": None,
        "text": "The mobile app lets librarians manage library books and track overdue book issues with barcodes.",
        "relevance_score": 0.55,
    }]
    res = eqa.generate_extractive_answer(
        "How much is the fine for overdue library books?",
        chunks,
        use_embeddings=False,
    )
    assert res["sufficient_evidence"] is False
    assert res["citations"] == []
    assert "insufficient evidence" in res["answer"].lower()


def test_date_and_eligibility_extraction():
    chunks = [{
        "doc_id": "s1",
        "doc_name": "Scholarship_Notice_2026.pdf",
        "page": 2,
        "text": (
            "Merit scholarships are awarded to students with a minimum CGPA of 8.5 and no active backlogs. "
            "The last date to submit the scholarship application form is 20 October 2026."
        ),
        "relevance_score": 0.78,
    }]
    elig = eqa.generate_extractive_answer(
        "Who is eligible for merit scholarships?",
        chunks,
        use_embeddings=False,
    )
    assert elig["sufficient_evidence"] is True
    assert "8.5" in elig["answer"]
    assert elig["citations"] == ["Scholarship_Notice_2026.pdf, p.2"]

    deadline = eqa.generate_extractive_answer(
        "What is the deadline date to submit the scholarship application?",
        chunks,
        use_embeddings=False,
    )
    assert deadline["sufficient_evidence"] is True
    assert "20 October 2026" in deadline["answer"]


def test_insufficient_evidence_never_invents_citations():
    chunks = [{
        "doc_id": "d1",
        "doc_name": "Hostel_Rules.txt",
        "page": 1,
        "text": "Hostel gates close at 10 PM every night. Quiet hours start at 11 PM.",
        "relevance_score": 0.42,
    }]
    res = eqa.generate_extractive_answer(
        "How do I apply for a duplicate driving license?",
        chunks,
        use_embeddings=False,
    )
    assert res["sufficient_evidence"] is False
    assert res["citations"] == []
    assert res["confidence"] == 0.0
    assert "cmrit" not in res["answer"].lower()


def test_end_to_end_four_agent_offline_extractive_pipeline(monkeypatch):
    """Verify all 4 LangGraph agents cooperate offline with zero API keys."""
    custom_chunk = {
        "doc_id": "custom1",
        "doc_name": "Custom_Hostel_Policy.txt",
        "page": "4",
        "pub_date": "2026-01-01",
        "effective_date": "2026-01-01",
        "text": "The refundable hostel caution deposit is Rs 5000 payable during admission.",
        "relevance_score": 0.81,
    }
    monkeypatch.setattr(lp, "LLM_PROVIDER", "demo")
    monkeypatch.setattr("app.agents.policy_agent.retrieve", lambda *a, **k: [custom_chunk])
    monkeypatch.setattr("app.agents.policy_agent.keyword_retrieve", lambda *a, **k: [custom_chunk])

    state = run_helpdesk("How much is the hostel caution deposit fee?")
    resp = state["response"]
    assert resp.status == "answered"
    assert resp.final_answer.startswith(f"[{eqa.OFFLINE_LABEL}]")
    assert "5000" in resp.final_answer
    assert any("Custom_Hostel_Policy.txt" in c for c in resp.citations)
    assert resp.verification is not None
    assert resp.verification.status.value == "VERIFIED"
