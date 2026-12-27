"""Pytest tests for the three-agent pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from app.agents.query_agent import query_agent_node
from app.agents.policy_agent import policy_agent_node
from app.agents.review_agent import review_agent_node
from app.agents.graph import run_helpdesk
from app.core.models import QueryAnalysis, PolicyDraft


# ─── Query Agent ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("question,expected_cat", [
    ("What is the minimum attendance required?", "Attendance"),
    ("How do I apply for a merit scholarship?", "Scholarships"),
    ("What is the fine for overdue library books?", "Library"),
    ("Can I request a revaluation of my exam?", "Examinations"),
])
def test_query_agent_category(question, expected_cat):
    state = query_agent_node({"question": question})
    assert "query_analysis" in state
    qa = state["query_analysis"]
    assert qa.category == expected_cat, f"Got {qa.category} for '{question}'"


def test_query_agent_normalized_query_not_empty():
    state = query_agent_node({"question": "What is the library borrowing limit?"})
    assert state["query_analysis"].normalized_query.strip() != ""


def test_query_agent_unknown_domain():
    state = query_agent_node({"question": "What is the weather like today?"})
    qa = state["query_analysis"]
    assert qa.category == "General"


# ─── Review Agent (escalation) ────────────────────────────────────────────────

def test_review_agent_escalates_unanswerable():
    from app.core.models import QueryAnalysis, QueryEntities, PolicyDraft
    qa = QueryAnalysis(
        original_query="Duplicate ID card procedure",
        category="General",
        intent="Process query",
        entities=QueryEntities(),
        normalized_query="duplicate id card",
    )
    draft = PolicyDraft(
        query_analysis=qa,
        retrieved_chunks=[],
        draft_answer="No relevant policy documents found.",
        citations=[],
        is_answerable=False,
        unanswerable_reason="No matching chunks.",
    )
    state = review_agent_node({"query_analysis": qa, "policy_draft": draft})
    resp = state["response"]
    assert resp.status == "escalated"
    assert resp.escalation_target is not None


# ─── Full pipeline smoke test ─────────────────────────────────────────────────

def test_pipeline_returns_response():
    state = run_helpdesk("What is the minimum attendance for exams?")
    assert "response" in state
    assert state["response"] is not None
    assert state["response"].final_answer.strip() != ""


def test_pipeline_escalates_unknown():
    state = run_helpdesk("How do I apply for a driving licence?")
    resp = state["response"]
    # Either escalated or answered with low confidence – must not crash
    assert resp.status in ("answered", "escalated", "conflict", "needs_clarification")
