"""Regression tests: off-topic queries must not be released as answered."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402
from app.agents import policy_agent, review_agent  # noqa: E402
from app.core.models import QueryAnalysis, QueryEntities, PolicyDraft, DocumentChunk  # noqa: E402


def _analysis(q="jfrhiuhgiurjdm"):
    return QueryAnalysis(
        original_query=q,
        category="General",
        intent="General enquiry",
        entities=QueryEntities(),
        normalized_query=q,
    )


def _chunk(score):
    return {
        "text": "EAMCET/ICET PGCET CODE CMR...",
        "doc_id": "abc",
        "doc_name": "CMRIT_Handbook_2024_25.pdf",
        "page": "48",
        "pub_date": "",
        "effective_date": "",
        "relevance_score": score,
    }


def test_gibberish_query_is_not_answerable(monkeypatch):
    monkeypatch.setattr(policy_agent, "retrieve", lambda *a, **k: [_chunk(0.24), _chunk(0.23)])

    def fail_if_called(*a, **k):
        raise AssertionError("LLM must not be called for irrelevant chunks")

    monkeypatch.setattr(policy_agent, "get_llm", fail_if_called)
    state = policy_agent.policy_agent_node({"query_analysis": _analysis()})
    draft = state["policy_draft"]
    assert draft.is_answerable is False
    assert draft.citations == []


def test_relevant_query_remains_answerable(monkeypatch):
    monkeypatch.setattr(policy_agent, "retrieve", lambda *a, **k: [_chunk(0.53)])

    class FakeLLM:
        def invoke(self, messages):
            class R:
                content = "The minimum attendance is 75%.\nCITATIONS: [CMRIT_Handbook_2024_25.pdf]"
            return R()

    monkeypatch.setattr(policy_agent, "get_llm", lambda *a, **k: FakeLLM())
    state = policy_agent.policy_agent_node(
        {"query_analysis": _analysis("What is the minimum attendance required?")}
    )
    draft = state["policy_draft"]
    assert draft.is_answerable is True
    assert draft.citations


def test_reviewer_escalate_verdict_is_not_downgraded_to_answered(monkeypatch):
    draft = PolicyDraft(
        query_analysis=_analysis(),
        retrieved_chunks=[
            DocumentChunk(
                doc_id="a",
                doc_name="CMRIT_Handbook_2024_25.pdf",
                page=48,
                text="...",
                relevance_score=0.5,
            )
        ],
        draft_answer="Some long generic draft answer that exceeds fifty characters in total length.",
        citations=["CMRIT_Handbook_2024_25.pdf"],
        is_answerable=True,
    )

    class FakeLLM:
        def invoke(self, messages):
            class R:
                content = (
                    "VERDICT: escalate\nCONFIDENCE: 0.2\nREVIEWER_NOTES: Not supported.\n"
                    "FINAL_ANSWER: This generic answer does not actually address the question asked."
                )
            return R()

    monkeypatch.setattr(review_agent, "get_llm", lambda *a, **k: FakeLLM())
    state = review_agent.review_agent_node({"policy_draft": draft})
    assert state["response"].status == "escalated"
