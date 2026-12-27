"""Tests for multi-query retrieval improvements in the Policy Agent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agents import policy_agent  # noqa: E402
from app.core.models import QueryAnalysis, QueryEntities  # noqa: E402


class FakeLLM:
    def invoke(self, messages):
        class R:
            content = (
                "A minimum of 75% attendance is mandatory.\n"
                "CITATIONS: [CMRIT_Handbook_2024_25.pdf]"
            )

        return R()


def _chunk(score=0.55):
    return {
        "text": "A minimum of 75% attendance is mandatory for semester examinations.",
        "doc_id": "d1",
        "doc_name": "CMRIT_Handbook_2024_25.pdf",
        "page": "48",
        "pub_date": "",
        "effective_date": "",
        "relevance_score": score,
    }


def _analysis():
    return QueryAnalysis(
        original_query="What is the minimum attendance required for semester examinations?",
        category="Attendance",
        intent="Check attendance eligibility",
        entities=QueryEntities(),
        normalized_query="minimum attendance requirement semester examination eligibility",
    )


def test_policy_agent_queries_multiple_variants_and_deduplicates(monkeypatch):
    calls = []

    def fake_retrieve(query, k=6):
        calls.append(query)
        return [_chunk()]

    monkeypatch.setattr(policy_agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(policy_agent, "get_llm", lambda *a, **k: FakeLLM())
    state = policy_agent.policy_agent_node({"query_analysis": _analysis()})
    draft = state["policy_draft"]

    assert len(calls) >= 3, calls
    assert len(calls) == len({c.lower() for c in calls}), calls
    assert any("attendance" in c.lower() and "policy" in c.lower() for c in calls)
    assert len(draft.retrieved_chunks) == 1
    assert draft.is_answerable is True


def test_general_category_does_not_add_generic_policy_query(monkeypatch):
    calls = []

    def fake_retrieve(query, k=6):
        calls.append(query)
        return [_chunk(0.1)]

    monkeypatch.setattr(policy_agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(policy_agent, "get_llm", lambda *a, **k: FakeLLM())
    analysis = QueryAnalysis(
        original_query="jfrhiuhgiurjdm",
        category="General",
        intent="General enquiry",
        entities=QueryEntities(),
        normalized_query="jfrhiuhgiurjdm",
    )
    state = policy_agent.policy_agent_node({"query_analysis": analysis})
    assert calls == ["jfrhiuhgiurjdm"]
    assert state["policy_draft"].is_answerable is False


def test_retrieve_queries_merges_results_and_keeps_best_score(monkeypatch):
    def fake_retrieve(query, k=6):
        if query == "attendance":
            return [_chunk(0.42)]
        return [dict(_chunk(0.61), page="49")]

    monkeypatch.setattr(policy_agent, "retrieve", fake_retrieve)
    results = policy_agent.retrieve_queries(["attendance", "attendance", "semester exams"])
    assert len(results) == 2
    assert results[0]["relevance_score"] == 0.61
    assert results[1]["relevance_score"] == 0.42
