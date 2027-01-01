"""
LangGraph workflow connecting the four agents.

Flow:
  query_agent → policy_agent → review_agent → verification_agent
                                              ├─ VERIFIED/CONFLICTING → END
                                              ├─ UNVERIFIED → evidence_retrieval → verification_agent
                                              │    (bounded by MAX_RETRIEVAL_RETRIES, then safe fallback)
                                              └─ PARTIALLY_VERIFIED → correction → verification_agent
                                                   (bounded by MAX_VERIFICATION_ATTEMPTS)
"""
from __future__ import annotations
import logging

from langgraph.graph import StateGraph, END

from app.core.models import HelpdeskGraphState
from app.agents.query_agent import query_agent_node
from app.agents.policy_agent import policy_agent_node
from app.agents.review_agent import review_agent_node
from app.agents.verification_agent import (
    verification_agent_node,
    evidence_retrieval_node,
    correct_answer_node,
    route_after_verification,
)

logger = logging.getLogger(__name__)


def build_graph() -> StateGraph:
    """Build and compile the LangGraph state machine."""

    graph = StateGraph(HelpdeskGraphState)

    # Register nodes
    graph.add_node("query_agent",  query_agent_node)
    graph.add_node("policy_agent", policy_agent_node)
    graph.add_node("review_agent", review_agent_node)
    graph.add_node("verification_agent", verification_agent_node)
    graph.add_node("evidence_retrieval", evidence_retrieval_node)
    graph.add_node("correction", correct_answer_node)

    # Linear pipeline up to independent verification
    graph.set_entry_point("query_agent")
    graph.add_edge("query_agent",  "policy_agent")
    graph.add_edge("policy_agent", "review_agent")
    graph.add_edge("review_agent", "verification_agent")

    # Conditional routing after verification with bounded retry loops
    graph.add_conditional_edges(
        "verification_agent",
        route_after_verification,
        {
            "retrieve": "evidence_retrieval",
            "correction": "correction",
            "end": END,
        },
    )
    graph.add_edge("evidence_retrieval", "verification_agent")
    graph.add_edge("correction", "verification_agent")

    return graph.compile()


# Singleton compiled graph
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_helpdesk(question: str) -> dict:
    """
    Run the full four-agent pipeline and return the final state dict.
    Returns keys: question, query_analysis, policy_draft, response,
    verification, verification_attempts, retrieval_attempts
    """
    graph = get_graph()
    initial_state = {"question": question}
    logger.info("[Graph] Running pipeline for: %s", question[:80])
    final_state = graph.invoke(initial_state)
    return final_state
