"""
LangGraph workflow connecting the three agents.

Flow:
  query_agent → policy_agent → review_agent → END
"""
from __future__ import annotations
import logging
from typing import Annotated

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from app.core.models import HelpdeskState
from app.agents.query_agent import query_agent_node
from app.agents.policy_agent import policy_agent_node
from app.agents.review_agent import review_agent_node

logger = logging.getLogger(__name__)


def build_graph() -> StateGraph:
    """Build and compile the LangGraph state machine."""

    # State schema: plain dict (compatible with LangGraph dict-based state)
    graph = StateGraph(dict)

    # Register nodes
    graph.add_node("query_agent",  query_agent_node)
    graph.add_node("policy_agent", policy_agent_node)
    graph.add_node("review_agent", review_agent_node)

    # Linear pipeline
    graph.set_entry_point("query_agent")
    graph.add_edge("query_agent",  "policy_agent")
    graph.add_edge("policy_agent", "review_agent")
    graph.add_edge("review_agent", END)

    return graph.compile()


# Singleton compiled graph
_graph = None


def get_graph():
    return build_graph()


def run_helpdesk(question: str) -> dict:
    """
    Run the full three-agent pipeline and return the final state dict.
    Returns keys: question, query_analysis, policy_draft, response
    """
    graph = get_graph()
    initial_state = {"question": question}
    logger.info("[Graph] Running pipeline for: %s", question[:80])
    final_state = graph.invoke(initial_state)
    return final_state
