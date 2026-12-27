"""
Agent 2 – Policy Agent
Retrieves relevant document chunks, drafts an answer with citations,
and detects conflicting provisions.
"""
from __future__ import annotations
import logging
import re
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.models import (
    QueryAnalysis, PolicyDraft, DocumentChunk, Conflict,
)
from app.core.config import RELEVANCE_THRESHOLD
from app.core.document_processor import retrieve
from app.core.llm_provider import get_llm

logger = logging.getLogger(__name__)

DRAFT_SYSTEM = """You are the Policy Agent of a Campus Policy Helpdesk.

You will receive a student's question and relevant passages from college
policy documents. Your job is to draft a clear, accurate answer that:

1. Directly addresses the student's question.
2. Uses ONLY the information from the provided document passages.
3. Quotes specific rules, percentages, deadlines, or amounts where present.
4. Notes if two documents disagree on a point.
5. Clearly states if the passages do not contain enough information.

Write in plain English. Be concise. Do not add information not in the passages.
End with: CITATIONS: [list the document names you used]
"""


def _detect_conflicts(chunks: list[dict]) -> list[Conflict]:
    """
    Detect when two documents from different dates mention different values
    for the same metric (e.g. attendance %, fine amount).
    """
    conflicts: list[Conflict] = []
    seen: dict[str, tuple[str, str]] = {}  # metric -> (doc_name, value)

    # Patterns that commonly conflict
    patterns = [
        (r'(\d{2,3})\s*%\s*attendance', "attendance_min"),
        (r'(?:fine|penalty)\s*(?:of|:)?\s*₹?\s*(\d+)', "library_fine"),
        (r'(\d+)\s*days?\s*(?:loan|borrowing)', "loan_period"),
        (r'condonation.*?(\d{2,3})\s*%', "condonation_limit"),
    ]

    for chunk in chunks:
        text = chunk["text"]
        doc = chunk["doc_name"]
        date = chunk.get("pub_date", "")

        for pattern, key in patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                value = m.group(1)
                if key in seen:
                    prev_doc, prev_value = seen[key]
                    if prev_value != value and prev_doc != doc:
                        conflicts.append(Conflict(
                            doc_a=prev_doc,
                            doc_b=doc,
                            description=(
                                f"Conflict on '{key}': "
                                f"{prev_doc} states {prev_value}, "
                                f"{doc} states {value}."
                            ),
                        ))
                else:
                    seen[key] = (doc, value)

    return conflicts


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        page = f", page {c['page']}" if c.get("page") else ""
        parts.append(
            f"[Document {i}: {c['doc_name']}{page} "
            f"(relevance {c['relevance_score']:.2f})]\n{c['text']}"
        )
    return "\n\n---\n\n".join(parts)


def policy_agent_node(state: dict) -> dict:
    analysis: QueryAnalysis = state["query_analysis"]
    logger.info("[PolicyAgent] Retrieving for: %s", analysis.normalized_query[:80])

    # ── Off-topic questions never reach retrieval or the LLM ──────────────
    if not analysis.is_policy_related:
        draft = PolicyDraft(
            query_analysis=analysis,
            retrieved_chunks=[],
            draft_answer=(
                "This question is not related to campus policies, so the "
                "policy documents cannot answer it."
            ),
            citations=[],
            is_answerable=False,
            unanswerable_reason="Question is outside the scope of the policy documents.",
        )
        logger.info("[PolicyAgent] → not answerable (off-topic question)")
        return {"policy_draft": draft}

    # ── Retrieve ──────────────────────────────────────────────────────────
    chunks_raw = retrieve(analysis.normalized_query)

    # Also retrieve on original query for breadth
    if analysis.normalized_query != analysis.original_query:
        extra = retrieve(analysis.original_query)
        seen_ids = {c["doc_id"] + c["text"][:40] for c in chunks_raw}
        for c in extra:
            cid = c["doc_id"] + c["text"][:40]
            if cid not in seen_ids:
                chunks_raw.append(c)
                seen_ids.add(cid)

    # Sort by relevance
    chunks_raw.sort(key=lambda x: x["relevance_score"], reverse=True)
    top_chunks = chunks_raw[:6]

    # ── Map to Pydantic models ─────────────────────────────────────────────
    doc_chunks = [
        DocumentChunk(
            doc_id=c["doc_id"],
            doc_name=c["doc_name"],
            page=int(c["page"]) if str(c.get("page", "")).isdigit() else None,
            text=c["text"],
            pub_date=c.get("pub_date", ""),
            effective_date=c.get("effective_date", ""),
            relevance_score=c["relevance_score"],
        )
        for c in top_chunks
    ]

    # ── Check answerability ───────────────────────────────────────────────
    if not doc_chunks or max(c.relevance_score for c in doc_chunks) < RELEVANCE_THRESHOLD:
        draft = PolicyDraft(
            query_analysis=analysis,
            retrieved_chunks=doc_chunks,
            draft_answer=(
                "The available policy documents do not contain information "
                "relevant to this query. This question cannot be answered "
                "from the current document set."
            ),
            citations=[],
            is_answerable=False,
            unanswerable_reason="No sufficiently relevant document passages found.",
        )
        logger.info("[PolicyAgent] → not answerable (low relevance)")
        return {"policy_draft": draft}

    # ── Draft answer via LLM ──────────────────────────────────────────────
    context = _build_context(top_chunks)
    llm = get_llm(temperature=0.1)

    try:
        messages = [
            SystemMessage(content=DRAFT_SYSTEM),
            HumanMessage(content=(
                f"Student question: {analysis.original_query}\n\n"
                f"Category: {analysis.category}\n"
                f"Intent: {analysis.intent}\n\n"
                f"Retrieved document passages:\n\n{context}"
            )),
        ]
        resp = llm.invoke(messages)
        draft_text = resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        logger.warning("LLM draft failed (%s); using context directly.", e)
        draft_text = f"Based on the retrieved documents:\n\n{context[:1200]}"

    # ── Extract citations from LLM output ────────────────────────────────
    citation_match = re.search(r'CITATIONS?\s*:?\s*\[(.+?)\]', draft_text, re.DOTALL | re.IGNORECASE)
    if citation_match:
        raw_cit = citation_match.group(1)
        citations = [c.strip().strip('"\'') for c in re.split(r'[,\n]', raw_cit) if c.strip()]
        draft_text = draft_text[:citation_match.start()].strip()
    else:
        citations = list({c.doc_name for c in doc_chunks})

    # ── Conflict detection ────────────────────────────────────────────────
    conflicts = _detect_conflicts(top_chunks)
    has_conflict = len(conflicts) > 0

    draft = PolicyDraft(
        query_analysis=analysis,
        retrieved_chunks=doc_chunks,
        draft_answer=draft_text,
        citations=citations,
        conflicts=conflicts,
        has_conflict=has_conflict,
        is_answerable=True,
    )
    logger.info(
        "[PolicyAgent] → %d chunks, %d conflicts, answerable=%s",
        len(doc_chunks), len(conflicts), draft.is_answerable,
    )
    return {"policy_draft": draft}
