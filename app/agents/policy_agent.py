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
from app.core.config import RELEVANCE_THRESHOLD, RETRIEVAL_K, RETRIEVAL_TOP_K
from app.core.document_processor import retrieve, parse_date, infer_date_from_name
from app.core.llm_provider import get_llm

logger = logging.getLogger(__name__)

DRAFT_SYSTEM = """You are the Policy Agent of a Campus Policy Helpdesk.

You will receive a student's question and relevant passages from college
policy documents. Your job is to draft a clear, accurate answer that:

1. Directly addresses the student's question.
2. Uses ONLY the information from the provided document passages.
3. Quotes specific rules, percentages, deadlines, or amounts where present.
4. When documents conflict, the document with the later effective/publication
   date supersedes the older one. Answer using the newer rule and cite it.
   If dates cannot resolve the disagreement, note that the documents disagree.
5. Clearly states if the passages do not contain enough information.

Write in plain English. Be concise. Do not add information not in the passages.
End with: CITATIONS: [list the document names you used]
"""

# Patterns that commonly conflict between documents
_CONFLICT_PATTERNS = [
    (r'(\d{2,3})\s*%\s*attendance', "attendance_min"),
    (r'(?:fine|penalty)\s*(?:of|:)?\s*₹?\s*(\d+)', "library_fine"),
    (r'(\d+)\s*days?\s*(?:loan|borrowing)', "loan_period"),
    (r'condonation.*?(\d{2,3})\s*%', "condonation_limit"),
]


def _chunk_governance_date(chunk: dict) -> str:
    """Date used for precedence: effective date, else publication date, else filename."""
    for key in ("effective_date", "pub_date"):
        parsed = parse_date(str(chunk.get(key) or ""))
        if parsed:
            return parsed
    return parse_date(infer_date_from_name(str(chunk.get("doc_name") or ""))) or ""


def _detect_conflicts(chunks: list[dict]) -> list[Conflict]:
    """
    Detect when two documents mention different values for the same metric
    (e.g. attendance %, fine amount). When dates establish precedence, the
    conflict is marked resolved with the newer document as governing.
    """
    metric_docs: dict[str, dict[str, tuple[str, str]]] = {}
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        doc = str(chunk.get("doc_name") or "")
        date = _chunk_governance_date(chunk)
        for pattern, key in _CONFLICT_PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if not m:
                continue
            docs = metric_docs.setdefault(key, {})
            if doc not in docs:
                docs[doc] = (m.group(1), date)

    conflicts: list[Conflict] = []
    for metric, docs in metric_docs.items():
        entries = [(doc, val, date) for doc, (val, date) in docs.items()]
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                doc_a, val_a, date_a = entries[i]
                doc_b, val_b, date_b = entries[j]
                if doc_a == doc_b or val_a == val_b:
                    continue

                resolved = False
                governing = None
                resolution = None
                if date_a and date_b and date_a != date_b:
                    resolved = True
                    if date_a > date_b:
                        newer_doc, newer_date, newer_val = doc_a, date_a, val_a
                        older_doc, older_date, older_val = doc_b, date_b, val_b
                    else:
                        newer_doc, newer_date, newer_val = doc_b, date_b, val_b
                        older_doc, older_date, older_val = doc_a, date_a, val_a
                    governing = newer_doc
                    resolution = (
                        f"{newer_doc} ({newer_date}) supersedes "
                        f"{older_doc} ({older_date}) on '{metric}': "
                        f"{newer_val} instead of {older_val}."
                    )
                    description = (
                        f"Conflict on '{metric}': {older_doc} ({older_date}) "
                        f"states {older_val}, superseded by {newer_doc} "
                        f"({newer_date}) stating {newer_val}."
                    )
                else:
                    description = (
                        f"Conflict on '{metric}': "
                        f"{doc_a} states {val_a}, "
                        f"{doc_b} states {val_b}."
                    )

                conflicts.append(Conflict(
                    doc_a=doc_a,
                    doc_b=doc_b,
                    description=description,
                    metric=metric,
                    value_a=val_a,
                    value_b=val_b,
                    date_a=date_a or None,
                    date_b=date_b or None,
                    resolved=resolved,
                    governing_doc=governing,
                    resolution=resolution,
                ))

    return conflicts


def _to_document_chunk(c: dict) -> DocumentChunk:
    page_raw = str(c.get("page", "") or "")
    return DocumentChunk(
        doc_id=str(c.get("doc_id", "")),
        doc_name=str(c.get("doc_name", "")),
        page=int(page_raw) if page_raw.isdigit() else None,
        text=str(c.get("text", "")),
        pub_date=str(c.get("pub_date", "") or ""),
        effective_date=str(c.get("effective_date", "") or ""),
        relevance_score=float(c.get("relevance_score", 0.0) or 0.0),
    )


def _retrieval_queries(analysis: QueryAnalysis) -> list[str]:
    """Query variants for broader recall; generic categories add no extra query."""
    raw = [analysis.original_query, analysis.normalized_query]
    if analysis.category and analysis.category not in ("General", "Unknown"):
        normalized = (analysis.normalized_query or analysis.original_query or "").strip()
        raw.append(f"{analysis.category} policy {normalized}".strip())

    queries: list[str] = []
    seen: set[str] = set()
    for q in raw:
        q = (q or "").strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            queries.append(q)
    return queries


def retrieve_queries(queries: list[str], k: int = RETRIEVAL_K) -> list[dict]:
    """Retrieve for several query variants, dedupe and keep the best score."""
    merged: dict[tuple, dict] = {}
    seen_queries: set[str] = set()
    for q in queries:
        q = (q or "").strip()
        if not q or q.lower() in seen_queries:
            continue
        seen_queries.add(q.lower())
        for c in retrieve(q, k=k):
            key = (
                c.get("doc_id", ""),
                str(c.get("page", "")),
                str(c.get("text", ""))[:100],
            )
            prev = merged.get(key)
            if prev is None or float(c.get("relevance_score", 0) or 0) > float(
                prev.get("relevance_score", 0) or 0
            ):
                merged[key] = c
    return sorted(
        merged.values(),
        key=lambda x: float(x.get("relevance_score", 0) or 0),
        reverse=True,
    )


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        page = f", page {c['page']}" if c.get("page") else ""
        date = _chunk_governance_date(c)
        date_part = f", dated {date}" if date else ""
        parts.append(
            f"[Document {i}: {c['doc_name']}{page}{date_part} "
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

    # ── Retrieve using several query variants for broader recall ─────────
    chunks_raw = retrieve_queries(_retrieval_queries(analysis))
    top_chunks = chunks_raw[:RETRIEVAL_TOP_K]

    # ── Map to Pydantic models ─────────────────────────────────────────────
    doc_chunks = [_to_document_chunk(c) for c in top_chunks]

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
    # Only unresolved conflicts block the answer; dated ones are resolved by precedence.
    has_conflict = any(not cf.resolved for cf in conflicts)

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
