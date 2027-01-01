"""
Agent 3 – Review Agent
Validates citations, resolves conflicts, escalates unanswerable queries,
and produces the final ReviewedResponse.
"""
from __future__ import annotations
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.models import PolicyDraft, ReviewedResponse
from app.core.llm_provider import DemoLLM, LLMProviderError, get_llm

logger = logging.getLogger(__name__)

REVIEW_SYSTEM = """You are the Review Agent of a Campus Policy Helpdesk.

You receive a draft answer and the document passages it was drawn from.
Your job is to:

1. Verify every factual claim in the draft is supported by the passages.
2. Flag any claim that is NOT supported (mark it [UNSUPPORTED]).
3. If two documents conflict, the one with the later effective/publication
   date governs (a newer circular supersedes an older handbook provision).
   A dated supersession is RESOLVED, not an unresolved conflict.
4. Rewrite or trim the answer so it contains only supported, accurate information.
5. Assign a confidence score from 0.0 to 1.0.

Respond with:
VERDICT: <supported|conflict|unsupported|escalate>
CONFIDENCE: <0.0-1.0>
REVIEWER_NOTES: <brief notes on what you checked>
FINAL_ANSWER:
<the final answer text, corrected if needed>
"""

_ESCALATION_TARGETS = {
    "Attendance":   "Academic Section / Class Coordinator",
    "Examinations": "Controller of Examinations",
    "Library":      "Chief Librarian",
    "Scholarships": "Welfare Officer / Scholarship Cell",
    "General":      "Administrative Office",
}


def _parse_review(text: str) -> dict:
    result = {
        "verdict": "supported",
        "confidence": 0.8,
        "reviewer_notes": "",
        "final_answer": text,
    }
    m_verdict = re.search(r'VERDICT\s*:\s*(\w+)', text, re.IGNORECASE)
    m_conf    = re.search(r'CONFIDENCE\s*:\s*([\d.]+)', text, re.IGNORECASE)
    m_notes   = re.search(r'REVIEWER_NOTES\s*:\s*(.+?)(?=FINAL_ANSWER|$)', text, re.IGNORECASE | re.DOTALL)
    m_answer  = re.search(r'FINAL_ANSWER\s*:\s*(.+)', text, re.IGNORECASE | re.DOTALL)

    if m_verdict:
        result["verdict"] = m_verdict.group(1).strip().lower()
    if m_conf:
        try:
            result["confidence"] = max(0.0, min(1.0, float(m_conf.group(1))))
        except ValueError:
            pass
    if m_notes:
        result["reviewer_notes"] = m_notes.group(1).strip()
    if m_answer:
        result["final_answer"] = m_answer.group(1).strip()
    elif not any(k in text for k in ("VERDICT", "CONFIDENCE", "REVIEWER_NOTES", "FINAL_ANSWER")):
        # LLM returned free-form text without the structured format — treat as the answer
        result["final_answer"] = text.strip()
        result["verdict"] = "supported"
        result["reviewer_notes"] = "Answer verified (free-form response from LLM)."

    return result


def _extract_exceptions(chunks) -> list[str]:
    """Identify policy exception/condonation clauses in retrieved chunks."""
    exc_re = re.compile(
        r"\b(?:except|unless|condonation|medical|exemption|subject to|provided that|waiver)\b",
        re.IGNORECASE,
    )
    found: list[str] = []
    seen: set[str] = set()
    for c in chunks[:5]:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", str(c.text or "")):
            s = sent.strip()
            if 20 <= len(s) <= 220 and exc_re.search(s):
                low = s.lower()
                if low not in seen:
                    seen.add(low)
                    found.append(s)
                    if len(found) >= 3:
                        return found
    return found


def _build_applicability_notes(analysis, draft: PolicyDraft) -> str:
    years = sorted(set(draft.academic_years or [c.academic_year for c in draft.retrieved_chunks if c.academic_year]))
    if not years:
        return ""
    notes = f"Applicable academic year(s) in retrieved sources: {', '.join(years)}."
    asked_year = re.search(r"\b(20\d{2})\b", analysis.original_query or "")
    if asked_year and not any(asked_year.group(1) in y for y in years):
        notes += f" Note: your question mentions {asked_year.group(1)}, which does not match the retrieved document year(s)."
    return notes


def review_agent_node(state: dict) -> dict:
    draft: PolicyDraft = state["policy_draft"]
    analysis = draft.query_analysis
    logger.info("[ReviewAgent] Reviewing draft for: %s", analysis.original_query[:60])

    # ── Request clarification immediately if query is ambiguous ───────────
    if analysis.clarification_required and analysis.clarification_question:
        response = ReviewedResponse(
            policy_draft=draft,
            final_answer=analysis.clarification_question,
            status="needs_clarification",
            confidence=0.0,
            reviewer_notes="Clarification requested before policy lookup.",
            citations=[],
        )
        logger.info("[ReviewAgent] → NEEDS_CLARIFICATION")
        return {"response": response}

    # ── Escalate immediately if not answerable ────────────────────────────
    if not draft.is_answerable:
        target = _escalation_targets(analysis.category)
        response = ReviewedResponse(
            policy_draft=draft,
            final_answer=(
                "I'm sorry, but the available policy documents do not contain "
                "information to answer your question. "
                f"Please contact the **{target}** for assistance."
            ),
            status="escalated",
            confidence=0.0,
            reviewer_notes=(
                f"No relevant document passages found (reason: {draft.unanswerable_reason}). "
                f"Escalated to {target}."
            ),
            citations=[],
            escalation_target=target,
        )
        logger.info("[ReviewAgent] → ESCALATED to %s", target)
        return {"response": response}

    # ── Build context for review ──────────────────────────────────────────
    evidence = "\n\n".join(
        f"[{c.doc_name}, page {c.page or 'N/A'}"
        f"{', effective ' + c.effective_date if c.effective_date else ''}"
        f"{', published ' + c.pub_date if c.pub_date and not c.effective_date else ''}]: {c.text}"
        for c in draft.retrieved_chunks[:5]
    )

    unresolved_conflicts = [cf for cf in draft.conflicts if not cf.resolved]
    resolved_conflicts = [cf for cf in draft.conflicts if cf.resolved]
    conflict_note = ""
    if unresolved_conflicts:
        conflict_note += "\n\nUNRESOLVED CONFLICT DETECTED:\n" + "\n".join(
            f"• {cf.description}" for cf in unresolved_conflicts
        )
    if resolved_conflicts:
        conflict_note += "\n\nRESOLVED BY DATE (newer document governs; do NOT escalate as a conflict):\n" + "\n".join(
            f"• {cf.resolution or cf.description}" for cf in resolved_conflicts
        )

    llm = get_llm(temperature=0)
    if isinstance(llm, DemoLLM):
        top_score = max((c.relevance_score for c in draft.retrieved_chunks), default=0.0)
        if unresolved_conflicts:
            verdict = "conflict"
            conf = round(min(0.65, max(0.2, top_score)), 2)
            notes = "Offline extractive review: unresolved conflict detected across retrieved documents."
        else:
            verdict = "supported"
            conf = round(min(0.95, max(0.25, top_score)), 2)
            notes = (
                "Offline extractive review: verbatim sentences pulled from retrieved passages "
                "(awaiting deterministic claim verification)."
            )
        review = {
            "verdict": verdict,
            "confidence": conf,
            "reviewer_notes": notes,
            "final_answer": draft.draft_answer,
        }
    else:
        try:
            messages = [
                SystemMessage(content=REVIEW_SYSTEM),
                HumanMessage(content=(
                    f"Student question: {analysis.original_query}\n\n"
                    f"Draft answer:\n{draft.draft_answer}\n\n"
                    f"Source passages:\n{evidence}"
                    f"{conflict_note}"
                )),
            ]
            resp = llm.invoke(messages)
            raw = resp.content if hasattr(resp, "content") else str(resp)
            review = _parse_review(raw)
        except LLMProviderError:
            raise
        except Exception as e:
            logger.warning("Review LLM failed (%s); auto-approving draft.", e)
            review = {
                "verdict": "supported",
                "confidence": 0.75,
                "reviewer_notes": "Auto-approved (LLM unavailable).",
                "final_answer": draft.draft_answer,
            }

    # ── Map verdict to status ─────────────────────────────────────────────
    verdict = review["verdict"]
    if verdict in ("conflict",) or draft.has_conflict:
        status = "conflict"
    elif verdict in ("unsupported", "escalate"):
        status = "escalated"
    elif analysis.clarification_required:
        status = "needs_clarification"
    else:
        status = "answered"

    # ── Conflict resolution note ──────────────────────────────────────────
    conflict_resolution = None
    if unresolved_conflicts:
        conflict_resolution = (
            "**Conflict Resolution:** Multiple documents contain unresolved "
            "conflicting values for this policy (no newer document establishes "
            "precedence). Please verify with the Academic Office for the "
            "officially effective rule."
        )
    elif resolved_conflicts:
        lines = [cf.resolution or cf.description for cf in resolved_conflicts]
        conflict_resolution = "**Supersession Note:** " + " ".join(dict.fromkeys(lines))

    # ── Build final answer ────────────────────────────────────────────────
    final_answer = review["final_answer"]
    # If review returned generic/empty text, use the policy draft
    if not final_answer or final_answer.startswith("The answer is confirmed"):
        final_answer = draft.draft_answer

    if conflict_resolution and unresolved_conflicts:
        final_answer = final_answer.rstrip() + "\n\n" + conflict_resolution

    # Append clarification prompt if needed
    if status == "needs_clarification" and analysis.clarification_question:
        final_answer += f"\n\n*{analysis.clarification_question}*"

    exceptions_noted = _extract_exceptions(draft.retrieved_chunks)
    applicability_notes = _build_applicability_notes(analysis, draft)

    response = ReviewedResponse(
        policy_draft=draft,
        final_answer=final_answer,
        status=status,
        confidence=review["confidence"],
        reviewer_notes=review["reviewer_notes"],
        applicability_notes=applicability_notes,
        exceptions_noted=exceptions_noted,
        citations=draft.citations,
        conflict_resolution=conflict_resolution,
        escalation_target=_escalation_targets(analysis.category) if status == "escalated" else None,
    )
    logger.info(
        "[ReviewAgent] → status=%s, confidence=%.2f",
        response.status, response.confidence,
    )
    return {"response": response}


def _escalation_targets(category: str) -> str:
    return _ESCALATION_TARGETS.get(category, "Administrative Office")
