"""
Agent 4 – Verification Agent.

Independently verifies that every policy claim in the generated answer is
supported by the retrieved document evidence, checks citations against the
actually retrieved chunks, detects unresolved conflicts, and enforces a
bounded correction loop with a safe fallback for unverified answers.
"""
from __future__ import annotations
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.policy_agent import _detect_conflicts
from app.agents.review_agent import _escalation_targets
from app.core.config import MAX_VERIFICATION_ATTEMPTS
from app.core.llm_provider import get_llm
from app.core.models import (
    CitationCheck,
    ClaimResult,
    DocumentChunk,
    PolicyDraft,
    ReviewedResponse,
    VerificationResult,
    VerificationStatus,
)

logger = logging.getLogger(__name__)

SAFE_FALLBACK = (
    "I couldn't verify this information using the available official university "
    "documents. Please contact the concerned department for confirmation."
)

VERIFY_SYSTEM = """You are an independent evidence-verification module for a campus policy helpdesk.

You DO NOT trust the candidate answer. Compare every important factual claim in the
candidate answer against the numbered evidence passages and return JSON only:

{
  "claims": [
    {
      "claim": "<factual claim copied verbatim from the candidate answer>",
      "supported": <true|false>,
      "evidence_doc": "<document name from the passages, or null>",
      "evidence_page": <page number from the passages, or null>,
      "evidence_quote": "<exact words from the passage that support the claim, or null>",
      "reason": "<short reason>"
    }
  ],
  "conflicts": ["<contradiction between passages, if any>"],
  "notes": "<short overall note>"
}

Rules:
- A claim is supported only when the passages explicitly state it.
- Numbers, percentages, fees, dates and amounts in a claim must appear in the passages.
- If a claim is not fully supported by the passages, set supported to false.
- Only list a document/page that actually appears in the passages; never invent one.
- If passages contradict each other, list the contradiction in "conflicts".
"""

_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had",
    "her", "was", "one", "our", "out", "has", "his", "how", "its", "may", "per",
    "who", "will", "with", "this", "that", "from", "they", "have", "been", "were",
    "what", "when", "where", "which", "their", "there", "these", "those", "into",
    "than", "then", "them", "such", "only", "also", "must", "should", "about",
    "must", "more", "most", "other", "some", "each", "students", "student",
    "college", "shall", "would", "could", "does", "done",
}

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?%?")
_PAGE_RE = re.compile(r"[,\s(]*\b(?:p\.?|page)\s*(\d+)\b\)?", re.IGNORECASE)


# ─── Text helpers ─────────────────────────────────────────────────────────────

def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _content_tokens(text: str) -> list[str]:
    return [t for t in _norm_tokens(text) if len(t) >= 3 and t not in _STOPWORDS]


def _claim_in_answer(claim: str, answer: str) -> bool:
    """True when the claim's words appear contiguously inside the answer."""
    ct = _norm_tokens(claim)
    at = _norm_tokens(answer)
    n = len(ct)
    if n == 0:
        return False
    return any(at[i:i + n] == ct for i in range(len(at) - n + 1))


def _numbers_in(text: str) -> list[str]:
    return [n.replace(",", "") for n in _NUMBER_RE.findall(text or "")]


def _numbers_present(claim_numbers: list[str], chunk_text: str) -> bool:
    flat = chunk_text.replace(",", "")
    tokens = set(re.findall(r"\d+(?:\.\d+)?%?", flat))
    return all(n.rstrip("%") in {t.rstrip("%") for t in tokens} or n in flat for n in claim_numbers)


# ─── Citation verification ────────────────────────────────────────────────────

def _match_doc(doc_str: str, chunks: list[DocumentChunk]) -> Optional[str]:
    """Return the canonical chunk doc_name matching a citation doc string."""
    ds = doc_str.strip().strip("\"'").lower()
    if not ds:
        return None
    ds_stem = ds[:-4] if ds.endswith((".pdf", ".txt", ".doc", ".docx")) else ds
    for c in chunks:
        name = (c.doc_name or "").lower()
        if not name:
            continue
        stem = name[:-4] if name.endswith((".pdf", ".txt", ".doc", ".docx")) else name
        if ds == name or ds == stem or ds_stem == name or ds_stem == stem:
            return c.doc_name
        if ds_stem and (ds_stem in name or name in ds):
            return c.doc_name
    return None


def _check_citations(citations: list[str], chunks: list[DocumentChunk]) -> list[CitationCheck]:
    checks: list[CitationCheck] = []
    for raw in citations or []:
        cit = str(raw).strip()
        if not cit:
            continue
        page_match = _PAGE_RE.search(cit)
        page = int(page_match.group(1)) if page_match else None
        doc_part = cit[:page_match.start()] if page_match else cit
        doc_part = doc_part.strip().strip(",").strip()

        matched = _match_doc(doc_part, chunks)
        if matched is None:
            checks.append(CitationCheck(
                citation=cit, valid=False, page=page,
                reason="Document is not among the retrieved sources (fabricated citation).",
            ))
            continue

        if page is not None:
            pages = {c.page for c in chunks if c.doc_name == matched and c.page is not None}
            if page not in pages:
                checks.append(CitationCheck(
                    citation=cit, valid=False, doc_name=matched, page=page,
                    reason=f"Page {page} was not found in the retrieved passages of {matched}.",
                ))
                continue

        checks.append(CitationCheck(citation=cit, valid=True, doc_name=matched, page=page))
    return checks


# ─── Claim extraction: LLM + deterministic fallback ──────────────────────────

def _llm_verify(
    llm: Any,
    answer: str,
    chunks: list[DocumentChunk],
) -> Optional[tuple[list[ClaimResult], list[str]]]:
    if llm is None or not (answer or "").strip():
        return None
    passages = []
    for i, c in enumerate(chunks, 1):
        page = f" p.{c.page}" if c.page is not None else ""
        passages.append(f"[Passage {i}: {c.doc_name}{page}]\n{c.text}")
    user = (
        f"Candidate answer:\n{answer}\n\n"
        f"Evidence passages:\n\n" + "\n\n".join(passages)
    )
    try:
        resp = llm.invoke([
            SystemMessage(content=VERIFY_SYSTEM),
            HumanMessage(content=user),
        ])
    except Exception as e:  # LLM failure -> heuristic fallback
        logger.warning("Verification LLM failed (%s); using deterministic checks.", e)
        return None

    text = resp.content if hasattr(resp, "content") else str(resp)
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        logger.warning("Verification LLM returned malformed response; using deterministic checks.")
        return None
    try:
        data = json.loads(m.group(0))
    except Exception:
        logger.warning("Verification LLM JSON parse failed; using deterministic checks.")
        return None
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        return None

    claims: list[ClaimResult] = []
    for item in data["claims"]:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()
        if not claim:
            continue
        supported = item.get("supported")
        if isinstance(supported, str):
            supported = supported.strip().lower() in ("true", "yes", "1")
        page = item.get("evidence_page")
        try:
            page = int(page) if page is not None and str(page).strip() != "" else None
        except (TypeError, ValueError):
            page = None
        claims.append(ClaimResult(
            claim=claim,
            supported=bool(supported),
            evidence_doc=str(item["evidence_doc"]).strip() if item.get("evidence_doc") else None,
            evidence_page=page,
            evidence_quote=str(item["evidence_quote"]).strip() if item.get("evidence_quote") else None,
            reason=str(item.get("reason") or ""),
        ))

    conflicts = [str(c).strip() for c in (data.get("conflicts") or []) if str(c).strip()]
    return claims, conflicts


def _heuristic_claims(answer: str, chunks: list[DocumentChunk]) -> list[ClaimResult]:
    """Deterministic verification used when the LLM is unavailable/malformed."""
    claims: list[ClaimResult] = []
    chunk_words = [(c, set(_norm_tokens(c.text or ""))) for c in chunks]
    union_words: set[str] = set()
    for _, words in chunk_words:
        union_words |= words

    for raw_sentence in _SENT_SPLIT.split((answer or "").strip()):
        sentence = re.sub(r"^[\s>*\-•\d.)]+", "", raw_sentence).strip()
        if len(sentence) < 18 or sentence.endswith("?"):
            continue
        content = _content_tokens(sentence)
        if not content:
            continue
        numbers = _numbers_in(sentence)

        unique = set(content)
        union_overlap = sum(1 for t in unique if t in union_words) / len(unique)
        numeric_chunks = [c for c, _ in chunk_words if _numbers_present(numbers, c.text or "")]
        numeric_ok = bool(numeric_chunks)  # always true when there are no numbers

        # Evidence chunk: prefer a chunk that contains the claim's numbers,
        # then the highest lexical overlap — used for doc name + page citation.
        candidates = [cw for cw in chunk_words if cw[0] in numeric_chunks] or chunk_words
        best_chunk, best_overlap = None, 0.0
        for chunk, words in candidates:
            overlap = sum(1 for t in unique if t in words) / len(unique)
            if overlap > best_overlap:
                best_chunk, best_overlap = chunk, overlap

        supported = best_chunk is not None and union_overlap >= 0.40 and numeric_ok
        reason = ""
        if not supported:
            if not numeric_ok:
                reason = "Numeric value in claim is not present in the retrieved passages."
            else:
                reason = "Insufficient lexical overlap with retrieved passages."
        claims.append(ClaimResult(
            claim=sentence,
            supported=supported,
            evidence_doc=best_chunk.doc_name if supported and best_chunk else None,
            evidence_page=best_chunk.page if supported and best_chunk else None,
            evidence_quote=(best_chunk.text[:160] if supported and best_chunk else None),
            reason=reason,
        ))
    return claims


def _ground_claims(claims: list[ClaimResult], chunks: list[DocumentChunk]) -> list[ClaimResult]:
    """Validate that each supported claim really maps to a retrieved passage."""
    grounded: list[ClaimResult] = []
    for c in claims:
        if not c.supported:
            grounded.append(c)
            continue

        chunk: Optional[DocumentChunk] = None
        if c.evidence_doc:
            matched = _match_doc(c.evidence_doc, chunks)
            if matched is None:
                c.supported = False
                c.reason = (c.reason + " " if c.reason else "") + \
                    "Cited document is not among the retrieved sources."
                grounded.append(c)
                continue
            candidates = [x for x in chunks if x.doc_name == matched]
            if c.evidence_page is not None:
                candidates = [x for x in candidates if x.page == c.evidence_page]
                if not candidates:
                    c.supported = False
                    c.reason = (c.reason + " " if c.reason else "") + \
                        "Cited page is not present in the retrieved passages."
                    grounded.append(c)
                    continue
            chunk = candidates[0]

        if chunk is None:
            # No doc given: locate the best supporting chunk ourselves.
            content = _content_tokens(c.claim)
            best, best_score = None, 0.0
            for x in chunks:
                words = set(_norm_tokens(x.text or ""))
                score = (
                    sum(1 for t in set(content) if t in words) / len(set(content))
                    if content else 0.0
                )
                if score > best_score:
                    best, best_score = x, score
            if best is not None and best_score >= 0.55:
                chunk = best
                c.evidence_doc = best.doc_name
                c.evidence_page = best.page

        if chunk is None:
            c.supported = False
            c.reason = (c.reason + " " if c.reason else "") + "No retrieved passage supports this claim."
            grounded.append(c)
            continue

        numbers = _numbers_in(c.claim)
        if numbers and not _numbers_present(numbers, chunk.text or ""):
            c.supported = False
            c.reason = (c.reason + " " if c.reason else "") + \
                "Numeric value in claim is not present in the supporting passage."
        c.evidence_doc = chunk.doc_name
        c.evidence_page = chunk.page
        grounded.append(c)
    return grounded


# ─── Core verification entry point ────────────────────────────────────────────

def verify_answer(
    answer: str,
    citations: list[str],
    chunks: list[DocumentChunk],
    conflicts: Optional[list[str]] = None,
    llm: Any = None,
    attempts: int = 1,
) -> VerificationResult:
    """Independently verify an answer against retrieved document evidence."""
    citation_checks = _check_citations(citations or [], chunks)
    fabricated = [c.citation for c in citation_checks if not c.valid]

    # ── Contradictory evidence → escalate ────────────────────────────────
    conflict_descs = list(conflicts or [])
    if chunks:
        raw_chunks = [
            {"text": c.text, "doc_name": c.doc_name, "pub_date": c.pub_date or ""}
            for c in chunks
        ]
        for cf in _detect_conflicts(raw_chunks):
            if cf.description not in conflict_descs:
                conflict_descs.append(cf.description)
    if conflict_descs:
        return VerificationResult(
            status=VerificationStatus.CONFLICTING,
            confidence=0.0,
            citation_checks=citation_checks,
            fabricated_citations=fabricated,
            conflicts=conflict_descs,
            notes="Retrieved official documents contain unresolved contradictions; escalated for human review.",
            attempts=attempts,
            requires_human_review=True,
        )

    # ── No evidence → unverified ─────────────────────────────────────────
    if not chunks:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            confidence=0.0,
            citation_checks=citation_checks,
            fabricated_citations=fabricated,
            notes="No official document evidence was retrieved.",
            attempts=attempts,
        )

    if not (answer or "").strip():
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            confidence=0.0,
            citation_checks=citation_checks,
            fabricated_citations=fabricated,
            notes="Answer is empty.",
            attempts=attempts,
        )

    # ── Extract + judge claims (LLM with deterministic fallback) ─────────
    parsed = _llm_verify(llm, answer, chunks) if llm is not None else None
    if parsed is not None:
        claims, llm_conflicts = parsed
        # Only keep claims that actually occur in the current answer.
        claims = [c for c in claims if _claim_in_answer(c.claim, answer)]
        if llm_conflicts:
            return VerificationResult(
                status=VerificationStatus.CONFLICTING,
                confidence=0.0,
                claims=_ground_claims(claims, chunks),
                citation_checks=citation_checks,
                fabricated_citations=fabricated,
                conflicts=llm_conflicts,
                notes="Verification found contradictory passages; escalated for human review.",
                attempts=attempts,
                requires_human_review=True,
            )
        if claims:
            claims = _ground_claims(claims, chunks)
        else:
            claims = _heuristic_claims(answer, chunks)
    else:
        claims = _heuristic_claims(answer, chunks)

    if not claims:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            confidence=0.0,
            citation_checks=citation_checks,
            fabricated_citations=fabricated,
            notes="No verifiable factual claims could be extracted from the answer.",
            attempts=attempts,
        )

    supported = [c for c in claims if c.supported]
    unsupported = [c.claim for c in claims if not c.supported]
    ratio = round(len(supported) / len(claims), 2)

    if supported and not unsupported and not fabricated:
        status = VerificationStatus.VERIFIED
        confidence = 1.0
    elif supported:
        status = VerificationStatus.PARTIALLY_VERIFIED
        confidence = round(ratio * (0.5 if fabricated else 1.0), 2)
    else:
        status = VerificationStatus.UNVERIFIED
        confidence = 0.0

    notes = ""
    if fabricated:
        notes += f"{len(fabricated)} citation(s) could not be matched to retrieved documents. "
    if unsupported:
        notes += f"{len(unsupported)} claim(s) lack supporting evidence."

    return VerificationResult(
        status=status,
        confidence=confidence,
        claims=claims,
        unsupported_claims=unsupported,
        citation_checks=citation_checks,
        fabricated_citations=fabricated,
        notes=notes.strip(),
        attempts=attempts,
    )


# ─── Node helpers ─────────────────────────────────────────────────────────────

def _verified_citations(citations: list[str], result: VerificationResult) -> list[str]:
    out: list[str] = []
    for chk in result.citation_checks:
        if chk.valid and chk.citation not in out:
            out.append(chk.citation)
    for c in result.claims:
        if c.supported and c.evidence_doc and c.evidence_doc not in out:
            out.append(c.evidence_doc)
    return out


def _apply_unverified(
    response: ReviewedResponse,
    analysis: Any,
    attempts: int,
    notes: str,
    result: Optional[VerificationResult] = None,
) -> dict:
    ver = result or VerificationResult(status=VerificationStatus.UNVERIFIED, attempts=attempts)
    ver.status = VerificationStatus.UNVERIFIED
    ver.confidence = 0.0
    ver.attempts = attempts
    ver.fallback_used = True
    ver.requires_human_review = False
    if notes:
        ver.notes = notes
    response.final_answer = SAFE_FALLBACK
    response.status = "escalated"
    response.confidence = 0.0
    response.citations = []
    response.escalation_target = response.escalation_target or _escalation_targets(analysis.category)
    response.human_review_required = False
    response.verification = ver
    return {
        "response": response,
        "verification": ver,
        "verification_attempts": attempts,
    }


# ─── LangGraph nodes ──────────────────────────────────────────────────────────

def verification_agent_node(state: dict) -> dict:
    """Independent verification node. Never trusts the draft/review output."""
    response: Optional[ReviewedResponse] = state.get("response")
    draft: Optional[PolicyDraft] = state.get("policy_draft")
    attempts = int(state.get("verification_attempts", 0) or 0) + 1
    if response is None or draft is None:
        return {"verification_attempts": attempts}
    analysis = draft.query_analysis

    # Clarification requests carry no policy claims.
    if response.status == "needs_clarification":
        res = VerificationResult(
            status=VerificationStatus.VERIFIED,
            confidence=response.confidence,
            notes="Clarification request — no policy claims to verify.",
            attempts=attempts,
        )
        response.verification = res
        return {"response": response, "verification": res, "verification_attempts": attempts}

    # No answerable draft / already escalated → safe fallback, no LLM.
    if not draft.is_answerable or response.status == "escalated":
        return _apply_unverified(
            response, analysis, attempts,
            notes="No sufficient evidence to support a policy answer.",
        )

    # Contradictory evidence → escalate for human review.
    conflict_descs = [c.description for c in draft.conflicts]
    raw_chunks = [
        {"text": c.text, "doc_name": c.doc_name, "pub_date": c.pub_date or ""}
        for c in draft.retrieved_chunks
    ]
    if raw_chunks:
        for cf in _detect_conflicts(raw_chunks):
            if cf.description not in conflict_descs:
                conflict_descs.append(cf.description)
    if response.status == "conflict" and not conflict_descs:
        conflict_descs = ["Reviewer flagged conflicting evidence in the retrieved documents."]

    if conflict_descs or response.status == "conflict":
        checks = _check_citations(response.citations, draft.retrieved_chunks)
        res = VerificationResult(
            status=VerificationStatus.CONFLICTING,
            confidence=0.0,
            citation_checks=checks,
            fabricated_citations=[c.citation for c in checks if not c.valid],
            conflicts=conflict_descs or ["Unresolved conflict between retrieved documents."],
            notes="Conflicting official provisions detected — escalated for human review.",
            attempts=attempts,
            requires_human_review=True,
        )
        response.verification = res
        response.human_review_required = True
        response.status = "conflict"
        response.escalation_target = response.escalation_target or _escalation_targets(analysis.category)
        return {"response": response, "verification": res, "verification_attempts": attempts}

    llm = None
    try:
        llm = get_llm(temperature=0)
    except Exception as e:
        logger.warning("Verification LLM unavailable (%s); deterministic checks only.", e)

    res = verify_answer(
        response.final_answer,
        response.citations,
        draft.retrieved_chunks,
        llm=llm,
        attempts=attempts,
    )

    if res.status == VerificationStatus.CONFLICTING:
        response.verification = res
        response.human_review_required = True
        response.status = "conflict"
        response.escalation_target = response.escalation_target or _escalation_targets(analysis.category)
        return {"response": response, "verification": res, "verification_attempts": attempts}

    if res.status == VerificationStatus.UNVERIFIED:
        return _apply_unverified(
            response, analysis, attempts,
            notes=res.notes or "Claims could not be verified against the retrieved documents.",
            result=res,
        )

    if res.status == VerificationStatus.PARTIALLY_VERIFIED and attempts >= MAX_VERIFICATION_ATTEMPTS:
        return _apply_unverified(
            response, analysis, attempts,
            notes=("Verification could not confirm all claims after the maximum "
                   f"retry limit ({MAX_VERIFICATION_ATTEMPTS})."),
            result=res,
        )

    # VERIFIED or PARTIALLY_VERIFIED (will be corrected by the next node)
    response.status = "answered"
    response.confidence = res.confidence
    response.citations = _verified_citations(response.citations, res)
    response.verification = res
    logger.info("[VerificationAgent] → %s (attempt %d)", res.status.value, attempts)
    return {"response": response, "verification": res, "verification_attempts": attempts}


def correct_answer_node(state: dict) -> dict:
    """Remove unsupported claims and fabricated citations, then re-verify."""
    response: Optional[ReviewedResponse] = state.get("response")
    res: Optional[VerificationResult] = state.get("verification")
    if response is None or res is None:
        return {}

    answer = response.final_answer or ""
    for bad in res.unsupported_claims:
        bad = bad.strip()
        if not bad:
            continue
        if bad in answer:
            answer = answer.replace(bad, "")
        else:
            pattern = re.compile(r"\s+".join(re.escape(w) for w in bad.split()), re.IGNORECASE)
            answer = pattern.sub("", answer)
    for fabricated in res.fabricated_citations:
        if fabricated and fabricated in answer:
            answer = answer.replace(fabricated, "")
    answer = re.sub(r"\s{2,}", " ", answer).strip()

    response.final_answer = answer
    response.citations = _verified_citations(response.citations, res)
    response.verification = res
    logger.info("[VerificationAgent] correction applied (attempt %d)", res.attempts)
    return {"response": response}


def route_after_verification(state: dict) -> str:
    """Conditional edge: 'correction' or 'end' (bounded by retry limit)."""
    res: Optional[VerificationResult] = state.get("verification")
    if res is None:
        return "end"
    attempts = int(state.get("verification_attempts", 0) or 0)
    if (
        res.status == VerificationStatus.PARTIALLY_VERIFIED
        and attempts < MAX_VERIFICATION_ATTEMPTS
    ):
        return "correction"
    return "end"
