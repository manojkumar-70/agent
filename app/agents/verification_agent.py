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

from app.agents.policy_agent import (
    _detect_conflicts,
    _to_document_chunk,
    retrieve_queries,
)
from app.agents.review_agent import _escalation_targets
from app.core.config import (
    MAX_RETRIEVAL_RETRIES,
    MAX_VERIFICATION_ATTEMPTS,
    RETRIEVAL_K,
    RETRIEVAL_TOP_K,
)
from app.core.document_processor import infer_date_from_name
from app.core.llm_provider import DemoLLM, LLMProviderError, get_llm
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
- If passages contradict each other, check their effective/publication dates. A later
  dated document supersedes an older one; do NOT report a dated supersession as an
  unresolved conflict. List only contradictions that remain unresolved in "conflicts".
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
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])")
_PAGE_RE = re.compile(r"[,\s(]*\b(?:p\.?|page)\s*(\d+)\b\)?", re.IGNORECASE)
_NEG_RE = re.compile(
    r"\b(?:not|no|never|without|prohibited|forbidden|ineligible|disallowed|barred|"
    r"cannot|can't|cant|won't|wont|don't|dont|doesn't|doesnt|isn't|isnt|aren't|arent|"
    r"wasn't|wasnt|weren't|werent|shouldn't|shouldnt|mustn't|mustnt)\b",
    re.IGNORECASE,
)


# ─── Text helpers ─────────────────────────────────────────────────────────────

def _normalize_text(text: str) -> str:
    """Normalize unicode spaces/quotes and punctuation from LLM/PDF output."""
    text = (text or "")
    for ch in ("\u00a0", "\u202f", "\u2009", "\u2007"):
        text = text.replace(ch, " ")
    return (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-"))


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _normalize_text(text).lower())


def _stem(token: str) -> str:
    """Lightweight morphological stemmer so plurals/verbs match their roots."""
    w = token.lower()
    if not w.isalpha() or len(w) <= 3:
        return w
    if w.endswith("'s"):
        w = w[:-2]
    if w.endswith("sses") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("ly") and len(w) > 5:
        w = w[:-2]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def _stemmed_tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9]+", _normalize_text(text).lower()):
        if raw.isdigit() or len(raw) < 3 or raw in _STOPWORDS:
            continue
        stem = _stem(raw)
        if len(stem) >= 3 and stem not in _STOPWORDS:
            out.append(stem)
    return out


def _claim_in_answer(claim: str, answer: str) -> bool:
    """True when the claim's words appear contiguously inside the answer."""
    ct = _norm_tokens(claim)
    at = _norm_tokens(answer)
    n = len(ct)
    if n == 0:
        return False
    return any(at[i:i + n] == ct for i in range(len(at) - n + 1))


def _numbers_in(text: str) -> list[str]:
    return [m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(_normalize_text(text))]


def _chunk_allowed_numbers(chunk: DocumentChunk) -> set[str]:
    """Numbers a claim may cite from a chunk: its text, name and dates."""
    allowed = set(_numbers_in(chunk.text or ""))
    allowed |= set(_numbers_in(chunk.doc_name or ""))
    allowed |= set(_numbers_in(f"{chunk.pub_date or ''} {chunk.effective_date or ''}"))
    return allowed


def _doc_metadata_numbers(chunks: list[DocumentChunk]) -> set[str]:
    """Numbers that merely identify a source document (years in filenames/dates)."""
    meta: set[str] = set()
    for c in chunks:
        meta |= set(_numbers_in(c.doc_name or ""))
        meta |= set(_numbers_in(f"{c.pub_date or ''} {c.effective_date or ''}"))
    return meta


def _has_negation(text: str) -> bool:
    return bool(_NEG_RE.search(_normalize_text(text)))


def _semantic_scores(claim: str, passages: list[str]) -> Optional[list[float]]:
    """Cosine similarity between a claim and passages using local embeddings.

    Returns None when embeddings are unavailable; callers then use lexical checks.
    """
    if not passages:
        return []
    try:
        from app.core.document_processor import embed_texts
        vectors = embed_texts([claim] + list(passages))
    except Exception as e:
        logger.warning("Semantic similarity unavailable (%s); using lexical checks.", e)
        return None
    if len(vectors) != len(passages) + 1:
        return None
    q = vectors[0]
    q_norm = sum(x * x for x in q) ** 0.5
    if not q_norm:
        return None
    scores: list[float] = []
    for v in vectors[1:]:
        v_norm = sum(x * x for x in v) ** 0.5
        if not v_norm:
            scores.append(0.0)
            continue
        dot = sum(a * b for a, b in zip(q, v))
        scores.append(max(0.0, min(1.0, dot / (q_norm * v_norm))))
    return scores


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
    resolved_conflicts: Optional[list[str]] = None,
) -> Optional[tuple[list[ClaimResult], list[str]]]:
    if llm is None or not (answer or "").strip():
        return None
    passages = []
    for i, c in enumerate(chunks, 1):
        page = f" p.{c.page}" if c.page is not None else ""
        date = c.effective_date or c.pub_date or infer_date_from_name(c.doc_name)
        date_part = f" ({date})" if date else ""
        passages.append(f"[Passage {i}: {c.doc_name}{page}{date_part}]\n{c.text}")
    resolved_note = ""
    if resolved_conflicts:
        resolved_note = (
            "\n\nResolved conflicts (newer effective/publication date governs; "
            "do NOT report these as unresolved conflicts):\n"
            + "\n".join(f"- {r}" for r in resolved_conflicts)
        )
    user = (
        f"Candidate answer:\n{answer}\n\n"
        f"Evidence passages:\n\n" + "\n\n".join(passages)
        + resolved_note
    )
    try:
        resp = llm.invoke([
            SystemMessage(content=VERIFY_SYSTEM),
            HumanMessage(content=user),
        ])
    except LLMProviderError:
        raise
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
    """Deterministic verification when the LLM is unavailable/malformed.

    Combines stemmed lexical coverage with local sentence-embedding similarity,
    then applies exact numeric and sentence-level negation/polarity checks.
    """
    claims: list[ClaimResult] = []
    units: list[dict[str, Any]] = []
    for chunk in chunks:
        text = _normalize_text(chunk.text or "")
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if p.strip()]
        if not parts and text.strip():
            parts = [text.strip()]
        for part in parts:
            units.append({
                "chunk": chunk,
                "text": part,
                "stems": set(_stemmed_tokens(part)),
                "numbers": set(_numbers_in(part)),
                "neg": _has_negation(part),
            })

    metadata_numbers = _doc_metadata_numbers(chunks)
    clean_answer = re.sub(r"^\s*\[Offline Extractive Answer\]\s*", "", answer or "", flags=re.IGNORECASE)
    for raw_sentence in _SENT_SPLIT.split(_normalize_text(clean_answer).strip()):
        sentence = re.sub(r"^[\s>*\-•\d.)]+", "", raw_sentence).strip()
        if len(sentence) < 18 or sentence.endswith("?"):
            continue
        content = set(_stemmed_tokens(sentence))
        # Years that only identify a cited document (e.g. "Circular_2025.pdf")
        # are not factual numeric claims about policy values.
        numbers = set(_numbers_in(sentence)) - metadata_numbers
        if not content and not numbers:
            continue

        candidates = units
        if numbers:
            candidates = [u for u in units if numbers.issubset(u["numbers"])]
        if not candidates:
            claims.append(ClaimResult(
                claim=sentence,
                supported=False,
                reason="Numeric value in claim is not present in the retrieved passages.",
            ))
            continue

        sem_scores = _semantic_scores(sentence, [u["text"] for u in candidates])
        best_unit: Optional[dict[str, Any]] = None
        best_score = -1.0
        best_sem: Optional[float] = None
        for idx, unit in enumerate(candidates):
            lexical = (
                len(content & unit["stems"]) / len(content) if content else 0.0
            )
            sem = (
                sem_scores[idx]
                if sem_scores is not None and idx < len(sem_scores)
                else None
            )
            score = (0.55 * lexical + 0.45 * sem) if sem is not None else lexical
            if score > best_score:
                best_unit, best_score, best_sem = unit, score, sem

        threshold = 0.45 if best_sem is not None else 0.55
        supported = best_unit is not None and best_score >= threshold
        reason = ""
        if not supported:
            reason = "Insufficient lexical or semantic similarity with retrieved passages."
        elif _has_negation(sentence) != best_unit["neg"]:
            supported = False
            reason = "Claim polarity/negation differs from the supporting passage."

        claims.append(ClaimResult(
            claim=sentence,
            supported=supported,
            evidence_doc=best_unit["chunk"].doc_name if supported and best_unit else None,
            evidence_page=best_unit["chunk"].page if supported and best_unit else None,
            evidence_quote=(best_unit["text"][:200] if supported and best_unit else None),
            reason=reason,
        ))
    return claims


def _best_chunk_for_claim(
    claim: str,
    candidates: list[DocumentChunk],
    use_semantic: bool = False,
) -> tuple[Optional[DocumentChunk], float, Optional[float]]:
    """Pick the candidate passage that best supports a claim."""
    if not candidates:
        return None, 0.0, None
    content = set(_stemmed_tokens(claim))
    numbers = set(_numbers_in(claim))
    sem_scores = (
        _semantic_scores(claim, [c.text or "" for c in candidates])
        if use_semantic else None
    )
    best: Optional[DocumentChunk] = None
    best_score = -1.0
    best_sem: Optional[float] = None
    for i, chunk in enumerate(candidates):
        text = _normalize_text(chunk.text or "")
        lexical = (
            len(content & set(_stemmed_tokens(text))) / len(content)
            if content else 0.0
        )
        sem = (
            sem_scores[i]
            if sem_scores is not None and i < len(sem_scores)
            else None
        )
        score = (0.55 * lexical + 0.45 * sem) if sem is not None else lexical
        if numbers and not numbers.issubset(_chunk_allowed_numbers(chunk)):
            score -= 1.0
        if score > best_score:
            best, best_score, best_sem = chunk, score, sem
    return best, best_score, best_sem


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
            # Several chunks may share a page; prefer the one containing the
            # claimed numbers and wording rather than blindly taking the first.
            chunk = _best_chunk_for_claim(c.claim, candidates)[0]

        if chunk is None:
            # No doc given: locate the best supporting chunk ourselves.
            best, best_score, best_sem = _best_chunk_for_claim(
                c.claim, chunks, use_semantic=True
            )
            threshold = 0.45 if best_sem is not None else 0.55
            if best is not None and best_score >= threshold:
                chunk = best
                c.evidence_doc = best.doc_name
                c.evidence_page = best.page

        if chunk is None:
            c.supported = False
            c.reason = (c.reason + " " if c.reason else "") + "No retrieved passage supports this claim."
            grounded.append(c)
            continue

        numbers = _numbers_in(c.claim)
        if numbers and not set(numbers).issubset(_chunk_allowed_numbers(chunk)):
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

    # ── Contradictory evidence → escalate unless dates resolve precedence ──
    conflict_descs = list(conflicts or [])
    resolved_conflicts: list[str] = []
    if chunks:
        raw_chunks = [
            {
                "text": c.text,
                "doc_name": c.doc_name,
                "pub_date": c.pub_date or "",
                "effective_date": c.effective_date or "",
            }
            for c in chunks
        ]
        for cf in _detect_conflicts(raw_chunks):
            if cf.resolved:
                label = cf.resolution or cf.description
                if label not in resolved_conflicts:
                    resolved_conflicts.append(label)
            elif cf.description not in conflict_descs:
                conflict_descs.append(cf.description)
    if conflict_descs:
        return VerificationResult(
            status=VerificationStatus.CONFLICTING,
            confidence=0.0,
            citation_checks=citation_checks,
            fabricated_citations=fabricated,
            conflicts=conflict_descs,
            resolved_conflicts=resolved_conflicts,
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
            resolved_conflicts=resolved_conflicts,
            notes="No official document evidence was retrieved.",
            attempts=attempts,
        )

    if not (answer or "").strip():
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            confidence=0.0,
            citation_checks=citation_checks,
            fabricated_citations=fabricated,
            resolved_conflicts=resolved_conflicts,
            notes="Answer is empty.",
            attempts=attempts,
        )

    # ── Extract + judge claims (LLM with deterministic fallback) ─────────
    is_demo = isinstance(llm, DemoLLM)
    parsed = (
        _llm_verify(llm, answer, chunks, resolved_conflicts=resolved_conflicts)
        if llm is not None and not is_demo else None
    )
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
                resolved_conflicts=resolved_conflicts,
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
            resolved_conflicts=resolved_conflicts,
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
        resolved_conflicts=resolved_conflicts,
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
        response.reviewer_notes = notes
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

    # Contradictory evidence → escalate unless dates establish precedence.
    conflict_descs: list[str] = []
    resolved_conflicts: list[str] = []
    for cf in draft.conflicts:
        if cf.resolved:
            label = cf.resolution or cf.description
            if label not in resolved_conflicts:
                resolved_conflicts.append(label)
        elif cf.description not in conflict_descs:
            conflict_descs.append(cf.description)
    raw_chunks = [
        {
            "text": c.text,
            "doc_name": c.doc_name,
            "pub_date": c.pub_date or "",
            "effective_date": c.effective_date or "",
        }
        for c in draft.retrieved_chunks
    ]
    if raw_chunks:
        for cf in _detect_conflicts(raw_chunks):
            if cf.resolved:
                label = cf.resolution or cf.description
                if label not in resolved_conflicts:
                    resolved_conflicts.append(label)
            elif cf.description not in conflict_descs:
                conflict_descs.append(cf.description)
    if response.status == "conflict" and not conflict_descs:
        if resolved_conflicts:
            # Only dated supersession was detected; it is resolved by precedence.
            response.status = "answered"
        else:
            conflict_descs = ["Reviewer flagged conflicting evidence in the retrieved documents."]

    if conflict_descs:
        checks = _check_citations(response.citations, draft.retrieved_chunks)
        conflict_note = "Conflicting official provisions detected — escalated for human review."
        res = VerificationResult(
            status=VerificationStatus.CONFLICTING,
            confidence=0.0,
            citation_checks=checks,
            fabricated_citations=[c.citation for c in checks if not c.valid],
            conflicts=conflict_descs,
            resolved_conflicts=resolved_conflicts,
            notes=conflict_note,
            attempts=attempts,
            requires_human_review=True,
        )
        response.verification = res
        response.human_review_required = True
        response.status = "conflict"
        response.confidence = 0.0
        response.reviewer_notes = conflict_note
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

    if resolved_conflicts:
        for label in resolved_conflicts:
            if label not in res.resolved_conflicts:
                res.resolved_conflicts.append(label)

    if res.status == VerificationStatus.CONFLICTING:
        response.verification = res
        response.human_review_required = True
        response.status = "conflict"
        response.escalation_target = response.escalation_target or _escalation_targets(analysis.category)
        return {"response": response, "verification": res, "verification_attempts": attempts}

    if res.status == VerificationStatus.UNVERIFIED:
        retrieval_attempts = int(state.get("retrieval_attempts", 0) or 0)
        if retrieval_attempts < MAX_RETRIEVAL_RETRIES:
            # The evidence gap may be a retrieval miss, not a hallucination:
            # keep the answer intact until expanded retrieval is re-verified.
            response.verification = res
            logger.info(
                "[VerificationAgent] → UNVERIFIED; expanding retrieval (retry %d)",
                retrieval_attempts + 1,
            )
            return {
                "response": response,
                "verification": res,
                "verification_attempts": attempts,
            }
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


def evidence_retrieval_node(state: dict) -> dict:
    """Expand retrieval using unsupported claim text, then re-verify.

    Triggered when verification fails with UNVERIFIED (a possible retrieval
    gap). Bounded by MAX_RETRIEVAL_RETRIES via route_after_verification.
    """
    draft: Optional[PolicyDraft] = state.get("policy_draft")
    if draft is None:
        return {}
    attempts = int(state.get("retrieval_attempts", 0) or 0) + 1
    res: Optional[VerificationResult] = state.get("verification")

    queries: list[str] = []
    if res is not None:
        for claim in res.unsupported_claims[:3]:
            queries.append(claim)
    analysis = draft.query_analysis
    if analysis is not None:
        queries.append(analysis.original_query)
        if analysis.normalized_query:
            queries.append(analysis.normalized_query)

    retrieved_raw = retrieve_queries(queries, k=RETRIEVAL_K)
    merged = list(draft.retrieved_chunks)
    existing_keys = {
        (c.doc_id, str(c.page or ""), (c.text or "")[:100]) for c in merged
    }
    for raw in retrieved_raw:
        key = (
            str(raw.get("doc_id", "")),
            str(raw.get("page", "") or ""),
            str(raw.get("text", ""))[:100],
        )
        if key in existing_keys:
            continue
        existing_keys.add(key)
        merged.append(_to_document_chunk(raw))

    merged.sort(key=lambda c: c.relevance_score, reverse=True)
    draft.retrieved_chunks = merged[:RETRIEVAL_TOP_K]

    raw_for_conflicts = [
        {
            "text": c.text,
            "doc_name": c.doc_name,
            "pub_date": c.pub_date or "",
            "effective_date": c.effective_date or "",
        }
        for c in draft.retrieved_chunks
    ]
    draft.conflicts = _detect_conflicts(raw_for_conflicts)
    draft.has_conflict = any(not cf.resolved for cf in draft.conflicts)

    logger.info(
        "[VerificationAgent] expanded retrieval with %d queries → %d chunks",
        len(queries), len(draft.retrieved_chunks),
    )
    return {"policy_draft": draft, "retrieval_attempts": attempts}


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
    """Conditional edge: 'retrieve', 'correction' or 'end' (bounded retries)."""
    res: Optional[VerificationResult] = state.get("verification")
    if res is None:
        return "end"
    attempts = int(state.get("verification_attempts", 0) or 0)
    retrieval_attempts = int(state.get("retrieval_attempts", 0) or 0)
    if (
        res.status == VerificationStatus.UNVERIFIED
        and retrieval_attempts < MAX_RETRIEVAL_RETRIES
    ):
        return "retrieve"
    if (
        res.status == VerificationStatus.PARTIALLY_VERIFIED
        and attempts < MAX_VERIFICATION_ATTEMPTS
    ):
        return "correction"
    return "end"
