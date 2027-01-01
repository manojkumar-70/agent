"""
Offline extractive question-answering engine.

Works with zero external API keys by combining:
  - ChromaDB semantic retrieval (sentence-transformers embeddings)
  - Keyword/stemmed lexical retrieval
  - Sentence-level relevance ranking (embedding + keyword + numeric/fee/date cues)
  - Verbatim extractive answer assembly with document name, page, and source passages

Never fabricates facts, numbers, or citations.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

OFFLINE_LABEL = "Offline Extractive Answer"
INSUFFICIENT_EVIDENCE_MSG = (
    "Insufficient evidence in the indexed documents to answer this question. "
    "Please upload a relevant policy document or contact the concerned department."
)

_STOPWORDS = {
    "what", "is", "are", "the", "for", "can", "does", "will", "how", "when",
    "where", "which", "who", "whom", "whose", "why", "do", "did", "a", "an",
    "my", "me", "i", "if", "it", "its", "in", "of", "to", "and", "or", "on",
    "at", "by", "from", "with", "about", "much", "many", "there", "that",
    "this", "these", "those", "be", "been", "being", "have", "has", "had",
    "was", "were", "please", "tell", "give", "show", "explain", "policy",
    "policies", "available", "college", "campus", "university", "student",
    "students", "need", "want", "know", "get", "per",
}

_ABBREV_RE = re.compile(r"\b(?:rs|mr|mrs|ms|dr|prof|no|st|e\.g|i\.e|vs|approx|min|max|p)\.$", re.IGNORECASE)
_NUM_UNIT_RE = re.compile(r"(?:₹|rs\.?|inr|\$|usd|€)?\s*\d+(?:[.,]\d+)?\s*(?:%|percent|days?|weeks?|months?|years?|hrs?|hours?)?", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}|(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2}|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s*,?\s*(?:19|20)?\d{2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*(?:19|20)\d{2})?)\b",
    re.IGNORECASE,
)

_FEE_TERMS = {"fine", "fee", "fees", "penalty", "charge", "charges", "amount", "cost", "pay", "payment", "refund", "deposit", "stipend", "scholarship", "rs", "inr", "rupee", "rupees"}
_PERCENT_TERMS = {"percentage", "percent", "attendance", "minimum", "maximum", "shortage", "condonation", "cgpa", "gpa", "marks", "score", "cutoff", "threshold", "limit"}
_DATE_TERMS = {"date", "deadline", "last", "due", "when", "schedule", "effective", "start", "end", "submit", "submission", "period", "days", "weeks", "months"}
_ELIG_TERMS = {"eligible", "eligibility", "qualify", "criteria", "condition", "conditions", "requirement", "requirements", "allowed", "permitted", "apply", "appear"}


def _stem(token: str) -> str:
    w = token.lower()
    if not w.isalpha() or len(w) <= 3:
        return w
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


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    out: list[str] = []
    for tok in raw:
        if len(tok) < 2:
            continue
        if drop_stopwords and tok in _STOPWORDS:
            continue
        if len(tok) == 2 and not tok.isdigit() and tok != "rs":
            continue
        out.append(tok)
    return out


def stemmed_set(text: str) -> set[str]:
    return {_stem(t) for t in tokenize(text, drop_stopwords=True)}


def split_sentences(text: str) -> list[str]:
    """Split PDF/DOCX/TXT text into clean sentences without splitting on abbreviations."""
    normalized = (text or "").replace("\r", "\n").replace("\u00a0", " ")
    # Join single line breaks that wrap mid-sentence (lowercase/comma before newline)
    lines = [ln.strip() for ln in normalized.split("\n")]
    merged_lines: list[str] = []
    for ln in lines:
        if not ln:
            if merged_lines and merged_lines[-1]:
                merged_lines.append("")
            continue
        if (
            merged_lines
            and merged_lines[-1]
            and not merged_lines[-1].endswith((".", "!", "?", ":", ";"))
            and not re.match(r"^(?:[-•*]|\d+[.)])\s", ln)
            and len(ln) > 2
            and not ln.isupper()
        ):
            merged_lines[-1] = f"{merged_lines[-1]} {ln}"
        else:
            merged_lines.append(ln)

    candidates: list[str] = []
    for block in merged_lines:
        if not block:
            continue
        block = re.sub(r"\s+", " ", block).strip()
        raw_parts = re.split(r"(?<=[.!?])\s+", block)
        buf = ""
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            if buf:
                buf = f"{buf} {part}"
            else:
                buf = part
            if _ABBREV_RE.search(buf):
                continue
            candidates.append(buf)
            buf = ""
        if buf:
            candidates.append(buf)

    cleaned: list[str] = []
    for sent in candidates:
        sent = sent.strip()
        if len(sent) < 12 or len(sent) > 500:
            continue
        letters = [ch for ch in sent if ch.isalpha()]
        # Skip noisy all-caps banners/headers
        if len(letters) >= 8 and sum(1 for ch in letters if ch.isupper()) / len(letters) > 0.85:
            continue
        cleaned.append(sent)
    return cleaned


def keyword_score(query_tokens: list[str], query_stems: set[str], text: str) -> float:
    """Compute a normalized lexical/keyword relevance score in [0, 1]."""
    if not query_stems or not text:
        return 0.0
    t_tokens = set(tokenize(text, drop_stopwords=True))
    t_stems = {_stem(t) for t in t_tokens}
    exact = len(set(query_tokens) & t_tokens)
    stem_hits = len(query_stems & t_stems)
    if stem_hits == 0:
        return 0.0
    recall = stem_hits / max(len(query_stems), 1)
    exact_ratio = exact / max(len(set(query_tokens)), 1)
    return round(min(1.0, 0.6 * recall + 0.4 * exact_ratio), 4)


def _compute_embedding_scores(query: str, texts: list[str]) -> Optional[list[float]]:
    if not texts:
        return []
    try:
        from app.core.document_processor import embed_texts
        vectors = embed_texts([query] + texts)
    except Exception as exc:
        logger.debug("Embedding scores unavailable in extractive_qa (%s).", exc)
        return None
    if len(vectors) != len(texts) + 1:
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


def _query_intents(question: str) -> dict[str, bool]:
    tokens = set(re.findall(r"[a-z0-9]+", (question or "").lower()))
    q_lower = (question or "").lower()
    return {
        "fee": bool(tokens & _FEE_TERMS) or "how much" in q_lower or "₹" in q_lower or "$" in q_lower,
        "percent": bool(tokens & _PERCENT_TERMS) or "%" in q_lower,
        "date": bool(tokens & _DATE_TERMS),
        "eligibility": bool(tokens & _ELIG_TERMS),
    }


def _intent_bonus(intents: dict[str, bool], sentence: str) -> float:
    bonus = 0.0
    s_lower = sentence.lower()
    has_digit = bool(re.search(r"\d", sentence))
    has_currency = bool(re.search(r"(?:₹|\brs\.?\b|\binr\b|\$|\busd\b|€)", s_lower))
    has_percent = bool(re.search(r"(?:\d\s*%|\bpercent\b|\bpercentage\b)", s_lower))
    has_date = bool(_DATE_RE.search(sentence))

    if intents["fee"]:
        if has_currency and has_digit:
            bonus += 0.25
        elif has_digit and any(w in s_lower for w in ("fine", "fee", "penalty", "charge", "amount", "scholarship", "stipend", "refund", "pay")):
            bonus += 0.18
    if intents["percent"]:
        if has_percent:
            bonus += 0.25
        elif has_digit and any(w in s_lower for w in ("minimum", "maximum", "attendance", "cgpa", "gpa", "marks", "percent")):
            bonus += 0.16
    if intents["date"]:
        if has_date:
            bonus += 0.25
        elif has_digit and any(w in s_lower for w in ("day", "days", "week", "weeks", "month", "months", "deadline", "due", "before", "within")):
            bonus += 0.18
    if intents["eligibility"]:
        if any(w in s_lower for w in ("eligib", "qualif", "must", "required", "criteria", "condition", "entitled", "permitted", "allowed")):
            bonus += 0.14
    return bonus


def _get_chunk_field(chunk: Any, field: str, default: Any = "") -> Any:
    if isinstance(chunk, dict):
        return chunk.get(field, default)
    return getattr(chunk, field, default)


def rank_sentences(
    question: str,
    chunks: list[Any],
    *,
    max_sentences: int = 3,
    use_embeddings: bool = True,
) -> list[dict[str, Any]]:
    """Rank sentences from retrieved chunks by hybrid semantic + keyword + intent score."""
    q_tokens = tokenize(question, drop_stopwords=True)
    q_stems = {_stem(t) for t in q_tokens}
    intents = _query_intents(question)

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        text = str(_get_chunk_field(chunk, "text", "") or "")
        doc_name = str(_get_chunk_field(chunk, "doc_name", "") or "unknown")
        page_raw = _get_chunk_field(chunk, "page", None)
        page: Optional[int] = None
        if isinstance(page_raw, int):
            page = page_raw
        elif str(page_raw or "").isdigit():
            page = int(str(page_raw))
        chunk_score = float(_get_chunk_field(chunk, "relevance_score", 0.0) or 0.0)

        for sent in split_sentences(text):
            norm = sent.lower()
            if norm in seen:
                continue
            seen.add(norm)
            kw = keyword_score(q_tokens, q_stems, sent)
            items.append({
                "sentence": sent,
                "doc_name": doc_name,
                "page": page,
                "chunk_score": chunk_score,
                "keyword_score": kw,
                "semantic_score": None,
                "intent_bonus": _intent_bonus(intents, sent),
                "has_numeric": bool(re.search(r"\d", sent)),
                "total_score": 0.0,
            })

    if not items:
        return []

    sem_scores = (
        _compute_embedding_scores(question, [it["sentence"] for it in items])
        if use_embeddings else None
    )

    for idx, it in enumerate(items):
        sem = sem_scores[idx] if sem_scores is not None and idx < len(sem_scores) else None
        it["semantic_score"] = round(sem, 4) if sem is not None else None
        base = (0.45 * sem + 0.55 * it["keyword_score"]) if sem is not None else it["keyword_score"]
        total = base + it["intent_bonus"] + min(0.08, max(0.0, it["chunk_score"] * 0.08))
        it["total_score"] = round(total, 4)

    items.sort(key=lambda x: x["total_score"], reverse=True)
    return items[:max_sentences]


def _format_citation(doc_name: str, page: Optional[int]) -> str:
    return f"{doc_name}, p.{page}" if page is not None else doc_name


def generate_extractive_answer(
    question: str,
    chunks: list[Any],
    *,
    max_sentences: int = 3,
    min_score: float = 0.28,
    min_keyword_score: float = 0.20,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """
    Generate a verbatim, offline extractive answer strictly from retrieved chunks.

    Returns dict:
      - sufficient_evidence: bool
      - answer: str (labeled as Offline Extractive Answer when supported)
      - raw_answer: str (unlabeled answer sentences for verification)
      - citations: list[str] (canonical doc_name or doc_name, p.N)
      - sources: list[dict] (sentence, doc_name, page, scores)
      - confidence: float in [0.0, 1.0]
      - label: str
    """
    if not chunks or not (question or "").strip():
        return {
            "sufficient_evidence": False,
            "answer": INSUFFICIENT_EVIDENCE_MSG,
            "raw_answer": "",
            "citations": [],
            "sources": [],
            "confidence": 0.0,
            "label": OFFLINE_LABEL,
        }

    ranked = rank_sentences(
        question, chunks, max_sentences=max_sentences * 2, use_embeddings=use_embeddings
    )
    if not ranked:
        return {
            "sufficient_evidence": False,
            "answer": INSUFFICIENT_EVIDENCE_MSG,
            "raw_answer": "",
            "citations": [],
            "sources": [],
            "confidence": 0.0,
            "label": OFFLINE_LABEL,
        }

    intents = _query_intents(question)
    wants_numeric_fact = intents["fee"] or intents["percent"] or intents["date"]

    # Keep only genuinely relevant sentences
    selected: list[dict[str, Any]] = []
    for item in ranked:
        if item["total_score"] < min_score:
            continue
        if item["keyword_score"] < min_keyword_score and (item["semantic_score"] or 0.0) < 0.55:
            continue
        selected.append(item)
        if len(selected) >= max_sentences:
            break

    # Extra honesty check: if user explicitly asked for a fee/amount/percentage/date
    # and the top matched sentences contain zero digits, do not pretend it's answered.
    if selected and wants_numeric_fact and not any(s["has_numeric"] for s in selected):
        return {
            "sufficient_evidence": False,
            "answer": (
                "Insufficient evidence: the indexed documents mention related topics, "
                "but do not specify the requested numeric value (fee, percentage, or date)."
            ),
            "raw_answer": "",
            "citations": [],
            "sources": [],
            "confidence": 0.0,
            "label": OFFLINE_LABEL,
        }

    if not selected:
        return {
            "sufficient_evidence": False,
            "answer": INSUFFICIENT_EVIDENCE_MSG,
            "raw_answer": "",
            "citations": [],
            "sources": [],
            "confidence": 0.0,
            "label": OFFLINE_LABEL,
        }

    sentences: list[str] = []
    citations: list[str] = []
    for s in selected:
        text = s["sentence"].strip()
        if not text.endswith((".", "!", "?")):
            text += "."
        sentences.append(text)
        cit = _format_citation(s["doc_name"], s["page"])
        if cit not in citations:
            citations.append(cit)

    raw_answer = " ".join(sentences)
    top_score = selected[0]["total_score"]
    avg_kw = sum(s["keyword_score"] for s in selected) / len(selected)
    confidence = round(max(0.25, min(0.95, 0.55 * min(1.0, top_score) + 0.45 * avg_kw)), 2)

    return {
        "sufficient_evidence": True,
        "answer": f"[{OFFLINE_LABEL}] {raw_answer}",
        "raw_answer": raw_answer,
        "citations": citations,
        "sources": selected,
        "confidence": confidence,
        "label": OFFLINE_LABEL,
    }
