"""
Hybrid retrieval engine combining:
  - Semantic vector search (ChromaDB)
  - Okapi BM25 keyword search
  - Reciprocal Rank Fusion (RRF)
  - Query normalization & domain synonym expansion
  - Metadata filtering (department, doc_type, academic_year, category)
  - Exact + near-duplicate chunk removal
  - Optional CrossEncoder reranking with evidence-aware fallback reranker
  - Neighboring chunk context expansion
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from typing import Any, Callable, Optional

from app.core.config import (
    BM25_WEIGHT,
    ENABLE_RERANKER,
    MIN_HYBRID_SCORE,
    NEIGHBOR_WINDOW,
    RERANKER_MODEL,
    RRF_K,
    SEMANTIC_WEIGHT,
)
from app.core.extractive_qa import _stem, tokenize

logger = logging.getLogger(__name__)

_SYNONYMS: dict[str, list[str]] = {
    "fine": ["penalty", "overdue", "late"],
    "overdue": ["late", "fine", "return"],
    "attendance": ["absent", "present", "shortage"],
    "condonation": ["medical", "exemption", "shortage"],
    "supplementary": ["backlog", "reappear", "arrear"],
    "backlog": ["supplementary", "fail"],
    "scholarship": ["stipend", "concession", "aid", "merit"],
    "revaluation": ["recheck", "answer script"],
    "borrow": ["loan", "issue", "checkout"],
    "loan": ["borrow", "period", "days"],
    "deadline": ["last date", "due date", "before"],
    "eligible": ["qualify", "criteria", "requirement"],
    "fee": ["charge", "payment", "amount", "rs"],
}

_METADATA_KEYS = ("department", "doc_type", "academic_year", "category")
_cross_encoder: Any = None
_cross_encoder_failed: bool = False


# ─── Query normalization & expansion ──────────────────────────────────────────

def normalize_query(query: str) -> str:
    """Lowercase, collapse whitespace, strip noisy punctuation."""
    q = (query or "").strip()
    q = re.sub(r"[^\w\s%₹$./-]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def expand_query(query: str, *, max_variants: int = 3) -> list[str]:
    """Return normalized query plus synonym-expanded variants."""
    norm = normalize_query(query)
    if not norm:
        return []
    variants = [norm]
    tokens = tokenize(norm, drop_stopwords=True)
    extra_terms: list[str] = []
    seen = set(tokens)
    for tok in tokens:
        for syn in _SYNONYMS.get(tok, ()):
            for part in syn.split():
                if part not in seen:
                    seen.add(part)
                    extra_terms.append(part)
    if extra_terms and len(variants) < max_variants:
        variants.append(f"{norm} {' '.join(extra_terms[:4])}")
    if tokens and len(variants) < max_variants:
        kw_only = " ".join(tokens)
        if kw_only.lower() not in {v.lower() for v in variants}:
            variants.append(kw_only)
    return variants[:max_variants]


# ─── Metadata filtering ───────────────────────────────────────────────────────

def filter_chunks_by_metadata(
    chunks: list[dict[str, Any]],
    filters: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    """Filter chunks by exact (case-insensitive) department/doc_type/academic_year/category."""
    if not filters:
        return list(chunks)
    active = {
        k: str(v).strip().lower()
        for k, v in filters.items()
        if k in _METADATA_KEYS and v is not None and str(v).strip()
    }
    if not active:
        return list(chunks)
    out: list[dict[str, Any]] = []
    for c in chunks:
        ok = True
        for k, expected in active.items():
            actual = str(c.get(k) or "").strip().lower()
            if actual != expected:
                ok = False
                break
        if ok:
            out.append(c)
    return out


# ─── Okapi BM25 index ─────────────────────────────────────────────────────────

def _bm25_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text, drop_stopwords=True)]


class BM25Index:
    """Lightweight pure-Python Okapi BM25 index over document chunks."""

    def __init__(self, chunks: list[dict[str, Any]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_lens: list[int] = []
        self.tfs: list[Counter[str]] = []
        self.df: Counter[str] = Counter()

        for chunk in self.chunks:
            # Include section heading so numbered policy titles contribute strongly
            combined = f"{chunk.get('section', '')} {chunk.get('text', '')}"
            toks = _bm25_tokens(combined)
            self.doc_tokens.append(toks)
            self.doc_lens.append(len(toks))
            tf = Counter(toks)
            self.tfs.append(tf)
            for term in tf:
                self.df[term] += 1

        self.n_docs = len(self.chunks)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        filters: Optional[dict[str, str]] = None,
    ) -> list[dict[str, Any]]:
        if not self.n_docs:
            return []
        q_terms = _bm25_tokens(query)
        if not q_terms:
            return []

        allowed_indices: Optional[set[int]] = None
        if filters:
            allowed_set = {
                id(c) for c in filter_chunks_by_metadata(self.chunks, filters)
            }
            allowed_indices = {i for i, c in enumerate(self.chunks) if id(c) in allowed_set}

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, chunk in enumerate(self.chunks):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            tf = self.tfs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf(term)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * ((f * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                item = dict(chunk)
                item["bm25_score"] = round(score, 4)
                item["relevance_score"] = round(score, 4)
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:k]]


# ─── Duplicate removal ────────────────────────────────────────────────────────

def _chunk_sig(chunk: dict[str, Any]) -> str:
    norm = re.sub(r"\s+", " ", (chunk.get("text") or "").strip().lower())
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def deduplicate_chunks(
    chunks: list[dict[str, Any]],
    *,
    jaccard_threshold: float = 0.90,
) -> list[dict[str, Any]]:
    """Remove exact duplicates and near-identical overlapping chunks."""
    out: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_token_sets: list[set[str]] = []

    for chunk in chunks:
        h = _chunk_sig(chunk)
        if h in seen_hashes:
            continue
        toks = set(tokenize(chunk.get("text", ""), drop_stopwords=True))
        if toks and any(_jaccard(toks, prev) >= jaccard_threshold for prev in seen_token_sets):
            continue
        seen_hashes.add(h)
        seen_token_sets.append(toks)
        out.append(chunk)
    return out


# ─── Reciprocal Rank Fusion (RRF) ─────────────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    weights: Optional[list[float]] = None,
    k_rrf: int = RRF_K,
) -> list[dict[str, Any]]:
    """Combine multiple ranked chunk lists using weighted Reciprocal Rank Fusion."""
    if not ranked_lists:
        return []
    eff_weights = weights if weights and len(weights) == len(ranked_lists) else [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    best_rel: dict[str, float] = {}

    for lst, weight in zip(ranked_lists, eff_weights):
        for rank, chunk in enumerate(lst, start=1):
            key = f"{chunk.get('doc_id', '')}:{chunk.get('page', '')}:{_chunk_sig(chunk)[:16]}"
            scores[key] = scores.get(key, 0.0) + (weight / (k_rrf + rank))
            rel = float(chunk.get("relevance_score", 0.0) or 0.0)
            if key not in items:
                items[key] = dict(chunk)
                best_rel[key] = rel
            elif rel > best_rel[key]:
                best_rel[key] = rel

    fused: list[dict[str, Any]] = []
    for key, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = dict(items[key])
        entry["rrf_score"] = round(rrf_score, 6)
        entry["relevance_score"] = round(max(min(1.0, best_rel[key]), rrf_score), 4)
        fused.append(entry)
    return deduplicate_chunks(fused)


# ─── Cross-encoder reranking with evidence-aware fallback ─────────────────────

def _get_cross_encoder() -> Any:
    global _cross_encoder, _cross_encoder_failed
    if _cross_encoder is not None:
        return _cross_encoder
    if _cross_encoder_failed:
        return None
    try:
        from sentence_transformers import CrossEncoder
        logger.info("Loading CrossEncoder reranker: %s", RERANKER_MODEL)
        _cross_encoder = CrossEncoder(RERANKER_MODEL)
        return _cross_encoder
    except Exception as exc:
        logger.warning("CrossEncoder unavailable (%s); using evidence-aware fallback reranker.", exc)
        _cross_encoder_failed = True
        return None


def _evidence_rerank_score(query: str, chunk: dict[str, Any]) -> float:
    """
    Lightweight reranker distinguishing policy evidence from mere keyword overlap.
    Rewards exact stem matches, section-title hits, and numeric/policy-rule cues.
    """
    q_toks = tokenize(query, drop_stopwords=True)
    q_stems = {_stem(t) for t in q_toks}
    if not q_stems:
        return 0.0

    text = str(chunk.get("text") or "")
    section = str(chunk.get("section") or "")
    doc_type = str(chunk.get("doc_type") or "").lower()
    t_stems = {_stem(t) for t in tokenize(text, drop_stopwords=True)}
    s_stems = {_stem(t) for t in tokenize(section, drop_stopwords=True)}

    overlap = len(q_stems & t_stems) / len(q_stems)
    sec_hit = len(q_stems & s_stems) / len(q_stems)

    bonus = 0.0
    q_lower = query.lower()
    # Reward concrete evidence (numbers/currency/%/dates) for policy questions
    wants_num = any(w in q_lower for w in ("how much", "how many", "fine", "fee", "minimum", "maximum", "percentage", "limit", "when", "date", "deadline", "cgpa", "days"))
    if wants_num and re.search(r"(?:\d\s*%|\brs\.?\s*\d|₹\s*\d|\b\d+\s*(?:days?|weeks?|months?)\b|\bcgpa\s*(?:of)?\s*\d|\b20\d{2}\b)", text, re.IGNORECASE):
        bonus += 0.30
    elif wants_num and not re.search(r"\d", text):
        # Penalize distractor passages lacking any number for numeric questions
        bonus -= 0.15

    # Prefer normative policy documents over informal notices/reports when scores are close
    if doc_type in ("handbook", "policy", "regulation", "circular"):
        bonus += 0.06
    elif doc_type in ("report", "notice", "event"):
        bonus -= 0.04

    rrf_prior = float(chunk.get("rrf_score", 0.0) or 0.0) * 10.0
    return round(0.55 * overlap + 0.25 * sec_hit + bonus + 0.20 * rrf_prior, 4)


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    use_cross_encoder: Optional[bool] = None,
) -> list[dict[str, Any]]:
    """Rerank fused chunks using CrossEncoder (if enabled/available) or evidence-aware scorer."""
    if len(chunks) <= 1:
        return list(chunks)

    enable_ce = ENABLE_RERANKER if use_cross_encoder is None else use_cross_encoder
    ce = _get_cross_encoder() if enable_ce else None

    rescored: list[tuple[float, dict[str, Any]]] = []
    if ce is not None:
        pairs = [(query, f"{c.get('section', '')} {c.get('text', '')}") for c in chunks]
        ce_scores = ce.predict(pairs)
        for chunk, raw_s in zip(chunks, ce_scores):
            item = dict(chunk)
            item["rerank_score"] = round(float(raw_s), 4)
            rescored.append((float(raw_s), item))
    else:
        for chunk in chunks:
            s = _evidence_rerank_score(query, chunk)
            item = dict(chunk)
            item["rerank_score"] = s
            rescored.append((s, item))

    rescored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in rescored]


# ─── Neighboring chunk expansion ──────────────────────────────────────────────

def expand_neighbors(
    seed_chunks: list[dict[str, Any]],
    fetch_doc_chunks: Callable[[str], list[dict[str, Any]]],
    *,
    window: int = NEIGHBOR_WINDOW,
) -> list[dict[str, Any]]:
    """Attach neighboring chunks (chunk_index ± window) from the same document."""
    if window <= 0 or not seed_chunks:
        return list(seed_chunks)

    doc_cache: dict[str, dict[int, dict[str, Any]]] = {}
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for chunk in seed_chunks:
        doc_id = str(chunk.get("doc_id") or "")
        idx_raw = chunk.get("chunk_index")
        key = (doc_id, _chunk_sig(chunk))
        if key not in seen:
            seen.add(key)
            out.append(chunk)
        if not doc_id or idx_raw is None or not str(idx_raw).isdigit():
            continue

        idx = int(idx_raw)
        if doc_id not in doc_cache:
            doc_chunks = fetch_doc_chunks(doc_id)
            doc_cache[doc_id] = {
                int(dc["chunk_index"]): dc
                for dc in doc_chunks
                if dc.get("chunk_index") is not None and str(dc["chunk_index"]).isdigit()
            }
        mapping = doc_cache[doc_id]
        for n_idx in range(idx - window, idx + window + 1):
            if n_idx == idx or n_idx not in mapping:
                continue
            nb = mapping[n_idx]
            n_key = (doc_id, _chunk_sig(nb))
            if n_key not in seen:
                seen.add(n_key)
                nb_copy = dict(nb)
                nb_copy["is_neighbor"] = True
                nb_copy["relevance_score"] = round(float(chunk.get("relevance_score", 0.0) or 0.0) * 0.85, 4)
                out.append(nb_copy)
    return out


# ─── End-to-end hybrid retrieval helper ───────────────────────────────────────

def hybrid_search(
    query: str,
    *,
    semantic_fn: Callable[[str, int], list[dict[str, Any]]],
    all_chunks: list[dict[str, Any]],
    k: int = 8,
    filters: Optional[dict[str, str]] = None,
    min_score: float = MIN_HYBRID_SCORE,
    expand_context: bool = False,
) -> list[dict[str, Any]]:
    """Run query expansion + ChromaDB semantic + BM25 + RRF + dedup + reranking."""
    variants = expand_query(query)
    if not variants:
        return []

    filtered_corpus = filter_chunks_by_metadata(all_chunks, filters)
    bm25 = BM25Index(filtered_corpus)

    ranked_lists: list[list[dict[str, Any]]] = []
    weights: list[float] = []
    for v in variants:
        sem_hits = filter_chunks_by_metadata(semantic_fn(v, k), filters)
        if sem_hits:
            ranked_lists.append(sem_hits)
            weights.append(SEMANTIC_WEIGHT)
        bm25_hits = bm25.search(v, k=k, filters=filters)
        if bm25_hits:
            ranked_lists.append(bm25_hits)
            weights.append(BM25_WEIGHT)

    fused = reciprocal_rank_fusion(ranked_lists, weights=weights, k_rrf=RRF_K)
    fused = [c for c in fused if float(c.get("rrf_score", 0.0) or 0.0) >= min_score]
    reranked = rerank_chunks(query, fused)[:k]

    if expand_context and reranked:
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for c in all_chunks:
            by_doc.setdefault(str(c.get("doc_id") or ""), []).append(c)
        reranked = expand_neighbors(reranked, lambda d: by_doc.get(d, []), window=NEIGHBOR_WINDOW)
    return reranked
