"""
Loads PDF / DOCX / TXT files, chunks them, and stores them in ChromaDB.
Embeds using sentence-transformers (local, free).
"""
from __future__ import annotations
import datetime as _dt
import hashlib
import logging
import re
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import (
    DOCUMENTS_DIR, VECTORSTORE_DIR,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, RETRIEVAL_K,
)

logger = logging.getLogger(__name__)


# ─── Embedding function (sentence-transformers, local) ───────────────────────

class LocalEmbeddingFunction(chromadb.EmbeddingFunction):
    """ChromaDB-compatible wrapper around sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        embeddings = self._model.encode(input, show_progress_bar=False)
        return embeddings.tolist()


# ─── Singleton ChromaDB client ────────────────────────────────────────────────

_client: Optional[chromadb.PersistentClient] = None
_embedding_fn: Optional[LocalEmbeddingFunction] = None
COLLECTION_NAME = "campus_policies"


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(VECTORSTORE_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def _get_embedding_fn() -> LocalEmbeddingFunction:
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = LocalEmbeddingFunction()
    return _embedding_fn


def get_collection() -> chromadb.Collection:
    return _get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )


_embedding_cache: dict[str, list[float]] = {}


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts with the local model, caching by exact text."""
    items = list(texts)
    missing = [t for t in dict.fromkeys(items) if t not in _embedding_cache]
    if missing:
        vectors = _get_embedding_fn()(missing)
        if len(_embedding_cache) + len(missing) > 4096:
            _embedding_cache.clear()
        for text, vector in zip(missing, vectors):
            _embedding_cache[text] = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    return [_embedding_cache[t] for t in items]


# ─── Date parsing (for conflict precedence) ───────────────────────────────────

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_RE = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
             r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
             r"nov(?:ember)?|dec(?:ember)?)")


def _valid_date(y: int, m: int, d: int) -> Optional[str]:
    try:
        return _dt.date(y, m, d).isoformat()
    except ValueError:
        return None


def _month_num(name: str) -> Optional[int]:
    return _MONTHS.get(name.lower().rstrip("."))


def parse_date(value: str) -> Optional[str]:
    """Parse common date formats into ISO YYYY-MM-DD (month/year precision -> day 1)."""
    if not value:
        return None
    text = str(value).replace("\u00a0", " ").replace("\u202f", " ").strip()

    m = re.search(r"\b((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", text)
    if m:
        parsed = _valid_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if parsed:
            return parsed

    m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.]((?:19|20)\d{2})\b", text)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        day_first = _valid_date(y, b, a)
        month_first = _valid_date(y, a, b)
        if a > 12 and day_first:
            return day_first
        if b > 12 and month_first:
            return month_first
        return day_first or month_first

    m = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\s*,?\s*((?:19|20)\d{{2}})\b",
        text, re.IGNORECASE,
    )
    if m:
        month = _month_num(m.group(2))
        if month:
            parsed = _valid_date(int(m.group(3)), month, int(m.group(1)))
            if parsed:
                return parsed

    m = re.search(
        rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*((?:19|20)\d{{2}})\b",
        text, re.IGNORECASE,
    )
    if m:
        month = _month_num(m.group(1))
        if month:
            parsed = _valid_date(int(m.group(3)), month, int(m.group(2)))
            if parsed:
                return parsed

    m = re.search(rf"\b({_MONTH_RE})\s*,?\s*((?:19|20)\d{{2}})\b", text, re.IGNORECASE)
    if m:
        month = _month_num(m.group(1))
        if month:
            parsed = _valid_date(int(m.group(2)), month, 1)
            if parsed:
                return parsed

    m = re.search(r"\b((?:19|20)\d{2})[-/.](\d{1,2})\b", text)
    if m:
        parsed = _valid_date(int(m.group(1)), int(m.group(2)), 1)
        if parsed:
            return parsed

    m = re.search(r"\b((?:19|20)\d{2})\b", text)
    if m:
        return f"{m.group(1)}-01-01"
    return None


def infer_date_from_name(doc_name: str) -> str:
    """Infer a date from a document filename (full date first, then year)."""
    if not doc_name:
        return ""
    stem = Path(str(doc_name)).stem
    # Underscores are word characters, so turn separators into spaces to let
    # date patterns match names like "Circular_2025" or "Notice_15.07.2025".
    return parse_date(stem.replace("_", " ")) or ""


def _extract_labeled_date(text: str, labels: str) -> str:
    m = re.search(rf"(?:{labels})\s*(?:date)?\s*[:\-]?\s*([^\n]{{0,60}})", text, re.IGNORECASE)
    if not m:
        return ""
    return parse_date(m.group(1)) or ""


def derive_document_dates(
    path: Path,
    pages: list[dict],
    pub_date: str = "",
    effective_date: str = "",
) -> tuple[str, str]:
    """Derive publication/effective dates from explicit args, text and filename."""
    head = " ".join(str(p.get("text") or "") for p in pages[:2])[:6000]
    text_pub = _extract_labeled_date(
        head,
        r"date\s+of\s+issue|issue\s+date|issued\s+on|issued|dated|date",
    )
    text_eff = _extract_labeled_date(
        head,
        r"effective\s+from|effective\s+date|with\s+effect\s+from|w\.?\s*e\.?\s*f\.?|effective|applicable\s+from",
    )
    name_date = infer_date_from_name(path.name) if path else ""

    explicit_pub = parse_date(pub_date) or (pub_date or "").strip()
    explicit_eff = parse_date(effective_date) or (effective_date or "").strip()

    pub = explicit_pub or text_pub or name_date or text_eff
    eff = explicit_eff or text_eff
    return pub, eff


# ─── Text extraction ──────────────────────────────────────────────────────────

def extract_text_pdf(path: Path) -> list[dict]:
    """Return list of {page, text} dicts."""
    import pymupdf  # fitz
    doc = pymupdf.open(str(path))
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


def extract_text_docx(path: Path) -> list[dict]:
    from docx import Document
    doc = Document(str(path))
    full = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [{"page": None, "text": full}]


def extract_text_txt(path: Path) -> list[dict]:
    return [{"page": None, "text": path.read_text(encoding="utf-8", errors="ignore")}]


def extract_text(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_pdf(path)
    if suffix in (".docx", ".doc"):
        return extract_text_docx(path)
    return extract_text_txt(path)


# ─── Chunking ────────────────────────────────────────────────────────────────

def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sentence-aware chunking."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current, current_len = [], [], 0
    for sent in sentences:
        slen = len(sent)
        if current_len + slen > chunk_size and current:
            chunks.append(" ".join(current))
            # overlap: keep last few sentences
            overlap_sents = []
            overlap_len = 0
            for s in reversed(current):
                if overlap_len + len(s) <= overlap:
                    overlap_sents.insert(0, s)
                    overlap_len += len(s)
                else:
                    break
            current = overlap_sents
            current_len = overlap_len
        current.append(sent)
        current_len += slen
    if current:
        chunks.append(" ".join(current))
    return [c.strip() for c in chunks if c.strip()]


# ─── Ingest ───────────────────────────────────────────────────────────────────

def _doc_id(path: Path) -> str:
    return hashlib.md5(path.name.encode()).hexdigest()[:12]


def ingest_document(path: Path, pub_date: str = "", effective_date: str = "") -> int:
    """Chunk and upsert one document. Returns number of chunks added."""
    collection = get_collection()
    pages = extract_text(path)
    doc_id = _doc_id(path)
    doc_pub_date, doc_effective_date = derive_document_dates(
        path, pages, pub_date, effective_date
    )
    ids, texts, metas = [], [], []

    for page_info in pages:
        for idx, chunk in enumerate(_chunk_text(page_info["text"])):
            chunk_id = f"{doc_id}_p{page_info['page']}_c{idx}"
            ids.append(chunk_id)
            texts.append(chunk)
            metas.append({
                "doc_id": doc_id,
                "doc_name": path.name,
                "page": str(page_info["page"] or ""),
                "pub_date": doc_pub_date,
                "effective_date": doc_effective_date,
            })

    if ids:
        collection.upsert(ids=ids, documents=texts, metadatas=metas)
        logger.info("Ingested %d chunks from %s", len(ids), path.name)
    return len(ids)


def ingest_all_documents() -> dict[str, int]:
    """Ingest every supported file in DOCUMENTS_DIR."""
    results = {}
    for ext in ("*.pdf", "*.docx", "*.doc", "*.txt"):
        for f in DOCUMENTS_DIR.glob(ext):
            results[f.name] = ingest_document(f)
    return results


# ─── Retrieval ────────────────────────────────────────────────────────────────

def retrieve(query: str, k: int = RETRIEVAL_K) -> list[dict]:
    """Return top-k document chunks with metadata and distance score."""
    collection = get_collection()
    n = collection.count()
    if n == 0:
        return []
    k = min(k, n)
    results = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        doc_name = meta.get("doc_name", "")
        chunks.append({
            "text": text,
            "doc_id": meta.get("doc_id", ""),
            "doc_name": doc_name,
            "page": meta.get("page", ""),
            # Older indexes predate date extraction; infer from filename.
            "pub_date": meta.get("pub_date", "") or infer_date_from_name(doc_name),
            "effective_date": meta.get("effective_date", ""),
            "relevance_score": round(1 - dist, 4),
        })
    return chunks


def document_count() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0
