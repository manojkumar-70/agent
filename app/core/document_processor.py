"""
Loads PDF / DOCX / TXT files, chunks them, and stores them in ChromaDB.
Embeds using sentence-transformers (local, free).
"""
from __future__ import annotations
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
                "pub_date": pub_date,
                "effective_date": effective_date,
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
        chunks.append({
            "text": text,
            "doc_id": meta.get("doc_id", ""),
            "doc_name": meta.get("doc_name", ""),
            "page": meta.get("page", ""),
            "pub_date": meta.get("pub_date", ""),
            "effective_date": meta.get("effective_date", ""),
            "relevance_score": round(1 - dist, 4),
        })
    return chunks


def document_count() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0
