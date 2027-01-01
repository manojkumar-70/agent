"""
Document Management System (DMS) for the Campus Policy Helpdesk.

Provides:
  - Safe multi-file ingestion with path-traversal protection
  - SHA-256 duplicate detection
  - SQLite document registry & version history
  - Separation of official_policy, general_reference, and student_report scopes
  - Admin authorization gating for marking documents as official_policy
  - Replace/supersede & delete (removing ChromaDB vector embeddings)
  - Reindex failed documents & extracted text preview
  - Authority + applicability + effective-date + explicit-supersession precedence
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.core.config import ADMIN_PASSCODE, DB_PATH, DOCUMENTS_DIR
from app.core.document_processor import (
    _doc_id,
    extract_text,
    get_collection,
    ingest_document,
)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
DOC_SCOPES = ("official_policy", "general_reference", "student_report")

# Higher integer = stronger issuing authority
AUTHORITY_RANKS: dict[str, int] = {
    "university": 5,
    "ugc": 5,
    "vtu": 5,
    "senate": 4,
    "principal": 4,
    "governing body": 4,
    "controller of examinations": 3,
    "registrar": 3,
    "dean": 3,
    "department": 2,
    "hod": 2,
    "library": 2,
    "scholarship cell": 2,
    "general": 1,
    "student": 0,
}

SCOPE_RANKS: dict[str, int] = {
    "official_policy": 3,
    "general_reference": 2,
    "student_report": 1,
}


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def init_dms_db() -> None:
    """Create document registry and version history tables if missing."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id            TEXT PRIMARY KEY,
                filename          TEXT NOT NULL,
                file_hash         TEXT NOT NULL,
                category          TEXT DEFAULT 'General',
                doc_scope         TEXT DEFAULT 'general_reference',
                doc_type          TEXT DEFAULT 'policy',
                academic_year     TEXT DEFAULT '',
                pub_date          TEXT DEFAULT '',
                effective_date    TEXT DEFAULT '',
                issuing_authority TEXT DEFAULT 'General',
                departments       TEXT DEFAULT 'All',
                supersedes_doc_id TEXT DEFAULT '',
                version           INTEGER DEFAULT 1,
                is_active         INTEGER DEFAULT 1,
                index_status      TEXT DEFAULT 'pending',
                chunk_count       INTEGER DEFAULT 0,
                error_message     TEXT DEFAULT '',
                uploaded_by       TEXT DEFAULT 'user',
                created_at        TEXT NOT NULL,
                updated_at        TEXT NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS document_versions (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id    TEXT NOT NULL,
                version   INTEGER NOT NULL,
                action    TEXT NOT NULL,
                actor     TEXT DEFAULT 'user',
                note      TEXT DEFAULT '',
                timestamp TEXT NOT NULL
            )
        """)
        con.commit()


def _log_version(doc_id: str, version: int, action: str, actor: str = "user", note: str = "") -> None:
    with _conn() as con:
        con.execute(
            """INSERT INTO document_versions (doc_id, version, action, actor, note, timestamp)
               VALUES (?,?,?,?,?,?)""",
            (doc_id, version, action, actor, note, datetime.now().isoformat()),
        )
        con.commit()


# ─── Security & validation ────────────────────────────────────────────────────

def sanitize_upload_path(filename: str, base_dir: Optional[Path] = None) -> Path:
    """Strip directory components and ensure the destination stays inside base_dir."""
    root = (base_dir or DOCUMENTS_DIR).resolve()
    raw_name = Path(filename or "").name.strip()
    if not raw_name or raw_name in (".", ".."):
        raise ValueError("Invalid filename.")
    suffix = Path(raw_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
    dest = (root / raw_name).resolve()
    if dest.parent != root:
        raise ValueError("Path traversal attempt rejected.")
    return dest


def verify_admin_passcode(passcode: str) -> bool:
    """Timing-safe admin check against ADMIN_PASSCODE env var (disabled if unset)."""
    expected = (ADMIN_PASSCODE or "").strip()
    if not expected:
        return False
    return hmac.compare_digest((passcode or "").strip(), expected)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def preview_document_text(path: Path, max_chars: int = 2000) -> str:
    """Return a clean text preview from a PDF, DOCX, or TXT file."""
    pages = extract_text(path)
    combined = "\n\n".join(
        f"[Page {p['page']}]\n{p['text']}" if p.get("page") else str(p.get("text") or "")
        for p in pages
    )
    return combined[:max_chars].strip()


# ─── CRUD / Indexing / Versioning ─────────────────────────────────────────────

def find_duplicate_by_hash(file_hash: str) -> Optional[dict[str, Any]]:
    init_dms_db()
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM documents WHERE file_hash = ? AND is_active = 1 LIMIT 1",
            (file_hash,),
        ).fetchone()
    return dict(row) if row else None


def delete_embeddings_for_doc(doc_id: str) -> None:
    """Remove all ChromaDB vectors associated with doc_id."""
    try:
        collection = get_collection()
        collection.delete(where={"doc_id": doc_id})
    except Exception as exc:
        logger.warning("Could not delete embeddings for doc_id=%s: %s", doc_id, exc)


def register_and_index_upload(
    filename: str,
    data: bytes,
    *,
    category: str = "General",
    doc_scope: str = "general_reference",
    doc_type: str = "policy",
    academic_year: str = "",
    pub_date: str = "",
    effective_date: str = "",
    issuing_authority: str = "General",
    departments: str = "All",
    supersedes_doc_id: str = "",
    is_admin: bool = False,
    actor: str = "user",
    allow_duplicate: bool = False,
) -> dict[str, Any]:
    """Validate, save, detect duplicates, register, and index an uploaded document."""
    init_dms_db()

    if doc_scope not in DOC_SCOPES:
        return {"ok": False, "status": "error", "message": f"Invalid doc_scope '{doc_scope}'."}

    if doc_scope == "official_policy" and not is_admin:
        return {
            "ok": False,
            "status": "unauthorized",
            "message": "Only authorized administrators may mark documents as official policies.",
        }

    try:
        dest = sanitize_upload_path(filename)
    except ValueError as exc:
        return {"ok": False, "status": "invalid_file", "message": str(exc)}

    file_hash = sha256_bytes(data)
    if not allow_duplicate:
        dup = find_duplicate_by_hash(file_hash)
        if dup:
            return {
                "ok": False,
                "status": "duplicate",
                "message": f"Duplicate content matches existing active document '{dup['filename']}'.",
                "existing": dup,
            }

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    doc_id = _doc_id(dest)
    now = datetime.now().isoformat()

    # Check if replacing an existing doc (same doc_id or explicit supersedes_doc_id)
    version = 1
    with _conn() as con:
        existing = con.execute("SELECT version FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if existing:
            version = int(existing["version"]) + 1
        if supersedes_doc_id and supersedes_doc_id != doc_id:
            con.execute(
                "UPDATE documents SET is_active = 0, index_status = 'superseded', updated_at = ? WHERE doc_id = ?",
                (now, supersedes_doc_id),
            )
            con.commit()
            delete_embeddings_for_doc(supersedes_doc_id)
            _log_version(supersedes_doc_id, version, "superseded", actor=actor, note=f"Replaced by {dest.name}")

    index_status = "indexed"
    chunk_count = 0
    error_message = ""
    try:
        chunk_count = ingest_document(
            dest,
            pub_date=pub_date,
            effective_date=effective_date,
            department=departments,
            doc_type=doc_type,
            academic_year=academic_year,
            category=category,
        )
    except Exception as exc:
        index_status = "failed"
        error_message = str(exc)[:300]
        logger.error("Indexing failed for %s: %s", dest.name, exc)

    with _conn() as con:
        con.execute(
            """INSERT INTO documents (
                   doc_id, filename, file_hash, category, doc_scope, doc_type,
                   academic_year, pub_date, effective_date, issuing_authority,
                   departments, supersedes_doc_id, version, is_active,
                   index_status, chunk_count, error_message, uploaded_by,
                   created_at, updated_at
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(doc_id) DO UPDATE SET
                   filename=excluded.filename,
                   file_hash=excluded.file_hash,
                   category=excluded.category,
                   doc_scope=excluded.doc_scope,
                   doc_type=excluded.doc_type,
                   academic_year=excluded.academic_year,
                   pub_date=excluded.pub_date,
                   effective_date=excluded.effective_date,
                   issuing_authority=excluded.issuing_authority,
                   departments=excluded.departments,
                   supersedes_doc_id=excluded.supersedes_doc_id,
                   version=excluded.version,
                   is_active=1,
                   index_status=excluded.index_status,
                   chunk_count=excluded.chunk_count,
                   error_message=excluded.error_message,
                   uploaded_by=excluded.uploaded_by,
                   updated_at=excluded.updated_at""",
            (
                doc_id, dest.name, file_hash, category, doc_scope, doc_type,
                academic_year, pub_date, effective_date, issuing_authority,
                departments, supersedes_doc_id, version, 1,
                index_status, chunk_count, error_message, actor, now, now,
            ),
        )
        con.commit()

    action = "replaced" if version > 1 else "uploaded"
    _log_version(doc_id, version, f"{action}:{index_status}", actor=actor, note=f"{chunk_count} chunks")

    return {
        "ok": index_status == "indexed",
        "status": index_status,
        "doc_id": doc_id,
        "filename": dest.name,
        "version": version,
        "chunk_count": chunk_count,
        "error_message": error_message,
        "message": (
            f"Indexed {chunk_count} chunks from {dest.name} (v{version})."
            if index_status == "indexed"
            else f"Registered {dest.name}, but indexing failed: {error_message}"
        ),
    }


def delete_document(doc_id: str, *, actor: str = "admin", remove_file: bool = True) -> dict[str, Any]:
    """Delete a document from active use and remove its vector embeddings."""
    init_dms_db()
    with _conn() as con:
        row = con.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if not row:
            return {"ok": False, "message": "Document not found."}
        doc = dict(row)
        delete_embeddings_for_doc(doc_id)
        if remove_file:
            path = DOCUMENTS_DIR / doc["filename"]
            if path.exists() and path.resolve().parent == DOCUMENTS_DIR.resolve():
                path.unlink()
        now = datetime.now().isoformat()
        con.execute(
            "UPDATE documents SET is_active = 0, index_status = 'deleted', chunk_count = 0, updated_at = ? WHERE doc_id = ?",
            (now, doc_id),
        )
        con.commit()
    _log_version(doc_id, int(doc["version"]), "deleted", actor=actor, note="Removed file and vectors")
    return {"ok": True, "message": f"Deleted '{doc['filename']}' and its vector embeddings."}


def reindex_document(doc_id: str, *, actor: str = "admin") -> dict[str, Any]:
    """Retry indexing a registered document."""
    init_dms_db()
    with _conn() as con:
        row = con.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if not row:
            return {"ok": False, "message": "Document not found."}
        doc = dict(row)
    path = DOCUMENTS_DIR / doc["filename"]
    if not path.exists():
        return {"ok": False, "message": f"File '{doc['filename']}' not found on disk."}

    now = datetime.now().isoformat()
    try:
        n = ingest_document(
            path,
            pub_date=doc.get("pub_date", ""),
            effective_date=doc.get("effective_date", ""),
            department=doc.get("departments", ""),
            doc_type=doc.get("doc_type", ""),
            academic_year=doc.get("academic_year", ""),
            category=doc.get("category", ""),
        )
        with _conn() as con:
            con.execute(
                "UPDATE documents SET index_status='indexed', is_active=1, chunk_count=?, error_message='', updated_at=? WHERE doc_id=?",
                (n, now, doc_id),
            )
            con.commit()
        _log_version(doc_id, int(doc["version"]), "reindexed", actor=actor, note=f"{n} chunks")
        return {"ok": True, "chunk_count": n, "message": f"Reindexed '{doc['filename']}' ({n} chunks)."}
    except Exception as exc:
        with _conn() as con:
            con.execute(
                "UPDATE documents SET index_status='failed', error_message=?, updated_at=? WHERE doc_id=?",
                (str(exc)[:300], now, doc_id),
            )
            con.commit()
        _log_version(doc_id, int(doc["version"]), "reindex_failed", actor=actor, note=str(exc)[:200])
        return {"ok": False, "message": f"Reindex failed: {exc}"}


def list_documents(*, include_inactive: bool = False) -> list[dict[str, Any]]:
    init_dms_db()
    with _conn() as con:
        if include_inactive:
            rows = con.execute("SELECT * FROM documents ORDER BY updated_at DESC").fetchall()
        else:
            rows = con.execute("SELECT * FROM documents WHERE is_active = 1 ORDER BY updated_at DESC").fetchall()
    return [dict(r) for r in rows]


def get_version_history(doc_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
    init_dms_db()
    with _conn() as con:
        if doc_id:
            rows = con.execute(
                "SELECT * FROM document_versions WHERE doc_id = ? ORDER BY id DESC LIMIT ?",
                (doc_id, limit),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM document_versions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_active_doc_ids(*, official_only: bool = False) -> set[str]:
    init_dms_db()
    with _conn() as con:
        if official_only:
            rows = con.execute(
                "SELECT doc_id FROM documents WHERE is_active = 1 AND index_status = 'indexed' AND doc_scope = 'official_policy'"
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT doc_id FROM documents WHERE is_active = 1 AND index_status = 'indexed'"
            ).fetchall()
    return {r["doc_id"] for r in rows}


def get_dms_stats() -> dict[str, int]:
    init_dms_db()
    docs = list_documents(include_inactive=True)
    return {
        "total": len(docs),
        "active": sum(1 for d in docs if d["is_active"]),
        "indexed": sum(1 for d in docs if d["is_active"] and d["index_status"] == "indexed"),
        "failed": sum(1 for d in docs if d["index_status"] == "failed"),
        "superseded": sum(1 for d in docs if d["index_status"] == "superseded"),
        "deleted": sum(1 for d in docs if d["index_status"] == "deleted"),
        "official_policy": sum(1 for d in docs if d["is_active"] and d["doc_scope"] == "official_policy"),
        "general_reference": sum(1 for d in docs if d["is_active"] and d["doc_scope"] == "general_reference"),
        "student_report": sum(1 for d in docs if d["is_active"] and d["doc_scope"] == "student_report"),
        "total_chunks": sum(int(d["chunk_count"] or 0) for d in docs if d["is_active"]),
    }


# ─── Precedence resolution (authority, scope, supersession, effective date) ──

def _authority_rank(authority: str) -> int:
    low = (authority or "").strip().lower()
    for key, rank in AUTHORITY_RANKS.items():
        if key in low:
            return rank
    return 1


def resolve_policy_precedence(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> dict[str, Any]:
    """
    Determine which document governs between two conflicting policies.

    Precedence order:
      1. Explicit supersession (`supersedes_doc_id`)
      2. Document scope (`official_policy` > `general_reference` > `student_report`)
      3. Issuing authority rank (`University/VTU/UGC` > `Principal` > `Controller/Registrar` > `Department/HOD`)
      4. Effective date (else publication date) — only breaks ties at equal scope & authority
    """
    id_a, id_b = doc_a.get("doc_id", ""), doc_b.get("doc_id", "")
    if doc_a.get("supersedes_doc_id") == id_b and id_b:
        return {"winner": doc_a, "reason": f"Explicitly supersedes {doc_b.get('filename', id_b)}."}
    if doc_b.get("supersedes_doc_id") == id_a and id_a:
        return {"winner": doc_b, "reason": f"Explicitly supersedes {doc_a.get('filename', id_a)}."}

    scope_a = SCOPE_RANKS.get(doc_a.get("doc_scope", "general_reference"), 1)
    scope_b = SCOPE_RANKS.get(doc_b.get("doc_scope", "general_reference"), 1)
    if scope_a != scope_b:
        winner = doc_a if scope_a > scope_b else doc_b
        return {"winner": winner, "reason": f"Higher document scope ({winner.get('doc_scope')})."}

    auth_a = _authority_rank(doc_a.get("issuing_authority", ""))
    auth_b = _authority_rank(doc_b.get("issuing_authority", ""))
    if auth_a != auth_b:
        winner = doc_a if auth_a > auth_b else doc_b
        return {"winner": winner, "reason": f"Higher issuing authority ({winner.get('issuing_authority')})."}

    date_a = doc_a.get("effective_date") or doc_a.get("pub_date") or ""
    date_b = doc_b.get("effective_date") or doc_b.get("pub_date") or ""
    if date_a and date_b and date_a != date_b:
        winner = doc_a if date_a > date_b else doc_b
        return {"winner": winner, "reason": f"Later effective/publication date ({max(date_a, date_b)})."}

    return {"winner": None, "reason": "Unresolved conflict: equal scope, authority, and no distinguishing date."}
