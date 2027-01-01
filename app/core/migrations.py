"""
Versioned SQLite database migrations for the Campus Policy Helpdesk.

Applies schema migrations idempotently and enables WAL mode for safer
concurrent access across Streamlit and FastAPI.
"""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Callable

from app.core.config import DB_PATH

logger = logging.getLogger(__name__)


def _m001_initial(con: sqlite3.Connection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS query_history (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT NOT NULL,
            question   TEXT NOT NULL,
            category   TEXT,
            status     TEXT,
            answer     TEXT,
            citations  TEXT,
            confidence REAL
        )
    """)


def _m002_dms_and_memory(con: sqlite3.Connection) -> None:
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
    con.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            session_id          TEXT PRIMARY KEY,
            user_id             TEXT NOT NULL,
            title               TEXT NOT NULL,
            active_category     TEXT DEFAULT '',
            entities_json       TEXT DEFAULT '{}',
            last_citations_json TEXT DEFAULT '[]',
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS conversation_messages (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id     TEXT NOT NULL,
            user_id        TEXT NOT NULL,
            role           TEXT NOT NULL,
            content        TEXT NOT NULL,
            category       TEXT DEFAULT '',
            status         TEXT DEFAULT '',
            citations_json TEXT DEFAULT '[]',
            entities_json  TEXT DEFAULT '{}',
            timestamp      TEXT NOT NULL
        )
    """)


def _m003_tickets_and_users(con: sqlite3.Connection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS support_tickets (
            ticket_id            TEXT PRIMARY KEY,
            student_id           TEXT DEFAULT 'anonymous',
            original_question    TEXT NOT NULL,
            conversation_summary TEXT DEFAULT '',
            policy_evidence      TEXT DEFAULT '[]',
            escalation_reason    TEXT NOT NULL,
            department           TEXT NOT NULL,
            priority             TEXT DEFAULT 'medium',
            status               TEXT DEFAULT 'open',
            delivery_mode        TEXT DEFAULT 'simulated_internal',
            staff_response       TEXT DEFAULT '',
            resolution_note      TEXT DEFAULT '',
            created_at           TEXT NOT NULL,
            updated_at           TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS ticket_events (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT NOT NULL,
            actor     TEXT NOT NULL,
            action    TEXT NOT NULL,
            note      TEXT DEFAULT '',
            timestamp TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id       TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            role          TEXT NOT NULL DEFAULT 'student',
            created_at    TEXT NOT NULL
        )
    """)


MIGRATIONS: list[tuple[int, str, Callable[[sqlite3.Connection], None]]] = [
    (1, "initial_query_history", _m001_initial),
    (2, "dms_and_conversation_memory", _m002_dms_and_memory),
    (3, "support_tickets_and_users", _m003_tickets_and_users),
]


def run_migrations(db_path: Path | None = None) -> list[int]:
    """Apply all pending SQLite schema migrations. Returns list of applied versions."""
    target = db_path or DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    applied_now: list[int] = []
    with sqlite3.connect(str(target)) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    INTEGER PRIMARY KEY,
                name       TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
        """)
        existing = {
            row[0] for row in con.execute("SELECT version FROM schema_migrations").fetchall()
        }
        for ver, name, fn in MIGRATIONS:
            if ver in existing:
                continue
            fn(con)
            con.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?,?,?)",
                (ver, name, datetime.now().isoformat()),
            )
            applied_now.append(ver)
            logger.info("Applied migration v%d: %s", ver, name)
        con.commit()
    return applied_now
