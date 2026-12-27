"""SQLite store for query history."""
import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path

from app.core.config import DB_PATH

logger = logging.getLogger(__name__)


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS query_history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT NOT NULL,
                question    TEXT NOT NULL,
                category    TEXT,
                status      TEXT,
                answer      TEXT,
                citations   TEXT,
                confidence  REAL
            )
        """)
        con.commit()


def save_query(
    question: str,
    category: str,
    status: str,
    answer: str,
    citations: list[str],
    confidence: float,
) -> None:
    try:
        with _conn() as con:
            con.execute(
                """INSERT INTO query_history
                   (timestamp, question, category, status, answer, citations, confidence)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    datetime.now().isoformat(),
                    question, category, status, answer,
                    json.dumps(citations), confidence,
                ),
            )
            con.commit()
    except Exception as e:
        logger.error("DB save failed: %s", e)


def get_history(limit: int = 20) -> list[dict]:
    try:
        with _conn() as con:
            rows = con.execute(
                "SELECT * FROM query_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []
