"""
Context-aware conversational memory backed by SQLite with strict user/session isolation.

Supports:
  - Isolated sessions scoped by (user_id, session_id) to prevent context leakage
  - Creating, listing, renaming, deleting, and exporting conversations (JSON/Markdown)
  - Entity extraction & carry-forward across turns (attendance %, attended/total classes,
    semester, academic year, CGPA, overdue days, backlogs, medical reason)
  - Follow-up query resolution & missing-information detection
  - Policy revalidation on every turn (follow-ups return enriched queries for fresh RAG
    retrieval & verification rather than blindly repeating previous answers)
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Literal, Optional

from app.core.config import DB_PATH


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def init_memory_db() -> None:
    """Create conversations and conversation_messages tables if missing."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as con:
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
        con.commit()


# ─── CRUD with strict user_id isolation ───────────────────────────────────────

def create_conversation(user_id: str, title: str = "New Conversation") -> dict[str, Any]:
    init_memory_db()
    if not (user_id or "").strip():
        raise ValueError("user_id is required for session isolation.")
    sid = uuid.uuid4().hex[:16]
    now = datetime.now().isoformat()
    clean_title = (title or "New Conversation").strip()[:120]
    with _conn() as con:
        con.execute(
            """INSERT INTO conversations
               (session_id, user_id, title, active_category, entities_json, last_citations_json, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (sid, user_id.strip(), clean_title, "", "{}", "[]", now, now),
        )
        con.commit()
    return {
        "session_id": sid,
        "user_id": user_id.strip(),
        "title": clean_title,
        "active_category": "",
        "entities": {},
        "last_citations": [],
        "created_at": now,
        "updated_at": now,
    }


def list_conversations(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    init_memory_db()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
            (user_id.strip(), limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(session_id: str, user_id: str) -> Optional[dict[str, Any]]:
    init_memory_db()
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM conversations WHERE session_id = ? AND user_id = ?",
            (session_id, user_id.strip()),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    d["entities"] = json.loads(d.get("entities_json") or "{}")
    d["last_citations"] = json.loads(d.get("last_citations_json") or "[]")
    return d


def rename_conversation(session_id: str, user_id: str, new_title: str) -> bool:
    init_memory_db()
    title = (new_title or "").strip()[:120]
    if not title:
        return False
    with _conn() as con:
        cur = con.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE session_id = ? AND user_id = ?",
            (title, datetime.now().isoformat(), session_id, user_id.strip()),
        )
        con.commit()
        return cur.rowcount > 0


def delete_conversation(session_id: str, user_id: str) -> bool:
    init_memory_db()
    with _conn() as con:
        own = con.execute(
            "SELECT 1 FROM conversations WHERE session_id = ? AND user_id = ?",
            (session_id, user_id.strip()),
        ).fetchone()
        if not own:
            return False
        con.execute("DELETE FROM conversation_messages WHERE session_id = ? AND user_id = ?", (session_id, user_id.strip()))
        con.execute("DELETE FROM conversations WHERE session_id = ? AND user_id = ?", (session_id, user_id.strip()))
        con.commit()
        return True


def get_messages(session_id: str, user_id: str) -> list[dict[str, Any]]:
    init_memory_db()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM conversation_messages WHERE session_id = ? AND user_id = ? ORDER BY id ASC",
            (session_id, user_id.strip()),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["citations"] = json.loads(d.get("citations_json") or "[]")
        d["entities"] = json.loads(d.get("entities_json") or "{}")
        out.append(d)
    return out


def export_conversation(
    session_id: str,
    user_id: str,
    fmt: Literal["json", "markdown"] = "markdown",
) -> Optional[str]:
    conv = get_conversation(session_id, user_id)
    if not conv:
        return None
    msgs = get_messages(session_id, user_id)
    if fmt == "json":
        return json.dumps({"conversation": conv, "messages": msgs}, indent=2)
    lines = [
        f"# {conv['title']}",
        f"- **Session ID:** `{conv['session_id']}`",
        f"- **Category:** {conv.get('active_category') or 'General'}",
        f"- **Entities:** `{json.dumps(conv.get('entities', {}))}`",
        "",
    ]
    for m in msgs:
        role = "Student" if m["role"] == "user" else "Helpdesk"
        lines.append(f"### {role} ({m['timestamp'][:19]})")
        lines.append(m["content"])
        if m.get("citations"):
            lines.append(f"*Citations:* {', '.join(m['citations'])}")
        lines.append("")
    return "\n".join(lines).strip()


# ─── Entity extraction & context carry-forward ────────────────────────────────

def extract_turn_entities(text: str) -> dict[str, Any]:
    """Extract student-provided numeric/academic entities from a message."""
    t = (text or "").strip()
    low = t.lower()
    ents: dict[str, Any] = {}

    m_pct = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", t)
    if m_pct:
        val = float(m_pct.group(1))
        if 0 <= val <= 100:
            ents["attendance_pct"] = val

    m_ratio = re.search(r"\b(\d{1,4})\s*(?:out\s+of|/)\s*(\d{1,4})\b", low)
    if m_ratio:
        a, tot = int(m_ratio.group(1)), int(m_ratio.group(2))
        if 0 <= a <= tot and tot > 0:
            ents["attended_classes"] = a
            ents["total_classes"] = tot
            ents["attendance_pct"] = round((a / tot) * 100.0, 2)

    m_att = re.search(r"attended\s+(\d{1,4})", low)
    m_tot = re.search(r"total\s+(?:classes\s+)?(?:is\s+|are\s+|=\s*)?(\d{1,4})", low)
    if m_att and m_tot:
        a, tot = int(m_att.group(1)), int(m_tot.group(1))
        if 0 <= a <= tot and tot > 0:
            ents["attended_classes"] = a
            ents["total_classes"] = tot
            ents["attendance_pct"] = round((a / tot) * 100.0, 2)

    m_sem = re.search(r"\b(\d(?:st|nd|rd|th)?\s*sem(?:ester)?)\b", low)
    if m_sem:
        ents["semester"] = m_sem.group(1).strip()

    m_yr = re.search(r"\b(20\d{2}(?:\s*-\s*\d{2,4})?)\b", t)
    if m_yr:
        ents["academic_year"] = m_yr.group(1).replace(" ", "")

    m_cgpa = re.search(r"\bcgpa\s*(?:is|of|:)?\s*(\d+(?:\.\d+)?)", low)
    if m_cgpa:
        ents["cgpa"] = float(m_cgpa.group(1))

    m_days = re.search(r"\b(\d{1,4})\s+days?\s*(?:overdue|late)", low)
    if m_days:
        ents["days_overdue"] = int(m_days.group(1))

    if any(w in low for w in ("medical", "hospital", "doctor", "sick", "illness")):
        ents["has_medical_reason"] = True

    return ents


def add_turn(
    session_id: str,
    user_id: str,
    role: Literal["user", "assistant"],
    content: str,
    *,
    category: str = "",
    status: str = "",
    citations: Optional[list[str]] = None,
    entities: Optional[dict[str, Any]] = None,
) -> bool:
    """Append a turn and merge extracted entities into the isolated session."""
    conv = get_conversation(session_id, user_id)
    if not conv:
        return False

    extracted = extract_turn_entities(content) if role == "user" else {}
    merged_ents = dict(conv.get("entities") or {})
    if extracted:
        merged_ents.update(extracted)
    if entities:
        merged_ents.update(entities)

    new_cat = category or conv.get("active_category") or ""
    new_cits = list(citations) if citations else list(conv.get("last_citations") or [])
    now = datetime.now().isoformat()

    with _conn() as con:
        con.execute(
            """INSERT INTO conversation_messages
               (session_id, user_id, role, content, category, status, citations_json, entities_json, timestamp)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                session_id, user_id.strip(), role, content, new_cat, status,
                json.dumps(citations or []), json.dumps(extracted), now,
            ),
        )
        con.execute(
            """UPDATE conversations
               SET active_category = ?, entities_json = ?, last_citations_json = ?, updated_at = ?
               WHERE session_id = ? AND user_id = ?""",
            (new_cat, json.dumps(merged_ents), json.dumps(new_cits), now, session_id, user_id.strip()),
        )
        con.commit()
    return True


# ─── Context-aware follow-up resolution (always revalidates evidence) ─────────

def resolve_followup(
    question: str,
    session_id: str,
    user_id: str,
) -> dict[str, Any]:
    """
    Resolve a follow-up question using isolated session context.

    Returns:
      - resolved_query: self-contained query for fresh RAG retrieval & verification
      - is_followup: bool
      - context_entities: merged entities from previous turns + current turn
      - previous_citations: list[str]
      - missing_info: list[str] (asks student rather than guessing)
      - requires_revalidation: always True (never blindly trusts prior answers)
    """
    conv = get_conversation(session_id, user_id)
    if not conv:
        raise PermissionError("Conversation not found or does not belong to this user.")

    prev_ents = dict(conv.get("entities") or {})
    new_ents = extract_turn_entities(question)
    merged = {**prev_ents, **new_ents}
    active_cat = (conv.get("active_category") or "").strip()
    prev_cits = list(conv.get("last_citations") or [])

    q = (question or "").strip()
    low = q.lower()
    is_followup = False
    missing_info: list[str] = []
    resolved = q

    # "Mine is 72%." / "It is 72%" / "72%"
    if (
        (low.startswith(("mine", "my ", "it is", "it's", "i got", "i have")) or len(q.split()) <= 5)
        and active_cat
        and new_ents
    ):
        is_followup = True
        detail = ", ".join(f"{k}={v}" for k, v in new_ents.items())
        resolved = f"{active_cat} policy eligibility check ({detail}): {q}"

    # "How many more classes should I attend?"
    elif any(p in low for p in ("how many more classes", "classes should i attend", "recover my attendance", "classes needed")):
        is_followup = True
        if "attended_classes" not in merged or "total_classes" not in merged:
            missing_info.extend([k for k in ("attended_classes", "total_classes") if k not in merged])
        resolved = f"Attendance recovery minimum requirement and shortage calculation for {merged.get('attendance_pct', 'student')}% attendance"

    # "Is there any condonation available?"
    elif "condonation" in low and active_cat:
        is_followup = True
        pct = merged.get("attendance_pct")
        pct_part = f" for {pct}% attendance" if pct is not None else ""
        resolved = f"{active_cat} condonation eligibility rules{pct_part}"

    # Generic pronoun/short follow-up
    elif len(q.split()) <= 6 and active_cat and active_cat.lower() not in low:
        if any(w in low for w in ("it", "that", "this", "what about", "any", "mine", "also")):
            is_followup = True
            resolved = f"{active_cat} policy: {q}"

    return {
        "resolved_query": resolved,
        "is_followup": is_followup,
        "context_entities": merged,
        "active_category": active_cat,
        "previous_citations": prev_cits,
        "missing_info": missing_info,
        "requires_revalidation": True,
    }
