"""
Human Escalation & Support Ticket System backed by SQLite.

NOTE: Tickets created here are **simulated internal records** stored locally in
SQLite. No external email, SMS, or college ERP notification is sent unless a
real integration is configured and connected.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Literal, Optional

from app.core.config import DB_PATH

DEPARTMENTS: tuple[str, ...] = (
    "Examination Department",
    "Library Department",
    "Scholarship Department",
    "Academic Department",
    "Student Administration",
)

CATEGORY_TO_DEPARTMENT: dict[str, str] = {
    "Examinations": "Examination Department",
    "Library": "Library Department",
    "Scholarships": "Scholarship Department",
    "Attendance": "Academic Department",
    "General": "Student Administration",
}

PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")
STATUSES: tuple[str, ...] = ("open", "in_review", "waiting_student", "resolved", "closed")

SIMULATED_NOTICE = (
    "Simulated internal ticket stored locally in SQLite — this has NOT been sent "
    "to an actual college department."
)


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def init_tickets_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as con:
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
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id  TEXT NOT NULL,
                actor      TEXT NOT NULL,
                action     TEXT NOT NULL,
                note       TEXT DEFAULT '',
                timestamp  TEXT NOT NULL
            )
        """)
        con.commit()


def _log_event(ticket_id: str, actor: str, action: str, note: str = "") -> None:
    with _conn() as con:
        con.execute(
            "INSERT INTO ticket_events (ticket_id, actor, action, note, timestamp) VALUES (?,?,?,?,?)",
            (ticket_id, actor, action, note, datetime.now().isoformat()),
        )
        con.commit()


def route_department(category: str) -> str:
    return CATEGORY_TO_DEPARTMENT.get(category or "", "Student Administration")


def prepare_ticket_draft(
    question: str,
    *,
    category: str = "General",
    conversation_summary: str = "",
    evidence_chunks: Optional[list[dict[str, Any]]] = None,
    escalation_reason: str = "AI could not reliably verify an answer from official documents.",
    is_conflict: bool = False,
) -> dict[str, Any]:
    """Build a pre-populated ticket draft from an escalated/conflicting helpdesk run."""
    evidence = []
    for c in (evidence_chunks or [])[:5]:
        evidence.append({
            "doc_name": c.get("doc_name", "unknown"),
            "page": c.get("page"),
            "snippet": str(c.get("text") or "")[:240],
        })
    return {
        "original_question": (question or "").strip(),
        "conversation_summary": (conversation_summary or "").strip(),
        "policy_evidence": evidence,
        "escalation_reason": escalation_reason,
        "department": route_department(category),
        "priority": "high" if is_conflict else "medium",
        "delivery_mode": "simulated_internal",
        "notice": SIMULATED_NOTICE,
    }


def create_ticket(
    original_question: str,
    *,
    student_id: str = "anonymous",
    conversation_summary: str = "",
    policy_evidence: Optional[list[dict[str, Any]]] = None,
    escalation_reason: str = "Escalated for human review.",
    department: str = "Student Administration",
    priority: str = "medium",
) -> dict[str, Any]:
    init_tickets_db()
    if department not in DEPARTMENTS:
        department = "Student Administration"
    if priority not in PRIORITIES:
        priority = "medium"

    stamp = datetime.now().strftime("%Y%m%d")
    ticket_id = f"TKT-{stamp}-{uuid.uuid4().hex[:6].upper()}"
    now = datetime.now().isoformat()

    with _conn() as con:
        con.execute(
            """INSERT INTO support_tickets (
                   ticket_id, student_id, original_question, conversation_summary,
                   policy_evidence, escalation_reason, department, priority,
                   status, delivery_mode, staff_response, resolution_note,
                   created_at, updated_at
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ticket_id,
                (student_id or "anonymous").strip(),
                (original_question or "").strip(),
                (conversation_summary or "").strip(),
                json.dumps(policy_evidence or []),
                escalation_reason,
                department,
                priority,
                "open",
                "simulated_internal",
                "",
                "",
                now,
                now,
            ),
        )
        con.commit()
    _log_event(ticket_id, student_id or "student", "created", f"Routed to {department} (simulated internal ticket).")
    return get_ticket(ticket_id)  # type: ignore[return-value]


def get_ticket(ticket_id: str) -> Optional[dict[str, Any]]:
    init_tickets_db()
    with _conn() as con:
        row = con.execute("SELECT * FROM support_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["policy_evidence"] = json.loads(d.get("policy_evidence") or "[]")
    d["events"] = get_ticket_events(ticket_id)
    d["notice"] = SIMULATED_NOTICE
    return d


def get_ticket_events(ticket_id: str) -> list[dict[str, Any]]:
    init_tickets_db()
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM ticket_events WHERE ticket_id = ? ORDER BY id ASC",
            (ticket_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def list_tickets(
    *,
    department: Optional[str] = None,
    status: Optional[str] = None,
    student_id: Optional[str] = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    init_tickets_db()
    clauses: list[str] = []
    params: list[Any] = []
    if department and department != "All":
        clauses.append("department = ?")
        params.append(department)
    if status and status != "All":
        clauses.append("status = ?")
        params.append(status)
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id.strip())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with _conn() as con:
        rows = con.execute(
            f"SELECT * FROM support_tickets {where} ORDER BY updated_at DESC LIMIT ?",
            params,
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["policy_evidence"] = json.loads(d.get("policy_evidence") or "[]")
        out.append(d)
    return out


def update_ticket_staff(
    ticket_id: str,
    *,
    status: Optional[str] = None,
    priority: Optional[str] = None,
    department: Optional[str] = None,
    staff_response: Optional[str] = None,
    resolution_note: Optional[str] = None,
    actor: str = "staff",
) -> Optional[dict[str, Any]]:
    init_tickets_db()
    current = get_ticket(ticket_id)
    if not current:
        return None

    new_status = status if status in STATUSES else current["status"]
    new_priority = priority if priority in PRIORITIES else current["priority"]
    new_dept = department if department in DEPARTMENTS else current["department"]
    new_resp = staff_response if staff_response is not None else current["staff_response"]
    new_res = resolution_note if resolution_note is not None else current["resolution_note"]
    now = datetime.now().isoformat()

    with _conn() as con:
        con.execute(
            """UPDATE support_tickets
               SET status=?, priority=?, department=?, staff_response=?, resolution_note=?, updated_at=?
               WHERE ticket_id=?""",
            (new_status, new_priority, new_dept, new_resp, new_res, now, ticket_id),
        )
        con.commit()

    notes = []
    if new_status != current["status"]:
        notes.append(f"status: {current['status']} → {new_status}")
    if new_dept != current["department"]:
        notes.append(f"dept: {current['department']} → {new_dept}")
    if staff_response:
        notes.append("staff response posted")
    if resolution_note:
        notes.append("resolution note updated")
    _log_event(ticket_id, actor, f"updated:{new_status}", "; ".join(notes) or "Ticket updated")
    return get_ticket(ticket_id)
