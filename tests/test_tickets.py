"""Tests for the human escalation and support ticket system."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import tickets as tk


def _setup_tickets(monkeypatch, tmp_path):
    monkeypatch.setattr(tk, "DB_PATH", tmp_path / "tickets_test.db")
    tk.init_tickets_db()


def test_prepare_and_create_ticket_marks_simulated_internal(monkeypatch, tmp_path):
    _setup_tickets(monkeypatch, tmp_path)
    draft = tk.prepare_ticket_draft(
        "My attendance is conflicting across two documents.",
        category="Attendance",
        conversation_summary="Student asked about 75% vs 85% requirement.",
        evidence_chunks=[{"doc_name": "Handbook.pdf", "page": 12, "text": "75% attendance required."}],
        escalation_reason="Unresolved policy conflict.",
        is_conflict=True,
    )
    assert draft["department"] == "Academic Department"
    assert draft["priority"] == "high"
    assert draft["delivery_mode"] == "simulated_internal"
    assert "NOT been sent" in draft["notice"]

    created = tk.create_ticket(
        draft["original_question"],
        student_id="stu_101",
        conversation_summary=draft["conversation_summary"],
        policy_evidence=draft["policy_evidence"],
        escalation_reason=draft["escalation_reason"],
        department=draft["department"],
        priority=draft["priority"],
    )
    assert created["ticket_id"].startswith("TKT-")
    assert created["status"] == "open"
    assert created["delivery_mode"] == "simulated_internal"
    assert len(created["events"]) == 1


def test_department_routing():
    assert tk.route_department("Examinations") == "Examination Department"
    assert tk.route_department("Library") == "Library Department"
    assert tk.route_department("Scholarships") == "Scholarship Department"
    assert tk.route_department("Attendance") == "Academic Department"
    assert tk.route_department("General") == "Student Administration"


def test_staff_dashboard_workflow_and_resolution_history(monkeypatch, tmp_path):
    _setup_tickets(monkeypatch, tmp_path)
    t = tk.create_ticket(
        "Need fee waiver approval.",
        student_id="stu_202",
        department="Scholarship Department",
        priority="medium",
    )
    tid = t["ticket_id"]

    # Student can track own ticket
    mine = tk.list_tickets(student_id="stu_202")
    assert len(mine) == 1 and mine[0]["ticket_id"] == tid

    # Staff responds and resolves
    updated = tk.update_ticket_staff(
        tid,
        status="resolved",
        staff_response="Please submit income certificate at Window 3.",
        resolution_note="Approved pending verification.",
        actor="scholarship_officer",
    )
    assert updated["status"] == "resolved"
    assert "Window 3" in updated["staff_response"]
    assert len(updated["events"]) == 2
    assert updated["events"][-1]["actor"] == "scholarship_officer"
