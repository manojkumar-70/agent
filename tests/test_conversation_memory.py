"""Tests for context-aware conversational memory with strict user isolation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pytest
from app.core import conversation_memory as cm


def _setup_mem(monkeypatch, tmp_path):
    monkeypatch.setattr(cm, "DB_PATH", tmp_path / "memory_test.db")
    cm.init_memory_db()


def test_multi_turn_attendance_followup_and_missing_info(monkeypatch, tmp_path):
    _setup_mem(monkeypatch, tmp_path)
    conv = cm.create_conversation("student_1", title="Attendance Check")
    sid = conv["session_id"]

    cm.add_turn(
        sid, "student_1", "user",
        "What is the minimum attendance requirement?",
        category="Attendance",
    )
    cm.add_turn(
        sid, "student_1", "assistant",
        "Minimum attendance is 75%.",
        category="Attendance",
        status="answered",
        citations=["Handbook_2025.pdf, p.12"],
    )

    # Follow-up: "Mine is 72%."
    f1 = cm.resolve_followup("Mine is 72%.", sid, "student_1")
    assert f1["is_followup"] is True
    assert f1["context_entities"]["attendance_pct"] == 72.0
    assert f1["requires_revalidation"] is True
    assert "Handbook_2025.pdf, p.12" in f1["previous_citations"]
    cm.add_turn(sid, "student_1", "user", "Mine is 72%.", category="Attendance")

    # Follow-up: "How many more classes should I attend?" -> asks for missing total/attended
    f2 = cm.resolve_followup("How many more classes should I attend?", sid, "student_1")
    assert f2["is_followup"] is True
    assert "attended_classes" in f2["missing_info"]
    assert "total_classes" in f2["missing_info"]

    # Provide ratio: "I attended 72 out of 100."
    cm.add_turn(sid, "student_1", "user", "I attended 72 out of 100.", category="Attendance")
    f3 = cm.resolve_followup("How many more classes should I attend?", sid, "student_1")
    assert f3["missing_info"] == []
    assert f3["context_entities"]["attended_classes"] == 72
    assert f3["context_entities"]["total_classes"] == 100

    # Follow-up: "Is there any condonation available?"
    f4 = cm.resolve_followup("Is there any condonation available?", sid, "student_1")
    assert f4["is_followup"] is True
    assert "72" in f4["resolved_query"]
    assert "condonation" in f4["resolved_query"].lower()
    assert f4["requires_revalidation"] is True


def test_strict_user_isolation_no_context_leakage(monkeypatch, tmp_path):
    _setup_mem(monkeypatch, tmp_path)
    c_a = cm.create_conversation("user_a", title="Alice Attendance")
    cm.add_turn(c_a["session_id"], "user_a", "user", "My attendance is 68% in 4th sem.", category="Attendance")

    c_b = cm.create_conversation("user_b", title="Bob Library")
    assert cm.list_conversations("user_b") == [cm.list_conversations("user_b")[0]]
    assert all(c["session_id"] != c_a["session_id"] for c in cm.list_conversations("user_b"))

    # User B cannot access, rename, export, or delete User A's session
    assert cm.get_conversation(c_a["session_id"], "user_b") is None
    assert cm.rename_conversation(c_a["session_id"], "user_b", "Hacked") is False
    assert cm.export_conversation(c_a["session_id"], "user_b") is None
    assert cm.delete_conversation(c_a["session_id"], "user_b") is False

    with pytest.raises(PermissionError):
        cm.resolve_followup("Mine is 70%.", c_a["session_id"], "user_b")

    # User B's entities never include User A's 68%
    fb = cm.resolve_followup("What is the fine?", c_b["session_id"], "user_b")
    assert "attendance_pct" not in fb["context_entities"]


def test_rename_export_and_delete_conversation(monkeypatch, tmp_path):
    _setup_mem(monkeypatch, tmp_path)
    c = cm.create_conversation("student_x", title="Draft Title")
    sid = c["session_id"]
    cm.add_turn(sid, "student_x", "user", "What is the library fine?", category="Library")
    cm.add_turn(sid, "student_x", "assistant", "Rs 5 per day.", category="Library", citations=["Lib.txt, p.1"])

    assert cm.rename_conversation(sid, "student_x", "Library Fine Discussion") is True
    assert cm.get_conversation(sid, "student_x")["title"] == "Library Fine Discussion"

    md = cm.export_conversation(sid, "student_x", fmt="markdown")
    assert "# Library Fine Discussion" in md
    assert "Rs 5 per day." in md
    assert "Lib.txt, p.1" in md

    js = json.loads(cm.export_conversation(sid, "student_x", fmt="json"))
    assert js["conversation"]["title"] == "Library Fine Discussion"
    assert len(js["messages"]) == 2

    assert cm.delete_conversation(sid, "student_x") is True
    assert cm.get_conversation(sid, "student_x") is None
    assert cm.get_messages(sid, "student_x") == []
