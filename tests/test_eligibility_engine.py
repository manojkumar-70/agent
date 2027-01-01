"""Comprehensive tests for the deterministic Student Policy Eligibility Engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.eligibility_engine import evaluate_eligibility


def _chunk(text, doc="Policy_2025.txt", page="1", pub_date="", effective_date=""):
    return {
        "doc_name": doc,
        "page": page,
        "text": text,
        "pub_date": pub_date,
        "effective_date": effective_date,
    }


def test_attendance_and_exam_eligibility_boundaries():
    chunks = [_chunk("A minimum of 75% attendance is mandatory for semester exams.")]

    exact = evaluate_eligibility("attendance_eligibility", {"attended_classes": 75, "total_classes": 100}, chunks)
    assert exact.status == "eligible"
    assert exact.citations == ["Policy_2025.txt, p.1"]

    below = evaluate_eligibility("attendance_eligibility", {"attended_classes": 74, "total_classes": 100}, chunks)
    assert below.status == "not_eligible"
    assert any("1.00%" in s for s in below.calculation_steps)

    # Exam eligibility blocked when dues not cleared
    dues = evaluate_eligibility(
        "examination_eligibility",
        {"attendance_pct": 85, "dues_cleared": False},
        chunks,
    )
    assert dues.status == "not_eligible"
    assert any("NOT cleared" in s for s in dues.calculation_steps)


def test_attendance_recovery_exact_formula():
    chunks = [_chunk("Students must maintain at least 75% attendance.")]
    res = evaluate_eligibility("attendance_recovery", {"attended_classes": 60, "total_classes": 100}, chunks)
    assert res.status == "not_eligible"
    # (60 + 60) / (100 + 60) = 120/160 = 75%
    assert res.extracted_thresholds["classes_needed"] == 60
    assert any("60 consecutive classes" in s for s in res.calculation_steps)

    already = evaluate_eligibility("attendance_recovery", {"attended_classes": 80, "total_classes": 100}, chunks)
    assert already.status == "eligible"
    assert already.extracted_thresholds["classes_needed"] == 0


def test_condonation_range_and_medical_clarification():
    chunks = [_chunk("Condonation is permitted for attendance between 65% and 75% on medical grounds.")]

    clarify = evaluate_eligibility("condonation_eligibility", {"attendance_pct": 68}, chunks)
    assert clarify.status == "needs_clarification"

    possible = evaluate_eligibility(
        "condonation_eligibility",
        {"attendance_pct": 68, "has_medical_reason": True},
        chunks,
    )
    assert possible.status == "condonation_possible"

    too_low = evaluate_eligibility(
        "condonation_eligibility",
        {"attendance_pct": 64.9, "has_medical_reason": True},
        chunks,
    )
    assert too_low.status == "not_eligible"

    not_needed = evaluate_eligibility("condonation_eligibility", {"attendance_pct": 75}, chunks)
    assert not_needed.status == "eligible"


def test_scholarship_library_credits_and_backlogs():
    sch = evaluate_eligibility(
        "scholarship_eligibility",
        {"cgpa": 8.5, "active_backlogs": 0},
        [_chunk("Merit scholarships require minimum CGPA of 8.5 and no active backlogs.")],
    )
    assert sch.status == "eligible"

    sch_bl = evaluate_eligibility(
        "scholarship_eligibility",
        {"cgpa": 9.0, "active_backlogs": 1},
        [_chunk("Merit scholarships require minimum CGPA of 8.5 and no active backlogs.")],
    )
    assert sch_bl.status == "not_eligible"

    fine = evaluate_eligibility(
        "library_fine",
        {"days_overdue": 4, "num_books": 2},
        [_chunk("A fine of Rs 5 per day is charged for overdue books.")],
    )
    assert fine.status == "not_eligible"
    assert fine.extracted_thresholds["total_fine"] == 40.0

    fine_zero = evaluate_eligibility(
        "library_fine",
        {"days_overdue": 0, "num_books": 2},
        [_chunk("A fine of Rs 5 per day is charged for overdue books.")],
    )
    assert fine_zero.status == "eligible"

    cred = evaluate_eligibility(
        "credit_requirements",
        {"earned_credits": 140},
        [_chunk("A minimum of 160 credits are required for graduation.")],
    )
    assert cred.status == "not_eligible"
    assert cred.extracted_thresholds["credit_deficit"] == 20.0

    bl = evaluate_eligibility(
        "backlog_eligibility",
        {"active_backlogs": 3},
        [_chunk("Students may fail in up to 3 subjects to write supplementary exams.")],
    )
    assert bl.status == "eligible"

    bl_over = evaluate_eligibility(
        "backlog_eligibility",
        {"active_backlogs": 4},
        [_chunk("Students may fail in up to 3 subjects to write supplementary exams.")],
    )
    assert bl_over.status == "not_eligible"


def test_missing_policy_or_student_info_asks_clarification():
    missing_policy = evaluate_eligibility("library_fine", {"days_overdue": 3}, [])
    assert missing_policy.status == "needs_clarification"
    assert missing_policy.missing_info

    missing_student = evaluate_eligibility(
        "library_fine",
        {},
        [_chunk("A fine of Rs 5 per day is charged for overdue books.")],
    )
    assert missing_student.status == "needs_clarification"


def test_conflicting_policies_and_date_supersession():
    # Undated conflict -> conflict status (no guessing)
    conflict_chunks = [
        _chunk("A minimum of 75% attendance is mandatory.", doc="Handbook_A.txt"),
        _chunk("A minimum of 85% attendance is mandatory.", doc="Circular_B.txt"),
    ]
    res = evaluate_eligibility("attendance_eligibility", {"attendance_pct": 80}, conflict_chunks)
    assert res.status == "conflict"
    assert len(res.citations) == 2

    # Dated conflict -> newer document supersedes older
    dated_chunks = [
        _chunk("A minimum of 75% attendance is mandatory.", doc="Handbook_2024.txt", effective_date="2024-06-01"),
        _chunk("A minimum of 85% attendance is mandatory.", doc="Circular_2026.txt", effective_date="2026-01-15"),
    ]
    res_dated = evaluate_eligibility("attendance_eligibility", {"attendance_pct": 80}, dated_chunks)
    assert res_dated.status == "not_eligible"
    assert res_dated.extracted_thresholds["minimum_attendance_pct"] == 85.0
    assert res_dated.citations == ["Circular_2026.txt, p.1"]
