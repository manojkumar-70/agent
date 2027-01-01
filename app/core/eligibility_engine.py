"""
Deterministic Student Policy Eligibility Engine.

Extracts applicable policy thresholds strictly from indexed document chunks
(never hardcodes campus thresholds) and performs all arithmetic in pure Python.
Returns `needs_clarification` whenever required policy thresholds or student
inputs are unavailable, and `conflict` when retrieved sources disagree without
date-based supersession.
"""
from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.core.document_processor import parse_date

EligibilityStatus = Literal[
    "eligible",
    "not_eligible",
    "condonation_possible",
    "needs_clarification",
    "conflict",
]

DEPARTMENT_MAP: dict[str, str] = {
    "attendance_eligibility": "Academic Section / Class Coordinator",
    "examination_eligibility": "Controller of Examinations",
    "attendance_recovery": "Academic Section / Class Coordinator",
    "condonation_eligibility": "Principal / Academic Section",
    "scholarship_eligibility": "Welfare Officer / Scholarship Cell",
    "library_fine": "Chief Librarian",
    "credit_requirements": "Academic Section / Head of Department",
    "backlog_eligibility": "Controller of Examinations",
}


class EligibilityResult(BaseModel):
    scenario: str
    status: EligibilityStatus
    student_info: dict[str, Any] = Field(default_factory=dict)
    applicable_policy: str = ""
    calculation_steps: list[str] = Field(default_factory=list)
    required_next_action: str = ""
    citations: list[str] = Field(default_factory=list)
    department: str = "Administrative Office"
    missing_info: list[str] = Field(default_factory=list)
    extracted_thresholds: dict[str, Any] = Field(default_factory=dict)


# ─── Chunk threshold extraction (date-precedence + conflict detection) ────────

def _chunk_date(chunk: dict[str, Any]) -> str:
    for key in ("effective_date", "pub_date"):
        d = parse_date(str(chunk.get(key) or ""))
        if d:
            return d
    return ""


def _chunk_citation(chunk: dict[str, Any]) -> str:
    name = str(chunk.get("doc_name") or "unknown")
    page = str(chunk.get("page") or "")
    return f"{name}, p.{page}" if page.isdigit() else name


def _extract_value(
    chunks: list[dict[str, Any]],
    patterns: list[re.Pattern[str]],
    *,
    cast=float,
) -> dict[str, Any]:
    """
    Extract a numeric threshold from chunks using regex patterns.

    Returns:
      - {"state": "missing"}
      - {"state": "ok", "value": val, "citation": cit, "snippet": text}
      - {"state": "conflict", "values": [(val, cit, date), ...], "citations": [...]}
    """
    # Prefer official policy documents over student/project reports when available
    _official = [c for c in chunks if str(c.get("doc_type") or "").lower() != "report"]
    if _official:
        chunks = _official

    found: list[tuple[Any, str, str, str]] = []  # (value, citation, date, snippet)
    for ch in chunks:
        text = str(ch.get("text") or "")
        for pat in patterns:
            m = pat.search(text)
            if not m:
                continue
            raw = m.group(1).replace(",", "")
            try:
                val = cast(raw)
            except (TypeError, ValueError):
                continue
            found.append((val, _chunk_citation(ch), _chunk_date(ch), text.strip()[:220]))
            break

    if not found:
        return {"state": "missing"}

    distinct_vals = {f[0] for f in found}
    if len(distinct_vals) == 1:
        val, cit, _, snip = found[0]
        return {"state": "ok", "value": val, "citation": cit, "snippet": snip}

    # Multiple differing values: check if a strictly newer dated chunk supersedes older ones
    dated = [f for f in found if f[2]]
    if len(dated) == len(found):
        max_date = max(f[2] for f in dated)
        newest = [f for f in dated if f[2] == max_date]
        if len({f[0] for f in newest}) == 1:
            val, cit, _, snip = newest[0]
            return {
                "state": "ok",
                "value": val,
                "citation": cit,
                "snippet": snip,
                "superseded": True,
            }

    return {
        "state": "conflict",
        "values": [(f[0], f[1], f[2]) for f in found],
        "citations": list(dict.fromkeys(f[1] for f in found)),
    }


def _extract_range(
    chunks: list[dict[str, Any]],
    pattern: re.Pattern[str],
) -> dict[str, Any]:
    found: list[tuple[tuple[float, float], str, str, str]] = []
    for ch in chunks:
        text = str(ch.get("text") or "")
        m = pattern.search(text)
        if not m:
            continue
        low, high = float(m.group(1)), float(m.group(2))
        if low > high:
            low, high = high, low
        found.append(((low, high), _chunk_citation(ch), _chunk_date(ch), text.strip()[:220]))
    if not found:
        return {"state": "missing"}
    if len({f[0] for f in found}) == 1:
        val, cit, _, snip = found[0]
        return {"state": "ok", "value": val, "citation": cit, "snippet": snip}
    dated = [f for f in found if f[2]]
    if len(dated) == len(found):
        max_date = max(f[2] for f in dated)
        newest = [f for f in dated if f[2] == max_date]
        if len({f[0] for f in newest}) == 1:
            val, cit, _, snip = newest[0]
            return {"state": "ok", "value": val, "citation": cit, "snippet": snip, "superseded": True}
    return {
        "state": "conflict",
        "values": [(f[0], f[1], f[2]) for f in found],
        "citations": list(dict.fromkeys(f[1] for f in found)),
    }


# ─── Regex banks (document-driven, zero hardcoded defaults) ───────────────────

_ATT_MIN_PATS = [
    re.compile(r"minimum\s+(?:of\s+)?(\d{2,3}(?:\.\d+)?)\s*%\s*(?:of\s+)?attendance", re.I),
    re.compile(r"(\d{2,3}(?:\.\d+)?)\s*%\s*(?:of\s+)?attendance\s+(?:is\s+)?(?:mandatory|required|minimum)", re.I),
    re.compile(r"at\s+least\s+(\d{2,3}(?:\.\d+)?)\s*%\s*(?:of\s+)?attendance", re.I),
]
_CONDON_RANGE_PAT = re.compile(
    r"condonation[^.]{0,80}?between\s+(\d{2,3}(?:\.\d+)?)\s*%\s*and\s+(\d{2,3}(?:\.\d+)?)\s*%"
    r"|between\s+(\d{2,3}(?:\.\d+)?)\s*%\s*and\s+(\d{2,3}(?:\.\d+)?)\s*%[^.]{0,60}?condonation",
    re.I,
)
_LIB_FINE_PATS = [
    re.compile(r"(?:fine|penalty)[^.\d]{0,30}(?:rs\.?|₹|inr)\s*(\d+(?:\.\d+)?)\s*(?:per|a|\/)\s*day", re.I),
    re.compile(r"(?:rs\.?|₹|inr)\s*(\d+(?:\.\d+)?)\s*(?:per|a|\/)\s*day[^.]{0,40}(?:fine|overdue|late)", re.I),
]
_CGPA_MIN_PATS = [
    re.compile(r"(?:minimum|at\s+least)\s+cgpa\s*(?:of|:)?\s*(\d+(?:\.\d+)?)", re.I),
    re.compile(r"cgpa\s*(?:of\s+)?(\d+(?:\.\d+)?)\s*(?:or\s+above|and\s+above|minimum|\+)", re.I),
]
_INCOME_MAX_PATS = [
    re.compile(r"income[^.\d]{0,40}(?:rs\.?|₹|inr)\s*([\d,]+)", re.I),
]
_CREDIT_MIN_PATS = [
    re.compile(r"(?:minimum|total|at\s+least)\s+(?:of\s+)?(\d{1,3})\s+credits?\s+(?:are\s+)?(?:required|needed|mandatory|for)", re.I),
    re.compile(r"(\d{1,3})\s+credits?\s+(?:are\s+)?(?:required|mandatory|minimum)", re.I),
]
_BACKLOG_MAX_PATS = [
    re.compile(r"(?:maximum|up\s+to|at\s+most|not\s+more\s+than)\s+(\d+)\s+(?:backlogs?|subjects?|arrears?)", re.I),
    re.compile(r"fail\s+in\s+(?:up\s+to\s+)?(\d+)\s+subjects?", re.I),
]


def _extract_condonation_range(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    found = []
    for ch in chunks:
        m = _CONDON_RANGE_PAT.search(str(ch.get("text") or ""))
        if not m:
            continue
        g1, g2, g3, g4 = m.groups()
        low = float(g1 if g1 is not None else g3)
        high = float(g2 if g2 is not None else g4)
        if low > high:
            low, high = high, low
        found.append(((low, high), _chunk_citation(ch), _chunk_date(ch), str(ch.get("text") or "").strip()[:220]))
    if not found:
        return {"state": "missing"}
    if len({f[0] for f in found}) == 1:
        val, cit, _, snip = found[0]
        return {"state": "ok", "value": val, "citation": cit, "snippet": snip}
    return {
        "state": "conflict",
        "values": [(f[0], f[1], f[2]) for f in found],
        "citations": list(dict.fromkeys(f[1] for f in found)),
    }


def _conflict_result(scenario: str, student_info: dict, label: str, extracted: dict) -> EligibilityResult:
    summary = "; ".join(f"{v} ({cit})" for v, cit, _ in extracted["values"])
    return EligibilityResult(
        scenario=scenario,
        status="conflict",
        student_info=student_info,
        applicable_policy=f"Conflicting {label} values found in official documents: {summary}.",
        calculation_steps=["Stopped calculation because indexed policies disagree without date precedence."],
        required_next_action=f"Escalate to {DEPARTMENT_MAP[scenario]} to confirm the currently effective rule.",
        citations=extracted["citations"],
        department=DEPARTMENT_MAP[scenario],
        extracted_thresholds={label: [v for v, _, _ in extracted["values"]]},
    )


def _clarify(scenario: str, student_info: dict, missing: list[str], policy_msg: str = "") -> EligibilityResult:
    return EligibilityResult(
        scenario=scenario,
        status="needs_clarification",
        student_info=student_info,
        applicable_policy=policy_msg or "Required policy threshold not found in indexed documents.",
        calculation_steps=[],
        required_next_action=f"Please provide/index: {', '.join(missing)}.",
        department=DEPARTMENT_MAP[scenario],
        missing_info=missing,
    )


# ─── Pure Python deterministic calculators ────────────────────────────────────

def _compute_attendance_pct(student_info: dict[str, Any]) -> Optional[float]:
    if student_info.get("attendance_pct") is not None:
        pct = float(student_info["attendance_pct"])
        return pct if 0.0 <= pct <= 100.0 else None
    attended = student_info.get("attended_classes")
    total = student_info.get("total_classes")
    if attended is not None and total is not None and float(total) > 0:
        a, t = float(attended), float(total)
        if 0 <= a <= t:
            return round((a / t) * 100.0, 2)
    return None


def evaluate_eligibility(
    scenario: str,
    student_info: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> EligibilityResult:
    """Evaluate a practical student eligibility scenario deterministically."""
    dept = DEPARTMENT_MAP.get(scenario, "Administrative Office")

    if scenario in ("attendance_eligibility", "examination_eligibility"):
        pct = _compute_attendance_pct(student_info)
        if pct is None:
            return _clarify(scenario, student_info, ["valid attended/total classes or attendance percentage (0–100)"])

        ext = _extract_value(chunks, _ATT_MIN_PATS)
        if ext["state"] == "missing":
            return _clarify(scenario, student_info, ["official document stating minimum attendance percentage"])
        if ext["state"] == "conflict":
            return _conflict_result(scenario, student_info, "minimum attendance %", ext)

        threshold = float(ext["value"])
        steps = [f"Student attendance: {pct:.2f}%", f"Extracted minimum threshold: {threshold:.2f}%"]
        eligible = pct >= threshold

        if scenario == "examination_eligibility" and student_info.get("dues_cleared") is False:
            steps.append("Fee/dues clearance check: NOT cleared.")
            eligible = False
            action = f"Clear pending dues and re-check with {dept}."
        elif eligible:
            steps.append(f"Comparison: {pct:.2f}% >= {threshold:.2f}% → Eligible.")
            action = "No further action required; verify hall ticket/exam schedule."
        else:
            deficit = round(threshold - pct, 2)
            steps.append(f"Comparison: {pct:.2f}% < {threshold:.2f}% (shortage of {deficit:.2f}%).")
            action = f"Check condonation/recovery options or contact {dept}."

        return EligibilityResult(
            scenario=scenario,
            status="eligible" if eligible else "not_eligible",
            student_info=student_info,
            applicable_policy=ext["snippet"],
            calculation_steps=steps,
            required_next_action=action,
            citations=[ext["citation"]],
            department=dept,
            extracted_thresholds={"minimum_attendance_pct": threshold},
        )

    if scenario == "attendance_recovery":
        attended = student_info.get("attended_classes")
        total = student_info.get("total_classes")
        if attended is None or total is None or float(total) <= 0 or float(attended) < 0 or float(attended) > float(total):
            return _clarify(scenario, student_info, ["valid attended_classes and total_classes (0 <= attended <= total, total > 0)"])

        ext = _extract_value(chunks, _ATT_MIN_PATS)
        if ext["state"] == "missing":
            return _clarify(scenario, student_info, ["official document stating minimum attendance percentage"])
        if ext["state"] == "conflict":
            return _conflict_result(scenario, student_info, "minimum attendance %", ext)

        a, t = float(attended), float(total)
        target_pct = float(ext["value"])
        p = target_pct / 100.0
        current_pct = (a / t) * 100.0
        steps = [
            f"Current attendance: {a:.0f}/{t:.0f} = {current_pct:.2f}%",
            f"Target minimum threshold: {target_pct:.2f}%",
        ]
        if current_pct >= target_pct:
            steps.append("Already meets target; 0 additional consecutive classes required.")
            return EligibilityResult(
                scenario=scenario,
                status="eligible",
                student_info=student_info,
                applicable_policy=ext["snippet"],
                calculation_steps=steps,
                required_next_action="Maintain attendance above the threshold.",
                citations=[ext["citation"]],
                department=dept,
                extracted_thresholds={"target_attendance_pct": target_pct, "classes_needed": 0},
            )
        if p >= 1.0:
            steps.append("Target is 100%; recovery is mathematically impossible once a class is missed.")
            return EligibilityResult(
                scenario=scenario,
                status="not_eligible",
                student_info=student_info,
                applicable_policy=ext["snippet"],
                calculation_steps=steps,
                required_next_action=f"Contact {dept} for guidance.",
                citations=[ext["citation"]],
                department=dept,
                extracted_thresholds={"target_attendance_pct": target_pct},
            )

        needed = math.ceil((p * t - a) / (1.0 - p))
        new_pct = ((a + needed) / (t + needed)) * 100.0
        steps.append(f"Formula: x = ceil(({p:.4f} * {t:.0f} - {a:.0f}) / (1 - {p:.4f})) = {needed} consecutive classes.")
        steps.append(f"Check: ({a:.0f} + {needed}) / ({t:.0f} + {needed}) = {new_pct:.2f}% >= {target_pct:.2f}%.")
        return EligibilityResult(
            scenario=scenario,
            status="not_eligible",
            student_info=student_info,
            applicable_policy=ext["snippet"],
            calculation_steps=steps,
            required_next_action=f"Attend the next {needed} consecutive classes without absence.",
            citations=[ext["citation"]],
            department=dept,
            extracted_thresholds={"target_attendance_pct": target_pct, "classes_needed": needed},
        )

    if scenario == "condonation_eligibility":
        pct = _compute_attendance_pct(student_info)
        if pct is None:
            return _clarify(scenario, student_info, ["valid attendance percentage or attended/total classes"])

        rng = _extract_condonation_range(chunks)
        if rng["state"] == "missing":
            return _clarify(scenario, student_info, ["official document specifying condonation attendance range"])
        if rng["state"] == "conflict":
            return _conflict_result(scenario, student_info, "condonation range %", rng)

        low, high = rng["value"]
        has_reason = bool(student_info.get("has_medical_reason", False))
        steps = [
            f"Student attendance: {pct:.2f}%",
            f"Extracted condonation band: {low:.2f}% to {high:.2f}%",
        ]
        if pct >= high:
            status = "eligible"
            steps.append(f"{pct:.2f}% >= {high:.2f}% → Condonation not needed.")
            action = "No condonation application required."
        elif low <= pct < high:
            if has_reason:
                status = "condonation_possible"
                steps.append(f"{low:.2f}% <= {pct:.2f}% < {high:.2f}% with documented medical/genuine reason.")
                action = f"Submit medical certificate and condonation request to {dept}."
            else:
                status = "needs_clarification"
                return _clarify(
                    scenario, student_info,
                    ["confirmation of valid medical/genuine reason and supporting certificate"],
                    policy_msg=rng["snippet"],
                )
        else:
            status = "not_eligible"
            steps.append(f"{pct:.2f}% < {low:.2f}% → Below condonation floor.")
            action = f"Contact {dept} regarding detention/re-registration rules."

        return EligibilityResult(
            scenario=scenario,
            status=status,
            student_info=student_info,
            applicable_policy=rng["snippet"],
            calculation_steps=steps,
            required_next_action=action,
            citations=[rng["citation"]],
            department=dept,
            extracted_thresholds={"condonation_min_pct": low, "condonation_max_pct": high},
        )

    if scenario == "scholarship_eligibility":
        cgpa = student_info.get("cgpa")
        if cgpa is None:
            return _clarify(scenario, student_info, ["student CGPA"])

        ext = _extract_value(chunks, _CGPA_MIN_PATS)
        if ext["state"] == "missing":
            return _clarify(scenario, student_info, ["official document stating minimum scholarship CGPA"])
        if ext["state"] == "conflict":
            return _conflict_result(scenario, student_info, "minimum scholarship CGPA", ext)

        min_cgpa = float(ext["value"])
        cgpa_val = float(cgpa)
        steps = [f"Student CGPA: {cgpa_val:.2f}", f"Extracted minimum CGPA: {min_cgpa:.2f}"]
        ok = cgpa_val >= min_cgpa

        inc_ext = _extract_value(chunks, _INCOME_MAX_PATS)
        if inc_ext["state"] == "ok" and student_info.get("family_income") is not None:
            max_inc = float(inc_ext["value"])
            inc_val = float(student_info["family_income"])
            steps.append(f"Family income: {inc_val:.0f} vs max allowed {max_inc:.0f}")
            ok = ok and (inc_val <= max_inc)

        if student_info.get("active_backlogs") is not None and "no active backlog" in ext["snippet"].lower():
            bl = int(student_info["active_backlogs"])
            steps.append(f"Active backlogs: {bl} (policy requires 0)")
            ok = ok and (bl == 0)

        return EligibilityResult(
            scenario=scenario,
            status="eligible" if ok else "not_eligible",
            student_info=student_info,
            applicable_policy=ext["snippet"],
            calculation_steps=steps,
            required_next_action=(
                f"Apply before the announced deadline via {dept}."
                if ok else f"Review alternative aid schemes with {dept}."
            ),
            citations=[ext["citation"]],
            department=dept,
            extracted_thresholds={"minimum_cgpa": min_cgpa},
        )

    if scenario == "library_fine":
        days = student_info.get("days_overdue")
        if days is None or int(days) < 0:
            return _clarify(scenario, student_info, ["non-negative days_overdue"])

        ext = _extract_value(chunks, _LIB_FINE_PATS)
        if ext["state"] == "missing":
            return _clarify(scenario, student_info, ["official document stating per-day library overdue fine"])
        if ext["state"] == "conflict":
            return _conflict_result(scenario, student_info, "library fine per day", ext)

        rate = float(ext["value"])
        d = int(days)
        books = max(1, int(student_info.get("num_books", 1)))
        total_fine = round(rate * d * books, 2)
        steps = [
            f"Overdue days: {d}",
            f"Books: {books}",
            f"Extracted per-day rate: Rs {rate:.2f}/day",
            f"Total fine = {rate:.2f} × {d} × {books} = Rs {total_fine:.2f}",
        ]
        return EligibilityResult(
            scenario=scenario,
            status="eligible" if total_fine == 0 else "not_eligible",
            student_info=student_info,
            applicable_policy=ext["snippet"],
            calculation_steps=steps,
            required_next_action=(
                "No fine due; return book on time."
                if total_fine == 0 else f"Pay Rs {total_fine:.2f} at the library counter ({dept})."
            ),
            citations=[ext["citation"]],
            department=dept,
            extracted_thresholds={"fine_per_day": rate, "total_fine": total_fine},
        )

    if scenario == "credit_requirements":
        earned = student_info.get("earned_credits")
        if earned is None or float(earned) < 0:
            return _clarify(scenario, student_info, ["earned_credits"])

        ext = _extract_value(chunks, _CREDIT_MIN_PATS)
        if ext["state"] == "missing":
            return _clarify(scenario, student_info, ["official document stating required academic credits"])
        if ext["state"] == "conflict":
            return _conflict_result(scenario, student_info, "required credits", ext)

        req = float(ext["value"])
        e = float(earned)
        diff = round(req - e, 2)
        steps = [f"Earned credits: {e:g}", f"Required credits: {req:g}"]
        ok = e >= req
        steps.append("Credit requirement met." if ok else f"Short by {diff:g} credit(s).")
        return EligibilityResult(
            scenario=scenario,
            status="eligible" if ok else "not_eligible",
            student_info=student_info,
            applicable_policy=ext["snippet"],
            calculation_steps=steps,
            required_next_action=(
                "Credit requirement satisfied." if ok else f"Complete {diff:g} additional credit(s); consult {dept}."
            ),
            citations=[ext["citation"]],
            department=dept,
            extracted_thresholds={"required_credits": req, "credit_deficit": max(0.0, diff)},
        )

    if scenario == "backlog_eligibility":
        bl = student_info.get("active_backlogs")
        if bl is None or int(bl) < 0:
            return _clarify(scenario, student_info, ["active_backlogs"])

        ext = _extract_value(chunks, _BACKLOG_MAX_PATS, cast=int)
        if ext["state"] == "missing":
            return _clarify(scenario, student_info, ["official document stating maximum allowed backlogs"])
        if ext["state"] == "conflict":
            return _conflict_result(scenario, student_info, "max allowed backlogs", ext)

        max_bl = int(ext["value"])
        b_val = int(bl)
        ok = b_val <= max_bl
        steps = [
            f"Active backlogs: {b_val}",
            f"Extracted maximum allowed backlogs: {max_bl}",
            f"Comparison: {b_val} <= {max_bl} → {'Eligible' if ok else 'Not eligible'}.",
        ]
        return EligibilityResult(
            scenario=scenario,
            status="eligible" if ok else "not_eligible",
            student_info=student_info,
            applicable_policy=ext["snippet"],
            calculation_steps=steps,
            required_next_action=(
                f"Register for supplementary exams via {dept}."
                if ok else f"Exceeds limit by {b_val - max_bl}; contact {dept}."
            ),
            citations=[ext["citation"]],
            department=dept,
            extracted_thresholds={"max_backlogs": max_bl},
        )

    return _clarify(scenario, student_info, [f"supported scenario (got '{scenario}')"])
