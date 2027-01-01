"""
Agent 1 – Query Agent
Classifies the student's question, extracts entities, and normalises it
into a structured QueryAnalysis for the Policy Agent.
"""
from __future__ import annotations
import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.models import QueryAnalysis, QueryEntities, HelpdeskState
from app.core.llm_provider import DemoLLM, LLMProviderError, get_llm

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Query Agent of a Campus Policy Helpdesk.

Your ONLY job is to understand and classify a student's question.
You must return a JSON object – nothing else – with these exact fields:

{
  "category": "<Attendance|Examinations|Library|Scholarships|General>",
  "is_policy_related": <true|false>,
  "intent": "<one sentence describing what the student wants to know>",
  "entities": {
    "semester": "<null or value>",
    "attendance_percentage": <null or number>,
    "examination_type": "<null or value>",
    "scholarship_category": "<null or value>",
    "subject": "<null or value>"
  },
  "clarification_required": <true|false>,
  "clarification_question": "<null or the question to ask>",
  "normalized_query": "<clean search string for document retrieval>"
}

Classify into Attendance if the question is about attendance percentages,
condonation, eligibility based on attendance, or leave.
Classify into Examinations if about hall tickets, results, supplementary exams,
grace marks, malpractice, or revaluation.
Classify into Library if about borrowing, fines, renewals, or access.
Classify into Scholarships if about merit/need-based aid, fee concession, SC/ST/OBC.
Otherwise classify as General.

Set "is_policy_related" to false when the question is NOT about college or
campus policies — for example sports results, weather, jokes, general
trivia, coding help, news, or celebrity gossip. Out-of-scope questions get
false even though they are still well-formed questions.
"""


# ─── Rule-based fallback (no LLM needed) ─────────────────────────────────────

_DOMAIN_KW = {
    "Attendance": ["attendance", "absent", "present", "75%", "70%", "detain",
                   "condon", "shortage", "proxy", "leave", "75 percent", "70 percent"],
    "Examinations": ["exam", "examination", "hall ticket", "revaluation",
                     "grace", "supplementary", "malpractice", "result",
                     "fail", "pass", "mark", "backlog"],
    "Library": ["library", "book", "borrow", "fine", "overdue", "renew",
                "catalogue", "digital", "e-journal", "return"],
    "Scholarships": ["scholarship", "merit", "fee", "concession", "need",
                     "income", "sc/st", "obc", "welfare", "aid", "stipend"],
}

_INTENT_RE = {
    "Check eligibility":  r"\b(eligible|eligibility|qualify|allowed|permitted|can i)\b",
    "Check fine/penalty": r"\b(fine|penalty|charge|overdue|late)\b",
    "Check procedure":    r"\b(how|procedure|process|apply|submit|steps)\b",
    "Check limits":       r"\b(limit|maximum|minimum|how many|how much)\b",
    "Check revaluation":  r"\b(revaluation|challenge|recheck)\b",
    "General enquiry":    r".*",
}


_CAMPUS_KW = [
    "college", "campus", "cmrit", "university", "student", "admission",
    "department", "principal", "faculty", "course", "semester", "hostel",
    "policy", "rule", "handbook", "identity", "card", "transport",
    "holiday", "calendar", "exam", "attendance", "scholarship", "library",
]


def _rule_based_classify(question: str) -> dict[str, Any]:
    q = question.lower()
    scores = {d: sum(q.count(kw) for kw in kws) for d, kws in _DOMAIN_KW.items()}
    best = max(scores, key=scores.get)
    category = best if scores[best] > 0 else "General"
    is_policy_related = (
        scores[best] > 0 or any(re.search(r'\b' + kw + r'\b', q) for kw in _CAMPUS_KW)
    )

    intent = "General enquiry"
    for label, pattern in _INTENT_RE.items():
        if re.search(pattern, q, re.IGNORECASE):
            intent = label
            break

    # Simple entity extraction
    pct = re.search(r'(\d{2,3})\s*%', question)
    att_pct = float(pct.group(1)) if pct else None

    sem = re.search(r'\b(\d(?:st|nd|rd|th)?\s*sem(?:ester)?)\b', question, re.I)

    stop = {"what","is","are","the","for","can","does","will","how","when",
            "where","which","who","do","a","an","my","me","i","if","it",
            "in","of","to","and","or","want","need","know","about","please","tell"}
    keywords = [w for w in re.findall(r'\b[a-z]{3,}\b', q) if w not in stop]
    normalized = " ".join(dict.fromkeys(keywords))[:200]

    # Detect genuinely ambiguous / underspecified policy questions
    clarification_required = False
    clarification_question = None
    if re.fullmatch(r"\s*(?:am i eligible|is it allowed|can i apply|what is the policy|tell me about policy)\s*\??\s*", q):
        is_policy_related = True
        clarification_required = True
        clarification_question = (
            "Which policy area are you asking about (Attendance, Examinations, "
            "Library, or Scholarships), and what specific detail do you need?"
        )
    elif is_policy_related and len(keywords) <= 1 and category in ("Attendance", "Examinations", "Library", "Scholarships"):
        clarification_required = True
        clarification_question = (
            f"Could you clarify what specific {category.lower()} rule you want to check "
            "(e.g., minimum requirement, fee/fine, deadline, or eligibility criteria)?"
        )

    return {
        "category": category,
        "is_policy_related": is_policy_related,
        "intent": f"{intent} about {category.lower()} policy",
        "entities": {
            "semester": sem.group(0).strip() if sem else None,
            "attendance_percentage": att_pct,
            "examination_type": "Semester Examination" if "semester" in q else None,
            "scholarship_category": None,
            "subject": None,
        },
        "clarification_required": clarification_required,
        "clarification_question": clarification_question,
        "normalized_query": normalized or question[:150],
    }


def _parse_llm_json(text: str, question: str) -> dict[str, Any]:
    """Extract JSON from LLM output, fall back to rule-based on failure."""
    try:
        # Find the first {...} block
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
    except Exception:
        pass
    logger.warning("LLM JSON parse failed; using rule-based fallback.")
    return _rule_based_classify(question)


# ─── Agent node ──────────────────────────────────────────────────────────────

def query_agent_node(state: dict) -> dict:
    question = state["question"]
    logger.info("[QueryAgent] Processing: %s", question[:80])

    llm = get_llm(temperature=0)

    if isinstance(llm, DemoLLM):
        data = _rule_based_classify(question)
    else:
        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Student question: {question}"),
            ]
            response = llm.invoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            data = _parse_llm_json(raw, question)
        except LLMProviderError:
            raise
        except Exception as e:
            logger.warning("LLM call failed (%s); using rule-based.", e)
            data = _rule_based_classify(question)

    entities = QueryEntities(
        semester=data["entities"].get("semester"),
        attendance_percentage=data["entities"].get("attendance_percentage"),
        examination_type=data["entities"].get("examination_type"),
        scholarship_category=data["entities"].get("scholarship_category"),
        subject=data["entities"].get("subject"),
    )

    related = data.get("is_policy_related")
    if related is None:
        related = _rule_based_classify(question)["is_policy_related"]
    elif isinstance(related, str):
        related = related.strip().lower() in ("true", "yes", "1")

    analysis = QueryAnalysis(
        original_query=question,
        category=data.get("category", "General"),
        intent=data.get("intent", "General policy query"),
        entities=entities,
        clarification_required=bool(data.get("clarification_required", False)),
        clarification_question=data.get("clarification_question"),
        normalized_query=data.get("normalized_query", question),
        is_policy_related=bool(related),
    )

    logger.info("[QueryAgent] → category=%s, intent=%s", analysis.category, analysis.intent)
    return {"query_analysis": analysis}
