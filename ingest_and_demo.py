"""
CLI demo: ingest documents then run the five demonstration scenarios.
Run: python ingest_and_demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import logging
logging.basicConfig(level=logging.WARNING)

from app.core.document_processor import ingest_all_documents, document_count
from app.core.database import init_db
from app.agents.graph import run_helpdesk

SEP = "=" * 72

SCENARIOS = [
    ("Normal attendance query",
     "What is the minimum attendance required to sit for the semester examination?"),
    ("Scholarship eligibility",
     "What is the merit scholarship amount and what are the eligibility criteria?"),
    ("Library fine – conflict demo",
     "How much is the fine for returning a library book late?"),
    ("Examination – supplementary exam",
     "Can I appear in a supplementary examination if I fail in two subjects?"),
    ("Unanswerable / escalation",
     "What is the procedure to get a duplicate identity card?"),
]


def _g(obj, attr, default=""):
    """Get attribute (Pydantic) or dict key safely."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(attr, default)
    return getattr(obj, attr, default)


def show(state: dict) -> None:
    # LangGraph final state only carries the last-node output key.
    # All prior data is nested inside response.policy_draft.query_analysis.
    resp = state.get("response")
    if resp is None:
        print("  ⚠  No response from pipeline.")
        return

    pd = _g(resp, "policy_draft")
    qa = _g(pd,   "query_analysis") if pd else None

    # ── Agent 1 ───────────────────────────────────────────────────────────
    print("\n[AGENT 1 – QUERY AGENT]")
    if qa:
        print(f"  Category  : {_g(qa,'category')}")
        print(f"  Intent    : {_g(qa,'intent')}")
        print(f"  Norm query: {str(_g(qa,'normalized_query'))[:90]}")
        pct = _g(_g(qa,'entities'), 'attendance_percentage')
        if pct:
            print(f"  Detected %: {pct}%")
    else:
        print("  (unavailable)")

    # ── Agent 2 ───────────────────────────────────────────────────────────
    print("\n[AGENT 2 – POLICY AGENT]")
    if pd:
        chunks    = _g(pd, 'retrieved_chunks') or []
        conflicts = _g(pd, 'conflicts') or []
        print(f"  Chunks retrieved : {len(chunks)}")
        print(f"  Answerable       : {_g(pd, 'is_answerable')}")
        print(f"  Conflict found   : {_g(pd, 'has_conflict')}")
        for cf in conflicts:
            print(f"    ⚠  {_g(cf,'description')}")
        for c in list(chunks)[:3]:
            score = _g(c, 'relevance_score') or 0.0
            doc   = _g(c, 'doc_name') or 'unknown'
            page  = _g(c, 'page') or '?'
            text  = str(_g(c, 'text') or '')[:110]
            print(f"    • [{float(score):.2f}] {doc} p.{page} – {text}…")
    else:
        print("  (unavailable)")

    # ── Agent 3 ───────────────────────────────────────────────────────────
    print("\n[AGENT 3 – REVIEW AGENT]")
    status = str(_g(resp, 'status') or 'unknown').upper()
    conf   = float(_g(resp, 'confidence') or 0)
    notes  = str(_g(resp, 'reviewer_notes') or '')[:140]
    target = _g(resp, 'escalation_target')
    icon   = {"ANSWERED":"✅","CONFLICT":"⚠️","ESCALATED":"🔴","NEEDS_CLARIFICATION":"💬"}.get(status,"❓")
    print(f"  Status     : {icon} {status}")
    print(f"  Confidence : {conf:.0%}")
    if notes:
        print(f"  Notes      : {notes}")
    if target:
        print(f"  Escalate → : {target}")

    # ── Final answer ──────────────────────────────────────────────────────
    print("\n[FINAL ANSWER]")
    for line in str(_g(resp,'final_answer') or '').strip().split("\n"):
        print(f"  {line}")
    print()


def main() -> None:
    init_db()

    print("Indexing documents…")
    results = ingest_all_documents()
    for fname, n in results.items():
        print(f"  ✓ {fname}: {n} chunks")
    print(f"  Total chunks in DB: {document_count()}")

    if document_count() == 0:
        print("\n⚠  No documents indexed.")
        print("  Place PDF/DOCX/TXT files in data/documents/ and retry.")
        return

    for title, question in SCENARIOS:
        print(f"\n{SEP}")
        print(f"SCENARIO : {title}")
        print(f"QUESTION : {question}")
        print(SEP)
        state = run_helpdesk(question)
        show(state)


if __name__ == "__main__":
    main()
