"""
Benchmark retrieval quality using Recall@K, Precision@K, and MRR.

Run: .\.venv\Scripts\python.exe eval/benchmark_retrieval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CORPUS = [
    {
        "doc_id": "acad25",
        "doc_name": "Academic_Handbook_2025.txt",
        "page": "1",
        "department": "Academics",
        "doc_type": "handbook",
        "academic_year": "2024-25",
        "category": "Attendance",
        "section": "1.1 Attendance Requirement",
        "text": "1.1 Attendance Requirement: Students must maintain a minimum of 75% attendance in each subject to be eligible for end-semester examinations.",
    },
    {
        "doc_id": "acad25",
        "doc_name": "Academic_Handbook_2025.txt",
        "page": "2",
        "department": "Academics",
        "doc_type": "handbook",
        "academic_year": "2024-25",
        "category": "Attendance",
        "section": "1.2 Medical Condonation",
        "text": "1.2 Medical Condonation: Students with attendance between 65% and 75% due to verified medical reasons may apply for condonation through the Principal.",
    },
    {
        "doc_id": "distractor1",
        "doc_name": "Campus_Software_Report_2025.txt",
        "page": "1",
        "department": "CSE",
        "doc_type": "report",
        "academic_year": "2024-25",
        "category": "General",
        "section": "3.2 Dashboard",
        "text": "The mobile dashboard displays daily attendance percentages, library book catalogues, and exam schedules using a REST API.",
    },
    {
        "doc_id": "lib25",
        "doc_name": "Library_Policy_2025.txt",
        "page": "1",
        "department": "Library",
        "doc_type": "policy",
        "academic_year": "2024-25",
        "category": "Library",
        "section": "2.1 Borrowing Period",
        "text": "2.1 Borrowing Period: Undergraduate students may borrow up to 4 textbooks for a loan period of 14 days from the central library.",
    },
    {
        "doc_id": "lib25",
        "doc_name": "Library_Policy_2025.txt",
        "page": "2",
        "department": "Library",
        "doc_type": "policy",
        "academic_year": "2024-25",
        "category": "Library",
        "section": "2.2 Overdue Fines",
        "text": "2.2 Overdue Fines: A late return fine of Rs 5 per day is charged for each overdue library book after the due date.",
    },
    {
        "doc_id": "distractor2",
        "doc_name": "Library_Events_Notice_2025.txt",
        "page": "1",
        "department": "Library",
        "doc_type": "notice",
        "academic_year": "2024-25",
        "category": "Library",
        "section": "Book Fair",
        "text": "The annual library book fair welcomes students to browse new textbooks and attend author talks in the reading hall.",
    },
    {
        "doc_id": "exam25",
        "doc_name": "Exam_Regulations_2025.txt",
        "page": "1",
        "department": "Examinations",
        "doc_type": "regulation",
        "academic_year": "2024-25",
        "category": "Examinations",
        "section": "4.1 Supplementary Exams",
        "text": "4.1 Supplementary Exams: Students who fail in up to three subjects may appear for the supplementary examination in the next cycle.",
    },
    {
        "doc_id": "exam25",
        "doc_name": "Exam_Regulations_2025.txt",
        "page": "2",
        "department": "Examinations",
        "doc_type": "regulation",
        "academic_year": "2024-25",
        "category": "Examinations",
        "section": "4.2 Revaluation",
        "text": "4.2 Revaluation: Answer script revaluation may be requested within 7 days of result declaration by paying a fee of Rs 500 per subject.",
    },
    {
        "doc_id": "sch26",
        "doc_name": "Scholarship_Circular_2026.txt",
        "page": "1",
        "department": "Welfare",
        "doc_type": "circular",
        "academic_year": "2025-26",
        "category": "Scholarships",
        "section": "5.1 Merit Scholarships",
        "text": "5.1 Merit Scholarships: Students with a minimum CGPA of 8.5 and zero active backlogs are eligible for the annual merit scholarship.",
    },
    {
        "doc_id": "sch26",
        "doc_name": "Scholarship_Circular_2026.txt",
        "page": "2",
        "department": "Welfare",
        "doc_type": "circular",
        "academic_year": "2025-26",
        "category": "Scholarships",
        "section": "5.2 Application Deadline",
        "text": "5.2 Application Deadline: Completed scholarship applications must be submitted before 20 October 2026.",
    },
]


def _is_relevant(chunk: dict, item: dict) -> bool:
    return (
        chunk.get("doc_name") == item["relevant_doc"]
        and item["relevant_contains"].lower() in (chunk.get("text") or "").lower()
    )


def evaluate(retriever_fn: Callable[[dict, int], list[dict]], dataset: list[dict], k: int = 3) -> dict:
    recalls, precisions, rrs = [], [], []
    for item in dataset:
        hits = retriever_fn(item, k)[:k]
        rel_flags = [_is_relevant(h, item) for h in hits]
        found = 1.0 if any(rel_flags) else 0.0
        recalls.append(found)
        precisions.append(sum(1 for f in rel_flags if f) / max(len(hits), 1))
        rr = 0.0
        for rank, f in enumerate(rel_flags, start=1):
            if f:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    n = max(len(dataset), 1)
    return {
        f"Recall@{k}": round(sum(recalls) / n, 4),
        f"Precision@{k}": round(sum(precisions) / n, 4),
        "MRR": round(sum(rrs) / n, 4),
    }


def main() -> None:
    dataset = json.loads((ROOT / "eval" / "retrieval_eval.json").read_text(encoding="utf-8"))

    # Baseline: naive lexical token-count overlap (no BM25, no RRF, no query expansion, no reranking)
    def naive_retrieve(item: dict, k: int) -> list[dict]:
        q_words = set(item["query"].lower().split())
        scored = []
        for c in CORPUS:
            overlap = len(q_words & set(c["text"].lower().split()))
            scored.append((overlap, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [dict(c, relevance_score=float(s)) for s, c in scored[:k]]

    print("Baseline (naive keyword overlap, k=3):", evaluate(naive_retrieve, dataset, k=3))

    try:
        from app.core.hybrid_retriever import BM25Index, expand_query, reciprocal_rank_fusion, rerank_chunks

        bm25 = BM25Index(CORPUS)

        def hybrid_retrieve_eval(item: dict, k: int) -> list[dict]:
            variants = expand_query(item["query"])
            ranked_lists = [bm25.search(v, k=6) for v in variants]
            fused = reciprocal_rank_fusion(ranked_lists, k_rrf=60)
            reranked = rerank_chunks(item["query"], fused, use_cross_encoder=False)
            return reranked[:k]

        print("Hybrid (BM25 + expansion + RRF + rerank, k=3):", evaluate(hybrid_retrieve_eval, dataset, k=3))
    except ImportError:
        print("Hybrid retriever not yet installed.")


if __name__ == "__main__":
    main()
