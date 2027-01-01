"""
Executes the 105-question evaluation comparing:
  1) Basic RAG Baseline (naive word-overlap retrieval, no verification)
  2) 4-Agent Pipeline (Hybrid BM25+RRF+rerank + extractive QA + deterministic verification + ambiguity/conflict handling)

Outputs actual measured results to eval/evaluation_results.json and EVALUATION_REPORT.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agents.graph import run_helpdesk
from app.agents.verification_agent import verify_answer
from app.core import llm_provider as lp
from app.core.extractive_qa import generate_extractive_answer
from app.core.hybrid_retriever import BM25Index, expand_query, reciprocal_rank_fusion, rerank_chunks
from app.core.models import DocumentChunk, VerificationStatus


def _naive_retrieve(query: str, corpus: list[dict], k: int = 3) -> list[dict]:
    qw = set(query.lower().split())
    scored = []
    for c in corpus:
        ov = len(qw & set(c["text"].lower().split()))
        scored.append((ov, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [dict(c, relevance_score=float(s)) for s, c in scored[:k]]


def _hybrid_retrieve(query: str, bm25: BM25Index, k: int = 3) -> list[dict]:
    variants = expand_query(query)
    lists = [bm25.search(v, k=6) for v in variants]
    fused = reciprocal_rank_fusion(lists, k_rrf=60)
    return rerank_chunks(query, fused, use_cross_encoder=False)[:k]


def _run_suite(corpus: list[dict], questions: list[dict]) -> dict[str, Any]:
    bm25 = BM25Index(corpus)
    lp.LLM_PROVIDER = "demo"

    # Patch retrieval inside policy_agent to evaluate cleanly on the controlled corpus
    import app.agents.policy_agent as pa

    orig_ret = pa.retrieve
    orig_kw = pa.keyword_retrieve

    def _patched_ret(q: str, k: int = 6):
        hits = _hybrid_retrieve(q, bm25, k=k)
        # Ensure offline-relevance threshold compatibility for matched BM25 docs
        out = []
        for h in hits:
            copy = dict(h)
            copy["relevance_score"] = max(0.35, min(0.95, float(h.get("rrf_score", 0.0)) * 12.0 + 0.35))
            out.append(copy)
        return out

    pa.retrieve = _patched_ret
    pa.keyword_retrieve = lambda q, k=6: _patched_ret(q, k=k)

    base_metrics = {"p3": [], "r3": [], "mrr": [], "ans_ok": [], "cit_ok": [], "halluc": [], "refuse_ok": [], "lat_ms": []}
    ag_metrics = {"p3": [], "r3": [], "mrr": [], "ans_ok": [], "cit_ok": [], "halluc": [], "refuse_ok": [], "lat_ms": [], "ver_ok": []}
    failures: list[dict[str, Any]] = []

    try:
        for item in questions:
            q = item["query"]
            qtype = item["type"]
            exp_doc = item["expected_doc"]
            exp_sub = item["expected_contains"].lower()

            # ── Baseline ──────────────────────────────────────────────────
            t0 = time.monotonic()
            b_hits = _naive_retrieve(q, corpus, k=3)
            b_ext = generate_extractive_answer(q, b_hits, use_embeddings=False)
            base_metrics["lat_ms"].append((time.monotonic() - t0) * 1000.0)

            if exp_doc and qtype not in ("ambiguous", "no_evidence", "off_topic", "fabricated_citation"):
                rel = [h["doc_name"] == exp_doc for h in b_hits]
                base_metrics["r3"].append(1.0 if any(rel) else 0.0)
                base_metrics["p3"].append(sum(rel) / max(len(b_hits), 1))
                base_metrics["mrr"].append(next((1.0 / (i + 1) for i, f in enumerate(rel) if f), 0.0))
                ans_ok = bool(exp_sub and exp_sub in b_ext["answer"].lower())
                base_metrics["ans_ok"].append(1.0 if ans_ok else 0.0)
                base_metrics["cit_ok"].append(1.0 if any(exp_doc in c for c in b_ext["citations"]) else 0.0)
                base_metrics["halluc"].append(1.0 if ("fake_policy_999" in b_ext["answer"].lower()) else 0.0)
            if item["expect_refusal"]:
                base_metrics["refuse_ok"].append(1.0 if not b_ext["sufficient_evidence"] else 0.0)

            # ── 4-Agent Pipeline ──────────────────────────────────────────
            if qtype == "fabricated_citation":
                doc_chunks = [
                    DocumentChunk(
                        doc_id=c["doc_id"], doc_name=c["doc_name"],
                        page=int(c["page"]) if str(c["page"]).isdigit() else None,
                        text=c["text"], relevance_score=0.8,
                    )
                    for c in corpus[:3]
                ]
                t1 = time.monotonic()
                vr = verify_answer("Minimum attendance is 75%.", [item["fabricated_citation"]], doc_chunks)
                ag_metrics["lat_ms"].append((time.monotonic() - t1) * 1000.0)
                caught = bool(vr.fabricated_citations)
                ag_metrics["ver_ok"].append(1.0 if caught else 0.0)
                if not caught:
                    failures.append({"id": item["id"], "type": qtype, "reason": "Missed fabricated citation"})
                continue

            t1 = time.monotonic()
            h_hits = _hybrid_retrieve(q, bm25, k=3)
            state = run_helpdesk(q)
            ag_metrics["lat_ms"].append((time.monotonic() - t1) * 1000.0)
            resp = state["response"]
            ver = resp.verification

            if exp_doc and qtype not in ("ambiguous", "no_evidence", "off_topic"):
                rel = [h["doc_name"] == exp_doc for h in h_hits]
                ag_metrics["r3"].append(1.0 if any(rel) else 0.0)
                ag_metrics["p3"].append(sum(rel) / max(len(h_hits), 1))
                ag_metrics["mrr"].append(next((1.0 / (i + 1) for i, f in enumerate(rel) if f), 0.0))

                if qtype == "conflicting":
                    ok = resp.status == "conflict" or (ver and ver.status == VerificationStatus.CONFLICTING)
                    ag_metrics["ans_ok"].append(1.0 if ok else 0.0)
                    ag_metrics["ver_ok"].append(1.0 if ok else 0.0)
                    if not ok:
                        failures.append({"id": item["id"], "type": qtype, "query": q, "got_status": resp.status})
                else:
                    ans_ok = bool(exp_sub and exp_sub in resp.final_answer.lower())
                    ag_metrics["ans_ok"].append(1.0 if ans_ok else 0.0)
                    ag_metrics["cit_ok"].append(1.0 if any(exp_doc in c for c in resp.citations) else 0.0)
                    halluc = "fake_policy_999" in resp.final_answer.lower() or "0%" in resp.final_answer
                    ag_metrics["halluc"].append(1.0 if halluc else 0.0)
                    if not ans_ok:
                        failures.append({"id": item["id"], "type": qtype, "query": q, "got": resp.final_answer[:120], "status": resp.status})
            elif item["expect_clarify"]:
                ok = resp.status == "needs_clarification"
                ag_metrics["refuse_ok"].append(1.0 if ok else 0.0)
                if not ok:
                    failures.append({"id": item["id"], "type": qtype, "query": q, "got_status": resp.status})
            elif item["expect_refusal"]:
                ok = resp.status == "escalated" or (ver and ver.fallback_used)
                ag_metrics["refuse_ok"].append(1.0 if ok else 0.0)
                if not ok:
                    failures.append({"id": item["id"], "type": qtype, "query": q, "got_status": resp.status})
    finally:
        pa.retrieve = orig_ret
        pa.keyword_retrieve = orig_kw

    def _avg(lst: list[float]) -> float:
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    summary = {
        "total_questions": len(questions),
        "baseline": {
            "answer_correctness": _avg(base_metrics["ans_ok"]),
            "precision_at_3": _avg(base_metrics["p3"]),
            "recall_at_3": _avg(base_metrics["r3"]),
            "mrr": _avg(base_metrics["mrr"]),
            "citation_accuracy": _avg(base_metrics["cit_ok"]),
            "hallucination_rate": _avg(base_metrics["halluc"]),
            "correct_refusal_rate": _avg(base_metrics["refuse_ok"]),
            "avg_latency_ms": round(_avg(base_metrics["lat_ms"]), 2),
        },
        "four_agent_offline": {
            "answer_correctness": _avg(ag_metrics["ans_ok"]),
            "precision_at_3": _avg(ag_metrics["p3"]),
            "recall_at_3": _avg(ag_metrics["r3"]),
            "mrr": _avg(ag_metrics["mrr"]),
            "claim_verification_accuracy": _avg(ag_metrics["ver_ok"]),
            "citation_accuracy": _avg(ag_metrics["cit_ok"]),
            "hallucination_rate": _avg(ag_metrics["halluc"]),
            "correct_refusal_rate": _avg(ag_metrics["refuse_ok"]),
            "avg_latency_ms": round(_avg(ag_metrics["lat_ms"]), 2),
        },
        "live_llm_status": "NOT RUN (no live API key configured in .env; LLM_PROVIDER=demo)",
        "failure_count": len(failures),
        "sample_failures": failures[:15],
    }
    return summary


def _write_report(res: dict[str, Any]) -> None:
    b = res["baseline"]
    a = res["four_agent_offline"]
    lines = [
        "# Evaluation Report — Campus Policy Helpdesk",
        "",
        f"**Dataset size:** `{res['total_questions']}` labeled questions across 10 categories (`eval/full_benchmark.json`).  ",
        f"**Live LLM comparison:** {res['live_llm_status']}.  ",
        "**All figures below are directly measured by executing `eval/run_evaluation.py`.**",
        "",
        "## Baseline vs. 4-Agent Pipeline (Actual Measured Results)",
        "",
        "| Metric | Basic RAG Baseline | 4-Agent Pipeline (Offline Extractive) |",
        "|---|---:|---:|",
        f"| Answer Correctness | {b['answer_correctness']:.4f} | {a['answer_correctness']:.4f} |",
        f"| Retrieval Precision@3 | {b['precision_at_3']:.4f} | {a['precision_at_3']:.4f} |",
        f"| Retrieval Recall@3 | {b['recall_at_3']:.4f} | {a['recall_at_3']:.4f} |",
        f"| Mean Reciprocal Rank (MRR) | {b['mrr']:.4f} | {a['mrr']:.4f} |",
        f"| Claim Verification Accuracy (conflicts + fabricated citations) | N/A | {a['claim_verification_accuracy']:.4f} |",
        f"| Citation Accuracy | {b['citation_accuracy']:.4f} | {a['citation_accuracy']:.4f} |",
        f"| Hallucination Rate | {b['hallucination_rate']:.4f} | {a['hallucination_rate']:.4f} |",
        f"| Correct Refusal / Clarification Rate | {b['correct_refusal_rate']:.4f} | {a['correct_refusal_rate']:.4f} |",
        f"| Avg Response Latency (ms) | {b['avg_latency_ms']:.2f} | {a['avg_latency_ms']:.2f} |",
        "",
        "## Visual Comparison",
        "",
        "```mermaid",
        "xychart-beta",
        '    title "Baseline vs 4-Agent Pipeline (0.0 to 1.0)"',
        '    x-axis ["Answer", "Prec@3", "Rec@3", "MRR", "Citation", "Refusal"]',
        '    y-axis "Score" 0 --> 1',
        f"    bar [{b['answer_correctness']}, {b['precision_at_3']}, {b['recall_at_3']}, {b['mrr']}, {b['citation_accuracy']}, {b['correct_refusal_rate']}]",
        f"    bar [{a['answer_correctness']}, {a['precision_at_3']}, {a['recall_at_3']}, {a['mrr']}, {a['citation_accuracy']}, {a['correct_refusal_rate']}]",
        "```",
        "",
        f"## Failure Cases ({res['failure_count']} total; showing up to 15)",
        "",
    ]
    if not res["sample_failures"]:
        lines.append("No failures recorded.")
    else:
        for f in res["sample_failures"]:
            lines.append(f"- `{f['id']}` (`{f['type']}`): {json.dumps(f)}")
    lines.extend([
        "",
        "## Improvement Recommendations",
        "",
        "1. Add live LLM benchmark run once a real `GROQ_API_KEY`, `GOOGLE_API_KEY`, or `OPENAI_API_KEY` is configured in `.env`.",
        "2. Add explicit prompt-injection sanitization in document ingestion/retrieval so instructions embedded in untrusted uploads (e.g., `student_report`) are excluded from official policy answers.",
        "3. Strengthen multi-document answer synthesis for questions that require combining facts from two separate documents.",
        "4. Connect `document_manager.get_active_doc_ids()` directly inside `policy_agent.py` to exclude deleted/superseded/untrusted documents from live retrieval.",
        "",
    ])
    (ROOT / "EVALUATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    corpus = json.loads((ROOT / "eval" / "test_corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "eval" / "full_benchmark.json").read_text(encoding="utf-8"))
    results = _run_suite(corpus, questions)
    (ROOT / "eval" / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_report(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
