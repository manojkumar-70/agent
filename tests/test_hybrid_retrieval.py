"""Unit tests for the hybrid retrieval engine and context-aware chunking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import hybrid_retriever as hr
from app.core import document_processor as dp


def _sample_corpus():
    return [
        {
            "doc_id": "lib25",
            "doc_name": "Library_Policy_2025.txt",
            "page": "2",
            "chunk_index": 1,
            "section": "2.2 Overdue Fines",
            "department": "Library",
            "doc_type": "policy",
            "academic_year": "2024-25",
            "category": "Library",
            "text": "A late return fine of Rs 5 per day is charged for overdue library books.",
        },
        {
            "doc_id": "lib25",
            "doc_name": "Library_Policy_2025.txt",
            "page": "2",
            "chunk_index": 2,
            "section": "2.2 Overdue Fines",
            "department": "Library",
            "doc_type": "policy",
            "academic_year": "2024-25",
            "category": "Library",
            "text": "Students with fines exceeding Rs 200 will have borrowing privileges suspended.",
        },
        {
            "doc_id": "dist1",
            "doc_name": "Library_Event_Notice_2025.txt",
            "page": "1",
            "chunk_index": 0,
            "section": "Book Fair",
            "department": "Library",
            "doc_type": "notice",
            "academic_year": "2024-25",
            "category": "Library",
            "text": "The library book fair displays new books and welcomes overdue returns with smiles.",
        },
        {
            "doc_id": "sch26",
            "doc_name": "Scholarship_Circular_2026.txt",
            "page": "1",
            "chunk_index": 0,
            "section": "5.1 Merit Scholarships",
            "department": "Welfare",
            "doc_type": "circular",
            "academic_year": "2025-26",
            "category": "Scholarships",
            "text": "Students with CGPA 8.5 or above qualify for the merit scholarship.",
        },
    ]


def test_expand_query_adds_synonyms():
    variants = hr.expand_query("What is the overdue library fine?")
    assert len(variants) >= 2
    combined = " ".join(variants).lower()
    assert "penalty" in combined or "late" in combined


def test_bm25_and_metadata_filtering():
    corpus = _sample_corpus()
    bm25 = hr.BM25Index(corpus)

    hits = bm25.search("merit scholarship CGPA", k=3, filters={"academic_year": "2025-26"})
    assert len(hits) == 1
    assert hits[0]["doc_name"] == "Scholarship_Circular_2026.txt"

    lib_hits = bm25.search("library fine", k=5, filters={"doc_type": "policy"})
    assert all(h["doc_type"] == "policy" for h in lib_hits)
    assert len(lib_hits) == 2


def test_reciprocal_rank_fusion_and_deduplication():
    c1 = {"doc_id": "d1", "page": "1", "text": "Minimum attendance is 75% for exams.", "relevance_score": 0.6}
    c2 = {"doc_id": "d2", "page": "1", "text": "Library fine is Rs 5 per day.", "relevance_score": 0.5}
    c1_dup = {"doc_id": "d1", "page": "1", "text": "Minimum attendance is 75% for exams.", "relevance_score": 0.7}

    fused = hr.reciprocal_rank_fusion([[c1, c2], [c2, c1]], weights=[1.0, 1.0], k_rrf=60)
    assert len(fused) == 2
    assert all("rrf_score" in item for item in fused)

    deduped = hr.deduplicate_chunks([c1, c1_dup, c2])
    assert len(deduped) == 2


def test_reranker_prefers_evidence_over_distractor():
    corpus = _sample_corpus()
    policy_chunk = corpus[0]
    distractor = corpus[2]
    reranked = hr.rerank_chunks(
        "How much is the overdue library book fine?",
        [distractor, policy_chunk],
        use_cross_encoder=False,
    )
    assert reranked[0]["doc_name"] == "Library_Policy_2025.txt"


def test_expand_neighbors_pulls_adjacent_chunk():
    corpus = _sample_corpus()
    seed = [corpus[0]]
    expanded = hr.expand_neighbors(
        seed,
        lambda doc_id: [c for c in corpus if c["doc_id"] == doc_id],
        window=1,
    )
    assert len(expanded) == 2
    assert any(c.get("is_neighbor") for c in expanded)
    assert any("Rs 200" in c["text"] for c in expanded)


def test_context_aware_chunking_preserves_sections():
    text = (
        "1.1 Attendance Rules\n"
        "Students must maintain 75% attendance in all courses.\n\n"
        "2.1 Library Fines\n"
        "Overdue books incur a fine of Rs 5 per day."
    )
    chunks = dp._chunk_text_with_sections(text)
    assert len(chunks) == 2
    assert "Attendance Rules" in chunks[0]["section"]
    assert "Library Fines" in chunks[1]["section"]


def test_hybrid_search_end_to_end():
    corpus = _sample_corpus()
    res = hr.hybrid_search(
        "How much is the overdue library fine?",
        semantic_fn=lambda q, k: [corpus[2], corpus[0]],
        all_chunks=corpus,
        k=3,
        filters={"department": "Library"},
        expand_context=True,
    )
    assert res
    assert res[0]["doc_name"] == "Library_Policy_2025.txt"
    assert any("Rs 200" in c["text"] for c in res)
