# Evaluation Report — Campus Policy Helpdesk

**Dataset size:** `105` labeled questions across 10 categories (`eval/full_benchmark.json`).  
**Live LLM comparison:** NOT RUN (no live API key configured in .env; LLM_PROVIDER=demo).  
**All figures below are directly measured by executing `eval/run_evaluation.py`.**

## Baseline vs. 4-Agent Pipeline (Actual Measured Results)

| Metric | Basic RAG Baseline | 4-Agent Pipeline (Offline Extractive) |
|---|---:|---:|
| Answer Correctness | 0.8400 | 0.7333 |
| Retrieval Precision@3 | 0.4356 | 0.5489 |
| Retrieval Recall@3 | 0.9333 | 1.0000 |
| Mean Reciprocal Rank (MRR) | 0.8622 | 0.8067 |
| Claim Verification Accuracy (conflicts + fabricated citations) | N/A | 0.3333 |
| Citation Accuracy | 0.8800 | 0.8615 |
| Hallucination Rate | 0.1067 | 0.2308 |
| Correct Refusal / Clarification Rate | 0.7333 | 0.6800 |
| Avg Response Latency (ms) | 0.30 | 146.43 |

## Visual Comparison

```mermaid
xychart-beta
    title "Baseline vs 4-Agent Pipeline (0.0 to 1.0)"
    x-axis ["Answer", "Prec@3", "Rec@3", "MRR", "Citation", "Refusal"]
    y-axis "Score" 0 --> 1
    bar [0.84, 0.4356, 0.9333, 0.8622, 0.88, 0.7333]
    bar [0.7333, 0.5489, 1.0, 0.8067, 0.8615, 0.68]
```

## Failure Cases (28 total; showing up to 15)

- `Q005` (`direct_policy`): {"id": "Q005", "type": "direct_policy", "query": "How many credits are required for undergraduate graduation?", "got": "I couldn't verify this information using the available official university documents. Please contact the concerned depar", "status": "escalated"}
- `Q025` (`direct_policy`): {"id": "Q025", "type": "direct_policy", "query": "What is the graduation credit threshold?", "got": "I couldn't verify this information using the available official university documents. Please contact the concerned depar", "status": "escalated"}
- `Q026` (`numerical`): {"id": "Q026", "type": "numerical", "query": "If I attend 60 out of 100 classes, how many consecutive classes for 75%?", "got": "I couldn't verify this information using the available official university documents. Please contact the concerned depar", "status": "escalated"}
- `Q034` (`numerical`): {"id": "Q034", "type": "numerical", "query": "If I have 140 credits out of 160 required, how many credits remain?", "got": "I couldn't verify this information using the available official university documents. Please contact the concerned depar", "status": "escalated"}
- `Q035` (`numerical`): {"id": "Q035", "type": "numerical", "query": "With 160 earned credits, do I meet graduation credits?", "got": "I couldn't verify this information using the available official university documents. Please contact the concerned depar", "status": "escalated"}
- `Q041` (`multi_document`): {"id": "Q041", "type": "multi_document", "query": "What are both the attendance requirement and hall ticket dues rule?", "got": "I couldn't verify this information using the available official university documents. Please contact the concerned depar", "status": "escalated"}
- `Q048` (`multi_document`): {"id": "Q048", "type": "multi_document", "query": "List attendance minimum and scholarship application deadline.", "got": "[Offline Extractive Answer] Merit scholarships require a minimum CGPA of 8.5 and no active backlogs. Merit scholarships ", "status": "answered"}
- `Q061` (`conflicting`): {"id": "Q061", "type": "conflicting", "query": "What is the hostel gate closing time on weekdays?", "got_status": "answered"}
- `Q062` (`conflicting`): {"id": "Q062", "type": "conflicting", "query": "When does the hostel curfew start?", "got_status": "answered"}
- `Q063` (`conflicting`): {"id": "Q063", "type": "conflicting", "query": "Is hostel gate closing 9:30 PM or 10:30 PM?", "got_status": "answered"}
- `Q064` (`conflicting`): {"id": "Q064", "type": "conflicting", "query": "Which hostel notice sets the weekday curfew?", "got_status": "answered"}
- `Q065` (`conflicting`): {"id": "Q065", "type": "conflicting", "query": "Tell me the exact hostel closing time.", "got_status": "answered"}
- `Q066` (`conflicting`): {"id": "Q066", "type": "conflicting", "query": "Hostel gate timing on Monday?", "got_status": "answered"}
- `Q067` (`conflicting`): {"id": "Q067", "type": "conflicting", "query": "What time must hostel students return on weekdays?", "got_status": "answered"}
- `Q068` (`conflicting`): {"id": "Q068", "type": "conflicting", "query": "Confirm the official hostel curfew hour.", "got_status": "answered"}

## Improvement Recommendations

1. Add live LLM benchmark run once a real `GROQ_API_KEY`, `GOOGLE_API_KEY`, or `OPENAI_API_KEY` is configured in `.env`.
2. Add explicit prompt-injection sanitization in document ingestion/retrieval so instructions embedded in untrusted uploads (e.g., `student_report`) are excluded from official policy answers.
3. Strengthen multi-document answer synthesis for questions that require combining facts from two separate documents.
4. Connect `document_manager.get_active_doc_ids()` directly inside `policy_agent.py` to exclude deleted/superseded/untrusted documents from live retrieval.
