# Project Audit — Campus Policy Helpdesk

**Date:** 2026-12-29  
**Scope:** Full read-through of `app/`, `streamlit_app.py`, `ingest_and_demo.py`, `requirements.txt`, `.env.example`, `.streamlit/config.toml`, `README.md`, and `tests/`, plus live verification checks in `.venv` (Python 3.11.9).  
**Constraint:** Preserve the existing LangGraph + ChromaDB + FastAPI + Streamlit architecture. Do not rebuild from scratch.

---

## Executive Summary

The core architecture is sound and clean, and the automated test suite currently passes (**56 passed, 22 warnings** in `36.26s`). However, several real defects prevent features advertised in `README.md`, `.env.example`, and the UI from working reliably:

1. **Broken/unimplemented providers:** `LLM_PROVIDER=ollama` fails to import (`ChatOllama` removed from `langchain_community.chat_models`; `langchain-ollama` not installed) and silently falls back to `DemoLLM`. `EMBEDDING_PROVIDER=openai` is ignored completely.
2. **Security gaps:** Both upload endpoints (`routes.py`, `streamlit_app.py`) write unsanitized filenames directly into `DOCUMENTS_DIR` (path traversal risk), `routes.py` uses wildcard CORS with no auth/upload size limit, and `streamlit_app.py` renders document/LLM/user strings with `unsafe_allow_html=True` without HTML escaping.
3. **Verification & confidence reliability:** Confidence is hardcoded/binary (`1.0` when deterministic checks pass, regardless of retrieval similarity), `DemoLLM` does not understand Agent 4's prompt (always triggering fallback warnings), and `MSW_MiniProject_Report.docx` is currently mixed into the same ChromaDB index as `CMRIT_Handbook_2024_25.pdf`.
4. **UX & state bugs:** Feedback buttons (`👍`/`👎`) do not persist data, sidebar query stats lag behind by one rerun, `Enter` does not submit the question, and the progress bar is a simulated `time.sleep` animation.

---

## Verification Baseline (What Was Actually Tested)

| Check | Result | Notes |
|---|---|---|
| `.\.venv\Scripts\python.exe -m pytest -q` | **PASS** — `56 passed, 22 warnings` (`36.26s`) | Warnings: deprecated FastAPI `@app.on_event("startup")` and ChromaDB `EmbeddingFunction.name()` missing. |
| Provider import probe in `.venv` | **PARTIAL FAIL** | `ChatOpenAI`: OK, `ChatGoogleGenerativeAI`: OK, `ChatGroq`: OK, `langchain_community.chat_models.ChatOllama`: **False**, `langchain_ollama`: **Not installed**. |
| Live FastAPI `TestClient` probe (`/status`, `/history`, `/query`) | **PASS (with issues)** | `/status`: `200` (`document_chunks: 216`), `/history`: `200` (`2 rows`), `/query`: `200` (`VERIFIED`, `confidence: 1.0`, mixed citations `['CMRIT_Handbook_2024_25.pdf', 'MSW_MiniProject_Report.docx']`, warning: `Verification LLM returned malformed response; using deterministic checks.`). |
| Live Streamlit browser check (`http://localhost:8501`) | **PASS (prior to latest edit)** | Confirmed `113` chunks before DOCX upload; confirmed `Queries: 0` stayed stale after submitting; confirmed `MSW_MiniProject_Report.docx` upload triggered `UNVERIFIED (0/3 claims supported)` with original hardcoded `DemoLLM`. |
| Live cloud LLM keys (`openai`, `google`, `groq`) | **NOT TESTED** | `.env` currently has `LLM_PROVIDER=demo` and placeholder keys; no real API keys are configured. |

---

## Detailed Findings

### P0 — Critical Security & Broken Core Features

#### 1. Path Traversal on File Uploads
- **Severity:** Critical
- **Affected files:**
  - `app/api/routes.py:73-79` (`dest = DOCUMENTS_DIR / file.filename`)
  - `streamlit_app.py:199-200` (`dest = DOCUMENTS_DIR / uploaded.name`)
- **Problem:** User-supplied filenames are joined directly onto `DOCUMENTS_DIR` without stripping directory components or checking that the resolved destination stays inside `DOCUMENTS_DIR`. A crafted filename such as `../../overwrite.py` can write outside `data/documents/`.
- **Proposed solution:** Sanitize with `safe_name = Path(filename).name`, validate allowed suffixes, and verify `dest.resolve().parent == DOCUMENTS_DIR.resolve()` before writing bytes.

#### 2. `LLM_PROVIDER=ollama` Is Broken (Silent Fallback to `DemoLLM`)
- **Severity:** High
- **Affected files:**
  - `app/core/llm_provider.py:250-257`
  - `requirements.txt`
- **Problem:** `from langchain_community.chat_models import ChatOllama` fails (`ChatOllama` is absent in installed `langchain-community 0.4.2`), and `langchain-ollama` is not listed in `requirements.txt`. Setting `LLM_PROVIDER=ollama` silently logs a warning and falls back to `DemoLLM`.
- **Proposed solution:** Add `langchain-ollama` to `requirements.txt`, import `from langchain_ollama import ChatOllama`, and surface an explicit error/warning in the UI when a configured provider fails to initialize.

#### 3. `EMBEDDING_PROVIDER=openai` Is Advertised But Not Implemented
- **Severity:** High
- **Affected files:**
  - `app/core/config.py:20-21`
  - `app/core/document_processor.py:26-36`
  - `.env.example:23-24`, `README.md:43`
- **Problem:** `config.py`, `.env.example`, and `README.md` claim `EMBEDDING_PROVIDER` supports `sentence-transformers` or `openai`, but `document_processor.py` never reads `EMBEDDING_PROVIDER` and unconditionally loads `SentenceTransformer(EMBEDDING_MODEL)`.
- **Proposed solution:** Either implement an OpenAI embedding function branch in `document_processor.py` (selected by `EMBEDDING_PROVIDER`) or remove/clarify the option in docs and config until implemented.

#### 4. Unescaped HTML / XSS via `unsafe_allow_html=True`
- **Severity:** High
- **Affected files:** `streamlit_app.py:226-229`, `373-381`, `410-416`, `435-443`, `471`
- **Problem:** Untrusted strings (`h["question"]`, `qa.intent`, `qa.normalized_query`, `c.doc_name`, `c.text`, `resp.reviewer_notes`, `resp.escalation_target`) are interpolated directly into raw HTML via `st.markdown(..., unsafe_allow_html=True)`. A malicious PDF/DOCX or prompt could inject HTML/JavaScript.
- **Proposed solution:** Escape all interpolated values with `html.escape(...)`, or replace raw HTML cards with native Streamlit components where possible.

#### 5. Wildcard CORS & Unrestricted FastAPI Uploads
- **Severity:** High
- **Affected files:** `app/api/routes.py:19-24`, `72-80`
- **Problem:** `CORSMiddleware` allows `allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]` with no authentication or rate limiting. `/ingest` calls `await file.read()` into memory with no max size check, and `/query` does not catch pipeline exceptions.
- **Proposed solution:** Restrict CORS origins via env var (default localhost), enforce a max upload size (e.g., 25 MB matching `.streamlit/config.toml`), validate `file.filename` non-empty and allowed MIME/extension, and wrap `run_helpdesk()` in `try/except` returning structured JSON errors.

---

### P1 — Accuracy, `DemoLLM`, Verification & Retrieval Issues

#### 6. `DemoLLM` Hardcoded Responses & Missing Agent 4 Prompt Support
- **Severity:** High
- **Affected files:** `app/core/llm_provider.py`
- **Problem:**
  - *Original behavior (fixed in Policy Agent during this session):* `DemoLLM` ignored retrieved chunks and returned hardcoded CMRIT answers for library/attendance/scholarship/exam queries, causing Verification Agent to reject real uploaded files (e.g., `MSW_MiniProject_Report.docx` → `0/3 claims supported`).
  - *Remaining issues:*
    - `DemoLLM` does not recognize Agent 4's `VERIFY_SYSTEM` prompt at all, returning `"Demo mode: unable to identify agent type from prompt."` and logging `Verification LLM returned malformed response; using deterministic checks.` on **every** demo query.
    - `DemoLLM`'s Query Agent omits `is_policy_related` in its JSON output and leaves `entities: {}` empty for most categories.
    - `DemoLLM._respond()` routes agents by fragile substring checks (`"source passages"`, `"draft answer"`, `"verdict"`).
    - Extractive output in `DemoLLM` can still include fragmented PDF sentences (e.g., `"A minimum of 75 % of Attendance is. End Semester Examinations."` observed in the live `/query` probe).
- **Proposed solution:** Add an explicit `is_verification_agent` branch (or skip LLM invocation in `verification_agent.py` when `LLM_PROVIDER == "demo"`), include `is_policy_related` and extracted entities from `_rule_based_classify()` in `DemoLLM`'s Query Agent, and improve PDF line-break joining before sentence splitting.

#### 7. Inflated / Uncalibrated Confidence Scores
- **Severity:** High
- **Affected files:** `app/agents/verification_agent.py:636-645`, `app/core/llm_provider.py:80-104`
- **Problem:**
  - `verify_answer()` sets `confidence = 1.0` whenever all extracted claims pass the threshold — even when chunk cosine similarity is low (`~0.35–0.45`) or when running in offline `demo` mode with fragmented extractive output (observed live in `/query`).
  - `DemoLLM` Review Agent returns hardcoded `0.82` / `0.68` / `0.0` with no grounding in retrieval scores.
- **Proposed solution:** Compute confidence as a calibrated combination of claim support ratio, average/top retrieval similarity score, and whether verification used a live LLM vs heuristic fallback (e.g., cap heuristic confidence or expose a separate `verification_method` field).

#### 8. Mixed/Polluted ChromaDB Index & No Stale-Chunk Cleanup
- **Severity:** High
- **Affected files:** `app/core/document_processor.py:288-323`, `data/documents/`
- **Problem:**
  - `ingest_document()` calls `collection.upsert()` with IDs `{doc_id}_p{page}_c{idx}`. Re-uploading a shorter version or deleting a file from `data/documents/` leaves orphaned old chunks in ChromaDB forever.
  - Currently `data/documents/` contains both `CMRIT_Handbook_2024_25.pdf` and `MSW_MiniProject_Report.docx` (`216` total chunks), so campus policy questions cite passages from the unrelated mini-project report.
- **Proposed solution:** Delete existing chunks for `doc_id` (`collection.delete(where={"doc_id": doc_id})`) before re-ingesting that document; add a UI/API action to remove documents and clear/rebuild the vectorstore.

#### 9. DOCX Tables/Headers Missed & `.doc` Files Unsupported
- **Severity:** Medium
- **Affected files:** `app/core/document_processor.py:234-251`, `320`, `app/api/routes.py:75`
- **Problem:** `extract_text_docx()` only iterates `doc.paragraphs` (skipping tables, headers, and footers) and always sets `page: None`. Both `document_processor.py` and `routes.py` accept `.doc` extensions, but `python-docx` cannot read legacy binary `.doc` files.
- **Proposed solution:** Extract table cell text in `extract_text_docx()`, and either reject `.doc` with a clear error message or convert `.doc` explicitly before extraction.

#### 10. Brittle Conflict Detection & Short-Claim Verification Blind Spot
- **Severity:** Medium
- **Affected files:** `app/agents/policy_agent.py:40-45`, `68-75`; `app/agents/verification_agent.py:371`
- **Problem:**
  - `_CONFLICT_PATTERNS` only checks 4 hardcoded regexes (`attendance_min`, `library_fine`, `loan_period`, `condonation_limit`) and keeps only the first match per document (`if doc not in docs:`), ignoring multiple values inside the same document.
  - `_heuristic_claims()` skips sentences shorter than `18` characters (`len(sentence) < 18`), so short factual rules like `"Fine is Rs 5."` are never verified.
- **Proposed solution:** Lower the length threshold when a sentence contains digits/currency/`%`, and inspect all metric occurrences per document rather than stopping at the first match.

#### 11. Contradictory Agent Outputs on Fallback
- **Severity:** Medium (partially fixed)
- **Affected files:** `app/agents/verification_agent.py:691-695`
- **Problem:** Previously, when Agent 4 rejected an answer and returned `ESCALATED (0%)` with `SAFE_FALLBACK`, Agent 3's card still displayed `"All key claims are supported by the retrieved document passages."`
- **Status:** Fixed in `_apply_unverified()` during this session (`response.reviewer_notes = notes`), verified by existing `pytest` suite (`56 passed`). Still recommend exposing separate `review_notes` vs `verification_override_note` fields in `ReviewedResponse` for full auditability.

---

### P2 — Frontend / Backend Integration, UX & Code Quality

#### 12. Streamlit Bypasses FastAPI Backend
- **Severity:** Medium
- **Affected files:** `streamlit_app.py:13-16`, `app/api/routes.py`
- **Problem:** `streamlit_app.py` imports and invokes `run_helpdesk()`, `document_processor`, and `database` directly. `app/api/routes.py` is unused by the UI, so the two entry points can diverge in behavior (e.g., error handling, validation, logging). Note that Streamlit Cloud deployment (`docs/superpowers/specs/2026-12-27-streamlit-deployment-design.md`) intentionally runs standalone, so direct imports are fine there — just document the choice or add an optional `API_BASE_URL` mode.

#### 13. Stale Sidebar Stats After Clicking `Ask →`
- **Severity:** Medium
- **Affected files:** `streamlit_app.py:164-172`, `223`, `337`
- **Problem:** The sidebar queries `get_history()` and renders `Queries` / `Recent` **before** `save_query()` runs for the current submission, so the counter and recent list lag by one rerun (observed live in the browser).
- **Proposed solution:** Render sidebar stats after `save_query()`, or trigger a rerun storing the latest response in `st.session_state`.

#### 14. Pressing `Enter` Does Not Submit Questions
- **Severity:** Low–Medium
- **Affected files:** `streamlit_app.py:278-286`
- **Problem:** `st.text_input` is not wrapped in `st.form`, so pressing `Enter` only updates session state without clicking `Ask →`.
- **Proposed solution:** Wrap the question input and submit button in `st.form("ask_form", clear_on_submit=False)` with `st.form_submit_button("Ask →")`.

#### 15. Non-Functional / Cosmetic Features (Appear Functional But Do Nothing)
- **Severity:** Medium
- **Affected files:**
  - `streamlit_app.py:573-580`: **Feedback buttons (`👍 Yes` / `👎 No`)** only call `st.toast(...)`; no feedback is saved to SQLite or logged.
  - `streamlit_app.py:307-317`: **Progress bar** sleeps `0.3s + 0.2s + 0.3s` and advances to `80%` *before* calling `run_helpdesk()`.
  - `streamlit_app.py:155-156`: **`st.session_state.active_tab`** is initialized and never used.
  - `streamlit_app.py:696`: **About tab** hardcodes `"Groq LLM"` regardless of the active `LLM_PROVIDER`.
  - `app/agents/graph.py:67-71`: **`_graph = None` singleton** is declared but `get_graph()` calls `build_graph()` on every query.
- **Proposed solution:** Persist thumbs-up/down feedback in SQLite (`query_feedback` table or columns on `query_history`), remove fake sleeps, display active `LLM_PROVIDER` dynamically in the About tab, remove unused `active_tab`, and cache `_graph` in `get_graph()`.

#### 16. Silent Error Swallowing & Scaling Limits
- **Severity:** Medium
- **Affected files:**
  - `app/core/database.py:68-69`: bare `except Exception: return []`
  - `app/core/document_processor.py:363-364`: `document_count()` swallows all exceptions and returns `0`
  - `streamlit_app.py:642`: bare `except Exception: pass`
  - `streamlit_app.py:164`: `total_q = len(get_history(1000))` caps query count at `1000`
- **Proposed solution:** Log swallowed exceptions with `logger.exception(...)`, add `count_queries()` using SQL `SELECT COUNT(*) FROM query_history`, and enable SQLite `PRAGMA journal_mode=WAL` for safer concurrent access.

#### 17. Deprecation Warnings & Outdated Model Default
- **Severity:** Low
- **Affected files:**
  - `app/api/routes.py:27`: `@app.on_event("startup")` → migrate to FastAPI `lifespan`.
  - `app/api/routes.py:64`: `c.dict()` → `c.model_dump()`.
  - `app/core/document_processor.py:26`: `LocalEmbeddingFunction` missing `name()` (causes ChromaDB deprecation warnings).
  - `app/core/config.py:14`, `.env.example:12`: `GOOGLE_MODEL=gemini-1.5-flash` may be deprecated/unavailable on newer Gemini API keys — update default or document current model IDs.

---

## Prioritized Implementation Roadmap

| Priority | Action | Affected Files | Effort |
|---|---|---|---|
| **P0** | Sanitize upload filenames + enforce path containment & FastAPI size limit | `app/api/routes.py`, `streamlit_app.py` | Small |
| **P0** | Escape HTML in `unsafe_allow_html=True` renders (or replace with native widgets) | `streamlit_app.py` | Small |
| **P0** | Restrict CORS via env var & handle pipeline errors cleanly in FastAPI | `app/api/routes.py` | Small |
| **P1** | Fix Ollama integration (`langchain-ollama`) & resolve `EMBEDDING_PROVIDER` mismatch | `app/core/llm_provider.py`, `app/core/document_processor.py`, `requirements.txt` | Small–Medium |
| **P1** | Add chunk cleanup before upsert + document delete/reset control in UI/API | `app/core/document_processor.py`, `streamlit_app.py`, `app/api/routes.py` | Medium |
| **P1** | Clean up `DemoLLM` Agent 4 handling, Query Agent fields, and PDF sentence joining | `app/core/llm_provider.py`, `app/agents/verification_agent.py` | Medium |
| **P1** | Calibrate confidence score (combine claim ratio + retrieval score + verification method) | `app/agents/verification_agent.py`, `app/core/llm_provider.py` | Medium |
| **P2** | Fix stale sidebar stats, wrap question input in `st.form`, remove fake `time.sleep`, persist feedback | `streamlit_app.py`, `app/core/database.py` | Small–Medium |
| **P2** | Extract DOCX tables, reject/handle `.doc`, widen conflict regexes & short numeric claim checks | `app/core/document_processor.py`, `app/agents/policy_agent.py`, `app/agents/verification_agent.py` | Medium |
| **P2** | Cache compiled LangGraph in `get_graph()`, migrate FastAPI `lifespan`, `model_dump()`, add `EmbeddingFunction.name()`, add `COUNT(*)` query | `app/agents/graph.py`, `app/api/routes.py`, `app/core/document_processor.py`, `app/core/database.py` | Small |
