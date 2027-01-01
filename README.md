# Campus Policy Helpdesk

A production-ready, retrieval-augmented university policy assistant built with **LangGraph**, **Hybrid RAG (ChromaDB + BM25 + RRF)**, **FastAPI**, and **Streamlit**. Works **fully offline** using the extractive QA engine (no API key required) or with **Google Gemini**, **Groq**, **OpenAI**, and local **Ollama**.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (8501)"] --> G["LangGraph 4-Agent Pipeline"]
    API["FastAPI Backend (8000)"] --> G
    G --> A1["1. Query Understanding"]
    A1 --> A2["2. Policy Research (Hybrid RAG)"]
    A2 --> A3["3. Policy Review"]
    A3 --> A4["4. Independent Verification"]
    A4 -->|VERIFIED / CONFLICTING| OUT["Grounded Answer + Citations"]
    A4 -->|UNVERIFIED & retries left| ER["evidence_retrieval"] --> A4
    A4 -->|PARTIALLY_VERIFIED & retries left| COR["correction"] --> A4
    A2 --> VDB[("ChromaDB + BM25")]
    UI --> DB[("SQLite (WAL)")]
    API --> DB
```

## Key Features
- **4-Agent LangGraph Pipeline:** Query Understanding (ambiguity & clarification), Policy Research (hybrid retrieval + section/year tracking + fabricated-citation filtering), Policy Review (applicability, exceptions & conflict resolution), and Independent Verification (deterministic/LLM claim checks with bounded retries).
- **Hybrid Retrieval Engine:** ChromaDB semantic search + Okapi BM25 + query expansion + Reciprocal Rank Fusion (RRF) + deduplication + optional CrossEncoder reranking + neighboring chunk expansion.
- **Offline Extractive Mode (`LLM_PROVIDER=demo`):** Zero-API-key verbatim QA grounded strictly in retrieved document chunks with `[Offline Extractive Answer]` labeling.
- **Multi-Provider LLM Layer:** Supports `google`, `groq`, `openai`, `ollama` (native `httpx /api/chat`), and `demo` with key validation, secret redaction, error classification, exponential backoff retries, explicit fallback chains, and live connectivity testing.
- **Student Policy Eligibility Calculator:** Deterministic Python calculators for attendance, exams, recovery classes, condonation, scholarships, library fines, credits, and backlogs — thresholds extracted from indexed documents.
- **Document Management System (DMS):** Multi-file upload, SHA-256 duplicate detection, admin-gated `official_policy` scope, authority/scope/supersession precedence, text preview, reindexing, delete (file + vectors), and version history.
- **Context-Aware Conversational Memory:** SQLite sessions strictly isolated by `(user_id, session_id)` with entity carry-forward, rename/delete/export, and mandatory policy revalidation on follow-ups.
- **Support Ticket System:** Simulated internal tickets (`delivery_mode="simulated_internal"`) routed across 5 departments with student tracking and staff dashboard.
- **Production Hardening:** RBAC (`student`/`staff`/`admin`), PBKDF2-SHA256 + HMAC-SHA256 tokens, prompt-injection detection, rate limiting, upload validation & size limits, structured JSON logging with secret redaction, versioned SQLite migrations, `/health` & `/ready` probes, Docker Compose, and GitHub Actions CI.

## Quick Start (Local)

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Windows: Copy-Item .env.example .env
python -m pytest -q
streamlit run streamlit_app.py
```

Open `http://localhost:8501` and click **Index folder** in the sidebar (or upload files in the **Document Manager** tab).

### Offline Mode (Default)
Leave `LLM_PROVIDER=demo` in `.env`. No API key or external LLM service is required.

### Live LLM Provider Configuration
Set `LLM_PROVIDER` in `.env` (never commit `.env`):

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | `demo` \| `google` \| `groq` \| `openai` \| `ollama` | `demo` |
| `LLM_FALLBACK_PROVIDERS` | Optional comma-separated fallback chain (empty = fail loudly) | `""` |
| `GOOGLE_API_KEY` / `GOOGLE_MODEL` | Google Gemini credentials | `gemini-2.0-flash` |
| `GROQ_API_KEY` / `GROQ_MODEL` | Groq credentials | `llama-3.3-70b-versatile` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | OpenAI credentials | `gpt-4o-mini` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | Local Ollama endpoint | `http://localhost:11434` / `llama3` |
| `ADMIN_PASSCODE` | Passcode to unlock `official_policy` uploads in DMS | `""` |
| `AUTH_SECRET_KEY` | Signing secret for HMAC-SHA256 tokens | ephemeral CSPRNG |
| `ALLOWED_ORIGINS` | FastAPI CORS allowlist | `http://localhost:8501,http://127.0.0.1:8501` |
| `RATE_LIMIT_PER_MIN` | Per-IP API rate limit | `60` |
| `MAX_UPLOAD_MB` | Maximum upload size | `25` |
| `RRF_K`, `BM25_WEIGHT`, `SEMANTIC_WEIGHT` | Hybrid retrieval fusion settings | `60`, `1.0`, `1.0` |
| `ENABLE_RERANKER` / `RERANKER_MODEL` | Optional CrossEncoder reranking | `false` |

## FastAPI Backend Endpoints

Start with:
```bash
uvicorn app.api.routes:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (chunks + provider status) |
| `POST` | `/query` | Run 4-agent pipeline (validated + injection-checked + rate-limited) |
| `POST` | `/ingest` | Validate & index uploaded PDF/DOCX/TXT (max 25 MB, safe path) |
| `GET` | `/status` | Current indexed chunk count |
| `GET` | `/history?limit=20` | Query history (bounded 1–200) |

## Docker Compose Deployment

```bash
cp .env.example .env
docker compose up --build -d
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Backend:** `http://localhost:8000/docs`
- Persistent data (SQLite DB, ChromaDB vectorstore, uploaded docs) is mounted in the `helpdesk_data` volume at `/app/data`.

## Tests & Evaluation

```bash
python -m pytest -q
python eval/benchmark_retrieval.py
python eval/run_evaluation.py
```

CI runs automatically via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on pushes and pull requests to `main`.
