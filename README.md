# Campus Policy Helpdesk

> [![Streamlit App](https://img.shields.io/badge/Live_App-quadquery.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://quadquery.streamlit.app/)

A retrieval-augmented helpdesk that answers questions about college policies
(attendance, examinations, library, hostel, fees, scholarships) straight from the
official handbook and circulars. A three-agent pipeline — **query → policy → review** —
retrieves evidence, drafts an answer, and checks it for conflicts or unsupported
claims before anything is released.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env      # then edit providers/keys
streamlit run streamlit_app.py
```

On first launch open the sidebar and click **Index folder** to build the vector
store from `data/documents/`.

### Tests

```bash
python -m pytest -q
```

## Configuration

Set in `.env` (local) or Streamlit Cloud → **Settings → Secrets** (hosted). Root-level
secrets are exposed as environment variables, so `app/core/config.py` reads either.

| Key | Purpose |
|-----|---------|
| `LLM_PROVIDER` | `demo` \| `openai` \| `google` \| `groq` \| `ollama` — `demo` needs no key |
| `GROQ_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` | provider credentials |
| `EMBEDDING_PROVIDER` | `sentence-transformers` (default, local) or `openai` |
| `RETRIEVAL_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | retrieval tuning |

## Layout

```
app/agents/    query, policy and review agents + LangGraph orchestration
app/core/      config, LLM providers, document processing, SQLite history
app/api/       FastAPI routes
streamlit_app.py   hosted UI (Streamlit Community Cloud)
ingest_and_demo.py CLI ingestion + demo queries
data/documents source PDFs (the index itself is gitignored)
tests/         pipeline tests
```

## Deployment

`quadquery.streamlit.app` is a Streamlit Community Cloud app that deploys automatically
from `main`. It installs `requirements.txt`, so that file must stay installable on
Streamlit's free tier — it already carries `chromadb` and `sentence-transformers`
(torch), which is why the build is slow. Theme and server settings live in
`.streamlit/config.toml`.
