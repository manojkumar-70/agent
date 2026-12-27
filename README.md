# Campus Policy Helpdesk

> [![Streamlit App](https://img.shields.io/badge/Live_App-quadquery.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://quadquery.streamlit.app/)

A retrieval-augmented helpdesk that answers questions about college policies
(attendance, examinations, library, hostel, fees, scholarships) straight from the
official handbook and circulars. A four-agent pipeline — **query → policy → review →
verification** — retrieves evidence, drafts an answer, and independently verifies every
claim and citation against the retrieved sources. Unsupported claims are removed or the
answer is replaced with a safe fallback. When verification hits an evidence gap, retrieval
is expanded once using the unsupported claim terms and the answer is re-verified before
falling back. Conflicts between documents are resolved by effective/publication date
(newer document supersedes older); only unresolved conflicts are escalated for human
review. The deterministic fallback verifier combines stemmed lexical overlap with local
sentence-embedding similarity plus exact numeric and negation/polarity checks.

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
| `RETRIEVAL_K`, `RETRIEVAL_TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | retrieval tuning |
| `MAX_VERIFICATION_ATTEMPTS` | correction rounds before the safe fallback (default `2`) |
| `MAX_RETRIEVAL_RETRIES` | expanded-retrieval retries on verification gaps (default `1`) |

## Layout

```
app/agents/    query, policy, review and verification agents + LangGraph orchestration
app/core/      config, LLM providers, document processing, SQLite history
app/api/       FastAPI routes
streamlit_app.py   hosted UI (Streamlit Community Cloud)
ingest_and_demo.py CLI ingestion + demo queries
data/documents source PDFs (the index itself is gitignored)
tests/         pipeline, verification, API and UI tests
```

## Deployment

`quadquery.streamlit.app` is a Streamlit Community Cloud app that deploys automatically
from `main`. It installs `requirements.txt`, so that file must stay installable on
Streamlit's free tier — it already carries `chromadb` and `sentence-transformers`
(torch), which is why the build is slow. Theme and server settings live in
`.streamlit/config.toml`.
