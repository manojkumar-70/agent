# Streamlit deployment design — quadquery.streamlit.app

**Date:** 2026-12-27 · **Status:** approved (approach 1, chosen by partner)

## Intent

Keep the existing Streamlit Community Cloud deployment (`https://quadquery.streamlit.app/`)
hosting this repository, with this project's code replacing the previous implementation.
Streamlit Cloud auto-deploys from `main`, so the deployment change is delivered by the push.

## Goals

- Live app runs the restructured `streamlit_app.py` + `app/` package.
- Hosted build installs everything the app imports at module load.
- Theme/server settings from the previous deployment are preserved.

## Non-goals

- No refactor of the embedding/store layer to shrink the hosted build (approach 2, rejected:
  `document_processor.py` hard-wires `sentence-transformers` and imports `chromadb` at
  top level; lightening it means porting the old hashed-embedding/in-memory architecture).
- No move to Docker/FastAPI hosting (approach 3, rejected: partner wants the same deployment).
- No change to Streamlit Cloud dashboard settings (branch, Python version, secrets) —
  partner-managed, invisible to this repo.

## Approaches considered

| # | Approach | Trade-off | Choice |
|---|----------|-----------|--------|
| 1 | Push as-is + fix deploy-blocking gaps | Streamlit installs chromadb + torch (~2 GB): slower build, some timeout risk. Zero code changes. | **Chosen** |
| 2 | Slim hosted requirements | Needs an embedding/store refactor. | Rejected |
| 3 | Redeploy via Docker elsewhere | Abandons quadquery.streamlit.app. | Rejected |

## What gets built

1. **`requirements.txt`** — add `langchain-groq>=0.3.0`. It is installed locally but absent
   from the file; with `LLM_PROVIDER=groq` the hosted app would die on
   `from langchain_groq import ChatGroq`.
2. **`.streamlit/config.toml`** — restored verbatim from the previous `main`
   (theme, `headless`, `maxUploadSize = 25`, telemetry off).
3. **`README.md`** — new, short; carries the `quadquery.streamlit.app` badge and run/secrets
   instructions. The old 451-line README documents code that no longer exists.
4. **Commit + force push** to `main`, replacing the previous history (partner's explicit choice).

## Constraints / partner-managed

- Streamlit Cloud secrets must supply `LLM_PROVIDER=groq` and `GROQ_API_KEY`
  (root-level secrets are exposed as env vars, so `app/core/config.py`'s `os.getenv` reads them).
- The app does not index on startup: first visitor sees "No documents indexed yet" until
  *Index folder* is clicked. Auto-index was offered and not requested — left unchanged.
- `data/vectorstore/` and `data/helpdesk.db` are gitignored; the hosted app builds its index
  from the committed `data/documents/*.pdf` at first manual index.
