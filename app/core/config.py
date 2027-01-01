"""Central configuration loaded from .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve .env relative to this file's project root
_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(_ROOT / ".env", override=False)

LLM_PROVIDER        = os.getenv("LLM_PROVIDER", "demo").strip().lower()
LLM_FALLBACK_PROVIDERS = [
    p.strip().lower()
    for p in os.getenv("LLM_FALLBACK_PROVIDERS", "").split(",")
    if p.strip()
]
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
LLM_MAX_RETRIES     = max(0, int(os.getenv("LLM_MAX_RETRIES", "2")))
LLM_RETRY_BASE_DELAY = max(0.0, float(os.getenv("LLM_RETRY_BASE_DELAY", "1.0")))
LLM_RETRY_MAX_DELAY  = max(0.0, float(os.getenv("LLM_RETRY_MAX_DELAY", "8.0")))

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL        = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
GOOGLE_API_KEY      = os.getenv("GOOGLE_API_KEY", "").strip()
GOOGLE_MODEL        = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash").strip()
GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL          = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
OLLAMA_BASE_URL     = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
OLLAMA_MODEL        = os.getenv("OLLAMA_MODEL", "llama3").strip()

EMBEDDING_PROVIDER  = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

DOCUMENTS_DIR       = Path(os.getenv("DOCUMENTS_DIR", "data/documents"))
VECTORSTORE_DIR     = Path(os.getenv("VECTORSTORE_DIR", "data/vectorstore"))
DB_PATH             = Path(os.getenv("DB_PATH", "data/helpdesk.db"))
ADMIN_PASSCODE      = os.getenv("ADMIN_PASSCODE", "").strip()

RETRIEVAL_K         = int(os.getenv("RETRIEVAL_K", "6"))
RETRIEVAL_TOP_K     = int(os.getenv("RETRIEVAL_TOP_K", "8"))
MAX_VERIFICATION_ATTEMPTS = int(os.getenv("MAX_VERIFICATION_ATTEMPTS", "2"))
MAX_RETRIEVAL_RETRIES = int(os.getenv("MAX_RETRIEVAL_RETRIES", "1"))
# Minimum top-chunk cosine similarity (1 - distance) for a query to be answerable.
# Off-topic/gibberish queries score ~0.12-0.29 on all-MiniLM-L6-v2; genuine policy
# questions score >=0.33 in calibration runs.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.30"))
RRF_K               = int(os.getenv("RRF_K", "60"))
BM25_WEIGHT         = float(os.getenv("BM25_WEIGHT", "1.0"))
SEMANTIC_WEIGHT     = float(os.getenv("SEMANTIC_WEIGHT", "1.0"))
MIN_HYBRID_SCORE    = float(os.getenv("MIN_HYBRID_SCORE", "0.01"))
ENABLE_RERANKER     = os.getenv("ENABLE_RERANKER", "false").strip().lower() in ("1", "true", "yes")
RERANKER_MODEL      = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
NEIGHBOR_WINDOW     = max(0, int(os.getenv("NEIGHBOR_WINDOW", "1")))
CHUNK_SIZE          = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP       = int(os.getenv("CHUNK_OVERLAP", "100"))

# Resolve relative paths from project root
if not DOCUMENTS_DIR.is_absolute():
    DOCUMENTS_DIR = _ROOT / DOCUMENTS_DIR
if not VECTORSTORE_DIR.is_absolute():
    VECTORSTORE_DIR = _ROOT / VECTORSTORE_DIR
if not DB_PATH.is_absolute():
    DB_PATH = _ROOT / DB_PATH

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
