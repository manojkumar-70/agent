"""Central configuration loaded from .env."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve .env relative to this file's project root
_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(_ROOT / ".env", override=False)

LLM_PROVIDER       = os.getenv("LLM_PROVIDER", "demo").lower()
OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL        = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GOOGLE_API_KEY      = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_MODEL        = os.getenv("GOOGLE_MODEL", "gemini-1.5-flash")
GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL          = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_BASE_URL     = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL        = os.getenv("OLLAMA_MODEL", "llama3")

EMBEDDING_PROVIDER  = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

DOCUMENTS_DIR       = Path(os.getenv("DOCUMENTS_DIR", "data/documents"))
VECTORSTORE_DIR     = Path(os.getenv("VECTORSTORE_DIR", "data/vectorstore"))
DB_PATH             = Path(os.getenv("DB_PATH", "data/helpdesk.db"))

RETRIEVAL_K         = int(os.getenv("RETRIEVAL_K", "6"))
RETRIEVAL_TOP_K     = int(os.getenv("RETRIEVAL_TOP_K", "8"))
MAX_VERIFICATION_ATTEMPTS = int(os.getenv("MAX_VERIFICATION_ATTEMPTS", "2"))
MAX_RETRIEVAL_RETRIES = int(os.getenv("MAX_RETRIEVAL_RETRIES", "1"))
# Minimum top-chunk cosine similarity (1 - distance) for a query to be answerable.
# Off-topic/gibberish queries score ~0.12-0.29 on all-MiniLM-L6-v2; genuine policy
# questions score >=0.33 in calibration runs.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.30"))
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
