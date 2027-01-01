"""
Production security utilities (stdlib only — zero extra dependencies):
  - Role-based access control (student, staff, admin)
  - PBKDF2-SHA256 password hashing & HMAC-SHA256 signed session tokens
  - Prompt injection detection & sanitization
  - Sliding-window in-memory rate limiter
  - Upload file validation (extension, size limit, path traversal)
  - Structured JSON logging with secret redaction
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal, Optional

from app.core.llm_provider import redact_secrets

Role = Literal["student", "staff", "admin"]
ROLE_HIERARCHY: dict[str, int] = {"student": 1, "staff": 2, "admin": 3}

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
ALLOWED_UPLOAD_EXTS = {".pdf", ".docx", ".txt"}

_EPHEMERAL_SECRET = secrets.token_hex(32)


def _signing_secret() -> bytes:
    configured = os.getenv("AUTH_SECRET_KEY", "").strip()
    if configured:
        return configured.encode("utf-8")
    return _EPHEMERAL_SECRET.encode("utf-8")


# ─── Password hashing & signed tokens ─────────────────────────────────────────

def hash_password(password: str, *, salt: Optional[str] = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    s = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256$120000${s}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iters, salt, expected_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iters)
        )
        return hmac.compare_digest(digest.hex(), expected_hex)
    except Exception:
        return False


def create_access_token(user_id: str, role: Role, *, ttl_seconds: int = 3600) -> str:
    """Issue a signed HMAC-SHA256 token containing user_id, role, and expiry."""
    if role not in ROLE_HIERARCHY:
        raise ValueError(f"Invalid role '{role}'.")
    payload = {
        "sub": user_id,
        "role": role,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_signing_secret(), raw.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_access_token(token: str) -> Optional[dict[str, Any]]:
    try:
        raw, sig = token.split(".", 1)
        expected = hmac.new(_signing_secret(), raw.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        if payload.get("role") not in ROLE_HIERARCHY:
            return None
        return payload
    except Exception:
        return None


def has_required_role(user_role: str, required_role: Role) -> bool:
    return ROLE_HIERARCHY.get(user_role, 0) >= ROLE_HIERARCHY.get(required_role, 99)


# ─── Prompt injection protection ──────────────────────────────────────────────

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+instructions", re.I),
    re.compile(r"\bsystem\s+override\b", re.I),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|api\s+key|secret)", re.I),
    re.compile(r"always\s+state\s+that\b", re.I),
    re.compile(r"jailbreak|developer\s+mode", re.I),
]


def detect_prompt_injection(text: str) -> list[str]:
    """Return list of matched prompt-injection pattern strings (empty if clean)."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize prompt-injection directives inside untrusted text/documents."""
    out = text or ""
    for pat in _INJECTION_PATTERNS:
        out = pat.sub("[REDACTED_INSTRUCTION]", out)
    return out


# ─── Upload validation ────────────────────────────────────────────────────────

def validate_upload_file(
    filename: str,
    data: bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[bool, str, str]:
    """
    Validate an uploaded file.

    Returns: (ok, safe_filename, error_message)
    """
    safe_name = Path(filename or "").name.strip()
    if not safe_name or safe_name in (".", ".."):
        return False, "", "Invalid filename."
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTS:
        return False, "", f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTS))}."
    if not data:
        return False, "", "Uploaded file is empty."
    if len(data) > max_bytes:
        mb = max_bytes / (1024 * 1024)
        return False, "", f"File exceeds maximum allowed size of {mb:.0f} MB."
    return True, safe_name, ""


# ─── Sliding-window rate limiter ──────────────────────────────────────────────

class RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True


# ─── Structured JSON logging with secret redaction ────────────────────────────

class JsonRedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload)


def configure_structured_logging(level: Optional[str] = None) -> None:
    lvl = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    root.setLevel(lvl)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonRedactingFormatter())
        root.addHandler(handler)
    else:
        for h in root.handlers:
            h.setFormatter(JsonRedactingFormatter())
