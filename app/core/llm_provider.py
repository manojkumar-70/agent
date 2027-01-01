"""
LLM provider factory with key validation, error classification, exponential-backoff
retries, explicit fallback chains, connectivity testing, and secret redaction.

Supported providers:
  - google : Google Gemini via langchain-google-genai (ChatGoogleGenerativeAI)
  - groq   : Groq via langchain-groq (ChatGroq)
  - openai : OpenAI via langchain-openai (ChatOpenAI)
  - ollama : Local Ollama (langchain-ollama if installed, else httpx /api/chat)
  - demo   : Offline extractive mode (DemoLLM, no API key required)

Important:
  - Never silently falls back to DemoLLM when a real provider fails.
  - Fallback only happens across providers explicitly listed in LLM_FALLBACK_PROVIDERS.
  - API keys are never included in logs, exception messages, or status payloads.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Iterable, Optional

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field

from app.core.config import (
    GOOGLE_API_KEY,
    GOOGLE_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_FALLBACK_PROVIDERS,
    LLM_MAX_RETRIES,
    LLM_PROVIDER,
    LLM_RETRY_BASE_DELAY,
    LLM_RETRY_MAX_DELAY,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS: tuple[str, ...] = ("google", "groq", "openai", "ollama", "demo")

DEFAULT_MODELS: dict[str, list[str]] = {
    "google": ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-pro"],
    "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
    "ollama": ["llama3", "llama3.2", "mistral", "qwen2.5"],
    "demo": ["extractive-offline"],
}

_PLACEHOLDER_PATTERNS = (
    "...",
    "your_",
    "your-",
    "replace_",
    "changeme",
    "placeholder",
    "example",
    "insert_",
)

_SECRET_TOKEN_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{8,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9\-_]{8,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9\-_]{8,}\b"),
)


# ─── Secret redaction ─────────────────────────────────────────────────────────

def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact known API keys and common token patterns from logs/errors."""
    out = str(text or "")
    candidates = [OPENAI_API_KEY, GOOGLE_API_KEY, GROQ_API_KEY, *extra_secrets]
    for secret in candidates:
        s = (secret or "").strip()
        if len(s) >= 6 and s in out:
            out = out.replace(s, "[REDACTED]")
    for pat in _SECRET_TOKEN_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


# ─── Typed error hierarchy ────────────────────────────────────────────────────

class LLMProviderError(RuntimeError):
    """Base error for LLM provider failures with redacted user-safe messages."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        code: str = "provider_error",
        retryable: bool = False,
    ) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(safe_msg)
        self.provider = provider
        self.model = model
        self.code = code
        self.retryable = retryable


class ProviderConfigurationError(LLMProviderError):
    def __init__(self, message: str, *, provider: str = "", model: str = "") -> None:
        super().__init__(message, provider=provider, model=model, code="config_error", retryable=False)


class InvalidAPIKeyError(LLMProviderError):
    def __init__(self, message: str, *, provider: str = "", model: str = "") -> None:
        super().__init__(message, provider=provider, model=model, code="invalid_api_key", retryable=False)


class ModelUnavailableError(LLMProviderError):
    def __init__(self, message: str, *, provider: str = "", model: str = "") -> None:
        super().__init__(message, provider=provider, model=model, code="model_unavailable", retryable=False)


class QuotaExhaustedError(LLMProviderError):
    def __init__(self, message: str, *, provider: str = "", model: str = "") -> None:
        super().__init__(message, provider=provider, model=model, code="quota_exhausted", retryable=False)


class RateLimitError(LLMProviderError):
    def __init__(self, message: str, *, provider: str = "", model: str = "") -> None:
        super().__init__(message, provider=provider, model=model, code="rate_limit", retryable=True)


class ProviderConnectionError(LLMProviderError):
    def __init__(self, message: str, *, provider: str = "", model: str = "") -> None:
        super().__init__(message, provider=provider, model=model, code="connection_error", retryable=True)


# ─── Provider metadata & validation ───────────────────────────────────────────

def _get_provider_key(provider: str) -> str:
    return {
        "openai": OPENAI_API_KEY,
        "google": GOOGLE_API_KEY,
        "groq": GROQ_API_KEY,
    }.get(provider, "")


def get_default_model(provider: str) -> str:
    return {
        "openai": OPENAI_MODEL,
        "google": GOOGLE_MODEL,
        "groq": GROQ_MODEL,
        "ollama": OLLAMA_MODEL,
        "demo": "extractive-offline",
    }.get(provider, "")


def validate_api_key(provider: str, api_key: str) -> tuple[bool, str]:
    """Validate API key presence and basic format without ever returning the key."""
    p = (provider or "").strip().lower()
    if p in ("demo", "ollama"):
        return True, "No API key required"

    key = (api_key or "").strip()
    if not key:
        return False, f"Missing API key for '{p}'."

    lower = key.lower()
    if any(tok in lower for tok in _PLACEHOLDER_PATTERNS):
        return False, f"API key for '{p}' is still a placeholder value."

    if any(ch.isspace() for ch in key):
        return False, f"API key for '{p}' contains whitespace."

    prefix_rules = {
        "openai": ("sk-", 20),
        "groq": ("gsk_", 20),
        "google": ("AIza", 20),
    }
    if p in prefix_rules:
        prefix, min_len = prefix_rules[p]
        if not key.startswith(prefix):
            return False, f"API key for '{p}' does not start with expected prefix '{prefix}'."
        if len(key) < min_len:
            return False, f"API key for '{p}' appears too short."

    return True, "API key format valid"


def _extract_status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def classify_llm_error(exc: Exception, provider: str, model: str = "") -> LLMProviderError:
    """Classify any SDK/HTTP exception into a typed, redacted LLMProviderError."""
    if isinstance(exc, LLMProviderError):
        return exc

    raw = redact_secrets(str(exc), extra_secrets=(_get_provider_key(provider),))
    msg = raw.lower()
    cls_name = exc.__class__.__name__.lower()
    status = _extract_status_code(exc)
    label = f"{provider}" + (f"/{model}" if model else "")

    if (
        status in (401, 403)
        or "invalid api key" in msg
        or "incorrect api key" in msg
        or "api_key_invalid" in msg
        or "api key not valid" in msg
        or "authentication" in cls_name
        or "unauthorized" in msg
        or "permission denied" in msg
    ):
        return InvalidAPIKeyError(
            f"[{label}] Invalid or unauthorized API key. Verify the key in .env or environment secrets.",
            provider=provider, model=model,
        )

    if (
        "insufficient_quota" in msg
        or "exceeded your current quota" in msg
        or "quota exceeded" in msg
        or "billing" in msg
        or "credit balance" in msg
    ):
        return QuotaExhaustedError(
            f"[{label}] Quota exhausted or billing limit reached. Check provider usage/billing.",
            provider=provider, model=model,
        )

    if (
        status == 429
        or "rate limit" in msg
        or "ratelimit" in cls_name
        or "too many requests" in msg
        or "resource_exhausted" in msg
        or "tokens per minute" in msg
        or "requests per minute" in msg
    ):
        return RateLimitError(
            f"[{label}] Rate limit hit (HTTP 429). Retry with backoff or switch to a fallback provider.",
            provider=provider, model=model,
        )

    if (
        status == 404
        or "model not found" in msg
        or "does not exist" in msg
        or "not found" in msg and "model" in msg
        or "decommissioned" in msg
        or "not supported for" in msg
        or "notfound" in cls_name
    ):
        return ModelUnavailableError(
            f"[{label}] Model '{model}' is unavailable or not found. Select a supported model.",
            provider=provider, model=model,
        )

    if (
        status in (500, 502, 503, 504)
        or "timeout" in msg
        or "timed out" in msg
        or "timeout" in cls_name
        or "connection" in msg
        or "connecterror" in cls_name
        or "overloaded" in msg
        or "temporarily unavailable" in msg
        or "service unavailable" in msg
        or "apiconnectionerror" in cls_name
    ):
        return ProviderConnectionError(
            f"[{label}] Transient connection/server error ({raw[:180]}).",
            provider=provider, model=model,
        )

    return LLMProviderError(
        f"[{label}] Provider error: {raw[:240]}",
        provider=provider, model=model,
        code="provider_error",
        retryable=False,
    )


def _sdk_available(provider: str) -> tuple[bool, str]:
    """Check whether the SDK required for a provider is importable."""
    if provider == "demo":
        return True, "Built-in"
    if provider == "ollama":
        return True, "httpx (native) / langchain-ollama optional"
    modules = {
        "openai": ("langchain_openai", "ChatOpenAI"),
        "google": ("langchain_google_genai", "ChatGoogleGenerativeAI"),
        "groq": ("langchain_groq", "ChatGroq"),
    }
    mod_name, cls_name = modules.get(provider, ("", ""))
    if not mod_name:
        return False, f"Unknown provider '{provider}'"
    try:
        mod = __import__(mod_name, fromlist=[cls_name])
        if hasattr(mod, cls_name):
            return True, f"{mod_name}.{cls_name}"
        return False, f"{cls_name} missing in {mod_name}"
    except Exception as exc:
        return False, redact_secrets(str(exc))


# ─── Demo LLM (offline extractive mode) ───────────────────────────────────────

class DemoLLM(BaseChatModel):
    """
    Fully deterministic, offline LLM using extractive answers from retrieved
    document passages. Never fabricates policy facts when no chunk matches.
    """

    model_name: str = "extractive-offline"

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = ""
        user_text = ""
        for m in messages:
            if not hasattr(m, "content"):
                continue
            cls = m.__class__.__name__
            if cls == "SystemMessage":
                system_text = m.content
            elif cls == "HumanMessage":
                user_text = m.content

        if not user_text and messages:
            user_text = messages[-1].content if hasattr(messages[-1], "content") else ""

        content = self._respond(system_text, user_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _respond(self, system: str, user: str) -> str:
        s = system.lower()
        u = user.lower()

        is_review_agent = "review agent" in s or "verdict" in s or "source passages" in s or "draft answer" in s
        is_policy_agent = "policy agent" in s or "retrieved document passages" in s or "source passage" in s
        is_query_agent = "query agent" in s or "classify" in s

        # ── REVIEW AGENT ──────────────────────────────────────────────────────
        if is_review_agent:
            m = re.search(
                r'student question:\s*(.+?)(?:\ndraft answer|\ncategory|\nretrieved|\nsource)',
                u, re.DOTALL,
            )
            orig = m.group(1).strip() if m else u[:120]
            if "conflict" in orig:
                return (
                    "VERDICT: conflict\n"
                    "CONFIDENCE: 0.68\n"
                    "REVIEWER_NOTES: Conflicting values detected across documents.\n"
                    "FINAL_ANSWER:\n"
                    "The retrieved documents contain conflicting information. "
                    "The most recently issued circular supersedes the older handbook provision. "
                    "Please verify with the Academic Office."
                )
            if "not contain" in u or "cannot be answered" in u or "does not contain" in u:
                return (
                    "VERDICT: escalate\n"
                    "CONFIDENCE: 0.0\n"
                    "REVIEWER_NOTES: Draft indicates no relevant policy found.\n"
                    "FINAL_ANSWER:\n"
                    "[UNSUPPORTED] No policy document covers this question."
                )
            return (
                "VERDICT: supported\n"
                "CONFIDENCE: 0.82\n"
                "REVIEWER_NOTES: Extractive draft drawn from retrieved document passages.\n"
                "FINAL_ANSWER:\n"
            )

        # ── POLICY AGENT ──────────────────────────────────────────────────────
        if is_policy_agent:
            m = re.search(
                r'student question:\s*(.+?)(?:\ncategory:|\nintent:)',
                user, re.DOTALL | re.IGNORECASE,
            )
            orig = m.group(1).strip() if m else user[:120]
            return self._extract_grounded_answer(orig, user)

        # ── QUERY AGENT ───────────────────────────────────────────────────────
        if is_query_agent:
            m = re.search(r'student question:\s*(.+?)$', u, re.DOTALL | re.IGNORECASE)
            q = m.group(1).strip().lower() if m else u.strip().lower()

            if any(kw in q for kw in ["attendance", "75%", "70%", "absent", "present", "condon"]):
                return (
                    '{"category":"Attendance",'
                    '"is_policy_related":true,'
                    '"intent":"Check attendance requirements and eligibility for examinations",'
                    '"entities":{"examination_type":"Semester Examination"},'
                    '"clarification_required":false,"clarification_question":null,'
                    '"normalized_query":"minimum attendance requirement semester examination eligibility condonation"}'
                )

            if any(kw in q for kw in ["library", "book", "fine", "overdue", "borrow", "renew"]):
                return (
                    '{"category":"Library",'
                    '"is_policy_related":true,'
                    '"intent":"Check library borrowing rules and fine for overdue books",'
                    '"entities":{},'
                    '"clarification_required":false,"clarification_question":null,'
                    '"normalized_query":"library fine overdue book late return borrowing rules"}'
                )

            if any(kw in q for kw in ["scholarship", "merit", "stipend", "fee concession", "need-based", "sc/st", "obc"]):
                return (
                    '{"category":"Scholarships",'
                    '"is_policy_related":true,'
                    '"intent":"Check merit scholarship eligibility and application process",'
                    '"entities":{},'
                    '"clarification_required":false,"clarification_question":null,'
                    '"normalized_query":"merit scholarship amount eligibility criteria application deadline"}'
                )

            if any(kw in q for kw in [
                "exam", "examination", "supplementary", "fail", "hall ticket",
                "revaluation", "backlog", "grace mark", "malpractice",
            ]):
                return (
                    '{"category":"Examinations",'
                    '"is_policy_related":true,'
                    '"intent":"Check examination rules eligibility and procedures",'
                    '"entities":{},'
                    '"clarification_required":false,"clarification_question":null,'
                    '"normalized_query":"examination eligibility supplementary backlog hall ticket rules"}'
                )

            normalized = " ".join(
                w for w in re.findall(r'\b[a-z]{3,}\b', q)
                if w not in {
                    "what", "the", "for", "can", "does", "will", "how", "when",
                    "where", "who", "do", "a", "an", "my", "me", "i", "if", "it",
                    "in", "of", "to", "and", "or", "want", "need", "know", "about",
                }
            )
            return (
                f'{{"category":"General",'
                f'"intent":"General administrative enquiry",'
                f'"entities":{{}},'
                f'"clarification_required":false,"clarification_question":null,'
                f'"normalized_query":"{normalized[:100]}"}}'
            )

        return "Demo mode: unable to identify agent type from prompt."

    @staticmethod
    def _extract_grounded_answer(question: str, user_prompt: str) -> str:
        """Build an extractive, source-grounded answer directly from retrieved passages."""
        stop = {
            "what", "is", "are", "the", "for", "can", "does", "will", "how", "when",
            "where", "which", "who", "do", "a", "an", "my", "me", "i", "if", "it",
            "in", "of", "to", "and", "or", "on", "at", "by", "from", "with", "about",
            "much", "many", "there", "that", "this", "these", "those", "be", "been",
            "being", "have", "has", "had", "was", "were", "please", "tell", "give",
            "policy", "policies", "rule", "rules", "available", "college", "campus",
        }
        q_tokens = {
            w for w in re.findall(r"[a-z0-9]+", (question or "").lower())
            if len(w) >= 3 and w not in stop
        }
        q_roots = {t[:5] if len(t) > 5 else t.rstrip("s") for t in q_tokens}
        q_lower = (question or "").lower()
        wants_number = any(
            w in q_lower
            for w in ("how much", "how many", "fine", "fee", "amount", "minimum", "maximum", "percentage", "limit", "%")
        )

        marker = re.search(r"retrieved document passages\s*:\s*", user_prompt, re.IGNORECASE)
        context = user_prompt[marker.end():] if marker else ""
        if not context.strip():
            return (
                "The available documents do not contain specific information to answer "
                "this question.\n\nCITATIONS: []"
            )

        header_re = re.compile(
            r"\[Document\s+\d+\s*:\s*([^,\]]+)(?:[^\]]*)\]\s*\n(.*?)(?=\n---\n|\Z)",
            re.DOTALL,
        )
        blocks = header_re.findall(context)
        if not blocks:
            return (
                "The available documents do not contain specific information to answer "
                "this question.\n\nCITATIONS: []"
            )

        scored: list[tuple[float, int, str, str]] = []
        seen_norm: set[str] = set()
        for doc_idx, (doc_name, raw_text) in enumerate(blocks):
            doc_name = doc_name.strip()
            cleaned = re.sub(r"[ \t]+", " ", raw_text.replace("\r", "\n"))
            parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
            for part in parts:
                sent = re.sub(r"\s+", " ", part).strip()
                if len(sent) < 25 or len(sent) > 400:
                    continue
                norm = sent.lower()
                if norm in seen_norm:
                    continue
                letters = [ch for ch in sent if ch.isalpha()]
                if letters and sum(1 for ch in letters if ch.isupper()) / len(letters) > 0.8:
                    continue

                s_tokens = {w for w in re.findall(r"[a-z0-9]+", norm) if len(w) >= 3}
                s_roots = {t[:5] if len(t) > 5 else t.rstrip("s") for t in s_tokens}
                exact_hits = len(q_tokens & s_tokens)
                root_hits = len(q_roots & s_roots)
                if exact_hits == 0 and root_hits == 0:
                    continue

                score = exact_hits * 2.0 + root_hits * 1.0
                if wants_number and re.search(r"\d", sent):
                    score += 0.75
                score += max(0.0, (len(blocks) - doc_idx) * 0.05)

                seen_norm.add(norm)
                scored.append((score, doc_idx, doc_name, sent))

        if not scored:
            return (
                "The available documents do not contain specific information matching "
                f"your question: '{question.strip()}'.\n\nCITATIONS: []"
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        if len(q_tokens) >= 2 and scored[0][0] < 2.0:
            return (
                "The available documents do not contain specific information matching "
                f"your question: '{question.strip()}'.\n\nCITATIONS: []"
            )

        sentences: list[str] = []
        used_docs: list[str] = []
        for _, _, doc_name, sent in scored[:3]:
            if not sent.endswith((".", "!", "?")):
                sent += "."
            sentences.append(sent)
            if doc_name not in used_docs:
                used_docs.append(doc_name)

        return f"{' '.join(sentences)}\n\nCITATIONS: [{', '.join(used_docs)}]"


# ─── Native Ollama ChatModel (httpx /api/chat) ────────────────────────────────

class OllamaChatModel(BaseChatModel):
    """Lightweight BaseChatModel talking to Ollama's native /api/chat endpoint."""

    base_url: str = OLLAMA_BASE_URL
    model: str = OLLAMA_MODEL
    temperature: float = 0.1
    timeout: float = LLM_TIMEOUT_SECONDS

    @property
    def _llm_type(self) -> str:
        return "ollama"

    @staticmethod
    def _to_role(msg: BaseMessage) -> str:
        if isinstance(msg, SystemMessage):
            return "system"
        if isinstance(msg, AIMessage):
            return "assistant"
        return "user"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        url = f"{self.base_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": self._to_role(m), "content": str(m.content)}
                for m in messages
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if stop:
            payload["options"]["stop"] = stop

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderConnectionError(
                f"[ollama/{self.model}] Request timed out after {self.timeout}s at {self.base_url}.",
                provider="ollama", model=self.model,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError(
                f"[ollama/{self.model}] Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?",
                provider="ollama", model=self.model,
            ) from exc

        if resp.status_code == 404:
            raise ModelUnavailableError(
                f"[ollama/{self.model}] Model '{self.model}' not found locally. Run: ollama pull {self.model}",
                provider="ollama", model=self.model,
            )
        if resp.status_code >= 400:
            raise classify_llm_error(
                RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}"),
                provider="ollama", model=self.model,
            )

        data = resp.json()
        content = ""
        if isinstance(data, dict):
            msg = data.get("message") or {}
            if isinstance(msg, dict):
                content = str(msg.get("content") or "")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


# ─── Raw provider instantiation ───────────────────────────────────────────────

def _build_raw_llm(provider: str, *, temperature: float, model: Optional[str] = None, timeout: Optional[float] = None) -> tuple[BaseChatModel, str]:
    """Instantiate a single provider's BaseChatModel after validating credentials."""
    p = (provider or "").strip().lower()
    if p not in SUPPORTED_PROVIDERS:
        raise ProviderConfigurationError(
            f"Unsupported LLM provider '{p}'. Supported providers: {', '.join(SUPPORTED_PROVIDERS)}.",
            provider=p,
        )

    eff_model = (model or get_default_model(p)).strip()
    eff_timeout = float(timeout if timeout is not None else LLM_TIMEOUT_SECONDS)

    if p == "demo":
        return DemoLLM(), "extractive-offline"

    if p == "ollama":
        try:
            from langchain_ollama import ChatOllama  # type: ignore
            return ChatOllama(
                base_url=OLLAMA_BASE_URL,
                model=eff_model,
                temperature=temperature,
                timeout=eff_timeout,
            ), eff_model
        except ImportError:
            return OllamaChatModel(
                base_url=OLLAMA_BASE_URL,
                model=eff_model,
                temperature=temperature,
                timeout=eff_timeout,
            ), eff_model

    key = _get_provider_key(p)
    valid, reason = validate_api_key(p, key)
    if not valid:
        raise InvalidAPIKeyError(f"[{p}/{eff_model}] {reason}", provider=p, model=eff_model)

    try:
        if p == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=eff_model,
                openai_api_key=key,
                temperature=temperature,
                request_timeout=eff_timeout,
                max_retries=0,
            ), eff_model

        if p == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(
                model=eff_model,
                google_api_key=key,
                temperature=temperature,
                timeout=eff_timeout,
                max_retries=0,
            ), eff_model

        if p == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(
                model=eff_model,
                groq_api_key=key,
                temperature=temperature,
                request_timeout=eff_timeout,
                max_retries=0,
            ), eff_model
    except LLMProviderError:
        raise
    except Exception as exc:
        raise classify_llm_error(exc, provider=p, model=eff_model) from exc

    raise ProviderConfigurationError(f"Unsupported LLM provider '{p}'.", provider=p, model=eff_model)


# ─── Resilient retry + explicit fallback wrapper ──────────────────────────────

class ResilientChatModel(BaseChatModel):
    """Wraps a primary LLM provider with exponential-backoff retries and explicit fallbacks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    primary_provider: str
    primary_model: Optional[str] = None
    fallback_providers: list[str] = Field(default_factory=list)
    temperature: float = 0.1
    timeout: float = LLM_TIMEOUT_SECONDS
    max_retries: int = LLM_MAX_RETRIES
    retry_base_delay: float = LLM_RETRY_BASE_DELAY
    retry_max_delay: float = LLM_RETRY_MAX_DELAY
    last_used_provider: str = ""
    last_used_model: str = ""

    @property
    def _llm_type(self) -> str:
        return f"resilient:{self.primary_provider}"

    def _provider_chain(self) -> list[tuple[str, Optional[str]]]:
        chain: list[tuple[str, Optional[str]]] = [(self.primary_provider, self.primary_model)]
        seen = {self.primary_provider}
        for fb in self.fallback_providers:
            p = (fb or "").strip().lower()
            if p and p not in seen:
                seen.add(p)
                chain.append((p, None))
        return chain

    def _invoke_with_retries(
        self,
        provider: str,
        model_override: Optional[str],
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> tuple[ChatResult, str]:
        llm, eff_model = _build_raw_llm(
            provider,
            temperature=self.temperature,
            model=model_override,
            timeout=self.timeout,
        )
        last_err: Optional[LLMProviderError] = None
        for attempt in range(self.max_retries + 1):
            try:
                result = llm._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                return result, eff_model
            except Exception as exc:
                err = classify_llm_error(exc, provider=provider, model=eff_model)
                last_err = err
                if not err.retryable or attempt >= self.max_retries:
                    raise err from exc
                delay = min(self.retry_base_delay * (2 ** attempt), self.retry_max_delay)
                logger.warning(
                    "Transient LLM error on %s/%s (%s); retry %d/%d in %.2fs.",
                    provider, eff_model, err.code, attempt + 1, self.max_retries, delay,
                )
                if delay > 0:
                    time.sleep(delay)
        assert last_err is not None
        raise last_err

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        errors: list[LLMProviderError] = []
        chain = self._provider_chain()
        for idx, (provider, model_override) in enumerate(chain):
            try:
                result, eff_model = self._invoke_with_retries(
                    provider, model_override, messages, stop=stop, run_manager=run_manager, **kwargs
                )
                self.last_used_provider = provider
                self.last_used_model = eff_model
                if idx > 0:
                    logger.warning(
                        "Primary provider '%s' failed; answered using explicit fallback '%s/%s'.",
                        self.primary_provider, provider, eff_model,
                    )
                return result
            except LLMProviderError as err:
                errors.append(err)
                logger.error("LLM provider '%s' failed (%s): %s", provider, err.code, err)
                if idx < len(chain) - 1:
                    continue
                raise err

        raise ProviderConfigurationError("No LLM providers configured.")


# ─── Public factory & status/connectivity helpers ─────────────────────────────

def get_llm(
    temperature: float = 0.1,
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    fallback_providers: Optional[list[str]] = None,
) -> BaseChatModel:
    """
    Return a configured LangChain BaseChatModel.

    Never silently falls back to DemoLLM when a non-demo provider fails.
    Only providers listed in LLM_FALLBACK_PROVIDERS (or fallback_providers) are tried.
    """
    eff_provider = (provider if provider is not None else LLM_PROVIDER).strip().lower()
    if eff_provider not in SUPPORTED_PROVIDERS:
        raise ProviderConfigurationError(
            f"Unsupported LLM provider '{eff_provider}'. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}.",
            provider=eff_provider,
        )

    eff_fallbacks = list(fallback_providers if fallback_providers is not None else LLM_FALLBACK_PROVIDERS)

    if eff_provider == "demo":
        logger.info("Using DemoLLM (offline extractive mode).")
        return DemoLLM()

    return ResilientChatModel(
        primary_provider=eff_provider,
        primary_model=model,
        fallback_providers=eff_fallbacks,
        temperature=temperature,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        retry_base_delay=LLM_RETRY_BASE_DELAY,
        retry_max_delay=LLM_RETRY_MAX_DELAY,
    )


def get_provider_status(provider: Optional[str] = None, model: Optional[str] = None) -> dict[str, Any]:
    """Return safe, redacted status metadata for a provider (never exposes API keys)."""
    p = (provider if provider is not None else LLM_PROVIDER).strip().lower()
    if p not in SUPPORTED_PROVIDERS:
        return {
            "provider": p,
            "model": model or "",
            "configured": False,
            "key_status": "invalid",
            "key_message": f"Unsupported provider '{p}'",
            "sdk_available": False,
            "sdk_detail": "",
            "fallback_providers": list(LLM_FALLBACK_PROVIDERS),
            "is_offline": False,
        }

    eff_model = (model or get_default_model(p)).strip()
    sdk_ok, sdk_detail = _sdk_available(p)

    if p in ("demo", "ollama"):
        key_status = "not_required"
        key_message = "No API key required"
        configured = sdk_ok
    else:
        valid, key_message = validate_api_key(p, _get_provider_key(p))
        key_status = "valid" if valid else ("missing" if "Missing" in key_message else "invalid")
        configured = valid and sdk_ok

    return {
        "provider": p,
        "model": eff_model,
        "configured": configured,
        "key_status": key_status,
        "key_message": key_message,
        "sdk_available": sdk_ok,
        "sdk_detail": sdk_detail,
        "fallback_providers": list(LLM_FALLBACK_PROVIDERS),
        "is_offline": p == "demo",
    }


def get_all_providers_status() -> list[dict[str, Any]]:
    """Return safe status metadata for all supported providers."""
    return [get_provider_status(p) for p in SUPPORTED_PROVIDERS]


def test_provider_connection(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """
    Test live connectivity to the given provider without exposing any API keys.

    Returns dict with keys: ok, provider, model, latency_ms, message, error_type.
    """
    p = (provider if provider is not None else LLM_PROVIDER).strip().lower()
    eff_model = (model or get_default_model(p)).strip()
    eff_timeout = float(timeout if timeout is not None else min(LLM_TIMEOUT_SECONDS, 15.0))
    start = time.monotonic()

    if p == "demo":
        return {
            "ok": True,
            "provider": "demo",
            "model": "extractive-offline",
            "latency_ms": 0,
            "message": "Offline extractive mode ready (no network or API key required).",
            "error_type": None,
        }

    try:
        if p == "ollama":
            with httpx.Client(timeout=eff_timeout) as client:
                resp = client.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
            if resp.status_code >= 400:
                raise classify_llm_error(
                    RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}"),
                    provider="ollama", model=eff_model,
                )
            data = resp.json() if resp.content else {}
            models = [m.get("name", "") for m in (data.get("models") or []) if isinstance(m, dict)]
            # Match exact name or tagless base name (e.g. "llama3" matches "llama3:latest")
            found = any(m == eff_model or m.split(":")[0] == eff_model.split(":")[0] for m in models)
            latency_ms = int((time.monotonic() - start) * 1000)
            if not found:
                raise ModelUnavailableError(
                    f"[ollama/{eff_model}] Connected to Ollama, but model '{eff_model}' is not pulled. "
                    f"Available: {', '.join(models[:5]) or 'none'}.",
                    provider="ollama", model=eff_model,
                )
            return {
                "ok": True,
                "provider": "ollama",
                "model": eff_model,
                "latency_ms": latency_ms,
                "message": f"Connected to Ollama ({eff_model}) in {latency_ms} ms.",
                "error_type": None,
            }

        llm, built_model = _build_raw_llm(p, temperature=0, model=eff_model, timeout=eff_timeout)
        res = llm.invoke([HumanMessage(content="Reply with exactly: OK")])
        latency_ms = int((time.monotonic() - start) * 1000)
        reply = str(getattr(res, "content", "") or "").strip()
        return {
            "ok": True,
            "provider": p,
            "model": built_model,
            "latency_ms": latency_ms,
            "message": f"Connected to {p}/{built_model} in {latency_ms} ms (reply: '{reply[:20]}').",
            "error_type": None,
        }
    except Exception as exc:
        err = classify_llm_error(exc, provider=p, model=eff_model)
        latency_ms = int((time.monotonic() - start) * 1000)
        return {
            "ok": False,
            "provider": p,
            "model": eff_model,
            "latency_ms": latency_ms,
            "message": str(err),
            "error_type": err.code,
        }
