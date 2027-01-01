"""Mocked unit tests for LLM provider validation, retries, fallbacks, and redaction."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.core import llm_provider as lp


# ─── API key validation & secret redaction ────────────────────────────────────

def test_validate_api_key_rules():
    assert lp.validate_api_key("demo", "")[0] is True
    assert lp.validate_api_key("ollama", "")[0] is True

    assert lp.validate_api_key("openai", "")[0] is False
    assert lp.validate_api_key("openai", "sk-...")[0] is False
    assert lp.validate_api_key("openai", "wrongprefix1234567890")[0] is False
    assert lp.validate_api_key("openai", "sk-short")[0] is False
    assert lp.validate_api_key("openai", "sk-valid key with spaces 12345")[0] is False
    assert lp.validate_api_key("openai", "sk-1234567890abcdefghij")[0] is True

    assert lp.validate_api_key("groq", "gsk_1234567890abcdefghij")[0] is True
    assert lp.validate_api_key("groq", "sk-1234567890abcdefghij")[0] is False

    assert lp.validate_api_key("google", "AIza1234567890abcdefghij")[0] is True
    assert lp.validate_api_key("google", "AIza...")[0] is False


def test_redact_secrets_masks_keys_and_tokens(monkeypatch):
    fake_openai = "sk-supersecretkey1234567890"
    fake_groq = "gsk_supersecretgroq123456789"
    fake_google = "AIzaSuperSecretGoogle12345678"
    monkeypatch.setattr(lp, "OPENAI_API_KEY", fake_openai)
    monkeypatch.setattr(lp, "GROQ_API_KEY", fake_groq)
    monkeypatch.setattr(lp, "GOOGLE_API_KEY", fake_google)

    raw = f"Auth failed with Bearer {fake_openai}, {fake_groq}, and {fake_google}"
    cleaned = lp.redact_secrets(raw)
    for secret in (fake_openai, fake_groq, fake_google):
        assert secret not in cleaned
    assert "[REDACTED]" in cleaned


# ─── Error classification ─────────────────────────────────────────────────────

class _HttpErr(Exception):
    def __init__(self, msg, status_code=None):
        super().__init__(msg)
        self.status_code = status_code


@pytest.mark.parametrize(
    "exc,expected_cls",
    [
        (_HttpErr("Incorrect API key provided", 401), lp.InvalidAPIKeyError),
        (_HttpErr("You exceeded your current quota", 429), lp.QuotaExhaustedError),
        (_HttpErr("Rate limit exceeded: too many requests", 429), lp.RateLimitError),
        (_HttpErr("The model 'foo' does not exist", 404), lp.ModelUnavailableError),
        (_HttpErr("Service temporarily unavailable", 503), lp.ProviderConnectionError),
    ],
)
def test_classify_llm_error(exc, expected_cls):
    classified = lp.classify_llm_error(exc, provider="openai", model="gpt-4o-mini")
    assert isinstance(classified, expected_cls)


# ─── Retries & explicit fallbacks (no silent demo fallback) ───────────────────

def test_unknown_provider_raises_config_error():
    with pytest.raises(lp.ProviderConfigurationError):
        lp.get_llm(provider="nonexistent")


def test_real_provider_never_silently_falls_back_to_demo(monkeypatch):
    monkeypatch.setattr(lp, "OPENAI_API_KEY", "sk-...")
    monkeypatch.setattr(lp, "LLM_FALLBACK_PROVIDERS", [])
    llm = lp.get_llm(provider="openai")
    with pytest.raises(lp.InvalidAPIKeyError):
        llm.invoke([HumanMessage(content="Hello")])


def test_retry_with_backoff_recovers_from_transient_error(monkeypatch):
    attempts = {"count": 0}
    sleeps = []

    class FlakyLLM:
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise _HttpErr("Rate limit exceeded", 429)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="OK"))])

    monkeypatch.setattr(lp, "_build_raw_llm", lambda p, **k: (FlakyLLM(), "gpt-4o-mini"))
    monkeypatch.setattr(lp.time, "sleep", lambda s: sleeps.append(s))

    model = lp.ResilientChatModel(
        primary_provider="openai",
        fallback_providers=[],
        max_retries=2,
        retry_base_delay=0.5,
        retry_max_delay=4.0,
    )
    res = model.invoke([HumanMessage(content="ping")])
    assert res.content == "OK"
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]


def test_explicit_fallback_provider_is_used(monkeypatch):
    class GoodLLM:
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="from-groq"))])

    def fake_build(provider, **kwargs):
        if provider == "google":
            raise lp.InvalidAPIKeyError("[google] Missing key", provider="google", model="gemini-2.0-flash")
        return GoodLLM(), "llama-3.3-70b-versatile"

    monkeypatch.setattr(lp, "_build_raw_llm", fake_build)

    model = lp.ResilientChatModel(
        primary_provider="google",
        fallback_providers=["groq"],
        max_retries=0,
    )
    res = model.invoke([HumanMessage(content="ping")])
    assert res.content == "from-groq"
    assert model.last_used_provider == "groq"
    assert model.last_used_model == "llama-3.3-70b-versatile"


# ─── Ollama native httpx client ───────────────────────────────────────────────

def test_ollama_chat_model_success_and_404(monkeypatch):
    class FakeResp:
        def __init__(self, status_code, json_data=None, text=""):
            self.status_code = status_code
            self._json = json_data or {}
            self.text = text

        def json(self):
            return self._json

    class FakeClient:
        def __init__(self, response):
            self._response = response

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            return self._response

    monkeypatch.setattr(
        httpx, "Client",
        lambda **k: FakeClient(FakeResp(200, {"message": {"content": "hello from ollama"}})),
    )
    ok = lp.OllamaChatModel(base_url="http://localhost:11434", model="llama3").invoke(
        [HumanMessage(content="hi")]
    )
    assert ok.content == "hello from ollama"

    monkeypatch.setattr(
        httpx, "Client",
        lambda **k: FakeClient(FakeResp(404, text="model not found")),
    )
    with pytest.raises(lp.ModelUnavailableError):
        lp.OllamaChatModel(base_url="http://localhost:11434", model="missing-model").invoke(
            [HumanMessage(content="hi")]
        )


# ─── Status & connectivity helpers ────────────────────────────────────────────

def test_provider_status_never_exposes_api_key(monkeypatch):
    secret = "gsk_verysecretvalue1234567890"
    monkeypatch.setattr(lp, "GROQ_API_KEY", secret)
    status = lp.get_provider_status("groq")
    assert status["key_status"] == "valid"
    assert status["configured"] is True
    assert secret not in str(status)


def test_connection_probe_demo_and_invalid_key(monkeypatch):
    demo = lp.test_provider_connection("demo")
    assert demo["ok"] is True
    assert demo["provider"] == "demo"

    secret = "sk-invalidkey123456789012345"
    monkeypatch.setattr(lp, "OPENAI_API_KEY", secret)

    class BadLLM:
        def invoke(self, messages):
            raise _HttpErr(f"Invalid API key {secret}", 401)

    monkeypatch.setattr(lp, "_build_raw_llm", lambda p, **k: (BadLLM(), "gpt-4o-mini"))
    bad = lp.test_provider_connection("openai")
    assert bad["ok"] is False
    assert bad["error_type"] == "invalid_api_key"
    assert secret not in bad["message"]


def test_connection_probe_ollama_checks_model_list(monkeypatch):
    class FakeResp:
        def __init__(self, models):
            self.status_code = 200
            self.content = b"{}"
            self.text = "{}"
            self._models = models

        def json(self):
            return {"models": [{"name": m} for m in self._models]}

    class FakeClient:
        def __init__(self, models):
            self._models = models

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            return FakeResp(self._models)

    monkeypatch.setattr(httpx, "Client", lambda **k: FakeClient(["llama3:latest"]))
    assert lp.test_provider_connection("ollama", model="llama3")["ok"] is True

    miss = lp.test_provider_connection("ollama", model="qwen2.5")
    assert miss["ok"] is False
    assert miss["error_type"] == "model_unavailable"


# ─── Agents propagate LLMProviderError instead of swallowing ──────────────────

def test_query_agent_propagates_provider_error(monkeypatch):
    from app.agents import query_agent

    class FailingLLM:
        def invoke(self, messages):
            raise lp.InvalidAPIKeyError("[openai] Invalid key", provider="openai", model="gpt-4o-mini")

    monkeypatch.setattr(query_agent, "get_llm", lambda *a, **k: FailingLLM())
    with pytest.raises(lp.InvalidAPIKeyError):
        query_agent.query_agent_node({"question": "What is the attendance rule?"})
