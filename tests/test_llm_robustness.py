"""Tests for robust timeout/retry/JSON in the LLM client."""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from forgeai.config import BudgetConfig, LLMConfig
from forgeai.llm import LLMClient, LLMExecutionError, LLMJSONError, extract_json_payload, UsageTracker


# ---------------------------------------------------------------------------
# extract_json_payload edge cases
# ---------------------------------------------------------------------------

def test_extract_json_clean():
    assert extract_json_payload('{"key": 1}') == {"key": 1}


def test_extract_json_with_backtick_fence():
    raw = "```json\n{\"answer\": 42}\n```"
    assert extract_json_payload(raw) == {"answer": 42}


def test_extract_json_embedded_in_prose():
    raw = 'Here is the result: {"fact": "22 days"} and that is all.'
    assert extract_json_payload(raw) == {"fact": "22 days"}


def test_extract_json_trailing_comma():
    raw = '{"cases": [{"q": "a"},]}'
    assert extract_json_payload(raw)["cases"][0]["q"] == "a"


def test_extract_json_raises_for_garbage():
    with pytest.raises(ValueError):
        extract_json_payload("not json at all!! <<>>")


# ---------------------------------------------------------------------------
# Retry on ReadTimeout (using real httpx mock via monkeypatching)
# ---------------------------------------------------------------------------

class _TimeoutOnFirstCall:
    """Simulate: first call times out, second call succeeds."""
    attempts = 0

    def __call__(self, *args, **kwargs):
        self._obj = type("R", (), {
            "raise_for_status": lambda self: None,
            "json": lambda self: {
                "message": {"content": '{"ok": true}'},
                "prompt_eval_count": 5,
                "eval_count": 3,
            },
        })()
        type(self._obj).status_code = property(lambda s: 200)
        return self._obj


def test_retry_on_read_timeout(monkeypatch):
    """Client retries ReadTimeout and succeeds on the second attempt."""
    call_count = [0]

    def _mock_post(self, url, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise httpx.ReadTimeout("timed out")
        r = type("R", (), {
            "raise_for_status": lambda s: None,
            "json": lambda s: {
                "message": {"content": '{"ok": true}'},
                "prompt_eval_count": 5,
                "eval_count": 3,
            },
        })()
        return r

    monkeypatch.setattr(httpx.Client, "post", _mock_post)
    cfg = LLMConfig(max_attempts=3, backoff_base_s=0.0, read_timeout_s=10.0)
    client = LLMClient(config=cfg, log_fn=lambda _: None)
    result = client.chat([{"role": "user", "content": "hi"}])
    assert '{"ok": true}' in result or result == '{"ok": true}'
    assert call_count[0] == 2
    assert client.usage.infra_retries == 1


def test_retry_exhaustion_raises_llm_execution_error(monkeypatch):
    """When all retries are exhausted an LLMExecutionError is raised (not a crash)."""
    def _always_timeout(self, url, **kwargs):
        raise httpx.ReadTimeout("persistent timeout")

    monkeypatch.setattr(httpx.Client, "post", _always_timeout)
    cfg = LLMConfig(max_attempts=3, backoff_base_s=0.0)
    client = LLMClient(config=cfg, log_fn=lambda _: None)
    with pytest.raises(LLMExecutionError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])
    assert "failed after 3 attempt" in str(exc_info.value)
    assert exc_info.value.attempts == 3
    assert client.usage.infra_retries == 2  # 2 retries before final failure


def test_malformed_json_retry_feeds_error_back(monkeypatch):
    """chat_json retries malformed JSON by sending the error back to the model."""
    call_count = [0]

    def _mock_post(self, url, **kwargs):
        call_count[0] += 1
        content = "not json" if call_count[0] == 1 else '{"answer": "valid"}'
        r = type("R", (), {
            "raise_for_status": lambda s: None,
            "json": lambda s: {
                "message": {"content": content},
                "prompt_eval_count": 5,
                "eval_count": len(content.split()),
            },
        })()
        return r

    monkeypatch.setattr(httpx.Client, "post", _mock_post)
    cfg = LLMConfig(max_attempts=1, backoff_base_s=0.0)
    client = LLMClient(config=cfg, log_fn=lambda _: None)
    result = client.chat_json([{"role": "user", "content": "give json"}], retries=2)
    assert result == {"answer": "valid"}
    assert call_count[0] == 2


def test_malformed_json_all_retries_raises_llm_json_error(monkeypatch):
    """When JSON is always malformed, LLMJSONError is raised (not LLMExecutionError)."""
    def _always_bad(self, url, **kwargs):
        r = type("R", (), {
            "raise_for_status": lambda s: None,
            "json": lambda s: {"message": {"content": "nope nope nope"}, "eval_count": 3, "prompt_eval_count": 5},
        })()
        return r

    monkeypatch.setattr(httpx.Client, "post", _always_bad)
    cfg = LLMConfig(max_attempts=1, backoff_base_s=0.0)
    client = LLMClient(config=cfg, log_fn=lambda _: None)
    with pytest.raises(LLMJSONError):
        client.chat_json([{"role": "user", "content": "hi"}], retries=1)


def test_infrastructure_failure_does_not_affect_budget(monkeypatch):
    """An LLMExecutionError does NOT consume completion tokens that were never generated."""
    def _always_timeout(self, url, **kwargs):
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(httpx.Client, "post", _always_timeout)
    cfg = LLMConfig(max_attempts=1, backoff_base_s=0.0)
    client = LLMClient(config=cfg, log_fn=lambda _: None)
    tokens_before = client.usage.total_tokens
    with pytest.raises(LLMExecutionError):
        client.chat([{"role": "user", "content": "hi"}])
    # No completion tokens should have been added since the request never returned
    assert client.usage.total_tokens == tokens_before
