"""LLM client abstraction with robust timeouts, retries, JSON repair, and budget tracking."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from forgeai.config import BudgetConfig, LLMConfig

T = TypeVar("T", bound=BaseModel)

TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


class BudgetExceededError(RuntimeError):
    """Raised when the token or wall-clock budget is exhausted."""


class LLMExecutionError(RuntimeError):
    """Raised when an LLM request fails after exhausting transient retries or hits a fatal HTTP error."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "unknown",
        model: str = "",
        attempts: int = 1,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.model = model
        self.attempts = attempts
        self.cause = cause


class LLMJSONError(RuntimeError):
    """Raised when the model fails to return valid/schema-compliant JSON after retries."""


@dataclass
class UsageTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_calls: int = 0
    total_latency_s: float = 0.0
    infra_retries: int = 0
    infra_failures: int = 0
    started_at: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def wall_seconds(self) -> float:
        return time.time() - self.started_at

    def add(self, prompt_toks: int, completion_toks: int, latency_s: float) -> None:
        self.prompt_tokens += max(0, prompt_toks)
        self.completion_tokens += max(0, completion_toks)
        self.total_calls += 1
        self.total_latency_s += max(0.0, latency_s)


def _balanced_json_slice(text: str, open_ch: str, close_ch: str) -> str | None:
    """Extract the first balanced JSON object/array respecting string quotes."""
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def extract_json_payload(raw: str) -> Any:
    """Extract and repair JSON from imperfect small-model outputs."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    for strict in (True, False):
        try:
            return json.loads(text, strict=strict)
        except json.JSONDecodeError:
            pass

    candidates: list[str] = []
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        balanced = _balanced_json_slice(text, open_ch, close_ch)
        if balanced:
            candidates.append(balanced)
        first = text.find(open_ch)
        last = text.rfind(close_ch)
        if first != -1 and last > first:
            candidates.append(text[first : last + 1])

    for cand in candidates:
        cleaned = re.sub(r",\s*([}\]])", r"\1", cand)
        for strict in (True, False):
            try:
                return json.loads(cleaned, strict=strict)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse JSON from model output: {raw[:240]!r}")


def _is_transient_exception(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            httpx.ReadTimeout,
            httpx.ConnectTimeout,
            httpx.WriteTimeout,
            httpx.PoolTimeout,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_HTTP_STATUSES
    return False


class LLMClient:
    """Unified client supporting Ollama and OpenAI-compatible APIs with retries and timeouts."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        budget: BudgetConfig | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.budget = budget or BudgetConfig()
        self.usage = UsageTracker()
        self.log_fn = log_fn or print
        self.current_stage = "general"

    def _build_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.config.connect_timeout_s,
            read=self.config.effective_read_timeout(),
            write=self.config.write_timeout_s,
            pool=self.config.pool_timeout_s,
        )

    def check_budget(self) -> None:
        if self.usage.total_tokens >= self.budget.max_total_tokens:
            raise BudgetExceededError(
                f"Token budget exceeded ({self.usage.total_tokens} >= {self.budget.max_total_tokens})"
            )
        if self.usage.wall_seconds >= self.budget.max_wall_seconds:
            raise BudgetExceededError(
                f"Wall-clock budget exceeded ({self.usage.wall_seconds:.1f}s >= {self.budget.max_wall_seconds}s)"
            )

    def remaining_budget_fraction(self) -> float:
        tok_rem = max(0.0, 1.0 - self.usage.total_tokens / max(1, self.budget.max_total_tokens))
        time_rem = max(0.0, 1.0 - self.usage.wall_seconds / max(1.0, self.budget.max_wall_seconds))
        return min(tok_rem, time_rem)

    def _post_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None,
        stage: str,
    ) -> dict[str, Any]:
        max_attempts = max(1, self.config.max_attempts)
        timeout = self._build_timeout()
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    return resp.json()
            except Exception as exc:
                last_exc = exc
                transient = _is_transient_exception(exc)
                if not transient or attempt >= max_attempts:
                    self.usage.infra_failures += 1
                    err_kind = "permanent HTTP error" if not transient else f"failed after {attempt} attempt(s)"
                    raise LLMExecutionError(
                        f"Ollama/LLM request {err_kind} during stage '{stage}' "
                        f"(model={self.config.model}): {type(exc).__name__}: {exc}",
                        stage=stage,
                        model=self.config.model,
                        attempts=attempt,
                        cause=exc,
                    ) from exc

                delay_s = self.config.backoff_base_s * (2 ** (attempt - 1))
                self.usage.infra_retries += 1
                reason = "timed out" if isinstance(exc, httpx.TimeoutException) else f"{type(exc).__name__}: {exc}"
                self.log_fn(
                    f"[ForgeAI] LLM request {reason} (stage={stage}, model={self.config.model}) "
                    f"- retrying {attempt}/{max_attempts} after {delay_s:.1f}s..."
                )
                time.sleep(delay_s)

        raise LLMExecutionError(
            f"LLM request failed during stage '{stage}' (model={self.config.model}): {last_exc}",
            stage=stage,
            model=self.config.model,
            attempts=max_attempts,
            cause=last_exc,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        enforce_budget: bool = True,
        stage: str | None = None,
    ) -> str:
        if enforce_budget:
            self.check_budget()

        active_stage = stage or self.current_stage
        temp = self.config.temperature if temperature is None else temperature
        num_predict = self.config.max_tokens if max_tokens is None else max_tokens
        t0 = time.time()

        if self.config.provider == "ollama":
            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temp,
                    "num_ctx": self.config.num_ctx,
                    "num_predict": num_predict,
                },
            }
            if json_mode:
                payload["format"] = "json"
            url = f"{self.config.base_url.rstrip('/')}/api/chat"
            data = self._post_with_retry(url, payload, headers=None, stage=active_stage)
            content = data.get("message", {}).get("content", "")
            p_toks = int(
                data.get("prompt_eval_count")
                or max(1, sum(len(m["content"]) for m in messages) // 4)
            )
            c_toks = int(data.get("eval_count") or max(1, len(content) // 4))
        elif self.config.provider in {"openai", "openai_compat"}:
            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"
            payload = {
                "model": self.config.model,
                "messages": messages,
                "temperature": temp,
                "max_tokens": num_predict,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            url = f"{self.config.base_url.rstrip('/')}/v1/chat/completions"
            data = self._post_with_retry(url, payload, headers=headers, stage=active_stage)
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            p_toks = int(usage.get("prompt_tokens") or 0)
            c_toks = int(usage.get("completion_tokens") or 0)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.config.provider}")

        self.usage.add(p_toks, c_toks, time.time() - t0)
        return content

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        schema: Type[T] | None = None,
        validator: Callable[[Any], None] | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        retries: int = 2,
        stage: str | None = None,
    ) -> Any:
        """Call the model expecting JSON, validating structure and feeding back errors on retry."""
        active_stage = stage or self.current_stage
        working_msgs = list(messages)
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            raw = self.chat(
                working_msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
                stage=active_stage,
            )
            try:
                parsed = extract_json_payload(raw)
                if schema is not None:
                    return schema.model_validate(parsed)
                if validator is not None:
                    validator(parsed)
                return parsed
            except (ValueError, ValidationError) as exc:
                last_err = exc
                if attempt < retries:
                    self.log_fn(
                        f"[ForgeAI] Malformed/invalid JSON in stage '{active_stage}' "
                        f"- retrying schema repair {attempt + 1}/{retries}..."
                    )
                    working_msgs.append({"role": "assistant", "content": raw[:1200]})
                    working_msgs.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed JSON/schema validation: {exc}. "
                                "Return ONLY corrected valid JSON matching the exact requested schema."
                            ),
                        }
                    )
        raise LLMJSONError(
            f"LLM failed to return valid JSON in stage '{active_stage}' after {retries + 1} attempts: {last_err}"
        )
