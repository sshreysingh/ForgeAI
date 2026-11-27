"""Configuration and budget settings for ForgeAI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return float(val)


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return int(val)


@dataclass
class LLMConfig:
    """Configuration for local Ollama or OpenAI-compatible inference."""

    provider: str = field(default_factory=lambda: os.getenv("FORGEAI_PROVIDER", "ollama"))
    model: str = field(default_factory=lambda: os.getenv("FORGEAI_MODEL", "qwen2.5:3b"))
    base_url: str = field(
        default_factory=lambda: os.getenv("FORGEAI_BASE_URL", "http://127.0.0.1:11434")
    )
    api_key: str = field(default_factory=lambda: os.getenv("FORGEAI_API_KEY", ""))
    temperature: float = 0.15
    connect_timeout_s: float = field(
        default_factory=lambda: _env_float("FORGEAI_CONNECT_TIMEOUT", 15.0)
    )
    read_timeout_s: float = field(
        default_factory=lambda: _env_float("FORGEAI_READ_TIMEOUT", 300.0)
    )
    write_timeout_s: float = field(
        default_factory=lambda: _env_float("FORGEAI_WRITE_TIMEOUT", 30.0)
    )
    pool_timeout_s: float = field(
        default_factory=lambda: _env_float("FORGEAI_POOL_TIMEOUT", 15.0)
    )
    max_attempts: int = field(default_factory=lambda: _env_int("FORGEAI_MAX_RETRIES", 3))
    backoff_base_s: float = field(default_factory=lambda: _env_float("FORGEAI_BACKOFF_BASE", 2.0))
    num_ctx: int = 4096
    max_tokens: int = 512
    # Deprecated single-value alias preserved for backward compatibility if explicitly passed
    timeout_s: float | None = None

    def effective_read_timeout(self) -> float:
        return self.timeout_s if self.timeout_s is not None else self.read_timeout_s


@dataclass
class BudgetConfig:
    """Token, time, and iteration limits for a factory run."""

    max_iterations: int = 3
    max_total_tokens: int = 250_000
    max_wall_seconds: float = 2400.0
    min_improvement_delta: float = 0.015
    target_pass_rate: float = 0.92


def load_prompt_template(filename: str) -> str:
    """Load a committed prompt template from the prompts directory."""
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")
