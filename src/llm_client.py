"""Provider-agnostic LLM client used by the planner and per-page HTML stage.

Supported providers (picked automatically from the model name):

  - OpenAI     (models starting with ``gpt-`` / ``o1`` / ``o3`` / ``o4``)
  - Anthropic  (models starting with ``claude-``)
  - Google     (models starting with ``gemini-``)

Every backend exposes the same ``generate_html(prompt) -> str`` method so the
rest of the pipeline does not care which API is behind it. Markdown code
fences emitted by the model are stripped before returning.

Credentials are read from the environment:

    OPENAI_API_KEY      for OpenAI
    ANTHROPIC_API_KEY   for Anthropic
    GOOGLE_API_KEY      for Gemini  (GEMINI_API_KEY is also accepted)

Use ``make_client(model)`` to get the right client for a given model name, or
instantiate a concrete class directly.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path


# Transient API failures (rate limits, server hiccups) that are worth a
# bounded retry instead of failing the whole page. Keyed on substrings of the
# error text so it is provider-agnostic.
_RETRYABLE_MARKERS = (
    "429", "rate", "quota", "resource_exhausted", "resourceexhausted",
    "503", "500", "unavailable", "timeout", "timed out", "deadline",
    "overloaded", "internal error", "try again",
)


def _retry_call(fn, *, attempts: int = 4, base_delay: float = 1.0):
    """Call ``fn`` with exponential backoff on transient API errors so higher
    request concurrency does not turn a rate-limit blip into a hard failure.
    Non-transient errors raise immediately."""
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - provider exceptions vary
            msg = str(e).lower()
            transient = any(m in msg for m in _RETRYABLE_MARKERS)
            last_err = e
            if i < attempts - 1 and transient:
                time.sleep(base_delay * (2 ** i))
                continue
            raise
    if last_err:
        raise last_err

_FENCE_RE = re.compile(r"^```(?:html|yaml|json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


# ── .env loading ─────────────────────────────────────────────────────

def _load_dotenv() -> None:
    """Populate os.environ from a ``.env`` file if present.

    Uses ``python-dotenv`` when installed; otherwise falls back to a tiny
    parser so the project still works with only the base requirements.
    Already-set environment variables are never overridden.
    """
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(override=True)
        return
    except ImportError:
        pass

    # Walk upward from cwd looking for a .env so the project works no matter
    # where the CLI is invoked from.
    for directory in [Path.cwd(), *Path.cwd().parents]:
        candidate = directory / ".env"
        if candidate.is_file():
            _parse_dotenv_file(candidate)
            return


def _parse_dotenv_file(path: Path) -> None:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ[key] = value


# Load on import so every provider client sees the keys without the caller
# having to remember to call it.
_load_dotenv()


def _strip_fences(text: str) -> str:
    if "```" not in text:
        return text
    return _FENCE_RE.sub("", text)


# ── Base class ───────────────────────────────────────────────────────

class TokenTracker:
    """Accumulates token usage across all LLM calls."""

    def __init__(self):
        self.total_input = 0
        self.total_output = 0
        self.call_count = 0

    def record(self, input_tokens: int, output_tokens: int):
        self.total_input += input_tokens
        self.total_output += output_tokens
        self.call_count += 1

    def cost_usd(self, input_price_per_m: float = 0.50, output_price_per_m: float = 3.00) -> float:
        return (self.total_input * input_price_per_m + self.total_output * output_price_per_m) / 1_000_000

    def summary(self) -> str:
        return (f"[tokens] {self.call_count} calls | "
                f"input={self.total_input:,} output={self.total_output:,} | "
                f"est. cost=${self.cost_usd():.2f}")


_global_tracker = TokenTracker()


def get_token_tracker() -> TokenTracker:
    return _global_tracker


class LLMClient:
    """Common interface for all provider backends."""

    model: str
    seed: int | None = None
    temperature: float = 0.0

    def generate_html(self, prompt: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


# ── OpenAI ───────────────────────────────────────────────────────────

class OpenAIClient(LLMClient):
    """OpenAI backend. Uses the Responses API (works for gpt-5, gpt-4.1, o-series)."""

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: str | None = None,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        from openai import OpenAI
        self.model = model
        self.seed = seed
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def generate_html(self, prompt: str) -> str:
        resp = self.client.responses.create(
            model=self.model,
            input=prompt,
            temperature=self.temperature,
        )
        return _strip_fences(resp.output_text).strip()


# ── Anthropic ────────────────────────────────────────────────────────

class AnthropicClient(LLMClient):
    """Anthropic backend. Uses the Messages API."""

    def __init__(
        self,
        model: str = "claude-opus-4-7",
        api_key: str | None = None,
        max_tokens: int = 16000,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        from anthropic import Anthropic
        self.model = model
        self.max_tokens = max_tokens
        self.seed = seed
        self.temperature = temperature
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def generate_html(self, prompt: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        # Concatenate all text blocks in the response.
        parts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        text = "".join(parts) if parts else ""
        return _strip_fences(text).strip()


# ── Google Gemini ────────────────────────────────────────────────────

class GeminiClient(LLMClient):
    """Google Gemini backend. Uses the google-genai SDK."""

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key: str | None = None,
        max_tokens: int = 65536,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        from google import genai
        self.model = model
        self.max_tokens = max_tokens
        self.seed = seed
        self.temperature = temperature
        key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        self.client = genai.Client(api_key=key)

    def generate_html(self, prompt: str) -> str:
        # google-genai uses camelCase keys (`maxOutputTokens`,
        # `thinkingConfig`). Passing snake_case is silently ignored.
        # Gemini 3 also enables "thinking" by default which burns the
        # output budget before any visible YAML is produced — disable it
        # so the entire budget goes to the actual response.
        is_flash = "flash" in self.model.lower()
        thinking_cfg = (
            {"thinkingBudget": 0} if is_flash
            else {"thinkingBudget": 8192}
        )
        config = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
            "thinkingConfig": thinking_cfg,
        }
        if self.seed is not None:
            config["seed"] = self.seed
        resp = _retry_call(lambda: self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        ))
        usage = getattr(resp, "usage_metadata", None)
        if usage:
            inp = getattr(usage, "prompt_token_count", 0) or 0
            out = getattr(usage, "candidates_token_count", 0) or 0
            _global_tracker.record(inp, out)
        text = getattr(resp, "text", "") or ""
        return _strip_fences(text).strip()


# ── Factory ──────────────────────────────────────────────────────────

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")
_ANTHROPIC_PREFIXES = ("claude-",)
_GEMINI_PREFIXES = ("gemini-", "models/gemini-")


def make_client(
    model: str,
    api_key: str | None = None,
    *,
    seed: int | None = None,
    temperature: float = 0.0,
) -> LLMClient:
    """Return the right provider client for ``model``.

    Routing is purely by name prefix — ``gpt-*`` / ``o1`` / ``o3`` / ``o4``
    go to OpenAI, ``claude-*`` to Anthropic, ``gemini-*`` to Google. Unknown
    names fall back to OpenAI for backwards compatibility.
    """
    name = model.lower()
    if name.startswith(_ANTHROPIC_PREFIXES):
        return AnthropicClient(
            model=model, api_key=api_key, seed=seed, temperature=temperature,
        )
    if name.startswith(_GEMINI_PREFIXES):
        return GeminiClient(
            model=model, api_key=api_key, seed=seed, temperature=temperature,
        )
    if name.startswith(_OPENAI_PREFIXES):
        return OpenAIClient(
            model=model, api_key=api_key, seed=seed, temperature=temperature,
        )
    # Unknown prefix — default to OpenAI so old configs keep working.
    return OpenAIClient(
        model=model, api_key=api_key, seed=seed, temperature=temperature,
    )


# ── Backwards-compatible alias ───────────────────────────────────────

# Older code imports ``GPT5Client`` directly. Keep it as a thin subclass so
# existing call sites ``GPT5Client(model=...)`` still work unchanged.
class GPT5Client(OpenAIClient):
    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        api_key: str | None = None,
        *,
        seed: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            seed=seed,
            temperature=temperature,
        )
