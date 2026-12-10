"""AI provider settings and the single chat-completion call path.

No Streamlit imports, so everything here is unit-testable with a mocked client.

- Groq is the default provider. Its model comes from the GROQ_MODEL setting
  (Streamlit secret or environment variable), defaulting to openai/gpt-oss-120b,
  because Groq retired llama-3.3-70b-versatile for free and developer tiers on 2026-08-16.
- OpenAI is used only when no GROQ_API_KEY is set (configuration fallback, not failover).
- GPT-OSS models are reasoning models: they get a reasoning effort, reasoning text
  excluded from the response, and extra completion budget so reasoning cannot
  crowd out the answer.
- Errors are logged sanitized: exception type and message, with anything that looks
  like a key or bearer token redacted. Keys and headers are never logged.
"""

from __future__ import annotations

import logging
import os
import re
import sys

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
OPENAI_MODEL = "gpt-4o"

DEFAULT_REASONING_EFFORT = "medium"          # what Kevin validated in the Groq Playground
REASONING_EFFORTS = ("low", "medium", "high")
REASONING_HEADROOM = 1536                    # completion tokens reserved for reasoning
TIMEOUT_S = 25


def get_logger(name: str = "melody_maestro") -> logging.Logger:
    """App logger that prints INFO and above to stderr (shown in Streamlit Cloud logs)."""
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


log = get_logger("melody_maestro.ai")


class EmptyAIResponse(RuntimeError):
    """The provider answered but returned no usable text."""


# ── Provider and model ───────────────────────────────────────────────────────

def is_groq(client) -> bool:
    return "groq.com" in str(getattr(client, "base_url", ""))


def groq_model() -> str:
    return (os.environ.get("GROQ_MODEL") or "").strip() or DEFAULT_GROQ_MODEL


def model_for(client) -> str:
    return groq_model() if is_groq(client) else OPENAI_MODEL


def is_reasoning_model(model: str) -> bool:
    return model.startswith("openai/gpt-oss")


def reasoning_effort() -> str:
    value = (os.environ.get("GROQ_REASONING_EFFORT") or "").strip().lower()
    return value if value in REASONING_EFFORTS else DEFAULT_REASONING_EFFORT


def completion_kwargs(client, max_tokens: int) -> dict:
    """Model plus token/reasoning parameters that fit the provider and model."""
    model = model_for(client)
    if is_groq(client) and is_reasoning_model(model):
        return {
            "model": model,
            "max_completion_tokens": max_tokens + REASONING_HEADROOM,
            "reasoning_effort": reasoning_effort(),
            "extra_body": {"include_reasoning": False},
        }
    return {"model": model, "max_tokens": max_tokens}


# ── The one call path ────────────────────────────────────────────────────────

def chat(client, messages: list[dict], max_tokens: int, temperature: float, task: str = "chat") -> str:
    """Run one chat completion and return the answer text, or raise.

    Raises EmptyAIResponse when the provider returns no text (for example when the
    completion budget ran out during reasoning).
    """
    kwargs = completion_kwargs(client, max_tokens)
    response = client.chat.completions.create(
        timeout=TIMEOUT_S, messages=messages, temperature=temperature, **kwargs,
    )
    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if not text:
        raise EmptyAIResponse(
            f"{task}: empty response from {kwargs['model']} "
            f"(finish_reason={getattr(choice, 'finish_reason', None)})"
        )
    return text


# ── Sanitized errors ─────────────────────────────────────────────────────────

_SECRET_PATTERNS = [
    re.compile(r"\b(gsk|sk|sk-proj|sk-ant)[-_][A-Za-z0-9_\-]{8,}"),     # provider API keys
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),                  # bearer tokens
    re.compile(r"(?i)(authorization|api[-_ ]?key)\s*[:=]\s*\S+"),       # header / key assignments
]


def sanitize_error(exc: BaseException, limit: int = 300) -> str:
    """'TypeName: message' with anything key-like redacted, trimmed to `limit` characters."""
    text = f"{type(exc).__name__}: {exc}"
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def log_ai_error(task: str, client, exc: BaseException) -> str:
    """Log one AI failure without secrets; returns the sanitized message."""
    provider = "groq" if is_groq(client) else ("openai" if client is not None else "none")
    model = model_for(client) if client is not None else "-"
    msg = sanitize_error(exc)
    log.warning("AI call failed: task=%s provider=%s model=%s error=%s", task, provider, model, msg)
    return msg
