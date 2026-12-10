"""AI provider settings and the single chat-completion call path.

No Streamlit imports, so everything here is unit-testable with a mocked client.

- Groq is the default provider. Its model comes from the GROQ_MODEL setting
  (Streamlit secret or environment variable), defaulting to openai/gpt-oss-120b,
  because Groq retired llama-3.3-70b-versatile for free and developer tiers on 2026-08-16.
- OpenAI is used only when no GROQ_API_KEY is set (configuration fallback, not failover).
- GPT-OSS models are reasoning models: they get a reasoning effort, reasoning text
  excluded from the response, and extra completion budget so reasoning cannot
  crowd out the answer.
- Errors are logged as controlled fields only: task, provider, model, exception class,
  HTTP status, a provider error code from a fixed allowlist ("unknown" otherwise), and finish reason.
  Raw exception messages are never logged or shown, so keys, headers and private
  content inside them cannot leak, whatever their format.
"""

from __future__ import annotations

import logging
import os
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

    def __init__(self, task: str, finish_reason: str | None):
        super().__init__(f"{task}: empty response")
        self.finish_reason = finish_reason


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
        raise EmptyAIResponse(task, getattr(choice, "finish_reason", None))
    return text


# ── Controlled error diagnostics ─────────────────────────────────────────────

USER_ERROR_MESSAGE = "The AI service is temporarily unavailable. Please try again in a moment."

# Provider error codes that may appear in logs. Anything else, including a value that
# merely looks like a code, is logged as "unknown", so free text can never get through.
KNOWN_PROVIDER_CODES = frozenset({
    "invalid_api_key",
    "model_decommissioned",
    "model_not_found",
    "model_not_active",
    "rate_limit_exceeded",
    "insufficient_quota",
    "context_length_exceeded",
    "request_too_large",
    "invalid_request_error",
    "json_validate_failed",
    "service_unavailable",
    "server_error",
    "organization_restricted",
    "permission_denied",
})
UNKNOWN_CODE = "unknown"
_FINISH_REASONS = frozenset({"stop", "length", "content_filter", "tool_calls", "function_call"})


def _provider_code(exc: BaseException) -> str | None:
    """A recognized provider code, "unknown" if a code is present but not recognized, else None."""
    candidates = [getattr(exc, "code", None)]
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            candidates.append(err.get("code"))
    present = False
    for c in candidates:
        if c is None or c == "":
            continue
        present = True
        if isinstance(c, str) and c in KNOWN_PROVIDER_CODES:
            return c
    return UNKNOWN_CODE if present else None


def describe_error(exc: BaseException) -> dict:
    """Controlled diagnostic fields for one failure. Never includes the exception message."""
    status = getattr(exc, "status_code", None)
    finish = getattr(exc, "finish_reason", None)
    return {
        "error_class": type(exc).__name__,
        "http_status": status if isinstance(status, int) and not isinstance(status, bool) else None,
        "provider_code": _provider_code(exc),
        "finish_reason": finish if isinstance(finish, str) and finish in _FINISH_REASONS else None,
    }


def log_ai_error(task: str, client, exc: BaseException) -> str:
    """Log one AI failure as controlled fields; returns the generic user-facing message."""
    provider = "groq" if is_groq(client) else ("openai" if client is not None else "none")
    model = model_for(client) if client is not None else "-"
    d = describe_error(exc)
    log.warning(
        "AI call failed: task=%s provider=%s model=%s error_class=%s http_status=%s "
        "provider_code=%s finish_reason=%s",
        task, provider, model, d["error_class"], d["http_status"], d["provider_code"], d["finish_reason"],
    )
    return USER_ERROR_MESSAGE
