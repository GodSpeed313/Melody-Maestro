"""AI provider settings, the single call path, sanitized errors, and the response parsers.

No network: every client here is a mock. Parsers are loaded from main.py by source
(main.py starts the Streamlit app on import, so it can't be imported in tests).
"""

import ast
import io
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import ai_client as A

GROQ = SimpleNamespace(base_url="https://api.groq.com/openai/v1/")
OPENAI = SimpleNamespace(base_url="https://api.openai.com/v1/")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_REASONING_EFFORT", raising=False)


# ── Model selection ──

def test_groq_defaults_to_gpt_oss_120b():
    assert A.model_for(GROQ) == "openai/gpt-oss-120b"


def test_groq_model_comes_from_setting(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.6-27b")
    assert A.model_for(GROQ) == "qwen/qwen3.6-27b"


def test_blank_setting_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "   ")
    assert A.model_for(GROQ) == "openai/gpt-oss-120b"


def test_openai_client_uses_openai_model(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")   # Groq setting never leaks to OpenAI
    assert A.model_for(OPENAI) == "gpt-4o"


def test_retired_model_is_not_the_default():
    assert A.DEFAULT_GROQ_MODEL != "llama-3.3-70b-versatile"


# ── Token budget and reasoning parameters ──

def test_gpt_oss_gets_reasoning_params_and_headroom():
    kw = A.completion_kwargs(GROQ, 700)
    assert kw == {
        "model": "openai/gpt-oss-120b",
        "max_completion_tokens": 700 + A.REASONING_HEADROOM,
        "reasoning_effort": "medium",
        "extra_body": {"include_reasoning": False},
    }
    assert "max_tokens" not in kw


def test_reasoning_effort_setting(monkeypatch):
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "LOW")
    assert A.completion_kwargs(GROQ, 600)["reasoning_effort"] == "low"
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "extreme")
    assert A.completion_kwargs(GROQ, 600)["reasoning_effort"] == "medium"


def test_non_reasoning_groq_model_keeps_plain_budget(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "some/other-model")
    assert A.completion_kwargs(GROQ, 700) == {"model": "some/other-model", "max_tokens": 700}


def test_openai_keeps_plain_budget():
    assert A.completion_kwargs(OPENAI, 600) == {"model": "gpt-4o", "max_tokens": 600}


# ── The call path (mocked client) ──

class FakeClient:
    def __init__(self, base_url, content="  MOVE 1 — DRUMS: x  ", finish_reason="stop", error=None):
        self.base_url = base_url
        self.calls = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                if error:
                    raise error
                msg = SimpleNamespace(content=content)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])

        self.chat = SimpleNamespace(completions=_Completions())


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_chat_sends_provider_params_and_strips_text():
    c = FakeClient(GROQ.base_url)
    assert A.chat(c, MSGS, max_tokens=700, temperature=0.85) == "MOVE 1 — DRUMS: x"
    sent = c.calls[0]
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["max_completion_tokens"] == 700 + A.REASONING_HEADROOM
    assert sent["reasoning_effort"] == "medium"
    assert sent["extra_body"] == {"include_reasoning": False}
    assert sent["temperature"] == 0.85 and sent["timeout"] == A.TIMEOUT_S and sent["messages"] == MSGS


@pytest.mark.parametrize("content", ["", "   ", None])
def test_empty_answer_raises_with_finish_reason(content):
    c = FakeClient(GROQ.base_url, content=content, finish_reason="length")
    with pytest.raises(A.EmptyAIResponse) as info:
        A.chat(c, MSGS, max_tokens=700, temperature=0.8, task="midi_advice")
    assert info.value.finish_reason == "length"


def test_provider_errors_propagate():
    c = FakeClient(GROQ.base_url, error=RuntimeError("model_decommissioned"))
    with pytest.raises(RuntimeError, match="model_decommissioned"):
        A.chat(c, MSGS, max_tokens=600, temperature=0.8)


# ── Controlled error diagnostics: no message content ever reaches logs or UI ──

import httpx
import openai

# Secrets and private content in formats the code has no pattern for
PRIVATE = [
    "gsk_abcdefghijklmnop1234",
    "xai-Q2hhbmdlTWVQbGVhc2U5OTk5",
    "AKIAIOSFODNN7EXAMPLE",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJrZXZpbiJ9.c2lnbmF0dXJl",
    "ghp_16C7e42F292c6912E7710c838347Ae178B4a",
    "hunter2-not-a-known-format-Zx9",
    "my unreleased verse about the east side",
]


def status_error(status, code, message):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    body = {"error": {"message": message, "type": "invalid_request_error", "code": code}}
    return openai.APIStatusError(message, response=httpx.Response(status, request=req, json=body), body=body)


def capture(fn):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    A.log.addHandler(handler)
    try:
        out = fn()
    finally:
        A.log.removeHandler(handler)
    return out, stream.getvalue()


def test_real_provider_error_gives_controlled_fields():
    exc = status_error(400, "model_decommissioned",
                       "The model `llama-3.3-70b-versatile` has been decommissioned. key gsk_abcdefghijklmnop1234")
    assert A.describe_error(exc) == {"error_class": "APIStatusError", "http_status": 400,
                                     "provider_code": "model_decommissioned", "finish_reason": None}


@pytest.mark.parametrize("secret", PRIVATE)
def test_no_message_content_in_log_or_user_text(secret):
    for exc in (RuntimeError(f"failed with {secret}"),
                status_error(401, "invalid_api_key", f"Invalid API Key {secret}"),
                ValueError(secret)):
        out, line = capture(lambda: A.log_ai_error("architect_chat", GROQ, exc))
        assert secret not in line and secret not in out
        assert out == A.USER_ERROR_MESSAGE


@pytest.mark.parametrize("code", [
    "has spaces gsk_abcdefghijklmnop1234",
    "x" * 200,
    "UPPER_CASE_KEY",
    "gsk_abcdefghijklmnop1234",            # a lowercase secret that looks like a code
    "sk_live_abcdefghijklmnopqrst",
    "my_private_lyric_line",
    42,
    ["model_decommissioned"],
    {"code": "model_decommissioned"},
])
def test_unrecognized_codes_become_unknown(code):
    exc = RuntimeError("boom")
    exc.code = code
    assert A.describe_error(exc)["provider_code"] == A.UNKNOWN_CODE
    _, line = capture(lambda: A.log_ai_error("midi_advice", GROQ, exc))
    assert "provider_code=unknown" in line
    if isinstance(code, str):
        assert code not in line


@pytest.mark.parametrize("code", [None, ""])
def test_absent_code_is_none(code):
    exc = RuntimeError("boom")
    exc.code = code
    assert A.describe_error(exc)["provider_code"] is None


@pytest.mark.parametrize("code", sorted(A.KNOWN_PROVIDER_CODES))
def test_every_allowlisted_code_is_logged(code):
    exc = RuntimeError("boom")
    exc.code = code
    assert A.describe_error(exc)["provider_code"] == code


@pytest.mark.parametrize("finish", [["length"], {"length": 1}, b"length", 7, None, "LENGTH", "length gsk_x"])
def test_malformed_finish_reason_is_none_without_raising(finish):
    exc = RuntimeError("boom")
    exc.finish_reason = finish
    assert A.describe_error(exc)["finish_reason"] is None
    capture(lambda: A.log_ai_error("midi_advice", GROQ, exc))   # must not raise


def test_code_read_from_body_when_attribute_missing():
    exc = RuntimeError("boom")
    exc.body = {"error": {"code": "rate_limit_exceeded", "message": "secret gsk_abcdefghijklmnop1234"}}
    assert A.describe_error(exc)["provider_code"] == "rate_limit_exceeded"


def test_status_and_finish_reason_are_type_checked():
    exc = RuntimeError("boom")
    exc.status_code = "401 gsk_abcdefghijklmnop1234"
    exc.finish_reason = "length gsk_abcdefghijklmnop1234"
    d = A.describe_error(exc)
    assert d["http_status"] is None and d["finish_reason"] is None


def test_empty_response_logs_finish_reason():
    c = FakeClient(GROQ.base_url, content="", finish_reason="length")
    with pytest.raises(A.EmptyAIResponse) as info:
        A.chat(c, MSGS, max_tokens=700, temperature=0.8, task="midi_advice")
    _, line = capture(lambda: A.log_ai_error("midi_advice", c, info.value))
    assert "error_class=EmptyAIResponse" in line and "finish_reason=length" in line


def test_log_line_has_exactly_the_controlled_fields():
    exc = status_error(429, "rate_limit_exceeded", "slow down, private prompt text here")
    _, line = capture(lambda: A.log_ai_error("midi_advice", GROQ, exc))
    assert ("AI call failed: task=midi_advice provider=groq model=openai/gpt-oss-120b "
            "error_class=APIStatusError http_status=429 provider_code=rate_limit_exceeded "
            "finish_reason=None") in line
    assert "slow down" not in line and "private prompt" not in line


def test_log_ai_error_without_client():
    out, line = capture(lambda: A.log_ai_error("architect_chat", None, RuntimeError("no client")))
    assert "provider=none" in line and "no client" not in line and out == A.USER_ERROR_MESSAGE


# ── Parsers (loaded from main.py source, unchanged) ──

def _load(*names):
    src = Path(__file__).resolve().parents[1].joinpath("main.py").read_text()
    tree = ast.parse(src)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {f.name for f in funcs} == set(names)
    ns = {}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "main.py", "exec"), ns)
    return [ns[n] for n in names]


parse_moves, parse_beat_grade = _load("parse_moves", "parse_beat_grade")

MOVES = (
    "MOVE 1 — DRUMS:\nTighten the hats. Plugin: Fruity Limiter — gentle.\n\n"
    "MOVE 2 — TEXTURE:\nAdd a pad. Plugin: Sytrus — warm patch.\n\n"
    "MOVE 3 — MIX:\nCarve 300 Hz. Plugin: Fruity Parametric EQ 2 — cut."
)
AUDIT = (
    "VIBE SCORE: 8\n"
    "VIBE REASON: Fits the genre.\n"
    "ARRANGEMENT CRITIQUE: Needs a drop at bar 17.\n"
    "SONIC BALANCE — KICK/BASS: Kick masks the 808.\n"
    "SONIC BALANCE — HIGH END: Hats are harsh."
)


def test_parse_moves_exact_format():
    m = parse_moves(MOVES)
    assert list(m) == ["Drums", "Texture", "Mix"]
    assert m["Drums"].startswith("Tighten") and "Sytrus" in m["Texture"] and m["Mix"].endswith("cut.")


def test_parse_beat_grade_exact_format():
    g = parse_beat_grade(AUDIT)
    assert g == {
        "vibe_score": 8,
        "vibe_reason": "Fits the genre.",
        "arrangement": "Needs a drop at bar 17.",
        "sonic_kick": "Kick masks the 808.",
        "sonic_high": "Hats are harsh.",
    }


@pytest.mark.xfail(strict=True, reason="Known parser fragility (unchanged in this PR): headers need the exact "
                                       "em dash. The live check must confirm the model keeps the format.")
def test_parse_moves_hyphen_variant():
    assert len(parse_moves(MOVES.replace("—", "-"))) == 3


@pytest.mark.xfail(strict=True, reason="Known parser fragility (unchanged in this PR): markdown-bold labels "
                                       "fall back to the default score of 7. The live check must confirm format.")
def test_parse_beat_grade_markdown_bold():
    assert parse_beat_grade(AUDIT.replace("VIBE SCORE:", "**VIBE SCORE:**"))["vibe_score"] == 8
