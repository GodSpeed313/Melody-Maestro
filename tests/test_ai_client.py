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
    with pytest.raises(A.EmptyAIResponse, match="finish_reason=length"):
        A.chat(c, MSGS, max_tokens=700, temperature=0.8, task="midi_advice")


def test_provider_errors_propagate():
    c = FakeClient(GROQ.base_url, error=RuntimeError("model_decommissioned"))
    with pytest.raises(RuntimeError, match="model_decommissioned"):
        A.chat(c, MSGS, max_tokens=600, temperature=0.8)


# ── Sanitized errors ──

@pytest.mark.parametrize("secret", [
    "gsk_abcdefghijklmnop1234",
    "sk-proj-abcdefghijklmnop1234",
    "Bearer abcdefghijklmnop.1234",
    "Authorization: gsk_zzzzzzzzzzzzzz",
    "api_key=supersecretvalue123",
])
def test_sanitize_redacts_secrets(secret):
    out = A.sanitize_error(RuntimeError(f"401 Invalid key {secret} for request"))
    assert out.startswith("RuntimeError: ")
    assert "REDACTED" in out
    for fragment in ("abcdefghijklmnop", "zzzzzzzzzzzzzz", "supersecretvalue"):
        assert fragment not in out


def test_sanitize_keeps_useful_detail_and_trims():
    msg = A.sanitize_error(ValueError("The model `llama-3.3-70b-versatile` has been decommissioned"))
    assert "decommissioned" in msg and "llama-3.3-70b-versatile" in msg
    assert len(A.sanitize_error(RuntimeError("x" * 1000))) <= 300


def test_log_ai_error_logs_task_provider_model_without_secrets():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    A.log.addHandler(handler)
    try:
        out = A.log_ai_error("midi_advice", GROQ, RuntimeError("bad key gsk_abcdefghijklmnop1234"))
    finally:
        A.log.removeHandler(handler)
    line = stream.getvalue()
    assert "task=midi_advice" in line and "provider=groq" in line and "model=openai/gpt-oss-120b" in line
    assert "gsk_abcdefghijklmnop1234" not in line and "gsk_abcdefghijklmnop1234" not in out


def test_log_ai_error_without_client():
    assert A.log_ai_error("architect_chat", None, RuntimeError("no client")) == "RuntimeError: no client"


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
