import json

import anthropic
import httpx
from fastapi.testclient import TestClient

import app as decode_app

FIELDS = {"summary", "explanation", "key_terms", "analogy", "bottom_line"}

VALID = {
    "summary": "A rate limit error.",
    "explanation": "You sent too many requests.",
    "key_terms": [{"term": "429", "definition": "Too Many Requests"}],
    "analogy": "Like a bouncer at a club.",
    "bottom_line": "Wait 60 seconds and retry.",
}


def test_valid_json_is_parsed(fake_claude):
    fake_claude.reply = json.dumps(VALID)
    result = decode_app.explain_with_claude("HTTP 429", "", "")
    assert result == VALID
    assert set(result) == FIELDS


def test_json_in_code_fences_is_parsed(fake_claude):
    fake_claude.reply = "```json\n" + json.dumps(VALID) + "\n```"
    result = decode_app.explain_with_claude("HTTP 429", "", "")
    assert result == VALID


def test_invalid_json_uses_fallback(fake_claude):
    fake_claude.reply = "Sorry, here is a plain answer instead of JSON."
    result = decode_app.explain_with_claude("HTTP 429", "", "")
    assert set(result) == FIELDS
    assert result["explanation"] == "Sorry, here is a plain answer instead of JSON."
    assert result["key_terms"] == []


def test_prompt_includes_context_and_question(fake_claude):
    fake_claude.reply = json.dumps(VALID)
    decode_app.explain_with_claude(
        "HTTP 429 Too Many Requests", "When can I retry?", "[Rate Limiting]: limits requests"
    )
    prompt = fake_claude.calls[0]["user"]
    assert "HTTP 429 Too Many Requests" in prompt
    assert "When can I retry?" in prompt
    assert "[Rate Limiting]: limits requests" in prompt


def test_claude_api_error_returns_502(fresh_collection, monkeypatch):
    def boom(system, user):
        raise anthropic.APITimeoutError(request=httpx.Request("POST", "https://api.anthropic.com"))

    monkeypatch.setattr(decode_app, "call_claude", boom)
    response = TestClient(decode_app.app).post("/api/decode/text", data={"text": "HTTP 429"})

    assert response.status_code == 502
    assert "unavailable" in response.json()["detail"]
