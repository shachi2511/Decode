import os
import sys
import uuid

import pytest

# Make `import app` work when running `pytest` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as decode_app  # noqa: E402


@pytest.fixture
def fresh_collection(monkeypatch):
    """A brand-new in-memory Chroma collection (with the glossary loaded) for each test."""
    name = f"test_{uuid.uuid4().hex}"
    col = decode_app.chroma_client.create_collection(name=name, embedding_function=decode_app.ef)
    monkeypatch.setattr(decode_app, "collection", col)
    decode_app.init_knowledge_base()
    yield col
    decode_app.chroma_client.delete_collection(name)


@pytest.fixture
def fake_claude(monkeypatch):
    """Replace the real Claude call. Set `.reply` to the canned text; `.calls` records prompts."""
    class Fake:
        reply = ""
        calls = []

        def __call__(self, system, user):
            self.calls.append({"system": system, "user": user})
            return self.reply

    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(decode_app, "call_claude", fake)
    return fake
