"""Fake second cloud adapter for AI-06 tests and browser checks (no billing, key or real network)."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from ai_mock import MockUpstream, sse_delta, sse_done, sse_line  # noqa: E402

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "ai06"
FAKE_NAME = "Учебное облако (имитация)"
FAKE_MODEL = "study-cloud-model"
PARTIAL_TRIGGER = "обрыв"
BILLING_TRIGGER = "биллинг"


def load_fixture(name):
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf8"))


def fixture_chunks(fixture):
    chunks = [sse_delta(text) for text in fixture["deltas"]]
    if fixture["finish_reason"] is not None:
        chunks.append(sse_line({
            "id": "x", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": fixture["finish_reason"]}],
        }))
    if fixture["done"]:
        chunks.append(sse_done())
    return chunks


def fixture_for(body):
    messages = body.get("messages") if isinstance(body, dict) else []
    last = ""
    for message in reversed(messages if isinstance(messages, list) else []):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            last = content.lower() if isinstance(content, str) else ""
            break
    if PARTIAL_TRIGGER in last:
        return load_fixture("partial_break")
    if BILLING_TRIGGER in last:
        return load_fixture("no_billing")
    return load_fixture("full")


@contextmanager
def fake_cloud():
    from backend import ai_settings
    from backend.ai_providers import ChatAdapter

    mock = MockUpstream().start()
    try:
        def respond(handler, record):
            mock.send_sse(handler, fixture_chunks(fixture_for(record.get("body"))))

        mock.responder = respond
        profile = ai_settings.Profile(
            id="fixture-cloud", name=FAKE_NAME, provider="ollama", url=mock.url,
            model=FAKE_MODEL, temperature=.2, max_tokens=2048, context_tokens=8192,
        )
        original = ai_settings.adapter_for_profile

        def adapter_for(candidate):
            if candidate == profile:
                return ChatAdapter("fixture-cloud", "cloud")
            return original(candidate)

        with patch.object(ai_settings, "polza_key", return_value=None), \
                patch.object(ai_settings, "adapter_for_profile", new=adapter_for):
            yield mock, profile
    finally:
        mock.stop()
