import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai06_fake import FAKE_NAME, fake_cloud, load_fixture  # noqa: E402
from ai_mock import (MockUpstream, mock_polza_url, origin_headers,  # noqa: E402
                     sse_delta, sse_done)
from backend import ai_settings  # noqa: E402
from backend.ai_providers import ChatAdapter  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def fixture_text(name):
    return "".join(load_fixture(name)["deltas"])


def events_of(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def profile_data(url, **changes):
    data = {
        "id": "local", "name": "Локальный", "provider": "ollama", "url": url,
        "model": "chat-model", "temperature": .4, "max_tokens": 2048, "context_tokens": 8192,
    }
    data.update(changes)
    return data


class FakeCloudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = MockUpstream().start()
        cls.app = FastAPI()
        cls.app.include_router(ai_settings.router)

    @classmethod
    def tearDownClass(cls):
        cls.raw.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original = ai_settings.SETTINGS
        ai_settings.SETTINGS = Path(self.temp.name) / "ai-settings.json"
        self.client = TestClient(self.app)
        self.raw.reset()
        self.raw.responder = None
        self.vault = patch.object(
            ai_settings, "vault", side_effect=AssertionError("vault must not be read"))
        self.vault.start()

    def tearDown(self):
        self.vault.stop()
        ai_settings.SETTINGS = self.original
        self.temp.cleanup()

    def save(self, body):
        response = self.client.put("/api/assistant/settings", json=body, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def state(self):
        response = self.client.get("/api/assistant/chat/state")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def body(self, profile, messages=None, question=None, **changes):
        target = profile if isinstance(profile, ai_settings.Profile) else ai_settings.Profile(**profile)
        if messages is None:
            messages = [] if question is not None else [{"role": "user", "content": "Что такое переобучение?"}]
        data = {
            "lecture": 1,
            "profile_id": target.id,
            "identity": ai_settings.profile_identity(target),
            "messages": messages,
            "place": {"chapter": 2, "cell": 9},
        }
        if question is not None:
            data.update(question=question, context=[], instruction_hash=self.state()["instruction_hash"])
        data.update(changes)
        return data

    def chat(self, body):
        return self.client.post("/api/assistant/chat", json=body, headers=origin_headers())

    @contextmanager
    def cloud(self, enabled=True):
        with fake_cloud() as (mock, profile):
            self.save({"enabled": enabled, "active_id": profile.id, "profiles": [profile.model_dump()]})
            yield mock, profile

    def assert_rejected(self, response, status, text=None):
        self.assertEqual(response.status_code, status, response.text)
        if text is not None:
            self.assertIn(text, response.json()["detail"])

    def assert_upstream(self, upstream, profile, messages):
        self.assertEqual(upstream["path"], "/v1/chat/completions")
        self.assertEqual(upstream["body"], {
            "model": profile.model,
            "messages": messages,
            "temperature": profile.temperature,
            "max_tokens": profile.max_tokens,
            "stream": True,
        })
        for name in ("authorization", "proxy-authorization", "x-api-key", "api-key"):
            self.assertNotIn(name, upstream["headers"])

    def test_full_answer_mode_cloud_consent_payload_and_no_billing(self):
        with self.cloud() as (mock, profile):
            self.assertEqual(profile.name, FAKE_NAME)
            self.assertEqual(profile.provider, "ollama")
            self.assertEqual(profile.url, mock.url)
            state = self.state()["profiles"][0]
            self.assertEqual((state["provider"], state["mode"]), ("ollama", "cloud"))

            body = self.body(profile)
            self.assertNotIn("cloud_consent", body)
            no_consent = self.chat(body)
            self.assertEqual(no_consent.status_code, 428, no_consent.text)
            explicit_false = self.chat({**body, "cloud_consent": False})
            self.assertEqual(explicit_false.status_code, 428, explicit_false.text)
            self.assertEqual(mock.requests, [])

            response = self.chat({**body, "cloud_consent": True})
            self.assertEqual(response.status_code, 200, response.text)
            events = events_of(response)
            self.assertEqual(events[0], {
                "type": "start", "model": profile.model,
                "profile": profile.name, "mode": "cloud",
            })
            self.assertEqual(events[-1], {"type": "done"})
            deltas = events[1:-1]
            self.assertTrue(all(set(event) == {"type", "text"} and event["type"] == "delta"
                                for event in deltas))
            self.assertEqual("".join(event["text"] for event in deltas), fixture_text("full"))
            self.assertEqual(len(mock.requests), 1)
            self.assert_upstream(mock.requests[0], profile, body["messages"])

            second_false = self.chat({**body, "cloud_consent": False})
            self.assertEqual(second_false.status_code, 428, second_false.text)
            self.assertEqual(len(mock.requests), 1)

            billing_messages = [{"role": "user", "content": "Есть ли БИЛЛИНГ?"}]
            billing = self.chat(self.body(profile, messages=billing_messages, cloud_consent=True))
            self.assertEqual(billing.status_code, 200, billing.text)
            billing_events = events_of(billing)
            self.assertEqual(billing_events[-1], {"type": "done"})
            self.assertEqual(
                "".join(event["text"] for event in billing_events if event["type"] == "delta"),
                fixture_text("no_billing"),
            )
            self.assertEqual(len(mock.requests), 2)

    def test_partial_break_error_once_and_last_user_trigger_only(self):
        partial = fixture_text("partial_break")
        with self.cloud() as (mock, profile):
            messages = [{"role": "user", "content": "Покажи ОбРыВ связи"}]
            response = self.chat(self.body(profile, messages=messages, cloud_consent=True))
            self.assertEqual(response.status_code, 200, response.text)
            events = events_of(response)
            self.assertEqual(events[0]["type"], "start")
            self.assertEqual(events[0]["mode"], "cloud")
            errors = [event for event in events if event["type"] == "error"]
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0], {
                "type": "error", "message": "Соединение прервано до завершения ответа.",
            })
            self.assertEqual(events[-1], errors[0])
            self.assertFalse([event for event in events if event["type"] == "done"])
            self.assertEqual(
                "".join(event["text"] for event in events if event["type"] == "delta"), partial)
            self.assertEqual(len(mock.requests), 1)
            self.assert_upstream(mock.requests[0], profile, messages)

            mock.reset()
            messages = [
                {"role": "user", "content": "Старый обрыв"},
                {"role": "assistant", "content": "Ок"},
                {"role": "user", "content": "Что такое переобучение?"},
            ]
            response = self.chat(self.body(profile, messages=messages, cloud_consent=True))
            self.assertEqual(response.status_code, 200, response.text)
            events = events_of(response)
            self.assertEqual(events[-1], {"type": "done"})
            self.assertEqual(
                "".join(event["text"] for event in events if event["type"] == "delta"),
                fixture_text("full"),
            )

    def test_stale_identity_instruction_hash_and_disabled_assistant(self):
        with self.cloud() as (mock, profile):
            good = self.body(profile, cloud_consent=True)
            self.assertEqual(self.chat(good).status_code, 200)

            changed = profile.model_copy(update={"max_tokens": 4096})
            self.save({"enabled": True, "active_id": profile.id, "profiles": [changed.model_dump()]})
            stale_profile = self.chat(good)
            self.assert_rejected(stale_profile, 409, "Начните новый диалог")
            self.assertEqual(len(mock.requests), 1)

            self.save({"enabled": True, "active_id": profile.id, "profiles": [profile.model_dump()]})
            personalization = self.state()["personalization"]
            structured = self.body(profile, question="Что такое переобучение?", cloud_consent=True)
            self.assertEqual(self.chat(structured).status_code, 200)
            self.save({
                "enabled": True,
                "active_id": profile.id,
                "profiles": [profile.model_dump()],
                "personalization": {**personalization, "detail": "detailed"},
            })
            stale_instruction = self.chat({**structured, "cloud_consent": True})
            self.assert_rejected(stale_instruction, 409, "персонализации")
            self.assertEqual(len(mock.requests), 2)

            self.save({"enabled": False, "active_id": profile.id, "profiles": [profile.model_dump()]})
            disabled = self.chat(good)
            self.assert_rejected(disabled, 409, "включите")
            self.assertEqual(len(mock.requests), 2)

    def test_unknown_mode_and_polza_mismatch_both_ways(self):
        with self.cloud() as (mock, profile):
            stub = object.__new__(ChatAdapter)
            object.__setattr__(stub, "provider_id", "fixture-cloud")
            object.__setattr__(stub, "mode", "unknown")

            def unknown_adapter(candidate):
                return stub

            with patch.object(ai_settings, "adapter_for_profile", unknown_adapter):
                unknown = self.chat(self.body(profile, cloud_consent=True))
            self.assert_rejected(unknown, 409, "режим")
            self.assertEqual(mock.requests, [])

            def polza_adapter(candidate):
                return ChatAdapter("polza", "cloud")

            with patch.object(ai_settings, "adapter_for_profile", polza_adapter), \
                    patch.object(ai_settings, "polza_key",
                                 side_effect=AssertionError("key must not be read")):
                mismatch = self.chat(self.body(profile, cloud_consent=True))
            self.assert_rejected(mismatch, 409, "Polza")

            with mock_polza_url(mock):
                polza = profile_data(
                    mock.url, id="cloud", name="Polza", provider="polza", model="openai/gpt-4o")

                def fake_adapter(candidate):
                    return ChatAdapter("fixture-cloud", "cloud")

                self.save({"enabled": True, "active_id": "cloud", "profiles": [polza]})
                with patch.object(ai_settings, "adapter_for_profile", fake_adapter), \
                        patch.object(ai_settings, "polza_key",
                                     side_effect=AssertionError("key must not be read")):
                    mismatch = self.chat(self.body(polza, cloud_consent=True))
            self.assert_rejected(mismatch, 409, "Polza")
            self.assertEqual(mock.requests, [])

    def test_client_cannot_enable_fake_and_rejects_arbitrary_urls(self):
        def respond(handler, record):
            self.raw.send_sse(handler, [sse_delta("Локальный ответ"), sse_done()])

        self.raw.responder = respond
        bad_profiles = [
            profile_data(self.raw.url, provider="fixture-cloud"),
            profile_data("https://example.com/v1", name=FAKE_NAME),
            profile_data("http://127.0.0.1:11434@evil.test/v1"),
            profile_data("https://example.com/api/v1", id="cloud", name="Polza",
                         provider="polza", model="openai/gpt-4o"),
        ]
        for profile in bad_profiles:
            response = self.client.put(
                "/api/assistant/settings",
                json={"enabled": True, "active_id": profile["id"], "profiles": [profile]},
                headers=origin_headers(),
            )
            self.assertEqual(response.status_code, 422, response.text)

        local = profile_data(
            self.raw.url, id="local-fake", name=FAKE_NAME, model="study-cloud-model")
        self.save({"enabled": True, "active_id": local["id"], "profiles": [local]})
        body = self.body(local)
        response = self.chat(body)
        self.assertEqual(response.status_code, 200, response.text)
        events = events_of(response)
        self.assertEqual(events[0], {
            "type": "start", "model": "study-cloud-model",
            "profile": FAKE_NAME, "mode": "local",
        })
        self.assertEqual(events[-1], {"type": "done"})
        self.assertEqual(len(self.raw.requests), 1)
        self.assertNotIn("authorization", self.raw.requests[0]["headers"])
        for key, value in (("adapter", "fixture-cloud"), ("mode", "cloud"),
                           ("provider", "fixture-cloud")):
            self.assertEqual(self.chat({**body, key: value}).status_code, 422)

    def test_structured_question_with_history_and_disabled_billing(self):
        history = [
            {"role": "user", "content": "Первый вопрос"},
            {"role": "assistant", "content": "Первый ответ"},
        ]
        question = "Есть ли биллинг у учебного облака?"
        with self.cloud() as (mock, profile):
            adapter = ai_settings.adapter_for_profile(profile)
            self.assertEqual((adapter.provider_id, adapter.mode), ("fixture-cloud", "cloud"))
            self.assertFalse(adapter.billing)

            state = self.state()
            body = self.body(
                profile,
                messages=history,
                question=question,
                cloud_consent=True,
            )
            with patch.object(ai_settings, "polza_key",
                              side_effect=AssertionError("key must not be read")):
                response = self.chat(body)
            self.assertEqual(response.status_code, 200, response.text)
            events = events_of(response)
            self.assertEqual(events[-1], {"type": "done"})
            self.assertEqual(len(mock.requests), 1)

            upstream = mock.requests[0]
            self.assertEqual(upstream["path"], "/v1/chat/completions")
            self.assertEqual(set(upstream["body"]), {
                "model", "messages", "temperature", "max_tokens", "stream",
            })
            self.assertEqual(upstream["body"]["messages"], [
                {"role": "system", "content": state["instruction"]},
                {"role": "user", "content": "Первый вопрос"},
                {"role": "assistant", "content": "Первый ответ"},
                {"role": "user", "content": question},
            ])
            self.assertEqual(upstream["body"]["model"], profile.model)
            self.assertEqual(upstream["body"]["temperature"], profile.temperature)
            self.assertEqual(upstream["body"]["max_tokens"], profile.max_tokens)
            self.assertIs(upstream["body"]["stream"], True)


if __name__ == "__main__":
    unittest.main()
