import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_mock import (MockUpstream, http_client_headers, mock_polza_url,  # noqa: E402
                     origin_headers, sse_delta, sse_done)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import ai_settings  # noqa: E402


def profile(provider="ollama", url="http://127.0.0.1:11434/v1", **changes):
    data = {
        "id": "local" if provider != "polza" else "cloud",
        "name": "Локальный" if provider != "polza" else "Polza",
        "provider": provider, "url": url, "model": "chat-model", "temperature": .3,
        "max_tokens": 1024, "context_tokens": 8192,
    }
    data.update(changes)
    return data


def identity_of(item):
    return ai_settings.profile_identity(ai_settings.Profile(**item))


def events_of(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


SELECTION_MESSAGE = (
    "Фрагмент:\n"
    "Функция потерь $L = \\frac{1}{n}\\sum_{i=1}^n (y_i - \\hat y_i)^2$.\n\n"
    "Вопрос: Объясни обозначения в этой формуле: что означает каждая переменная, индекс и оператор."
)


class LectureSelectionChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock = MockUpstream().start()
        cls.app = FastAPI()
        cls.app.include_router(ai_settings.router)

    @classmethod
    def tearDownClass(cls):
        cls.mock.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original = ai_settings.SETTINGS
        ai_settings.SETTINGS = Path(self.temp.name) / "ai-settings.json"
        self.mock.reset()
        self.mock.responder = lambda h, r: self.mock.send_sse(h, [sse_delta("Ответ"), sse_done()])
        self.client = TestClient(self.app)
        self.local = profile(url=self.mock.url)
        self.save({"enabled": True, "active_id": "local", "profiles": [self.local]})

    def tearDown(self):
        ai_settings.SETTINGS = self.original
        self.temp.cleanup()

    def save(self, body):
        response = self.client.put("/api/assistant/settings", json=body, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def body(self, target=None, messages=None, **changes):
        target = target or self.local
        data = {
            "lecture": 1,
            "profile_id": target["id"],
            "identity": identity_of(target),
            "messages": messages or [{"role": "user", "content": SELECTION_MESSAGE}],
            "place": {"chapter": 1, "cell": 8},
            "cloud_consent": False,
        }
        data.update(changes)
        return data

    def chat(self, body=None):
        return self.client.post("/api/assistant/chat", json=body or self.body(), headers=origin_headers())

    def test_selected_fragment_and_question_only_go_upstream(self):
        response = self.chat()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([event["type"] for event in events_of(response)], ["start", "delta", "done"])
        self.assertEqual(len(self.mock.requests), 1)
        upstream = self.mock.requests[0]
        self.assertEqual(upstream["body"], {
            "model": "chat-model",
            "messages": [{"role": "user", "content": SELECTION_MESSAGE}],
            "temperature": .3,
            "max_tokens": 1024,
            "stream": True,
        })
        raw = upstream["raw"].decode("utf8")
        for marker in ("chapter", "cell", "lecture", "identity", "profile_id", "url"):
            self.assertNotIn(marker, raw)
        self.assertEqual(raw.count("Функция потерь"), 1)

    def test_selection_schema_rejects_extra_fields_and_invalid_lectures_without_upstream(self):
        valid = self.body()
        bad = [
            {**valid, "fragment": "скрытый фрагмент"},
            {**valid, "selection": {"text": "x"}},
            {**valid, "messages": [{**valid["messages"][0], "fragment": "x"}]},
            {**valid, "lecture": -1},
            {**valid, "lecture": 15},
            {**valid, "lecture": True},
            {**valid, "lecture": "1"},
            {**valid, "messages": [{"role": "assistant", "content": SELECTION_MESSAGE}]},
        ]
        for index, body in enumerate(bad):
            with self.subTest(case=index):
                response = self.chat(body)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.mock.requests, [])

    def test_disabled_assistant_rejects_selection_without_provider_call(self):
        self.save({"enabled": False, "active_id": "local", "profiles": [self.local]})
        with patch.object(ai_settings, "polza_key", side_effect=AssertionError("key must not be read")):
            response = self.chat()
        self.assertEqual(response.status_code, 409)
        self.assertIn("включите", response.json()["detail"])
        self.assertEqual(self.mock.requests, [])

    def test_cloud_selection_requires_consent_and_sends_exact_snapshot(self):
        with mock_polza_url(self.mock):
            cloud = profile(provider="polza", url=self.mock.url, id="cloud", name="Polza",
                            model="cloud-model", max_tokens=2048)
            self.save({"enabled": True, "active_id": "cloud", "profiles": [cloud]})
            snapshot = [
                {"role": "user", "content": "Предыдущий вопрос"},
                {"role": "assistant", "content": "Предыдущий ответ"},
                {"role": "user", "content": SELECTION_MESSAGE},
            ]
            body = self.body(profile_cloud := cloud, messages=snapshot)
            with patch.object(ai_settings, "polza_key", return_value="sk-cloud-secret") as key:
                rejected = self.chat(body)
                self.assertEqual(rejected.status_code, 428)
                self.assertEqual(self.mock.requests, [])
                key.assert_not_called()
                accepted = self.chat({**body, "cloud_consent": True})
            self.assertEqual(accepted.status_code, 200, accepted.text)
            self.assertEqual(self.mock.requests[-1]["headers"]["authorization"], "Bearer sk-cloud-secret")
            self.assertEqual(self.mock.requests[-1]["body"], {
                "model": "cloud-model",
                "messages": snapshot,
                "temperature": .3,
                "max_tokens": 2048,
                "stream": True,
            })
            self.assertNotIn("sk-cloud-secret", accepted.text)
            self.assertEqual(self.mock.requests[0]["body"]["messages"], snapshot)


if __name__ == "__main__":
    unittest.main()
