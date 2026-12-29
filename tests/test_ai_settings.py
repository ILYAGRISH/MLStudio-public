import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_mock import MockUpstream, free_port, mock_polza_url, origin_headers  # noqa: E402

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from backend import ai_settings  # noqa: E402


def local_profile(**changes):
    data = {
        "id": "local", "name": "Локальный", "provider": "ollama", "url": "http://127.0.0.1:11434/v1",
        "model": "test-model", "temperature": .3, "max_tokens": 1024, "context_tokens": 8192,
    }
    data.update(changes)
    return data


def polza_profile(url="https://polza.ai/api/v1", **changes):
    data = {
        "id": "cloud", "name": "Polza", "provider": "polza", "url": url,
        "model": "openai/gpt-4o", "temperature": .3, "max_tokens": 1024, "context_tokens": 8192,
    }
    data.update(changes)
    return data


def settings_body(enabled=True, active="local", profiles=None):
    return {"enabled": enabled, "active_id": active, "profiles": profiles or [local_profile()]}


class AssistantSettingsTests(unittest.TestCase):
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
        self.mock.responder = None
        self.client = TestClient(self.app)

    def tearDown(self):
        ai_settings.SETTINGS = self.original
        self.temp.cleanup()

    def save(self, body):
        response = self.client.put("/api/assistant/settings", json=body, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_defaults_and_profile_validation(self):
        response = self.client.get("/api/assistant/settings")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["enabled"])
        self.assertEqual(data["active_id"], "ollama")
        self.assertEqual({item["provider"] for item in data["profiles"]},
                         {"ollama", "llama-cpp", "lm-studio", "polza"})
        self.assertFalse(ai_settings.SETTINGS.exists())

        with self.assertRaises(ValidationError):
            ai_settings.Profile(**polza_profile(url="https://example.com/v1"))
        bad_urls = [
            "http://example.com:1234/v1",
            "http://user@127.0.0.1:1234/v1",
            "http://127.0.0.1/v1",
            "http://127.0.0.1:1234/v1?x=1",
            "http://127.0.0.1:1234/v1#fragment",
            "ftp://127.0.0.1:1234/v1",
            "http://127.0.0.1:1234/v1 bad",
        ]
        for url in bad_urls:
            with self.subTest(url=url), self.assertRaises(ValidationError):
                ai_settings.Profile(**local_profile(url=url))
        valid = ai_settings.Profile(**local_profile(url="http://localhost:11434/v1/"))
        self.assertEqual(valid.url, "http://localhost:11434/v1")
        with self.assertRaises(ValidationError):
            ai_settings.Profile(**local_profile(max_tokens=8192, context_tokens=8192))
        with self.assertRaises(ValidationError):
            ai_settings.Settings(enabled=True, active_id="local",
                                 profiles=[local_profile(), local_profile()])
        with self.assertRaises(ValidationError):
            ai_settings.Settings(enabled=True, active_id="missing", profiles=[local_profile()])
        invalid = self.client.put("/api/assistant/settings", json=settings_body(profiles=[
            polza_profile(url="https://example.com/v1")]), headers=origin_headers())
        self.assertEqual(invalid.status_code, 422)

    def test_same_origin_and_atomic_persistence(self):
        body = settings_body(enabled=False)
        self.assertEqual(self.client.put("/api/assistant/settings", json=body).status_code, 403)
        self.assertEqual(self.client.put("/api/assistant/settings", json=body,
                                         headers={"Origin": "http://evil.test", "X-MLStudio": "ai-settings"}).status_code, 403)
        self.assertEqual(self.client.put("/api/assistant/settings", json=body,
                                         headers={"Origin": "http://testserver", "X-MLStudio": "live"}).status_code, 403)
        self.assertFalse(ai_settings.SETTINGS.exists())

        saved = self.save(body)
        self.assertEqual(saved["enabled"], False)
        self.assertTrue(ai_settings.SETTINGS.exists())
        self.assertEqual(self.client.get("/api/assistant/settings").json(), saved)
        changed = settings_body(enabled=True, profiles=[local_profile(model="other")])
        saved_changed = self.save(changed)
        self.assertEqual(self.client.get("/api/assistant/settings").json(), saved_changed)
        self.assertNotIn("sk-", ai_settings.SETTINGS.read_text(encoding="utf8"))

    def test_disabled_setting_blocks_all_provider_calls(self):
        self.save(settings_body(enabled=False, profiles=[local_profile(url=self.mock.url, model="m")]))
        profile = local_profile(url=self.mock.url, model="m")
        with patch.object(ai_settings, "polza_key", side_effect=AssertionError("key must not be read")):
            models = self.client.post("/api/assistant/models", json=profile, headers=origin_headers())
            probe = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
            start = self.client.post("/api/assistant/llama/start", json=profile, headers=origin_headers())
        self.assertEqual(models.status_code, 409)
        self.assertEqual(probe.status_code, 409)
        self.assertEqual(start.status_code, 409)
        self.assertEqual(self.mock.requests, [])

    def test_models_and_local_probe_payload(self):
        self.save(settings_body(enabled=True, profiles=[
            local_profile(url=self.mock.url, model="chat-model", temperature=.4, max_tokens=4096)]))

        def respond(handler, record):
            if record["method"] == "GET":
                self.mock.send_json(handler, 200, {"data": [
                    {"id": "b"}, {"id": "a"}, {"id": "b"}, {"id": 3}, {"no": "id"}]})
            else:
                self.mock.send_json(handler, 200, {"choices": [{"message": {"content": "  Готов.  "}}]})

        self.mock.responder = respond
        profile = local_profile(url=self.mock.url, model="chat-model", temperature=.4, max_tokens=4096)
        models = self.client.post("/api/assistant/models", json=profile, headers=origin_headers())
        self.assertEqual(models.status_code, 200)
        self.assertEqual(models.json(), {"models": ["a", "b"]})
        self.assertEqual(self.mock.requests[0]["path"], "/v1/models")
        self.assertEqual(self.mock.requests[0]["method"], "GET")
        self.assertNotIn("authorization", self.mock.requests[0]["headers"])

        probe = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
        self.assertEqual(probe.status_code, 200)
        self.assertEqual(probe.json(), {"text": "Готов."})
        request = self.mock.requests[-1]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["method"], "POST")
        self.assertNotIn("authorization", request["headers"])
        self.assertEqual(request["body"], {
            "model": "chat-model",
            "messages": [{"role": "user", "content": "Ответь одним словом: готов."}],
            "temperature": .4,
            "max_tokens": 512,
            "stream": False,
        })

    def test_probe_reports_safe_upstream_errors(self):
        self.save(settings_body(enabled=True, profiles=[
            local_profile(url=self.mock.url, model="m", max_tokens=4096)]))
        profile = local_profile(url=self.mock.url, model="m", max_tokens=4096)
        cases = [(401, "Провайдер не принял ключ доступа."), (403, "Нет доступа у этого ключа."),
                 (402, "Провайдер сообщил о нехватке средств."), (429, "Провайдер ограничил число запросов."),
                 (404, "Сервер не нашёл этот путь API или выбранную модель."), (500, "Сервер вернул HTTP 500.")]
        for status, expected in cases:
            with self.subTest(status=status):
                self.mock.responder = lambda h, r, status=status: self.mock.send_raw(
                    h, status, '{"error":"sk-leak-secret"}')
                response = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["detail"], expected)
                self.assertNotIn("sk-leak-secret", response.text)
        self.mock.responder = lambda h, r: self.mock.send_json(h, 200, {"choices": [{"message": {"content": " "}}]})
        response = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
        self.assertEqual(response.status_code, 502)
        self.assertIn("не вернула текст", response.json()["detail"])
        self.mock.responder = lambda h, r: self.mock.send_raw(h, 200, "not json")
        response = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
        self.assertEqual(response.status_code, 502)
        self.assertIn("неизвестном формате", response.json()["detail"])

    def test_disabled_model_blocks_before_upstream_and_connection_error_is_safe(self):
        self.save(settings_body(enabled=True, profiles=[local_profile()]))
        response = self.client.post("/api/assistant/probe", json=local_profile(model=""),
                                    headers=origin_headers())
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.mock.requests, [])
        closed_url = f"http://127.0.0.1:{free_port()}/v1"
        self.save(settings_body(enabled=True, profiles=[local_profile(url=closed_url, model="m")]))
        profile = local_profile(url=closed_url, model="m")
        response = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], "Не удалось подключиться. Проверьте адрес и запуск сервера.")

    def test_polza_probe_uses_vault_key_and_caps_tokens(self):
        with mock_polza_url(self.mock):
            profile = polza_profile(url=self.mock.url, temperature=.2, max_tokens=4096)
            self.save(settings_body(enabled=True, active="cloud", profiles=[profile]))
            self.mock.responder = lambda h, r: self.mock.send_json(
                h, 200, {"choices": [{"message": {"content": "Готов."}}]})
            with patch.object(ai_settings, "polza_key", return_value="sk-test-secret-123"):
                response = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
            self.assertEqual(response.status_code, 200, response.text)
            request = self.mock.requests[-1]
            self.assertEqual(request["headers"]["authorization"], "Bearer sk-test-secret-123")
            self.assertEqual(request["body"]["max_tokens"], 128)
            self.assertEqual(request["body"]["temperature"], .2)
            self.assertEqual(request["body"]["model"], "openai/gpt-4o")
            self.assertNotIn("sk-test-secret-123", response.text)

            self.mock.reset()
            with patch.object(ai_settings, "polza_key", return_value=None):
                missing = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
            self.assertEqual(missing.status_code, 422)
            self.assertIn("ключ Polza AI", missing.json()["detail"])
            self.assertEqual(self.mock.requests, [])

            self.mock.responder = lambda h, r: self.mock.send_raw(h, 401, "sk-test-secret-123")
            with patch.object(ai_settings, "polza_key", return_value="sk-test-secret-123"):
                failed = self.client.post("/api/assistant/probe", json=profile, headers=origin_headers())
            self.assertEqual(failed.status_code, 502)
            self.assertEqual(failed.json()["detail"], "Провайдер не принял ключ доступа.")
            self.assertNotIn("sk-test-secret-123", failed.text)

    def test_credential_storage_is_separate_from_profiles(self):
        class FakeVault:
            def __init__(self):
                self.data = {}

            def get_password(self, service, account):
                return self.data.get((service, account))

            def set_password(self, service, account, value):
                self.data[(service, account)] = value

            def delete_password(self, service, account):
                self.data.pop((service, account), None)

        vault = FakeVault()
        with patch.object(ai_settings, "vault", return_value=vault):
            self.assertEqual(self.client.get("/api/assistant/credential").json(),
                             {"configured": False, "available": True})
            for bad in ("   ", "has space", "ключ", "x" * 4097):
                response = self.client.put("/api/assistant/credential", json={"key": bad},
                                           headers=origin_headers())
                self.assertEqual(response.status_code, 422, bad[:20])
            empty = self.client.put("/api/assistant/credential", json={"key": ""},
                                    headers=origin_headers())
            self.assertEqual(empty.status_code, 200)
            self.assertEqual(vault.data, {})
            saved = self.client.put("/api/assistant/credential", json={"key": "sk-test"},
                                    headers=origin_headers())
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json(), {"configured": True, "available": True})
            self.assertEqual(vault.data, {("ML Studio", "Polza AI"): "sk-test"})
            self.assertEqual(self.client.get("/api/assistant/credential").json(),
                             {"configured": True, "available": True})
            removed = self.client.put("/api/assistant/credential", json={"key": None},
                                      headers=origin_headers())
            self.assertEqual(removed.json(), {"configured": False, "available": True})
            self.assertEqual(vault.data, {})
        with patch.object(ai_settings, "vault", side_effect=OSError("no vault")):
            self.assertEqual(self.client.get("/api/assistant/credential").json(),
                             {"configured": False, "available": False})
            failed = self.client.put("/api/assistant/credential", json={"key": "sk-test"},
                                     headers=origin_headers())
            self.assertEqual(failed.status_code, 503)

    def test_loaded_models_and_unload(self):
        profile = local_profile(url=self.mock.url, model="m")
        self.save(settings_body(enabled=True, profiles=[profile]))
        state = {"loaded": True}

        def respond(handler, record):
            if record["path"].endswith("/api/ps"):
                models = [{"model": "m1", "name": "m1"}] if state["loaded"] else []
                self.mock.send_json(handler, 200, {"models": models})
            elif record["path"].endswith("/api/generate"):
                state["loaded"] = False
                self.mock.send_json(handler, 200, {"done": True})
            else:
                self.mock.send_json(handler, 200, {})

        self.mock.responder = respond
        loaded = self.client.post("/api/assistant/loaded", json=profile, headers=origin_headers())
        self.assertEqual(loaded.status_code, 200)
        self.assertEqual(loaded.json(), {"models": [{"id": "m1", "name": "m1"}]})
        unloaded = self.client.post("/api/assistant/unload", json={"profile": profile, "instance_id": "m1"},
                                    headers=origin_headers())
        self.assertEqual(unloaded.status_code, 200)
        self.assertEqual(unloaded.json(), {"models": [], "loaded": False})
        generate = [r for r in self.mock.requests if r["path"].endswith("/api/generate")]
        self.assertEqual(generate[0]["body"], {"model": "m1", "keep_alive": 0})


if __name__ == "__main__":
    unittest.main()
