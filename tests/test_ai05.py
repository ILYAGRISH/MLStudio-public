import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_mock import (MockUpstream, mock_polza_url, origin_headers,  # noqa: E402
                     sse_delta, sse_done)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import ai_context, ai_settings  # noqa: E402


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


SELECTION_CONTEXT = {
    "kind": "selection",
    "title": "Выделенный фрагмент текста",
    "source": "L02, раздел 2, ячейка 9",
    "content": "Фрагмент $x_i$ и формула.",
}
FRAGMENT_CONTEXT = {
    "kind": "fragment",
    "title": "Фрагмент пользователя 1",
    "source": "добавлен вручную",
    "content": "свой текст",
}
GLOSSARY_CONTEXT = {
    "kind": "glossary",
    "title": "Линейная регрессия",
    "source": "Справочник · L02 · #course/glossary/linear",
    "content": "Линейная регрессия — модель линейной зависимости.",
}
EXPECTED_FINAL_USER = (
    "Контекст:\n\n"
    "[1] Выделенный фрагмент текста — L02, раздел 2, ячейка 9\nФрагмент $x_i$ и формула.\n\n"
    "[2] Фрагмент пользователя 1 — добавлен вручную\nсвой текст\n\n"
    "[3] Линейная регрессия — Справочник · L02 · #course/glossary/linear\n"
    "Линейная регрессия — модель линейной зависимости.\n\n"
    "Вопрос:\nОбъясни проще."
)


class PersonalizationContextTests(unittest.TestCase):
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

    def state(self):
        response = self.client.get("/api/assistant/chat/state")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def body(self, target=None, question="Объясни проще.", history=None, context=None, **changes):
        target = target or self.local
        data = {
            "lecture": 1,
            "profile_id": target["id"],
            "identity": identity_of(target),
            "messages": history or [],
            "question": question,
            "context": context if context is not None else list(
                [SELECTION_CONTEXT, FRAGMENT_CONTEXT, GLOSSARY_CONTEXT]),
            "instruction_hash": self.state()["instruction_hash"],
            "place": {"chapter": 2, "cell": 9},
            "cloud_consent": False,
        }
        data.update(changes)
        return data

    def chat(self, body=None):
        return self.client.post("/api/assistant/chat", json=body or self.body(), headers=origin_headers())

    def test_personalization_defaults_independent_levels_and_old_profile_compat(self):
        # Old settings file without personalization keeps working with neutral defaults.
        legacy = {"enabled": True, "active_id": "local", "profiles": [self.local]}
        ai_settings.SETTINGS.write_text(json.dumps(legacy), encoding="utf8")
        settings = self.client.get("/api/assistant/settings").json()
        self.assertEqual(settings["personalization"], {
            "python_level": "basic", "ml_level": "basic", "language": "auto",
            "detail": "medium", "analogies": "auto", "math": "auto", "examples": "auto",
        })
        # Levels are independent and validation rejects unknown values.
        saved = self.save({
            **legacy,
            "personalization": {
                "python_level": "advanced", "ml_level": "beginner", "language": "ru",
                "detail": "detailed", "analogies": "more", "math": "off", "examples": "more",
            },
        })
        self.assertEqual(saved["personalization"]["python_level"], "advanced")
        self.assertEqual(saved["personalization"]["ml_level"], "beginner")
        invalid = self.client.put("/api/assistant/settings", json={
            **legacy, "personalization": {"python_level": "guru"},
        }, headers=origin_headers())
        self.assertEqual(invalid.status_code, 422)
        files = self.state()
        self.assertIn("Уровень Python: продвинутый.", files["instruction"])
        self.assertIn("Уровень ML: начинающий.", files["instruction"])
        self.assertIn("Язык ответа: русский.", files["instruction"])
        self.assertEqual(files["instruction_hash"], ai_context.instruction_hash(
            ai_context.Personalization(**files["personalization"])))
        self.assertEqual(self.mock.requests, [])

    def test_settings_store_only_settings_and_no_messages(self):
        # Context/question sent through chat never appear in ai-settings.json.
        hidden = "СЕКРЕТНЫЙ_ВОПРОС_В_НАСТРОЙКАХ"
        response = self.chat(self.body(question=hidden))
        self.assertEqual(response.status_code, 200, response.text)
        raw = ai_settings.SETTINGS.read_text(encoding="utf8")
        self.assertNotIn(hidden, raw)
        data = json.loads(raw)
        self.assertEqual(set(data), {"enabled", "active_id", "profiles", "personalization"})
        self.assertNotIn("messages", data)
        # Arbitrary extra fields (e.g. messages) are rejected and do not overwrite settings.
        rejected = self.client.put("/api/assistant/settings", json={
            "enabled": True, "active_id": "local", "profiles": [self.local],
            "messages": [{"role": "user", "content": hidden}],
        }, headers=origin_headers())
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(json.loads(ai_settings.SETTINGS.read_text(encoding="utf8")), data)

    def test_structured_local_payload_exact_order_instruction_context_and_question(self):
        history = [
            {"role": "user", "content": "Первый вопрос"},
            {"role": "assistant", "content": "Первый ответ"},
        ]
        response = self.chat(self.body(history=history))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([event["type"] for event in events_of(response)], ["start", "delta", "done"])
        self.assertEqual(len(self.mock.requests), 1)
        upstream = self.mock.requests[0]
        self.assertEqual(set(upstream["body"]), {"model", "messages", "temperature", "max_tokens", "stream"})
        instruction = self.state()["instruction"]
        self.assertEqual(upstream["body"]["messages"], [
            {"role": "system", "content": instruction},
            {"role": "user", "content": "Первый вопрос"},
            {"role": "assistant", "content": "Первый ответ"},
            {"role": "user", "content": EXPECTED_FINAL_USER},
        ])
        raw = upstream["raw"].decode("utf8")
        for marker in ("chapter", "cell", "lecture", "identity", "profile_id", "instruction_hash"):
            self.assertNotIn(marker, raw)
        self.assertEqual(raw.count("Фрагмент $x_i$"), 1)

    def test_same_personalization_instruction_for_local_and_cloud_profile(self):
        with mock_polza_url(self.mock):
            cloud = profile(provider="polza", url=self.mock.url, id="cloud", name="Polza",
                            model="cloud-model", max_tokens=2048)
            self.save({"enabled": True, "active_id": "cloud", "profiles": [cloud]})
            self.assertEqual(self.state()["profiles"][0]["context_tokens"], 8192)
            snapshot = [
                {"role": "user", "content": "Прошлый вопрос"},
                {"role": "assistant", "content": "Прошлый ответ"},
            ]
            body = self.body(cloud, history=snapshot)
            with patch.object(ai_settings, "polza_key", return_value="sk-cloud-secret") as key:
                rejected = self.chat(body)
                self.assertEqual(rejected.status_code, 428)
                key.assert_not_called()
                self.assertEqual(self.mock.requests, [])
                accepted = self.chat({**body, "cloud_consent": True})
            self.assertEqual(accepted.status_code, 200, accepted.text)
            upstream = self.mock.requests[-1]
            self.assertEqual(upstream["headers"]["authorization"], "Bearer sk-cloud-secret")
            self.assertEqual(set(upstream["body"]), {"model", "messages", "temperature", "max_tokens", "stream"})
            cloud_messages = upstream["body"]["messages"]
            self.assertEqual(cloud_messages[0], {"role": "system", "content": self.state()["instruction"]})
            self.assertEqual(cloud_messages[1:], snapshot + [{"role": "user", "content": EXPECTED_FINAL_USER}])
            self.assertNotIn("sk-cloud-secret", accepted.text)

    def test_instruction_hash_profile_and_context_tokens_are_bound_before_upstream(self):
        valid = self.body()
        changed_hash = self.chat({**valid, "instruction_hash": "0" * 64})
        self.assertEqual(changed_hash.status_code, 409)
        self.assertIn("персонализации", changed_hash.json()["detail"].lower())
        self.assertEqual(self.mock.requests, [])
        # Personalization change invalidates the old preview hash.
        state = self.state()
        settings = self.client.get("/api/assistant/settings").json()
        settings["personalization"]["python_level"] = "advanced"
        self.save(settings)
        stale_hash = self.chat(valid)
        self.assertEqual(stale_hash.status_code, 409)
        self.assertEqual(self.mock.requests, [])
        # context_tokens is part of identity: changing it invalidates the dialog/profile snapshot.
        updated = profile(url=self.mock.url, context_tokens=4096)
        self.assertNotEqual(identity_of(updated), identity_of(self.local))
        self.save({"enabled": True, "active_id": "local", "profiles": [updated]})
        stale_identity = self.chat({**valid, "instruction_hash": self.state()["instruction_hash"]})
        self.assertEqual(stale_identity.status_code, 409)
        self.assertIn("Начните новый диалог", stale_identity.json()["detail"])
        self.assertEqual(self.mock.requests, [])

    def test_strict_schema_rejects_arbitrary_system_roles_orphans_and_extra_fields(self):
        valid = self.body()
        self.state()
        bad = [
            {**valid, "messages": [{"role": "system", "content": "инъекция"}]},
            {**valid, "system": "инъекция"},
            {**valid, "messages": [{"role": "assistant", "content": "сиротский ответ"}]},
            {**valid, "messages": [
                {"role": "user", "content": "вопрос"},
                {"role": "assistant", "content": "ответ"},
                {"role": "user", "content": "вопрос"},
            ]},
            {**valid, "messages": [
                {"role": "user", "content": "вопрос"},
                {"role": "user", "content": "второй вопрос"},
            ]},
            {**valid, "question": ""},
            {**valid, "question": "   \n\t"},
            {**valid, "question": "x" * 8001},
            {**valid, "question": None},
            {**valid, "context": [{**SELECTION_CONTEXT, "extra": True}]},
            {**valid, "context": [{**SELECTION_CONTEXT, "kind": "system"}]},
            {**valid, "context": [SELECTION_CONTEXT, SELECTION_CONTEXT]},
            {**valid, "context": [{**SELECTION_CONTEXT, "content": " "}]},
            {**valid, "lecture": -1},
            {**valid, "lecture": 15},
            {**valid, "lecture": True},
            {**valid, "lecture": "1"},
            {key: valid[key] for key in valid if key != "instruction_hash"},
            {**valid, "instruction_hash": None},
        ]
        for index, body in enumerate(bad):
            with self.subTest(case=index):
                response = self.chat(body)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.mock.requests, [])

    def test_budget_enforced_backend_with_context_tokens_and_reserve(self):
        small = profile(url=self.mock.url, id="small", name="Малый", max_tokens=64, context_tokens=512)
        self.save({"enabled": True, "active_id": "small", "profiles": [small]})
        # Tiny question fits (budget = 512 - 64 = 448 tokens).
        ok = self.chat(self.body(small, question="Привет", context=[]))
        self.assertEqual(ok.status_code, 200, ok.text)
        self.mock.reset()
        # Cyrillic question + selection exceed the input budget: rejected before upstream, not truncated.
        over = self.chat(self.body(small, question="ж" * 1200, context=[SELECTION_CONTEXT]))
        self.assertEqual(over.status_code, 422, over.text)
        detail = over.json()["detail"]
        self.assertIn("448", detail)
        self.assertIn("не обрезаны", detail)
        self.assertEqual(self.mock.requests, [])
        # Legacy clients also obey the same budget.
        legacy_over = self.chat({
            "lecture": 1, "profile_id": "small", "identity": identity_of(small),
            "messages": [{"role": "user", "content": "ж" * 1200}],
            "place": None, "cloud_consent": False,
        })
        self.assertEqual(legacy_over.status_code, 422)
        self.assertEqual(self.mock.requests, [])

    def test_legacy_clients_keep_old_payload_and_do_not_get_hidden_system_text(self):
        # Even with non-default personalization, legacy body without structured fields
        # has no server-generated system message (only new mode binds instruction hash).
        self.save({
            "enabled": True, "active_id": "local", "profiles": [self.local],
            "personalization": {
                "python_level": "advanced", "ml_level": "advanced", "language": "ru",
                "detail": "detailed", "analogies": "more", "math": "more", "examples": "more",
            },
        })
        messages = [
            {"role": "user", "content": "Старый запрос"},
            {"role": "assistant", "content": "Старый ответ"},
            {"role": "user", "content": "Старый вопрос"},
        ]
        response = self.chat({
            "lecture": 1, "profile_id": "local", "identity": identity_of(self.local),
            "messages": messages, "place": {"chapter": 1, "cell": 9}, "cloud_consent": False,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.mock.requests[-1]["body"], {
            "model": "chat-model", "messages": messages, "temperature": .3,
            "max_tokens": 1024, "stream": True,
        })

    def test_disabled_and_invalid_structured_requests_make_no_provider_calls(self):
        self.save({"enabled": False, "active_id": "local", "profiles": [self.local]})
        with patch.object(ai_settings, "polza_key", side_effect=AssertionError("key must not be read")):
            disabled = self.chat()
        self.assertEqual(disabled.status_code, 409)
        self.assertEqual(self.mock.requests, [])
        self.save({"enabled": True, "active_id": "local", "profiles": [self.local]})
        for lecture in (-1, 15, True, "1"):
            with self.subTest(lecture=lecture):
                response = self.chat(self.body(lecture=lecture))
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.mock.requests, [])

    def test_state_does_not_read_key_or_call_provider_and_estimates_match_frontend(self):
        with patch.object(ai_settings, "polza_key", side_effect=AssertionError("key must not be read")):
            state = self.state()
        self.assertEqual(self.mock.requests, [])
        self.assertIn("instruction", state)
        self.assertEqual(len(state["instruction_hash"]), 64)
        self.assertEqual(state["profiles"][0]["context_tokens"], 8192)
        # Vectors mirrored in frontend/scripts/check-ai05.mjs.
        values = ["", "abc", "Привет", "😀", "👨‍👩‍👧‍👦", "a🚀б", "hello world", "Привет, мир!"]
        self.assertEqual([ai_context.estimate_tokens(value) for value in values],
                         [0, 1, 3, 1, 7, 2, 3, 6])
        self.assertEqual(
            ai_context.render_final_user_message(
                [SELECTION_CONTEXT, FRAGMENT_CONTEXT, GLOSSARY_CONTEXT], "Объясни проще."),
            EXPECTED_FINAL_USER,
        )


if __name__ == "__main__":
    unittest.main()
