import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import anyio

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai_mock import (MockUpstream, free_port, http_client_headers, mock_polza_url,  # noqa: E402
                     origin_headers, serve_app, sse_delta, sse_done, sse_line)

import httpx  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import ai_settings  # noqa: E402


def local_profile(url, **changes):
    data = {
        "id": "local", "name": "Локальный", "provider": "ollama", "url": url,
        "model": "chat-model", "temperature": .4, "max_tokens": 2048, "context_tokens": 8192,
    }
    data.update(changes)
    return data


def cloud_profile(url, **changes):
    data = {
        "id": "cloud", "name": "Polza", "provider": "polza", "url": url,
        "model": "openai/gpt-4o", "temperature": .25, "max_tokens": 2048, "context_tokens": 8192,
    }
    data.update(changes)
    return data


def identity_of(profile):
    return ai_settings.profile_identity(ai_settings.Profile(**profile))


def settings_body(enabled=True, active="local", profiles=None):
    return {"enabled": enabled, "active_id": active, "profiles": profiles or []}


def events_of(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class AssistantChatTests(unittest.TestCase):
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
        self.profile = local_profile(self.mock.url)
        self.save(settings_body(enabled=True, active="local", profiles=[self.profile]))

    def tearDown(self):
        ai_settings.SETTINGS = self.original
        self.temp.cleanup()

    def save(self, body):
        response = self.client.put("/api/assistant/settings", json=body, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def body(self, profile=None, messages=None, **changes):
        target = profile or self.profile
        data = {
            "lecture": 1,
            "profile_id": target["id"],
            "identity": identity_of(target),
            "messages": messages or [{"role": "user", "content": "Привет"}],
            "place": {"chapter": 2, "cell": 9},
            "cloud_consent": False,
        }
        data.update(changes)
        return data

    def chat(self, body=None, headers=None, **kwargs):
        return self.client.post("/api/assistant/chat", json=body or self.body(),
                                headers=origin_headers() if headers is None else headers, **kwargs)

    def test_strict_schema_rejects_bad_bodies_without_upstream(self):
        self.mock.responder = lambda h, r: self.mock.send_sse(h, [sse_delta("x"), sse_done()])
        valid = self.body()
        bad_bodies = []
        for lecture in (-1, 15, 16, "L02", "1", "14", True, False, 1.0, None):
            bad_bodies.append({**valid, "lecture": lecture})
        for key in ("url", "model", "api_key", "system", "api_url", "profile"):
            bad_bodies.append({**valid, key: "injected"})
        bad_bodies.extend([
            {**valid, "profile_id": "UPPER"},
            {**valid, "profile_id": ""},
            {**valid, "identity": "abc"},
            {**valid, "identity": "A" * 64},
            {**valid, "messages": []},
            {**valid, "messages": [{"role": "assistant", "content": "ответ"}]},
            {**valid, "messages": [{"role": "system", "content": "инструкция"},
                                   {"role": "user", "content": "вопрос"}]},
            {**valid, "messages": [{"role": "tool", "content": "x"}]},
            {**valid, "messages": [{"role": "user", "content": "вопрос"},
                                   {"role": "assistant", "content": "ответ"}]},
            {**valid, "messages": [{"role": "user", "content": ""}]},
            {**valid, "messages": [{"role": "user", "content": "   \n\t"}]},
            {**valid, "messages": [{"role": "user", "content": "x" * 8001}]},
            {**valid, "messages": [{"role": "user", "content": "x", "name": "extra"}]},
            {**valid, "place": {"chapter": 1, "cell": 2, "extra": True}},
            {**valid, "place": {"chapter": -1, "cell": 2}},
            {**valid, "place": {"chapter": 1, "cell": "cell-2"}},
            {**valid, "place": {"chapter": 1, "cell": -1}},
            {**valid, "cloud_consent": "yes"},
            {**valid, "messages": [{"role": "user" if i % 2 == 0 else "assistant",
                                    "content": "x" * 7000} for i in range(4)]},
            {**valid, "messages": [{"role": "user" if i % 2 == 0 else "assistant",
                                    "content": "x"} for i in range(41)]},
        ])
        for index, body in enumerate(bad_bodies):
            with self.subTest(case=index):
                response = self.chat(body=body)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.mock.requests, [])

    def test_preconditions_reject_before_any_upstream_request(self):
        valid = self.body()
        for headers in ({}, {"Origin": "http://evil.test", "X-MLStudio": "ai-settings"},
                        {"Origin": "http://testserver", "X-MLStudio": "live"},
                        {"Origin": "http://testserver"}):
            with self.subTest(headers=headers):
                response = self.chat(body=valid, headers=headers)
                self.assertEqual(response.status_code, 403)
        self.assertEqual(self.mock.requests, [])

        self.save(settings_body(enabled=False, profiles=[self.profile]))
        with patch.object(ai_settings, "polza_key", side_effect=AssertionError("key must not be read")):
            disabled = self.chat(body=valid)
        self.assertEqual(disabled.status_code, 409)
        self.assertIn("включите", disabled.json()["detail"])
        self.assertEqual(self.mock.requests, [])

        self.save(settings_body(enabled=True, profiles=[self.profile]))
        unknown = self.chat(body={**valid, "profile_id": "missing"})
        self.assertEqual(unknown.status_code, 409)
        stale = self.chat(body={**valid, "identity": identity_of(local_profile(self.mock.url, model="old"))})
        self.assertEqual(stale.status_code, 409)
        self.assertIn("Начните новый диалог", stale.json()["detail"])
        self.assertEqual(self.mock.requests, [])

        no_model_profile = local_profile(self.mock.url, model="")
        self.save(settings_body(enabled=True, profiles=[no_model_profile]))
        no_model = self.chat(body=self.body(profile=no_model_profile))
        self.assertEqual(no_model.status_code, 422)
        self.assertIn("модель", no_model.json()["detail"].lower())
        self.assertEqual(self.mock.requests, [])
        self.save(settings_body(enabled=True, profiles=[self.profile]))

    def test_local_stream_payload_utf8_and_service_chunks(self):
        messages = [
            {"role": "user", "content": "Первый вопрос"},
            {"role": "assistant", "content": "Первый видимый ответ"},
            {"role": "user", "content": "Второй вопрос"},
        ]
        cyrillic = sse_delta("Привет, ").encode("utf8")
        split = len(sse_delta("Привет, ").encode("utf8")) - 10
        chunks = [
            b": keep-alive\n\n",
            ("event: message\n" + sse_line({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})).encode("utf8"),
            cyrillic[:split],
            cyrillic[split:],
            sse_delta("", reasoning_content="секретные размышления"),
            sse_line({"choices": [], "usage": {"total_tokens": 4}}),
            sse_line({"object": "service", "note": "ignored"}),
            sse_delta("мир"),
            sse_delta("!").replace("\n\n", "\r\n\r\n").encode("utf8"),
            sse_line({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            sse_done(),
        ]
        self.mock.responder = lambda h, r: self.mock.send_sse(h, chunks)
        response = self.chat(body=self.body(messages=messages, place={"chapter": 1, "cell": 9}))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("application/x-ndjson", response.headers["content-type"])
        self.assertIn("charset=utf-8", response.headers["content-type"].lower())
        self.assertIn("no-cache", response.headers["cache-control"])
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        raw_text = response.content.decode("utf8")
        self.assertNotIn("секретные размышления", raw_text)
        self.assertNotIn("reasoning_content", raw_text)
        events = events_of(response)
        self.assertEqual(events[0], {"type": "start", "model": "chat-model", "profile": "Локальный", "mode": "local"})
        deltas = [event["text"] for event in events if event["type"] == "delta"]
        self.assertEqual(deltas, ["Привет, ", "мир", "!"])
        self.assertEqual([event for event in events if event["type"] == "done"], [{"type": "done"}])
        self.assertFalse([event for event in events if event["type"] == "error"])

        self.assertEqual(len(self.mock.requests), 1)
        upstream = self.mock.requests[0]
        self.assertEqual(upstream["path"], "/v1/chat/completions")
        self.assertEqual(upstream["method"], "POST")
        self.assertNotIn("authorization", upstream["headers"])
        self.assertEqual(upstream["body"], {
            "model": "chat-model",
            "messages": messages,
            "temperature": .4,
            "max_tokens": 2048,
            "stream": True,
        })
        raw_upstream = upstream["raw"].decode("utf8")
        for marker in ("chapter", "cell", "lecture", "identity", "profile_id", "url", "first question"):
            self.assertNotIn(marker, raw_upstream)

    def test_reasoning_only_and_finish_reason_without_done(self):
        self.mock.responder = lambda h, r: self.mock.send_sse(h, [
            sse_delta("", reasoning_content="только мысли"),
        ])
        response = self.chat()
        self.assertEqual(response.status_code, 200)
        events = events_of(response)
        self.assertEqual([event["type"] for event in events], ["start", "error"])
        self.assertNotIn("только мысли", response.text)
        self.assertIn("прервано", events[-1]["message"])

        self.mock.responder = lambda h, r: self.mock.send_sse(h, [
            sse_delta("Готово"),
            sse_line({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        ])
        events = events_of(self.chat())
        self.assertEqual([event["type"] for event in events], ["start", "delta", "done"])
        self.assertEqual(events[1]["text"], "Готово")

    def test_length_limit_reports_error_and_preserves_partial_answer(self):
        for text in ("", "Начало ответа"):
            with self.subTest(text=text):
                self.mock.responder = lambda h, r: self.mock.send_sse(h, [
                    sse_delta(text, reasoning_content="внутренний текст"),
                    sse_line({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}),
                    sse_done(),
                ])
                response = self.chat()
                events = events_of(response)
                self.assertEqual(events[0]["type"], "start")
                self.assertEqual(events[1:-1], [{"type": "delta", "text": text}] if text else [])
                self.assertEqual(events[-1]["type"], "error")
                self.assertIn("лимита ответа", events[-1]["message"])
                self.assertNotIn("внутренний текст", response.text)

    def test_cloud_consent_payload_key_and_safety(self):
        with mock_polza_url(self.mock):
            profile = cloud_profile(self.mock.url)
            self.save(settings_body(enabled=True, active="cloud", profiles=[profile]))
            self.mock.responder = lambda h, r: self.mock.send_sse(h, [
                sse_delta("Облачный ответ"), sse_done()])
            with patch.object(ai_settings, "polza_key", return_value="sk-cloud-secret-999") as key:
                no_consent = self.chat(body=self.body(profile=profile))
                self.assertEqual(no_consent.status_code, 428)
                self.assertEqual(self.mock.requests, [])
                key.assert_not_called()
                explicit_false = self.chat(body=self.body(profile=profile, cloud_consent=False))
                self.assertEqual(explicit_false.status_code, 428)
                self.assertEqual(self.mock.requests, [])
                response = self.chat(body=self.body(profile=profile, cloud_consent=True))
            self.assertEqual(response.status_code, 200, response.text)
            self.assertNotIn("sk-cloud-secret-999", response.text)
            events = events_of(response)
            self.assertEqual(events[0]["mode"], "cloud")
            self.assertEqual(events[0]["model"], "openai/gpt-4o")
            self.assertEqual([event["text"] for event in events if event["type"] == "delta"], ["Облачный ответ"])
            self.assertIn({"type": "done"}, events)
            upstream = self.mock.requests[-1]
            self.assertEqual(upstream["headers"]["authorization"], "Bearer sk-cloud-secret-999")
            self.assertEqual(upstream["body"], {
                "model": "openai/gpt-4o",
                "messages": [{"role": "user", "content": "Привет"}],
                "temperature": .25,
                "max_tokens": 2048,
                "stream": True,
            })
            self.assertNotIn("sk-cloud-secret-999", upstream["raw"].decode("utf8"))

            self.mock.reset()
            with patch.object(ai_settings, "polza_key", return_value=None):
                no_key = self.chat(body=self.body(profile=profile, cloud_consent=True))
            self.assertEqual(no_key.status_code, 422)
            self.assertIn("ключ Polza AI", no_key.json()["detail"])
            self.assertEqual(self.mock.requests, [])

            self.mock.responder = lambda h, r: self.mock.send_raw(h, 401, "sk-cloud-secret-999 invalid key")
            with patch.object(ai_settings, "polza_key", return_value="sk-cloud-secret-999"):
                failed = self.chat(body=self.body(profile=profile, cloud_consent=True))
            self.assertEqual(failed.status_code, 200)
            failed_events = events_of(failed)
            self.assertEqual([event["type"] for event in failed_events], ["start", "error"])
            self.assertEqual(failed_events[1]["message"], "Провайдер не принял ключ доступа.")
            self.assertNotIn("sk-cloud-secret-999", failed.text)

    def test_premature_eof_partial_answer_and_safe_errors(self):
        self.mock.responder = lambda h, r: self.mock.send_sse(h, [sse_delta("Частичный ответ ")])
        response = self.chat()
        self.assertEqual(response.status_code, 200)
        events = events_of(response)
        self.assertEqual([event["type"] for event in events], ["start", "delta", "error"])
        self.assertEqual(events[1]["text"], "Частичный ответ ")
        self.assertEqual(events[2]["message"], "Соединение прервано до завершения ответа.")

        cases = [
            ("malformed", [sse_delta("часть"), "data: {bad json\n\n"],
             "Сервер вернул некорректный поток."),
            ("error-chunk", [sse_delta("часть"), sse_line({"error": {"message": "SECRET sk-key-123"}})],
             "Сервер сообщил об ошибке."),
            ("bad-utf8", [sse_delta("часть"), b"data: \xff\xfe\n\n"],
             "Сервер вернул текст в неизвестной кодировке."),
        ]
        for name, chunks, expected in cases:
            with self.subTest(case=name):
                self.mock.reset()
                self.mock.responder = lambda h, r, chunks=chunks: self.mock.send_sse(h, chunks)
                response = self.chat()
                self.assertEqual(response.status_code, 200)
                events = events_of(response)
                self.assertEqual(events[0]["type"], "start")
                self.assertEqual(events[1], {"type": "delta", "text": "часть"})
                self.assertEqual(events[-1], {"type": "error", "message": expected})
                self.assertNotIn("SECRET", response.text)
                self.assertNotIn("sk-key-123", response.text)

    def test_redirects_http_errors_and_unreachable_upstream_are_safe(self):
        self.mock.responder = lambda h, r: self.mock.send_raw(
            h, 302, "redirect", headers={"Location": self.mock.url + "/elsewhere"})
        redirect = self.chat()
        self.assertEqual(redirect.status_code, 200)
        redirect_events = events_of(redirect)
        self.assertEqual([event["type"] for event in redirect_events], ["start", "error"])
        self.assertIn("перенаправление", redirect_events[-1]["message"])
        self.assertEqual(len(self.mock.requests), 1)

        self.mock.reset()
        self.mock.responder = lambda h, r: self.mock.send_raw(h, 500, "secret sk-leak body")
        failed = self.chat()
        self.assertEqual(failed.status_code, 200)
        failed_events = events_of(failed)
        self.assertEqual([event["type"] for event in failed_events], ["start", "error"])
        self.assertEqual(failed_events[-1]["message"], "Сервер вернул HTTP 500.")
        self.assertNotIn("sk-leak", failed.text)
        self.assertEqual(len(self.mock.requests), 1)

        self.mock.reset()
        self.mock.responder = lambda h, r: self.mock.send_raw(
            h, 402, "insufficient funds sk-balance-secret")
        no_funds = self.chat()
        self.assertEqual(no_funds.status_code, 200)
        no_funds_events = events_of(no_funds)
        self.assertEqual([event["type"] for event in no_funds_events], ["start", "error"])
        self.assertEqual(no_funds_events[-1]["message"],
                         "Провайдер сообщил о нехватке средств.")
        self.assertNotIn("sk-balance-secret", no_funds.text)
        self.assertEqual(len(self.mock.requests), 1)

        dead = local_profile(f"http://127.0.0.1:{free_port()}/v1")
        self.save(settings_body(enabled=True, profiles=[dead]))
        unreachable = self.chat(body=self.body(profile=dead))
        self.assertEqual(unreachable.status_code, 200)
        unreachable_events = events_of(unreachable)
        self.assertEqual([event["type"] for event in unreachable_events], ["start", "error"])
        self.assertEqual(unreachable_events[-1]["message"],
                         "Не удалось подключиться. Проверьте адрес и запуск сервера.")

    def test_chat_state_lists_opaque_identities_without_provider_calls(self):
        state = self.client.get("/api/assistant/chat/state")
        self.assertEqual(state.status_code, 200)
        data = state.json()
        self.assertTrue(data["enabled"])
        self.assertEqual(data["active_id"], "local")
        item = data["profiles"][0]
        self.assertEqual(set(item), {"id", "name", "provider", "model", "max_tokens", "context_tokens", "mode", "identity"})
        self.assertEqual(item["mode"], "local")
        self.assertEqual(item["max_tokens"], 2048)
        self.assertEqual(item["context_tokens"], 8192)
        self.assertEqual(item["identity"], identity_of(self.profile))
        self.assertNotIn("url", json.dumps(data))
        self.assertEqual(self.mock.requests, [])

        updated = local_profile(self.mock.url, max_tokens=4096)
        self.save(settings_body(enabled=True, active="local", profiles=[updated]))
        item = self.client.get("/api/assistant/chat/state").json()["profiles"][0]
        self.assertEqual(item["max_tokens"], 4096)
        self.assertNotEqual(item["identity"], identity_of(self.profile))
        self.assertEqual(item["identity"], identity_of(updated))

        with mock_polza_url(self.mock):
            cloud = cloud_profile(self.mock.url, max_tokens=1024)
            self.save(settings_body(enabled=False, active="cloud", profiles=[cloud]))
            with patch.object(ai_settings, "polza_key", side_effect=AssertionError("must not read key")):
                data = self.client.get("/api/assistant/chat/state").json()
            self.assertFalse(data["enabled"])
            self.assertEqual(data["profiles"][0]["mode"], "cloud")
            self.assertEqual(data["profiles"][0]["max_tokens"], 1024)
            self.assertEqual(data["profiles"][0]["identity"], identity_of(cloud))
        self.assertEqual(self.mock.requests, [])

    def test_stop_disconnect_closes_upstream_and_stream_is_not_buffered(self):
        first = threading.Event()
        hold = threading.Event()
        disconnected = threading.Event()
        chunks = [sse_delta("Первая часть "), sse_delta("Вторая часть"), sse_done()]
        self.mock.responder = lambda h, r: self.mock.send_sse(
            h, chunks, first=first, hold=hold, disconnected=disconnected, probe_after_hold=True)
        body = self.body()
        with serve_app(self.app) as base:
            with httpx.Client(base_url=base, timeout=8) as client:
                with client.stream("POST", "/api/assistant/chat", json=body,
                                   headers=http_client_headers(base)) as response:
                    self.assertEqual(response.status_code, 200)
                    lines = response.iter_lines()
                    start = json.loads(next(lines))
                    delta = json.loads(next(lines))
                    self.assertEqual(start["type"], "start")
                    self.assertEqual(delta, {"type": "delta", "text": "Первая часть "})
                    # The first delta arrived while the upstream is still holding the rest.
                    self.assertTrue(first.is_set())
                    self.assertTrue(hold.is_set() is False)
                # Response closed: behaves like Stop in the browser.
                time.sleep(0.25)
                hold.set()
                self.assertTrue(disconnected.wait(4), "upstream connection was not closed on client abort")
        self.assertEqual(len(self.mock.requests), 1)
        self.assertEqual(self.mock.requests[0]["path"], "/v1/chat/completions")

    def test_disconnect_before_upstream_headers_cancels_upstream_request(self):
        received = threading.Event()
        disconnected = threading.Event()
        release = threading.Event()
        self.mock.responder = lambda h, r: self.mock.hold_before_headers(h, received, disconnected, release)
        body = self.body()
        try:
            with serve_app(self.app) as base:
                with httpx.Client(base_url=base, timeout=8) as client:
                    with client.stream("POST", "/api/assistant/chat", json=body,
                                       headers=http_client_headers(base)) as response:
                        self.assertEqual(response.status_code, 200)
                        lines = response.iter_lines()
                        start = json.loads(next(lines))
                        self.assertEqual(start["type"], "start")
                        self.assertTrue(received.wait(3), "upstream request was not started")
                        self.assertFalse(disconnected.is_set())
                    # Client closed the connection while upstream has not yet sent headers.
                    closed_at = time.monotonic()
                    self.assertTrue(disconnected.wait(3),
                                    "upstream request was not cancelled before headers")
                    self.assertLess(time.monotonic() - closed_at, 2.5)
        finally:
            release.set()
        self.assertEqual(len(self.mock.requests), 1)
        self.assertEqual(self.mock.requests[0]["body"]["stream"], True)

    def test_all_local_providers_use_keyless_openai_chat_payload(self):
        self.mock.responder = lambda h, r: self.mock.send_sse(h, [sse_delta("ok"), sse_done()])
        for provider in ("ollama", "llama-cpp", "lm-studio"):
            with self.subTest(provider=provider):
                self.mock.reset()
                local = local_profile(self.mock.url, id=provider, name=provider, provider=provider)
                self.save(settings_body(enabled=True, active=provider, profiles=[local]))
                with patch.object(ai_settings, "polza_key",
                                  side_effect=AssertionError("key must not be read for local provider")):
                    response = self.chat(body=self.body(profile=local))
                self.assertEqual(response.status_code, 200, response.text)
                events = events_of(response)
                self.assertEqual(events[0]["mode"], "local")
                self.assertEqual(events[-1], {"type": "done"})
                self.assertEqual(len(self.mock.requests), 1)
                request = self.mock.requests[0]
                self.assertEqual(request["path"], "/v1/chat/completions")
                self.assertEqual(request["body"], {
                    "model": "chat-model",
                    "messages": [{"role": "user", "content": "Привет"}],
                    "temperature": .4,
                    "max_tokens": 2048,
                    "stream": True,
                })
                self.assertNotIn("authorization", request["headers"])

    def test_stop_after_upstream_headers_before_first_delta_closes_upstream(self):
        headers_sent = threading.Event()
        hold_first = threading.Event()
        disconnected = threading.Event()
        chunks = [sse_delta("Поздний ответ"), sse_done()]
        self.mock.responder = lambda h, r: self.mock.send_sse(
            h, chunks, headers_sent=headers_sent, hold_first=hold_first,
            disconnected=disconnected, probe_after_hold=True)
        body = self.body()
        try:
            with serve_app(self.app) as base:
                with httpx.Client(base_url=base, timeout=8) as client:
                    with client.stream("POST", "/api/assistant/chat", json=body,
                                       headers=http_client_headers(base)) as response:
                        self.assertEqual(response.status_code, 200)
                        lines = response.iter_lines()
                        start = json.loads(next(lines))
                        self.assertEqual(start["type"], "start")
                        self.assertTrue(headers_sent.wait(3), "upstream headers were not received")
                        self.assertFalse(disconnected.is_set())
                    # Client closed after an empty 200 event-stream from upstream, before any delta.
                    closed_at = time.monotonic()
                    hold_first.set()
                    self.assertTrue(disconnected.wait(3),
                                    "upstream was not closed after headers and before the first delta")
                    self.assertLess(time.monotonic() - closed_at, 2.5)
        finally:
            hold_first.set()
        self.assertEqual(len(self.mock.requests), 1)
        self.assertEqual(self.mock.requests[0]["body"]["stream"], True)

    def test_key_is_only_sent_to_polza_profile_with_mixed_profiles(self):
        def respond(handler, record):
            body = record["body"]
            if record["method"] == "POST" and isinstance(body, dict) and body.get("stream") is True:
                self.mock.send_sse(handler, [sse_delta("Ответ"), sse_done()])
            elif record["method"] == "GET":
                self.mock.send_json(handler, 200, {"data": [{"id": "chat-model"}]})
            else:
                self.mock.send_json(handler, 200, {"choices": [{"message": {"content": "Готов."}}]})

        self.mock.responder = respond
        with mock_polza_url(self.mock):
            polza = cloud_profile(self.mock.url, model="openai/gpt-4o")
            self.save(settings_body(enabled=True, active="local", profiles=[self.profile, polza]))
            with patch.object(ai_settings, "polza_key",
                              side_effect=AssertionError("Polza key must not be read for a local profile")):
                local = self.chat(body=self.body(profile=self.profile))
                probe = self.client.post("/api/assistant/probe", json=self.profile,
                                         headers=origin_headers())
                models = self.client.post("/api/assistant/models", json=self.profile,
                                          headers=origin_headers())
            self.assertEqual(local.status_code, 200, local.text)
            self.assertEqual(events_of(local)[-1], {"type": "done"})
            self.assertEqual(probe.status_code, 200, probe.text)
            self.assertEqual(probe.json(), {"text": "Готов."})
            self.assertEqual(models.status_code, 200, models.text)
            self.assertEqual(models.json(), {"models": ["chat-model"]})
            self.assertEqual(len(self.mock.requests), 3)
            for request in self.mock.requests:
                self.assertNotIn("authorization", request["headers"])
                self.assertNotIn("sk-cloud-secret-mixed", request["raw"].decode("utf8"))

            self.mock.reset()
            with patch.object(ai_settings, "polza_key", return_value="sk-cloud-secret-mixed"):
                cloud = self.chat(body=self.body(profile=polza, cloud_consent=True))
            self.assertEqual(cloud.status_code, 200, cloud.text)
            self.assertEqual(events_of(cloud)[-1], {"type": "done"})
            self.assertEqual(len(self.mock.requests), 1)
            self.assertEqual(self.mock.requests[0]["headers"]["authorization"],
                             "Bearer sk-cloud-secret-mixed")
            self.assertNotIn("sk-cloud-secret-mixed", cloud.text)

            self.mock.reset()
            with patch.object(ai_settings, "polza_key",
                              side_effect=AssertionError("Polza key must not be read for a local profile")):
                again = self.chat(body=self.body(profile=self.profile))
            self.assertEqual(again.status_code, 200, again.text)
            self.assertEqual(events_of(again)[-1], {"type": "done"})
            self.assertEqual(len(self.mock.requests), 1)
            self.assertNotIn("authorization", self.mock.requests[0]["headers"])
            self.assertNotIn("sk-cloud-secret-mixed", self.mock.requests[0]["raw"].decode("utf8"))

    def test_disconnect_listener_runs_for_asgi_2_4(self):
        async def scenario():
            disconnected = anyio.Event()
            body_closed = anyio.Event()
            sent = []

            async def body():
                try:
                    yield '{"type":"start"}\n'
                    await anyio.sleep(10)
                finally:
                    body_closed.set()

            async def receive():
                await disconnected.wait()
                await anyio.sleep(0.05)
                return {"type": "http.disconnect"}

            async def send(message):
                sent.append(message)
                if message["type"] == "http.response.body" and message.get("body"):
                    disconnected.set()

            response = ai_settings.ChatStreamingResponse(
                body(), media_type="application/x-ndjson; charset=utf-8")
            scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}
            with anyio.fail_after(2):
                await response(scope, receive, send)
            self.assertTrue(body_closed.is_set())
            self.assertTrue(any(m["type"] == "http.response.body" and b'"start"' in m.get("body", b"")
                                for m in sent))

        anyio.run(scenario)


if __name__ == "__main__":
    unittest.main()
