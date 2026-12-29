import copy
import json
import re
import sys
import tempfile
import threading
import unittest
import uuid
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai06_fake import fake_cloud, fixture_chunks, fixture_for, load_fixture  # noqa: E402
from ai_mock import origin_headers  # noqa: E402
from backend import ai_archive, ai_settings  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

HEX32 = r"^[0-9a-f]{32}$"
FULL = "".join(load_fixture("full")["deltas"])


def events_of(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class ArchiveApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = FastAPI()
        cls.app.include_router(ai_settings.router)
        if hasattr(ai_archive, "router"):
            known = {getattr(route, "path", None) for route in cls.app.routes}
            extra = {getattr(route, "path", None) for route in ai_archive.router.routes}
            if not extra <= known:
                cls.app.include_router(ai_archive.router)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.saved_settings = ai_settings.SETTINGS
        self.saved_db = ai_archive.DB
        ai_settings.SETTINGS = self.root / "ai-settings.json"
        ai_archive.DB = self.root / "studio.db"
        self.client = TestClient(self.app)
        self.vault = patch.object(
            ai_settings, "vault", side_effect=AssertionError("vault must not be read"))
        self.vault.start()

    def tearDown(self):
        self.vault.stop()
        ai_settings.SETTINGS = self.saved_settings
        ai_archive.DB = self.saved_db
        self.temp.cleanup()

    def save_settings(self, profile):
        response = self.client.put("/api/assistant/settings", json={
            "enabled": True, "active_id": profile.id, "profiles": [profile.model_dump()],
        }, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)

    def state(self):
        response = self.client.get("/api/assistant/archive/state")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"enabled", "epoch"})
        self.assertRegex(data["epoch"], HEX32)
        return data

    def set_archive(self, enabled):
        response = self.client.put(
            "/api/assistant/archive/state", json={"enabled": enabled}, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"enabled", "epoch"})
        self.assertIs(data["enabled"], enabled)
        self.assertRegex(data["epoch"], HEX32)
        return data

    def ref(self, epoch, chat_id=None, turn_id=None):
        return {
            "chat_id": chat_id or uuid.uuid4().hex,
            "turn_id": turn_id or uuid.uuid4().hex,
            "epoch": epoch,
        }

    def body(self, profile, question, *, lecture=1, messages=None, place=None,
             archive=None, context=None):
        chat_state = self.client.get("/api/assistant/chat/state").json()
        data = {
            "lecture": lecture,
            "profile_id": profile.id,
            "identity": ai_settings.profile_identity(profile),
            "messages": messages or [],
            "question": question,
            "context": context or [],
            "instruction_hash": chat_state["instruction_hash"],
            "cloud_consent": True,
        }
        if place is not None:
            data["place"] = place
        if archive is not None:
            data["archive"] = archive
        return data

    def chat(self, body):
        return self.client.post("/api/assistant/chat", json=body, headers=origin_headers())

    def assert_done(self, response, archived=None):
        self.assertEqual(response.status_code, 200, response.text)
        events = events_of(response)
        expected = {"type": "done"} if archived is None else {"type": "done", "archived": archived}
        self.assertEqual(events[-1], expected)
        return events

    def chats(self, **params):
        response = self.client.get("/api/assistant/archive/chats", params=params)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"chats"})
        return {item["id"]: item for item in data["chats"]}

    def detail(self, chat_id, status=200):
        response = self.client.get(f"/api/assistant/archive/chats/{chat_id}")
        self.assertEqual(response.status_code, status, response.text)
        return response if status != 200 else response.json()

    def test_strict_requests_exact_payload_and_no_legacy_records(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            self.assertFalse(self.state()["enabled"])

            question = "Что такое переобучение?"
            old = self.body(profile, question, place={"chapter": 2, "cell": 9})
            response = self.chat(old)
            self.assert_done(response)
            chat_state = self.client.get("/api/assistant/chat/state").json()
            upstream = mock.requests[0]
            self.assertEqual(upstream["path"], "/v1/chat/completions")
            self.assertEqual(upstream["body"], {
                "model": profile.model,
                "messages": [
                    {"role": "system", "content": chat_state["instruction"]},
                    {"role": "user", "content": question},
                ],
                "temperature": profile.temperature,
                "max_tokens": profile.max_tokens,
                "stream": True,
            })

            epoch = self.set_archive(True)["epoch"]
            response = self.chat(self.body(profile, question, lecture=2))
            self.assert_done(response)
            self.assertEqual(self.chats(), {})

            valid_ref = self.ref(epoch)
            response = self.chat(self.body(
                profile, question, place={"chapter": 2, "cell": 9, "line": None},
                archive=valid_ref,
            ))
            self.assert_done(response, True)
            detail = self.detail(valid_ref["chat_id"])
            self.assertEqual(detail["turns"][0]["place"]["chapter"], 2)
            self.assertEqual(detail["turns"][0]["place"]["cell"], 9)
            self.assertIsNone(detail["turns"][0]["place"].get("line"))
            self.assertEqual(set(self.chats()), {valid_ref["chat_id"]})

            base = self.body(
                profile, question, place={"chapter": 2, "cell": 9, "line": 3},
                archive=self.ref(epoch),
            )
            cases = []

            def changed(edit):
                item = copy.deepcopy(base)
                edit(item)
                cases.append(item)

            changed(lambda b: b.update(metadata={"x": 1}))
            changed(lambda b: b["place"].update(line=0))
            changed(lambda b: b["place"].update(line=-1))
            changed(lambda b: b["place"].update(line="3"))
            changed(lambda b: b["place"].update(line=True))
            changed(lambda b: b["place"].update(extra=1))
            changed(lambda b: b["archive"].pop("turn_id"))
            changed(lambda b: b["archive"].update(extra=1))
            changed(lambda b: b["archive"].update(chat_id="a" * 31))
            changed(lambda b: b["archive"].update(chat_id="A" * 32))
            changed(lambda b: b["archive"].update(turn_id=str(uuid.uuid4())))
            changed(lambda b: b["archive"].update(epoch="0" * 31))
            before = len(mock.requests)
            for case in cases:
                response = self.chat(case)
                self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(len(mock.requests), before)
            self.assertEqual(set(self.chats()), {valid_ref["chat_id"]})

    def test_archive_flow_search_export_delete_and_local_only(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            epoch = self.set_archive(True)["epoch"]
            first_q = "Что такое переобучение?"
            c1, t1 = uuid.uuid4().hex, uuid.uuid4().hex
            history = [
                {"role": "user", "content": "Старый вопрос"},
                {"role": "assistant", "content": "Старый ответ"},
            ]
            response = self.chat(self.body(
                profile, first_q, lecture=1, messages=history,
                place={"chapter": 2, "cell": 9, "line": 3},
                archive={"chat_id": c1, "turn_id": t1, "epoch": epoch},
            ))
            self.assert_done(response, True)
            chat_state = self.client.get("/api/assistant/chat/state").json()
            self.assertEqual(mock.requests[0]["body"], {
                "model": profile.model,
                "messages": [
                    {"role": "system", "content": chat_state["instruction"]},
                    {"role": "user", "content": "Старый вопрос"},
                    {"role": "assistant", "content": "Старый ответ"},
                    {"role": "user", "content": first_q},
                ],
                "temperature": profile.temperature,
                "max_tokens": profile.max_tokens,
                "stream": True,
            })

            detail = self.detail(c1)
            self.assertEqual(detail["id"], c1)
            self.assertEqual(detail["title"], first_q)
            self.assertEqual(detail["lecture"], 1)
            self.assertEqual(len(detail["turns"]), 1)
            turn = detail["turns"][0]
            for key in ("id", "question", "answer", "context", "place", "favorite"):
                self.assertIn(key, turn)
            self.assertEqual(turn["id"], t1)
            self.assertEqual(turn["question"], first_q)
            self.assertEqual(turn["answer"], FULL)
            self.assertEqual(turn["context"], [])
            self.assertEqual(turn["place"], {"chapter": 2, "cell": 9, "line": 3})
            self.assertIs(turn["favorite"], False)
            self.assertNotIn("Старый вопрос", json.dumps(detail["turns"], ensure_ascii=False))

            second_q = "Зачем нужна кросс-валидация?"
            t1b = uuid.uuid4().hex
            response = self.chat(self.body(
                profile, second_q,
                messages=[{"role": "user", "content": first_q}, {"role": "assistant", "content": FULL}],
                archive={"chat_id": c1, "turn_id": t1b, "epoch": epoch},
            ))
            self.assert_done(response, True)
            detail = self.detail(c1)
            self.assertEqual([t["id"] for t in detail["turns"]], [t1, t1b])
            self.assertEqual([t["question"] for t in detail["turns"]], [first_q, second_q])

            broken_q = "Проверь обрыв связи"
            response = self.chat(self.body(
                profile, broken_q,
                place={"chapter": 2, "cell": 9, "line": 1},
                archive={"chat_id": c1, "turn_id": uuid.uuid4().hex, "epoch": epoch},
            ))
            self.assertEqual(response.status_code, 200, response.text)
            broken_events = events_of(response)
            self.assertEqual(broken_events[-1]["type"], "error")
            self.assertFalse([event for event in broken_events if event["type"] == "done"])
            self.assertEqual(len(self.detail(c1)["turns"]), 2)

            c2, t2 = uuid.uuid4().hex, uuid.uuid4().hex
            context = [{"kind": "selection", "title": "Фрагмент", "source": "L02",
                        "content": "Выделенный текст"}]
            response = self.chat(self.body(
                profile, "Что такое свертка?", lecture=2, context=context,
                archive={"chat_id": c2, "turn_id": t2, "epoch": epoch},
            ))
            self.assert_done(response, True)
            self.assertEqual(self.detail(c2)["turns"][0]["context"], context)

            calls = len(mock.requests)
            with patch.object(ai_settings, "polza_key",
                              side_effect=AssertionError("provider key must not be read")), \
                    patch.object(ai_settings, "adapter_for_profile",
                                 side_effect=AssertionError("provider must not be called")):
                self.assertEqual(set(self.chats()), {c1, c2})
                self.assertEqual(set(self.chats(lecture=1)), {c1})
                self.assertEqual(set(self.chats(lecture=2)), {c2})
                self.assertEqual(set(self.chats(q="кросс")), {c1})
                self.assertEqual(set(self.chats(q="сверт")), {c2})

                renamed = self.client.patch(
                    f"/api/assistant/archive/chats/{c1}", json={"title": "Подготовка к экзамену"},
                    headers=origin_headers(),
                )
                self.assertEqual(renamed.status_code, 200, renamed.text)
                self.assertEqual(renamed.json()["title"], "Подготовка к экзамену")
                self.assertEqual(len(renamed.json()["turns"]), 2)
                self.assertEqual(set(self.chats(q="экзамен")), {c1})

                favorite = self.client.put(
                    f"/api/assistant/archive/chats/{c2}/turns/{t2}/favorite",
                    json={"favorite": True}, headers=origin_headers(),
                )
                self.assertEqual(favorite.status_code, 200, favorite.text)
                self.assertIs(favorite.json()["turns"][0]["favorite"], True)
                self.assertEqual(set(self.chats(favorite="true")), {c2})

                unmark = self.client.put(
                    f"/api/assistant/archive/chats/{c2}/turns/{t2}/favorite",
                    json={"favorite": False}, headers=origin_headers(),
                )
                self.assertEqual(unmark.status_code, 200, unmark.text)
                self.assertIs(unmark.json()["turns"][0]["favorite"], False)
                self.assertEqual(self.chats(favorite="true"), {})
                self.client.put(
                    f"/api/assistant/archive/chats/{c2}/turns/{t2}/favorite",
                    json={"favorite": True}, headers=origin_headers(),
                )

                exported = self.client.get(f"/api/assistant/archive/chats/{c1}/export")
                self.assertEqual(exported.status_code, 200, exported.text)
                self.assertIn("markdown", exported.headers.get("content-type", "").lower())
                text = exported.text
                self.assertIn("Подготовка к экзамену", text)
                self.assertIn(first_q, text)
                self.assertIn("overfitting", text)
                self.assertRegex(text, r"(?i)(личн|персональн)\w*\s+данн")
                self.assertNotIn(str(self.root), text)
                self.assertNotIn(mock.url, text)
                self.assertNotIn("Authorization", text)

                removed = self.client.delete(
                    f"/api/assistant/archive/chats/{c2}", headers=origin_headers())
                self.assertIn(removed.status_code, (200, 204), removed.text)
                self.assertEqual(self.detail(c2, status=404).status_code, 404)
                self.assertEqual(set(self.chats()), {c1})

                cleared = self.client.delete("/api/assistant/archive/chats", headers=origin_headers())
                self.assertIn(cleared.status_code, (200, 204), cleared.text)
                self.assertEqual(self.chats(), {})
                self.assertEqual(self.detail(c1, status=404).status_code, 404)
            self.assertEqual(len(mock.requests), calls)

    def test_same_origin_and_append_failure_keeps_chat_answer(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            denied = self.client.put(
                "/api/assistant/archive/state", json={"enabled": True})
            self.assertEqual(denied.status_code, 403)
            self.assertFalse(self.state()["enabled"])

            epoch = self.set_archive(True)["epoch"]
            chat_id, turn_id = uuid.uuid4().hex, uuid.uuid4().hex
            body = self.body(
                profile, "Что такое переобучение?",
                archive={"chat_id": chat_id, "turn_id": turn_id, "epoch": epoch},
            )
            with ExitStack() as stack:
                append = stack.enter_context(
                    patch.object(ai_archive, "append_turn", side_effect=RuntimeError("disk full")))
                if hasattr(ai_settings, "append_turn"):
                    stack.enter_context(patch.object(
                        ai_settings, "append_turn", side_effect=RuntimeError("disk full")))
                response = self.chat(body)
            self.assertEqual(response.status_code, 200, response.text)
            events = events_of(response)
            self.assertEqual(
                "".join(e["text"] for e in events if e["type"] == "delta"), FULL)
            self.assertEqual(events[-1], {"type": "done", "archived": False})
            self.assertTrue(append.called)
            self.assertEqual(len(mock.requests), 1)
            self.assertEqual(self.chats(), {})

            chat2, turn2 = uuid.uuid4().hex, uuid.uuid4().hex
            response = self.chat(self.body(
                profile, "Что такое свертка?",
                archive={"chat_id": chat2, "turn_id": turn2, "epoch": epoch},
            ))
            self.assert_done(response, True)
            mutations = [
                ("PUT", "/api/assistant/archive/state", {"enabled": False}),
                ("PATCH", f"/api/assistant/archive/chats/{chat2}", {"title": "Взлом"}),
                ("PUT", f"/api/assistant/archive/chats/{chat2}/turns/{turn2}/favorite",
                 {"favorite": True}),
                ("DELETE", f"/api/assistant/archive/chats/{chat2}", None),
                ("DELETE", "/api/assistant/archive/chats", None),
            ]
            for method, url, data in mutations:
                for headers in ({}, {"Origin": "http://evil.test", "X-MLStudio": "ai-settings"}):
                    response = self.client.request(method, url, json=data, headers=headers)
                    self.assertEqual(response.status_code, 403, (method, url, response.text))
            self.assertTrue(self.state()["enabled"])
            detail = self.detail(chat2)
            self.assertNotEqual(detail["title"], "Взлом")
            self.assertIs(detail["turns"][0]["favorite"], False)
            self.assertEqual(set(self.chats()), {chat2})

    def test_disable_and_clear_during_stream_do_not_resurrect(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)

            def start_chat(body):
                started, release, out = threading.Event(), threading.Event(), {}

                def held(handler, record):
                    started.set()
                    release.wait(8)
                    mock.send_sse(handler, fixture_chunks(fixture_for(record.get("body"))))

                mock.responder = held

                def worker():
                    try:
                        with TestClient(self.app) as client:
                            out["response"] = client.post(
                                "/api/assistant/chat", json=body, headers=origin_headers())
                    except BaseException as exc:  # pragma: no cover - surfaced below
                        out["error"] = exc

                thread = threading.Thread(target=worker, daemon=True)
                thread.start()
                self.assertTrue(started.wait(6), "provider request did not start")
                return thread, release, out

            def finish(thread, release, out, archived):
                release.set()
                thread.join(8)
                self.assertFalse(thread.is_alive())
                self.assertNotIn("error", out)
                response = out["response"]
                self.assertEqual(response.status_code, 200, response.text)
                events = events_of(response)
                self.assertEqual(
                    "".join(e["text"] for e in events if e["type"] == "delta"), FULL)
                self.assertEqual(events[-1], {"type": "done", "archived": archived})

            epoch = self.set_archive(True)["epoch"]
            first = self.ref(epoch)
            thread, release, out = start_chat(self.body(
                profile, "Что такое переобучение?", archive=first))
            self.assertFalse(self.set_archive(False)["enabled"])
            finish(thread, release, out, False)
            self.assertEqual(self.chats(), {})
            epoch = self.set_archive(True)["epoch"]
            self.assertEqual(self.chats(), {})
            self.assertEqual(self.detail(first["chat_id"], status=404).status_code, 404)

            chat_id, turn_id = uuid.uuid4().hex, uuid.uuid4().hex
            response = self.chat(self.body(
                profile, "Что такое переобучение?",
                archive={"chat_id": chat_id, "turn_id": turn_id, "epoch": epoch},
            ))
            self.assert_done(response, True)
            second_turn = self.ref(epoch, chat_id=chat_id)
            thread, release, out = start_chat(self.body(
                profile, "Как бороться с переобучением?",
                messages=[{"role": "user", "content": "Что такое переобучение?"},
                          {"role": "assistant", "content": FULL}],
                archive=second_turn,
            ))
            cleared = self.client.delete("/api/assistant/archive/chats", headers=origin_headers())
            self.assertIn(cleared.status_code, (200, 204), cleared.text)
            finish(thread, release, out, False)
            self.assertEqual(self.chats(), {})
            self.assertEqual(self.detail(chat_id, status=404).status_code, 404)

    def test_personalization_edit_requires_new_confirmation_for_archived_cloud_turn(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            epoch = self.set_archive(True)["epoch"]
            first = self.ref(epoch)
            question = "Что такое переобучение?"
            response = self.chat(self.body(profile, question, archive=first))
            self.assert_done(response, True)
            self.assertEqual(len(mock.requests), 1)
            old_state = self.client.get("/api/assistant/chat/state").json()

            settings = self.client.get("/api/assistant/settings").json()
            settings["personalization"]["detail"] = "detailed"
            saved = self.client.put("/api/assistant/settings", json=settings,
                                    headers=origin_headers())
            self.assertEqual(saved.status_code, 200, saved.text)
            new_state = self.client.get("/api/assistant/chat/state").json()
            self.assertNotEqual(old_state["instruction_hash"], new_state["instruction_hash"])

            second = self.ref(epoch, chat_id=first["chat_id"])
            stale = self.body(profile, "Как бороться с переобучением?", archive=second)
            stale["instruction_hash"] = old_state["instruction_hash"]
            rejected = self.chat(stale)
            self.assertEqual(rejected.status_code, 409, rejected.text)
            self.assertIn("персонализации", rejected.json()["detail"].lower())
            self.assertEqual(len(mock.requests), 1)
            self.assertEqual(len(self.detail(first["chat_id"])["turns"]), 1)

            accepted = self.chat(self.body(
                profile, "Как бороться с переобучением?", archive=second))
            self.assert_done(accepted, True)
            self.assertEqual(len(mock.requests), 2)
            payload = mock.requests[-1]["body"]
            self.assertEqual(payload["messages"], [
                {"role": "system", "content": new_state["instruction"]},
                {"role": "user", "content": "Как бороться с переобучением?"},
            ])
            detail = self.detail(first["chat_id"])
            self.assertEqual(detail["id"], first["chat_id"])
            self.assertEqual([turn["id"] for turn in detail["turns"]], [first["turn_id"], second["turn_id"]])


if __name__ == "__main__":
    unittest.main()
