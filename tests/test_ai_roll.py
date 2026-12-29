"""AI-ROLL: all 15 lectures (indices 0..14) in chat, archive and export, offline only."""
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai06_fake import fake_cloud, load_fixture  # noqa: E402
from ai_mock import origin_headers  # noqa: E402
from backend import ai_archive, ai_archive_export, ai_context, ai_settings  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

FULL = "".join(load_fixture("full")["deltas"])
LECTURES = tuple(range(15))


def events_of(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class AiRollTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = FastAPI()
        cls.app.include_router(ai_settings.router)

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

    def save_settings(self, profile, *, enabled=True):
        response = self.client.put("/api/assistant/settings", json={
            "enabled": enabled, "active_id": profile.id, "profiles": [profile.model_dump()],
        }, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def chat_state(self):
        response = self.client.get("/api/assistant/chat/state")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def body(self, profile, lecture, *, question="Что такое градиент?",
             archive=None, place=None, cloud_consent=True, legacy_messages=None):
        if legacy_messages is not None:
            data = {
                "lecture": lecture,
                "profile_id": profile.id,
                "identity": ai_settings.profile_identity(profile),
                "messages": legacy_messages,
                "place": None,
                "cloud_consent": cloud_consent,
            }
        else:
            data = {
                "lecture": lecture,
                "profile_id": profile.id,
                "identity": ai_settings.profile_identity(profile),
                "messages": [],
                "question": question,
                "context": [],
                "instruction_hash": self.chat_state()["instruction_hash"],
                "cloud_consent": cloud_consent,
            }
        if archive is not None:
            data["archive"] = archive
        if place is not None:
            data["place"] = place
        return data

    def chat(self, body):
        return self.client.post("/api/assistant/chat", json=body, headers=origin_headers())

    def set_archive(self, enabled):
        response = self.client.put(
            "/api/assistant/archive/state", json={"enabled": enabled}, headers=origin_headers())
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def ref(self, epoch, chat_id=None, turn_id=None):
        return {
            "chat_id": chat_id or uuid.uuid4().hex,
            "turn_id": turn_id or uuid.uuid4().hex,
            "epoch": epoch,
        }

    def chats(self, **params):
        response = self.client.get("/api/assistant/archive/chats", params=params)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"chats"})
        return {item["id"]: item for item in data["chats"]}

    def detail(self, chat_id):
        response = self.client.get(f"/api/assistant/archive/chats/{chat_id}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def assert_done(self, response, archived=None):
        self.assertEqual(response.status_code, 200, response.text)
        events = events_of(response)
        expected = {"type": "done"} if archived is None else {"type": "done", "archived": archived}
        self.assertEqual(events[-1], expected)
        return events

    def test_all_fifteen_lectures_fake_consent_disabled_and_confirmed(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            state = self.chat_state()
            for lecture in LECTURES:
                with self.subTest(lecture=lecture):
                    question = f"Вопрос по лекции {lecture + 1}: что такое градиент?"
                    data = self.body(profile, lecture, question=question)
                    before = len(mock.requests)
                    no_consent = {key: value for key, value in data.items() if key != "cloud_consent"}
                    rejected = self.chat(no_consent)
                    self.assertEqual(rejected.status_code, 428, rejected.text)
                    explicit_false = self.chat({**data, "cloud_consent": False})
                    self.assertEqual(explicit_false.status_code, 428, explicit_false.text)
                    self.assertEqual(len(mock.requests), before)

                    with patch.object(ai_settings, "polza_key",
                                      side_effect=AssertionError("key must not be read")):
                        accepted = self.chat({**data, "cloud_consent": True})
                    events = self.assert_done(accepted)
                    self.assertEqual(events[0]["mode"], "cloud")
                    self.assertEqual(
                        "".join(event["text"] for event in events if event["type"] == "delta"), FULL)
                    self.assertEqual(len(mock.requests), before + 1)
                    upstream = mock.requests[-1]
                    self.assertEqual(upstream["path"], "/v1/chat/completions")
                    self.assertEqual(upstream["body"], {
                        "model": profile.model,
                        "messages": [
                            {"role": "system", "content": state["instruction"]},
                            {"role": "user", "content": question},
                        ],
                        "temperature": profile.temperature,
                        "max_tokens": profile.max_tokens,
                        "stream": True,
                    })
                    self.assertEqual(state["instruction"], ai_context.build_instruction(
                        ai_context.Personalization(**state["personalization"])))

            calls = len(mock.requests)
            self.save_settings(profile, enabled=False)
            disabled_bodies = [
                self.body(profile, lecture, cloud_consent=True) for lecture in LECTURES]
            with patch.object(ai_settings, "polza_key",
                              side_effect=AssertionError("key must not be read")), \
                    patch.object(ai_settings, "adapter_for_profile",
                                 side_effect=AssertionError("provider must not be called")):
                for lecture, body in zip(LECTURES, disabled_bodies, strict=True):
                    with self.subTest(disabled=lecture):
                        response = self.chat(body)
                        self.assertEqual(response.status_code, 409, response.text)
                        self.assertIn("включите", response.json()["detail"])
            self.assertEqual(len(mock.requests), calls)

    def test_all_fifteen_lectures_archive_search_export_and_foreign_lecture(self):
        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            epoch = self.set_archive(True)["epoch"]
            chats = {}
            for lecture in LECTURES:
                with self.subTest(lecture=lecture):
                    ref = self.ref(epoch)
                    question = f"Уникальныймаркер{lecture:02d} вопрос лекции {lecture + 1}"
                    response = self.chat(self.body(
                        profile, lecture, question=question, archive=ref,
                        place={"chapter": 0, "cell": lecture, "line": 1},
                    ))
                    self.assert_done(response, archived=True)
                    chats[lecture] = (ref, question)
                    detail = self.detail(ref["chat_id"])
                    self.assertEqual(detail["lecture"], lecture)
                    self.assertEqual(len(detail["turns"]), 1)
                    self.assertEqual(detail["turns"][0]["question"], question)
            self.assertEqual(len(mock.requests), 15)

            calls = len(mock.requests)
            with patch.object(ai_settings, "polza_key",
                              side_effect=AssertionError("key must not be read")), \
                    patch.object(ai_settings, "adapter_for_profile",
                                 side_effect=AssertionError("provider must not be called")):
                all_chats = self.chats()
                self.assertEqual(set(all_chats), {ref["chat_id"] for ref, _ in chats.values()})
                for lecture in LECTURES:
                    with self.subTest(filter=lecture):
                        ref, question = chats[lecture]
                        label = f"L{lecture + 1:02d}"
                        items = self.chats(lecture=lecture)
                        self.assertEqual(set(items), {ref["chat_id"]})
                        self.assertEqual(items[ref["chat_id"]]["lecture"], lecture)
                        self.assertEqual(set(self.chats(q=question)), {ref["chat_id"]})
                        self.assertEqual(
                            set(self.chats(lecture=lecture, q=question)), {ref["chat_id"]})

                        exported = self.client.get(
                            f"/api/assistant/archive/chats/{ref['chat_id']}/export")
                        self.assertEqual(exported.status_code, 200, exported.text)
                        self.assertIn(
                            f"- **Лекция:** {label}",
                            exported.text.splitlines(),
                        )
                        self.assertIn(
                            f"**Место:** {label}, раздел 1, ячейка {lecture}, строка 1",
                            exported.text,
                        )
            self.assertEqual(len(mock.requests), calls)

            for lecture in LECTURES:
                with self.subTest(foreign=lecture):
                    ref, question = chats[lecture]
                    foreign = (lecture + 1) % 15
                    response = self.chat(self.body(
                        profile, foreign, question="Чужой вопрос лекции",
                        archive={"chat_id": ref["chat_id"],
                                 "turn_id": uuid.uuid4().hex, "epoch": epoch},
                    ))
                    self.assert_done(response, archived=False)
                    detail = self.detail(ref["chat_id"])
                    self.assertEqual(detail["lecture"], lecture)
                    self.assertEqual(len(detail["turns"]), 1)
                    self.assertEqual([turn["question"] for turn in detail["turns"]], [question])

    def test_lecture_bounds_strict_types_archive_validation_and_export_labels(self):
        for lecture in LECTURES:
            out = ai_archive_export.export_markdown({"lecture": lecture, "turns": []})
            self.assertIn(f"- **Лекция:** L{lecture + 1:02d}", out.splitlines())
        for bad in (-1, 15, 16, True, False, "0", "14", "L01", 1.0, None):
            out = ai_archive_export.export_markdown({"lecture": bad, "turns": []})
            self.assertIn("- **Лекция:** не указана", out.splitlines())

        epoch = self.set_archive(True)["epoch"]
        for bad in (-1, 15, 16, True, False, "0", "14", "L01", 1.0, None):
            with self.subTest(append_bad=bad):
                ok = ai_archive.append_turn(
                    chat_id=uuid.uuid4().hex, turn_id=uuid.uuid4().hex, epoch=epoch,
                    lecture=bad, profile_id="local", profile_name="Локальный",
                    identity="a" * 64, model="model", mode="cloud",
                    question="Вопрос", answer="Ответ", place=None, context=[],
                )
                self.assertIs(ok, False)
        self.assertEqual(ai_archive.list_chats(), [])

        boundary_chats = {}
        for lecture in (0, 14):
            chat_id, turn_id = uuid.uuid4().hex, uuid.uuid4().hex
            self.assertIs(ai_archive.append_turn(
                chat_id=chat_id, turn_id=turn_id, epoch=epoch,
                lecture=lecture, profile_id="local", profile_name="Локальный",
                identity="a" * 64, model="model", mode="cloud",
                question=f"Граница {lecture}", answer="Ответ", place=None, context=[],
            ), True)
            boundary_chats[lecture] = chat_id
            self.assertEqual(
                {item["id"] for item in ai_archive.list_chats(lecture=lecture)}, {chat_id})
            self.assertEqual(set(self.chats(lecture=lecture)), {chat_id})
        self.assertEqual(set(self.chats(lecture=0)), {boundary_chats[0]})
        self.assertEqual(set(self.chats(lecture=14)), {boundary_chats[14]})
        for query in ("-1", "15", "16", "true", "false", "L01", "0.5", "abc"):
            with self.subTest(filter_bad=query):
                response = self.client.get(
                    "/api/assistant/archive/chats", params={"lecture": query})
                self.assertEqual(response.status_code, 422, response.text)

        with fake_cloud() as (mock, profile):
            self.save_settings(profile)
            for bad in (-1, 15, 16, True, False, "0", "1", "14", "L01", 1.0, None):
                with self.subTest(chat_bad=bad):
                    response = self.chat(self.body(profile, bad, cloud_consent=True))
                    self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(mock.requests, [])

            for lecture in (0, 14):
                with self.subTest(legacy=lecture):
                    messages = [{"role": "user", "content": f"Старый запрос {lecture}"}]
                    response = self.chat(self.body(
                        profile, lecture, legacy_messages=messages, cloud_consent=True))
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(events_of(response)[-1], {"type": "done"})
                    self.assertEqual(mock.requests[-1]["body"]["messages"], messages)

    def test_instruction_describes_course_of_fifteen_without_full_lecture_claim(self):
        instruction = ai_context.build_instruction(ai_context.Personalization())
        self.assertIn("15 лекций", instruction)
        self.assertIn("L01", instruction)
        self.assertIn("L15", instruction)
        self.assertNotIn("L02 и L03", instruction)
        self.assertIn("не видишь всю лекцию целиком", instruction)
        self.assertIn("только на переданный контекст и вопрос пользователя", instruction)
        self.assertIn("Уровень Python: базовый.", instruction)
        self.assertIn("Уровень ML: базовый.", instruction)


if __name__ == "__main__":
    unittest.main()
