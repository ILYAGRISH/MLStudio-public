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

from backend import ai_settings, live  # noqa: E402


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


TRACEBACK_MESSAGE = (
    "L02, ячейка 9, вывод №1 (stderr / ошибка; выполнение [4]; ошибка):\n\n"
    "Статус: вывод устарел — код в редакторе изменён после запуска. "
    "Ниже приведён именно код, отправленный при запуске, а не текущий код редактора.\n\n"
    "Выбранный вывод (ошибка / stderr):\n```text\n"
    "Traceback (most recent call last):\n  File \"<ipython-input-1>\", line 2, in <module>\n"
    "    1 / 0\nZeroDivisionError: division by zero\n```\n\n"
    "Код, отправленный при запуске (сохранён вместе с выводом):\n```python\n"
    "value = 1\nresult = value / 0\n```\n\n"
    "Вопрос: Разбери эту ошибку Python (traceback): объясни причину и предложи исправление только текстом. "
    "Не запускай и не изменяй код."
)


class CodeResultChatTests(unittest.TestCase):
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
            "messages": messages or [{"role": "user", "content": TRACEBACK_MESSAGE}],
            "place": {"chapter": 2, "cell": 9},
            "cloud_consent": False,
        }
        data.update(changes)
        return data

    def chat(self, body=None):
        return self.client.post("/api/assistant/chat", json=body or self.body(), headers=origin_headers())

    def test_code_and_traceback_message_is_sent_unchanged_without_new_fields(self):
        response = self.chat()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([event["type"] for event in events_of(response)], ["start", "delta", "done"])
        self.assertEqual(len(self.mock.requests), 1)
        upstream = self.mock.requests[0]
        self.assertEqual(set(upstream["body"]), {"model", "messages", "temperature", "max_tokens", "stream"})
        self.assertEqual(upstream["body"]["messages"], [{"role": "user", "content": TRACEBACK_MESSAGE}])
        raw = upstream["raw"].decode("utf8")
        for marker in ("chapter", "cell", "lecture", "identity", "profile_id", "action", "outputIndex"):
            self.assertNotIn(marker, raw)
        self.assertEqual(raw.count("ZeroDivisionError"), 1)
        self.assertNotIn("value = 2", raw)

    def test_new_client_fields_are_rejected_before_upstream(self):
        valid = self.body()
        bad = [
            {**valid, "code": "print(1)"},
            {**valid, "output": {"text": "1"}},
            {**valid, "stale": True},
            {**valid, "messages": [{**valid["messages"][0], "kind": "error"}]},
            {**valid, "messages": [{"role": "user", "content": "x" * (ai_settings.CHAT_MAX_MESSAGE_CHARS + 1)}]},
            {**valid, "messages": [{"role": "assistant", "content": "x" * 8000},
                                   {"role": "user", "content": "y" * 8000},
                                   {"role": "user", "content": "z" * 8001}]},
        ]
        for index, body in enumerate(bad):
            with self.subTest(case=index):
                response = self.chat(body)
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.mock.requests, [])

    def test_disabled_and_invalid_lectures_are_rejected_without_provider_calls(self):
        self.save({"enabled": False, "active_id": "local", "profiles": [self.local]})
        with patch.object(ai_settings, "polza_key", side_effect=AssertionError("key must not be read")):
            disabled = self.chat()
        self.assertEqual(disabled.status_code, 409)
        self.assertEqual(self.mock.requests, [])
        self.save({"enabled": True, "active_id": "local", "profiles": [self.local]})
        for lecture in (-1, 15, True, "1"):
            with self.subTest(lecture=lecture):
                response = self.chat(self.body(lecture=lecture))
                self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.mock.requests, [])

    def test_cloud_preview_snapshot_requires_consent_and_expands_history_exactly(self):
        with mock_polza_url(self.mock):
            cloud = profile(provider="polza", url=self.mock.url, id="cloud", name="Polza",
                            model="cloud-model", max_tokens=2048)
            self.save({"enabled": True, "active_id": "cloud", "profiles": [cloud]})
            snapshot = [
                {"role": "user", "content": "Код строки 4:\n```python\nvalue = 1\n```"},
                {"role": "assistant", "content": "Ответ помощника"},
                {"role": "user", "content": TRACEBACK_MESSAGE},
            ]
            body = self.body(cloud, messages=snapshot)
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

    def test_live_routes_and_cells_cover_all_fifteen_lectures(self):
        self.assertEqual(set(live.LECTURES), set(range(15)))
        from backend import (
            l01_explanations,
            l04_explanations,
            l05_explanations,
            l06_explanations,
            l07_explanations,
            l08_explanations,
            l09_explanations,
            l10_explanations,
            l11_explanations,
            l12_explanations,
            l13_explanations,
            l14_explanations,
            l15_explanations,
            live_l02,
            live_l03,
        )
        from backend import app as studio
        from backend.live_explanations import explain_cell

        base = "http://127.0.0.1:18765"
        app = FastAPI()
        app.include_router(live.router)
        client = TestClient(app, base_url=base)
        modules = {
            0: l01_explanations,
            3: l04_explanations,
            4: l05_explanations,
            5: l06_explanations,
            6: l07_explanations,
            7: l08_explanations,
            8: l09_explanations,
            9: l10_explanations,
            10: l11_explanations,
            11: l12_explanations,
            12: l13_explanations,
            13: l14_explanations,
            14: l15_explanations,
        }
        installers = {
            0: "install-live-roll.bat",
            1: "install-live.bat",
            2: "install-live-l03.bat",
            **{index: "install-live-roll.bat" for index in range(3, 15)},
        }
        def normalized_explanations(items):
            return {
                int(key): [
                    {
                        **group,
                        "details": {
                            int(line): notes
                            for line, notes in (group.get("details") or {}).items()
                        },
                    }
                    for group in groups
                ]
                for key, groups in items.items()
            }

        section_cache = {}

        def original_from_section(index, cell):
            chapters = studio.catalog()[index]["chapters"]
            chapter = max(
                (i for i, item in enumerate(chapters) if item["start"] <= cell),
                default=0,
            )
            key = (index, chapter)
            if key not in section_cache:
                section_cells = studio.section(index, chapter)
                section_cache[key] = {
                    item["id"]: item["source"]
                    for item in section_cells
                    if item["type"] == "code"
                }
            return section_cache[key].get(cell)

        with patch.object(live, "start", side_effect=AssertionError("kernel must not start")), \
                patch.object(live, "execute", side_effect=AssertionError("code must not run")):
            for index in range(15):
                with self.subTest(index=index):
                    response = client.get(f"/api/live/{index}/cells")
                    self.assertEqual(response.status_code, 200, response.text)
                    data = response.json()
                    for key in ("codes", "notes", "explanations", "installed", "installer"):
                        self.assertIn(key, data)
                    self.assertIs(type(data["installed"]), bool)
                    self.assertEqual(data["installer"], installers[index])
                    self.assertIsInstance(data["notes"], dict)
                    original_sources = {
                        cell: studio.text(item)
                        for cell, item in enumerate(studio.notebook(index))
                        if item["cell_type"] == "code"
                    }
                    notes = data["notes"]
                    if index in (1, 2):
                        module = live_l02 if index == 1 else live_l03
                        sources = module.sources()
                        expected_explanations = {
                            key: explain_cell(source, module.EXPLANATIONS.get(key, {}))
                            for key, source in sources.items()
                        }
                    else:
                        module = modules[index]
                        sources = module.sources()
                        expected_explanations = module.explanations()
                    self.assertEqual(set(module.sources()), set(original_sources))
                    codes = {int(key): value for key, value in data["codes"].items()}
                    self.assertEqual(set(codes), set(original_sources))
                    for cell, code in codes.items():
                        self.assertIn(cell, sources)
                        if code == original_sources[cell]:
                            self.assertEqual(code, sources.get(cell))
                        else:
                            note = notes.get(str(cell)) or notes.get(cell)
                            self.assertIsInstance(note, str, f"L{index + 1:02d} cell {cell}: missing note")
                            self.assertTrue(note.strip(), f"L{index + 1:02d} cell {cell}: empty note")
                            self.assertEqual(
                                original_from_section(index, cell),
                                original_sources[cell],
                                f"L{index + 1:02d} cell {cell}: original not preserved in section API",
                            )
                    self.assertEqual(
                        normalized_explanations(data["explanations"]),
                        normalized_explanations(expected_explanations),
                    )
            for index in (-1, 15):
                with self.subTest(bad=index):
                    self.assertEqual(client.get(f"/api/live/{index}/cells").status_code, 404)
                    headers = {"Origin": base, "X-MLStudio": "live"}
                    self.assertEqual(
                        client.post(f"/api/live/{index}/run", json={"code": "print(1)"},
                                    headers=headers).status_code, 404)
                    self.assertEqual(
                        client.post(f"/api/live/{index}/interrupt", headers=headers).status_code, 404)

    def test_live_adaptations_cover_l04_194_and_l09_27_with_notes_and_originals(self):
        from backend import app as studio, live_course

        expected = {
            (3, 194): "wine_quality_data.csv",
            (8, 27): "airline-passengers.csv",
        }
        for (index, cell), local_name in expected.items():
            with self.subTest(lecture=index + 1, cell=cell):
                payload = live_course.lecture_cells(index)
                live_code = payload["codes"][cell]
                original = studio.text(studio.notebook(index)[cell])
                self.assertNotEqual(live_code, original)
                self.assertNotRegex(live_code, r"read_csv\(\s*[\"']https?://")
                self.assertIn(local_name, live_code)
                if index == 3:
                    self.assertEqual(live_code.splitlines()[5].strip(), "dataset")
                self.assertTrue(payload["notes"].get(cell) or payload["notes"].get(str(cell)))
                chapters = studio.catalog()[index]["chapters"]
                chapter = max(
                    (i for i, item in enumerate(chapters) if item["start"] <= cell),
                    default=0,
                )
                section = {item["id"]: item["source"] for item in studio.section(index, chapter)}
                self.assertEqual(section[cell], original)


if __name__ == "__main__":
    unittest.main()
