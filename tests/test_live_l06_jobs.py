"""Isolated tests for L06 weight preparation actions and status fields."""
import json
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import live

BASE = "http://127.0.0.1:18765"
L06_ASSETS = [
    "2layer.pt",
    "cat.jpg",
    "data.zip",
    "digit.png",
    "fox.jpg",
    "someones_epi.nii.gz",
]
L06_STATUS = {
    "reserve_available": True,
    "reserve_ready": False,
    "reserve_accuracy": 0.91,
    "trained_file": None,
    "trained_accuracy": None,
    "dataset_ready": True,
}


def api_headers(**extra):
    return {"Origin": BASE, "X-MLStudio": "live", **extra}


class WeightsError(Exception):
    pass


class FakeCourse:
    def lecture_cells(self, index):
        return {
            "codes": {1: f"print({index})"},
            "notes": {1: "note"},
            "explanations": {1: [{"start": 0, "end": 0, "summary": "s", "details": {}}]},
        }


class LiveL06JobsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "root"
        self.env = self.root / ".venv-live"
        self.root.mkdir()
        self.state = {"packages": ["torch", "torchvision"], "files": ["2layer.pt"]}
        self.setup_calls = []
        self.close_calls = []
        self.weights_perform_calls = []
        self.weights_status_calls = []
        self.setup_perform_calls = []
        self.l06_status = dict(L06_STATUS)
        self.weights_status_error = None
        self.weights_perform = self.default_weights_perform
        self.original_job = live.setup_job

        self.weights = SimpleNamespace(
            WeightsError=WeightsError,
            status=self.fake_weights_status,
            perform=self.call_weights_perform,
        )
        self.setup_actions = SimpleNamespace(
            SetupError=type("SetupError", (Exception,), {}),
            allowed=lambda index, action: action == "asset:2layer.pt",
            perform=self.fake_setup_perform,
        )

        def fake_setup(index, root=None, env=None):
            self.setup_calls.append(index)
            return {"packages": list(self.state["packages"]),
                    "files": list(self.state["files"])}

        self.patches = [
            patch.object(live, "ROOT", self.root),
            patch.object(live, "ENV", self.env),
            patch.object(live, "live_setup", SimpleNamespace(lecture_setup=fake_setup)),
            patch.object(live, "live_course", FakeCourse()),
            patch.object(live, "close", side_effect=lambda: self.close_calls.append(1)),
            patch.object(live, "_setup_actions", return_value=self.setup_actions),
            patch.object(live, "_weights_actions", return_value=self.weights),
        ]
        for p in self.patches:
            p.start()
        live.setup_job = None
        if live.lock.locked():
            try:
                live.lock.release()
            except RuntimeError:
                pass
        self.app = FastAPI()
        self.app.include_router(live.router)
        self.client = TestClient(self.app, base_url=BASE)

    def tearDown(self):
        try:
            deadline = time.time() + 5
            while live.lock.locked() and time.time() < deadline:
                time.sleep(0.01)
            if live.lock.locked():
                try:
                    live.lock.release()
                except RuntimeError:
                    pass
            self.client.close()
        finally:
            live.setup_job = self.original_job
            for p in reversed(self.patches):
                p.stop()
            self.tmp.cleanup()

    def fake_weights_status(self, root):
        self.weights_status_calls.append(root)
        if self.weights_status_error is not None:
            raise self.weights_status_error
        if isinstance(self.l06_status, dict):
            return dict(self.l06_status)
        return self.l06_status

    def call_weights_perform(self, root, action, progress):
        self.weights_perform_calls.append((root, action, progress))
        return self.weights_perform(root, action, progress)

    def default_weights_perform(self, root, action, progress):
        return "Веса готовы."

    def fake_setup_perform(self, index, action):
        self.setup_perform_calls.append((index, action))
        return "Файл подготовлен."

    def post(self, client, index, body, headers=None):
        return client.post(f"/api/live/{index}/setup", json=body,
                           headers=api_headers() if headers is None else headers)

    def wait_job(self, client, timeout=5):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            response = client.get("/api/live/5/setup")
            self.assertEqual(response.status_code, 200, response.text)
            last = response.json()["job"]
            if last and last["state"] != "running":
                return response, last
            time.sleep(0.01)
        self.fail(f"job did not finish: {last}")

    def test_status_is_added_only_to_l06_get_setup_and_cells(self):
        response = self.client.get("/api/live/5/setup")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["setup"], {
            "packages": ["torch", "torchvision"],
            "files": ["2layer.pt"],
            "assets": L06_ASSETS,
            "l06": L06_STATUS,
        })
        self.assertEqual(self.weights_status_calls, [self.root])

        cells = self.client.get("/api/live/5/cells")
        self.assertEqual(cells.status_code, 200, cells.text)
        self.assertEqual(cells.json()["setup"]["l06"], L06_STATUS)
        self.assertEqual(cells.json()["codes"], {"1": "print(5)"})
        self.assertEqual(self.weights_status_calls, [self.root, self.root])

        before_calls = len(self.weights_status_calls)
        for index in (0, 3, 4, 6, 14):
            setup = self.client.get(f"/api/live/{index}/setup")
            self.assertEqual(setup.status_code, 200, setup.text)
            self.assertNotIn("l06", setup.json()["setup"])
            cells = self.client.get(f"/api/live/{index}/cells")
            self.assertEqual(cells.status_code, 200, cells.text)
            self.assertNotIn("l06", cells.json()["setup"])
        self.assertEqual(len(self.weights_status_calls), before_calls)

    def test_status_is_normalized_or_omitted_when_module_is_broken(self):
        self.l06_status = {
            "reserve_available": True,
            "reserve_ready": 1,
            "reserve_accuracy": 1,
            "trained_file": "trained.pt",
            "trained_accuracy": "0.9",
            "dataset_ready": True,
            "extra": "not exposed",
        }
        response = self.client.get("/api/live/5/setup")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["setup"]["l06"], {
            "reserve_available": True,
            "reserve_ready": False,
            "reserve_accuracy": 1.0,
            "trained_file": "trained.pt",
            "trained_accuracy": None,
            "dataset_ready": True,
        })

        for bad_status in (None, [], "status", 42):
            self.l06_status = bad_status
            with self.subTest(bad_status=bad_status):
                cells = self.client.get("/api/live/5/cells")
                self.assertEqual(cells.status_code, 200, cells.text)
                self.assertNotIn("l06", cells.json()["setup"])
                self.assertEqual(cells.json()["codes"], {"1": "print(5)"})

        self.weights_status_error = RuntimeError("secret C:\\private\\token=abc")
        response = self.client.get("/api/live/5/setup")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn("l06", response.json()["setup"])
        text = json.dumps(response.json(), ensure_ascii=False)
        for forbidden in ("secret", "private", "token", "C:\\"):
            self.assertNotIn(forbidden, text)

        self.weights_status_error = None
        with patch.object(live, "_weights_actions",
                          side_effect=ImportError("secret C:\\private")):
            cells = self.client.get("/api/live/5/cells")
        self.assertEqual(cells.status_code, 200, cells.text)
        self.assertEqual(cells.json()["codes"], {"1": "print(5)"})
        self.assertNotIn("l06", cells.json()["setup"])
        for forbidden in ("secret", "private", "ImportError"):
            self.assertNotIn(forbidden, cells.text)

    def test_weights_post_requires_write_headers_and_l06_only(self):
        for action in ("weights:reserve", "weights:train"):
            for headers in ({}, {"Origin": BASE},
                            {"Origin": "http://evil.test", "X-MLStudio": "live"},
                            {"Origin": BASE, "X-MLStudio": "wrong"}):
                response = self.post(self.client, 5, {"action": action}, headers=headers)
                self.assertEqual(response.status_code, 403, (action, headers, response.text))
            for index in (0, 3, 4, 6, 14):
                response = self.post(self.client, index, {"action": action})
                self.assertEqual(response.status_code, 400, (index, action, response.text))
        self.assertEqual(self.post(self.client, 15, {"action": "weights:reserve"}).status_code, 404)
        self.assertEqual(self.post(self.client, -1, {"action": "weights:reserve"}).status_code, 404)
        self.assertEqual(self.weights_perform_calls, [])
        self.assertFalse(live.lock.locked())
        self.assertIsNone(self.client.get("/api/live/5/setup").json()["job"])

    def test_arbitrary_weight_names_and_paths_are_rejected(self):
        actions = [
            "weights:", "weights:reserve ", "weights: reserve", "weights:RESERVE",
            "weights:reserver", "weights:reserve/../x", "weights:..\\train",
            "weights:reserve --flag", "weights:train; calc", "weights:reserve\x00",
            "weights:reserve\ncalc", "weights:train?x=1", "weights:train/",
        ]
        for action in actions:
            with self.subTest(action=action):
                response = self.post(self.client, 5, {"action": action})
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.weights_perform_calls, [])
        self.assertFalse(live.lock.locked())
        self.assertIsNone(self.client.get("/api/live/5/setup").json()["job"])

    def test_author_asset_action_is_unchanged_and_does_not_call_weights(self):
        self.weights.perform = lambda *args: self.fail("weights must not run for asset")
        response = self.post(self.client, 5, {"action": "asset:2layer.pt"})
        self.assertEqual(response.status_code, 200, response.text)
        created = response.json()
        self.assertEqual(created["job"]["action"], "asset:2layer.pt")
        self.assertEqual(created["setup"]["l06"], L06_STATUS)
        _, done = self.wait_job(self.client)
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["message"], "Файл подготовлен.")
        self.assertEqual(self.setup_perform_calls, [(5, "asset:2layer.pt")])
        self.assertEqual(self.weights_perform_calls, [])
        self.assertFalse(live.lock.locked())

    def test_weights_job_uses_queue_lock_root_and_sanitized_progress(self):
        progressed = threading.Event()
        allow_finish = threading.Event()
        captured = {}

        def perform(root, action, progress):
            captured.update(root=root, action=action, progress=progress)
            progress("\x1b[31m Шаг 1\n подробнее \x1b[0m")
            progressed.set()
            if not allow_finish.wait(5):
                raise RuntimeError("timeout")
            progress("x" * 700)
            progress(None)
            progress(123)
            progress("")
            progress("   ")
            return "Веса готовы."

        self.weights_perform = perform
        response = self.post(self.client, 5, {"action": "weights:reserve"})
        self.assertEqual(response.status_code, 200, response.text)
        created = response.json()
        self.assertEqual(set(created), {"installed", "setup", "job"})
        self.assertEqual(created["setup"]["l06"], L06_STATUS)
        job = created["job"]
        self.assertEqual(job["index"], 5)
        self.assertEqual(job["action"], "weights:reserve")
        self.assertEqual(job["state"], "running")
        self.assertTrue(progressed.wait(2))
        self.assertTrue(live.lock.locked())

        running = self.client.get("/api/live/5/setup").json()
        self.assertEqual(running["job"]["id"], job["id"])
        self.assertEqual(running["job"]["message"], "Шаг 1 подробнее")
        self.assertEqual(self.post(self.client, 5, {"action": "weights:train"}).status_code, 409)
        busy_run = self.client.post("/api/live/5/run", json={"code": None},
                                    headers=api_headers())
        self.assertEqual(busy_run.status_code, 409, busy_run.text)
        self.assertEqual(len(self.weights_perform_calls), 1)

        allow_finish.set()
        done_response, done = self.wait_job(self.client)
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["message"], "Веса готовы.")
        self.assertFalse(live.lock.locked())
        self.assertEqual(self.weights_perform_calls, [
            (self.root, "weights:reserve", captured["progress"])
        ])
        self.assertEqual(captured["root"], self.root)
        self.assertIsInstance(captured["root"], Path)
        self.assertEqual(captured["action"], "weights:reserve")
        self.assertTrue(callable(captured["progress"]))

        # A late progress callback cannot overwrite a finished job.
        captured["progress"]("Поздно")
        after = self.client.get("/api/live/5/setup").json()
        self.assertEqual(after["job"], done)
        self.assertEqual(done_response.json()["job"], done)

    def test_progress_sanitizer_strips_ansi_control_and_bounds_length(self):
        self.assertEqual(live._safe_progress_text("\x1b[31m  Шаг\n1\t\x1b[0m  "),
                         "Шаг 1")
        self.assertEqual(len(live._safe_progress_text("x" * 900)), 500)
        for bad in (None, "", "   ", 5, b"bytes", {"text": "x"}):
            self.assertEqual(live._safe_progress_text(bad), "")

    def test_weights_errors_are_safe_and_release_lock(self):
        def expected_error(root, action, progress):
            progress("Пробую обучить")
            raise self.weights.WeightsError("\x1b[31mНе удалось обучить веса.\x1b[0m")

        self.weights_perform = expected_error
        response = self.post(self.client, 5, {"action": "weights:train"})
        self.assertEqual(response.status_code, 200, response.text)
        _, failed = self.wait_job(self.client)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "Не удалось обучить веса.")
        self.assertFalse(live.lock.locked())

        def unexpected_error(root, action, progress):
            raise RuntimeError("secret C:\\Users\\private\\token=abc")

        self.weights_perform = unexpected_error
        response = self.post(self.client, 5, {"action": "weights:reserve"})
        self.assertEqual(response.status_code, 200, response.text)
        response, failed = self.wait_job(self.client)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "Не удалось выполнить подготовку.")
        text = json.dumps(response.json(), ensure_ascii=False)
        for forbidden in ("secret", "Users", "private", "token", "RuntimeError"):
            self.assertNotIn(forbidden, text)
        self.assertFalse(live.lock.locked())

        self.weights_perform = self.default_weights_perform
        response = self.post(self.client, 5, {"action": "weights:train"})
        self.assertEqual(response.status_code, 200, response.text)
        _, done = self.wait_job(self.client)
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["message"], "Веса готовы.")

    def test_missing_or_broken_weights_module_is_safe(self):
        with patch.object(live, "_weights_actions",
                          side_effect=ImportError("secret C:\\private")):
            response = self.post(self.client, 5, {"action": "weights:reserve"})
        self.assertEqual(response.status_code, 503, response.text)
        self.assertNotIn("import", response.text.lower())
        self.assertNotIn("secret", response.text)
        self.assertNotIn("private", response.text)
        self.assertNotIn("C:\\", response.text)
        self.assertIsNone(self.client.get("/api/live/5/setup").json()["job"])
        self.assertFalse(live.lock.locked())
        self.assertEqual(self.weights_perform_calls, [])

        del self.weights.perform
        response = self.post(self.client, 5, {"action": "weights:reserve"})
        self.assertEqual(response.status_code, 200, response.text)
        _, failed = self.wait_job(self.client)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "Не удалось выполнить подготовку.")
        self.assertFalse(live.lock.locked())


if __name__ == "__main__":
    unittest.main()
