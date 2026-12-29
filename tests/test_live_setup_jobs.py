"""Isolated API/job tests for live lecture setup actions (no installs/network)."""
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


def api_headers(**extra):
    return {"Origin": BASE, "X-MLStudio": "live", **extra}


class FakeCourse:
    def lecture_cells(self, index):
        return {"codes": {1: f"print({index})"}, "notes": {}, "explanations": {}}


class LiveSetupJobsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "root"
        self.env = self.root / ".venv-live"
        self.root.mkdir()
        self.state = {"packages": ["torch"], "files": ["2layer.pt"]}
        self.setup_calls = []
        self.close_calls = []
        self.perform_calls = []
        self.original_job = live.setup_job
        self.module = types.ModuleType("backend.live_setup_actions")

        class SetupError(Exception):
            pass

        self.SetupError = SetupError
        self.module.SetupError = SetupError
        self.module.allowed = lambda index, action: action in {"base", "l06"}

        def default_perform(index, action):
            self.perform_calls.append((index, action))
            return "Готово."

        self.module.perform = default_perform
        self.l06_status = {
            "reserve_available": True,
            "reserve_ready": False,
            "reserve_accuracy": 0.9,
            "trained_file": None,
            "trained_accuracy": None,
            "dataset_ready": True,
        }
        weights = SimpleNamespace(status=lambda root: dict(self.l06_status))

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
            patch.object(live, "_setup_actions", return_value=self.module),
            patch.object(live, "_weights_actions", return_value=weights),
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
            deadline = time.time() + 2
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

    def set_installed(self, value=True):
        python = self.env / "Scripts" / "python.exe"
        spec = self.env / "share" / "jupyter" / "kernels" / "python3" / "kernel.json"
        if value:
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"")
            spec.parent.mkdir(parents=True, exist_ok=True)
            spec.write_text("{}", encoding="utf-8")
        else:
            for path in (python, spec):
                if path.exists():
                    path.unlink()

    def actions(self, allowed=None, perform=None):
        if allowed is not None:
            self.module.allowed = allowed
        if perform is not None:
            self.module.perform = perform
        return self.module

    def post(self, client, index, body, headers=None):
        return client.post(f"/api/live/{index}/setup", json=body,
                           headers=api_headers() if headers is None else headers)

    def wait_job(self, client, index=0, timeout=5):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            response = client.get(f"/api/live/{index}/setup")
            self.assertEqual(response.status_code, 200, response.text)
            last = response.json()["job"]
            if last and last["state"] != "running":
                return response, last
            time.sleep(0.01)
        self.fail(f"job did not finish: {last}")

    def test_get_requires_host_and_returns_setup_assets_and_no_job(self):
        self.set_installed(True)
        response = self.client.get("/api/live/5/setup")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"installed", "setup", "job"})
        self.assertTrue(data["installed"])
        self.assertIsNone(data["job"])
        self.assertEqual(data["setup"], {
            "packages": ["torch"],
            "files": ["2layer.pt"],
            "assets": L06_ASSETS,
            "l06": self.l06_status,
        })
        self.assertEqual(
            self.client.get("/api/live/5/setup", headers={"Host": "evil.test"}).status_code,
            403,
        )
        self.assertEqual(self.client.get("/api/live/15/setup").status_code, 404)
        self.assertEqual(self.client.get("/api/live/-1/setup").status_code, 404)

    def test_validation_origin_and_disallowed_action_before_start(self):
        self.actions()
        for headers in ({}, {"Origin": BASE}, {"Origin": "http://evil.test", "X-MLStudio": "live"},
                        {"Origin": BASE, "X-MLStudio": "wrong"}):
            response = self.post(self.client, 5, {"action": "base"}, headers=headers)
            self.assertEqual(response.status_code, 403, headers)
        for body in (
            {"action": "base", "extra": 1},
            {},
            {"action": 5},
            {"action": ""},
            {"action": "x" * 129},
            {"action": None},
        ):
            response = self.post(self.client, 5, body)
            self.assertEqual(response.status_code, 422, body)
        self.assertEqual(self.post(self.client, 15, {"action": "base"}).status_code, 404)
        response = self.post(self.client, 5, {"action": "../../etc"})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIsNone(self.client.get("/api/live/5/setup").json()["job"])
        self.assertEqual(self.perform_calls, [])
        self.assertFalse(live.lock.locked())
        self.assertEqual(self.close_calls, [])

    def test_setup_response_reads_job_before_installed_and_setup(self):
        running = {"id": "job-1", "index": 5, "action": "l06",
                   "state": "running", "message": "Подготовка выполняется…"}
        calls = []

        def snapshot():
            calls.append("job")
            return running

        def installed_state():
            calls.append("installed")
            return True

        def setup_state(index):
            calls.append("setup")
            return {"packages": ["torch"], "files": ["2layer.pt"], "assets": []}

        with patch.object(live, "_job_snapshot", side_effect=snapshot), \
                patch.object(live, "installed", side_effect=installed_state), \
                patch.object(live, "_setup_state", side_effect=setup_state):
            data = live._setup_response(5)
        self.assertEqual(calls, ["job", "installed", "setup"])
        self.assertEqual(data, {
            "installed": True,
            "setup": {"packages": ["torch"], "files": ["2layer.pt"], "assets": []},
            "job": running,
        })

    def test_post_running_nonblocking_shared_job_refresh_and_persistence(self):
        started = threading.Event()
        release = threading.Event()

        def perform(index, action):
            self.perform_calls.append((index, action))
            started.set()
            release.wait(5)
            self.state["packages"] = ["torch", "torchvision"]
            self.state["files"] = ["2layer.pt", "digit.png"]
            self.set_installed(True)
            return "Установка завершена."

        self.actions(perform=perform)
        response = self.post(self.client, 5, {"action": "l06"})
        self.assertEqual(response.status_code, 200, response.text)
        created = response.json()
        self.assertEqual(set(created), {"installed", "setup", "job"})
        self.assertFalse(created["installed"])
        self.assertEqual(created["setup"]["assets"], L06_ASSETS)
        job = created["job"]
        self.assertEqual(set(job), {"id", "index", "action", "state", "message"})
        self.assertEqual(job["index"], 5)
        self.assertEqual(job["action"], "l06")
        self.assertEqual(job["state"], "running")
        self.assertTrue(isinstance(job["id"], str) and job["id"])
        self.assertTrue(job["message"])
        self.assertTrue(started.wait(2))
        self.assertTrue(live.lock.locked())

        # Non-blocking GET shows the shared running job and does not start another.
        running = self.client.get("/api/live/0/setup").json()
        self.assertEqual(running["job"], job)
        self.assertEqual(self.perform_calls, [(5, "l06")])

        second = self.post(self.client, 5, {"action": "base"})
        self.assertEqual(second.status_code, 409, second.text)
        busy_run = self.client.post("/api/live/5/run", json={"code": None}, headers=api_headers())
        self.assertEqual(busy_run.status_code, 409, busy_run.text)
        self.assertEqual(self.perform_calls, [(5, "l06")])
        self.assertEqual(self.close_calls, [])

        release.set()
        done_response, done = self.wait_job(self.client, index=0)
        self.assertEqual(done["id"], job["id"])
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["message"], "Установка завершена.")
        self.assertTrue(done_response.json()["installed"])
        self.assertEqual(done_response.json()["setup"]["packages"], ["torch", "torchvision"])
        self.assertEqual(done_response.json()["setup"]["files"], ["2layer.pt", "digit.png"])
        self.assertFalse(live.lock.locked())
        self.assertEqual(self.close_calls, [])

        # The last job survives closing and recreating the browser/client.
        self.client.close()
        self.client = TestClient(self.app, base_url=BASE)
        persisted = self.client.get("/api/live/12/setup")
        self.assertEqual(persisted.status_code, 200, persisted.text)
        self.assertEqual(persisted.json()["job"], done)
        self.assertEqual(self.perform_calls, [(5, "l06")])

        # The shared lock was released, so a new job can start.
        started.clear()
        release.clear()
        next_response = self.post(self.client, 0, {"action": "base"})
        self.assertEqual(next_response.status_code, 200, next_response.text)
        self.assertNotEqual(next_response.json()["job"]["id"], done["id"])
        release.set()
        self.wait_job(self.client, index=0)
        self.assertEqual(self.close_calls, [])

    def test_expected_and_unexpected_errors_are_safe_and_release_lock(self):
        module = self.actions()

        def expected_error(index, action):
            raise module.SetupError("Не удалось установить пакеты.")

        module.perform = expected_error
        response = self.post(self.client, 5, {"action": "base"})
        self.assertEqual(response.status_code, 200, response.text)
        _, failed = self.wait_job(self.client, index=0)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "Не удалось установить пакеты.")
        self.assertFalse(live.lock.locked())

        def unexpected_error(index, action):
            raise RuntimeError("secret C:\\Users\\private\\token=abc")

        module.perform = unexpected_error
        response = self.post(self.client, 4, {"action": "base"})
        self.assertEqual(response.status_code, 200, response.text)
        response, failed = self.wait_job(self.client, index=0)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "Не удалось выполнить подготовку.")
        text = json.dumps(response.json(), ensure_ascii=False)
        for forbidden in ("secret", "Users", "private", "token", "RuntimeError"):
            self.assertNotIn(forbidden, text)
        self.assertFalse(live.lock.locked())
        self.assertEqual(self.close_calls, [])

        # A normal job works afterwards.
        module.perform = lambda index, action: "Готово."
        self.assertEqual(self.post(self.client, 5, {"action": "base"}).status_code, 200)
        _, done = self.wait_job(self.client, index=0)
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["message"], "Готово.")

    def test_missing_actions_module_and_cells_contract(self):
        with patch.object(live, "_setup_actions", side_effect=ImportError("hidden")):
            response = self.post(self.client, 5, {"action": "base"})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("import", response.text.lower())
            self.assertNotIn("hidden", response.text.lower())
        self.assertIsNone(self.client.get("/api/live/5/setup").json()["job"])
        self.assertFalse(live.lock.locked())

        cells = self.client.get("/api/live/5/cells")
        self.assertEqual(cells.status_code, 200, cells.text)
        data = cells.json()
        self.assertEqual(set(data), {"codes", "notes", "explanations",
                                     "installed", "installer", "setup"})
        self.assertEqual(data["setup"], {
            "packages": ["torch"],
            "files": ["2layer.pt"],
            "assets": L06_ASSETS,
            "l06": self.l06_status,
        })
        self.assertEqual(self.perform_calls, [])
        self.assertEqual(self.close_calls, [])


if __name__ == "__main__":
    unittest.main()
