"""Isolation, API and real-kernel tests for the Jupyter roll."""
import base64
import json
import os
import queue
import sysconfig
import tempfile
import threading
import time
import types
import unittest
import venv
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import live, live_l02, live_l03

BASE = "http://127.0.0.1:18765"
ROOT = Path(__file__).resolve().parents[1]


def api_headers(**extra):
    return {"Origin": BASE, "X-MLStudio": "live", **extra}


def make_app():
    app = FastAPI()
    app.include_router(live.router)
    return app


class FakeCourse:
    def __init__(self):
        self.prepared = []

    def lecture_cells(self, index):
        return {
            "codes": {1: f"print({index})", 2: "x = 1"},
            "notes": {2: f"note {index}"},
            "explanations": {1: [{"start": 0, "end": 0, "summary": "s", "details": {}}]},
        }

    def prepare(self, index, work: Path):
        self.prepared.append((index, Path(work)))


class FakeClient:
    def __init__(self, manager):
        self.manager = manager
        self.iopub = queue.Queue()
        self.shell = queue.Queue()
        self.cancel = None
        self.count = 0
        self.started = False

    def start_channels(self):
        self.started = True
        self.manager.record("start_channels")

    def stop_channels(self):
        self.started = False
        self.manager.record("stop_channels")
        if self.cancel is not None:
            self.cancel.set()

    def wait_for_ready(self, timeout=None):
        self.manager.record("wait_for_ready", timeout)

    def execute_interactive(self, code, timeout=None, silent=False, output_hook=None):
        self.manager.record("execute_interactive", code, silent, threading.get_ident())
        return {"content": {"status": "ok", "execution_count": 0}}

    def execute(self, code, **kwargs):
        self.manager.record("execute", code, threading.get_ident())
        self.count += 1
        msg_id = f"msg-{self.count}"
        cancel = threading.Event()
        self.cancel = cancel
        threading.Thread(target=self._run, args=(code, msg_id, cancel),
                         daemon=True).start()
        return msg_id

    def _run(self, code, msg_id, cancel):
        parent = {"msg_id": msg_id}

        def iopub(kind, content):
            self.iopub.put({"msg_type": kind, "parent_header": parent, "content": content})

        def shell(content):
            self.shell.put({"parent_header": parent, "content": content})

        iopub("status", {"execution_state": "busy"})
        iopub("execute_input", {"code": code})
        count = self.count
        if code == "slow":
            while not cancel.is_set():
                time.sleep(0.01)
            iopub("error", {"traceback": ["\x1b[31mKeyboardInterrupt\x1b[0m"]})
            shell({"status": "error", "execution_count": count})
            iopub("status", {"execution_state": "idle"})
            return
        if code == "dead":
            self.manager.has_kernel = False
            return
        if code == "text":
            iopub("stream", {"name": "stdout", "text": "hello\n"})
            iopub("stream", {"name": "stderr", "text": "warn\n"})
            iopub("clear_output", {"wait": False})
            iopub("stream", {"name": "stdout", "text": "again\n"})
        elif code == "image":
            iopub("display_data", {"data": {"image/png": "UE5H", "image/jpeg": "SlBHUA=="}})
            iopub("display_data", {"data": {"text/html": "<script>alert(1)</script>"}})
            iopub("display_data", {"data": {"image/jpeg": "SlBHUA=="}})
        elif code == "jpeg":
            iopub("display_data", {"data": {"image/jpeg": "SlBHUA=="}})
        elif code == "svg":
            svg = "<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>"
            iopub("display_data", {"data": {
                "image/svg+xml": svg,
                "text/plain": "<graphviz.graphs.Digraph object>",
            }})
        elif code == "svg_huge":
            iopub("display_data", {"data": {"image/svg+xml": "x" * 3_800_000}})
        elif code == "html":
            iopub("display_data", {"data": {"text/html": "<script>alert(1)</script>"}})
        elif code == "err":
            iopub("error", {"traceback": ["\x1b[31mValueError: bad\x1b[0m"]})
        elif code == "huge":
            iopub("stream", {"name": "stdout", "text": "x" * 5_000_001})
        shell({"status": "error" if code == "err" else "ok", "execution_count": count})
        iopub("status", {"execution_state": "idle"})

    def get_iopub_msg(self, timeout=None):
        try:
            return self.iopub.get(timeout=timeout if timeout is not None else 1)
        except queue.Empty:
            from queue import Empty
            raise Empty

    def get_shell_msg(self, timeout=0):
        try:
            return self.shell.get(timeout=timeout)
        except queue.Empty:
            from queue import Empty
            raise Empty


class FakeManager:
    def __init__(self, specs):
        self.kernel_spec = types.SimpleNamespace(argv=["python"])
        self.has_kernel = False
        self.client = None
        self.records = []
        self.start_gate = None
        self.start_entered = threading.Event()

    def record(self, action, *extra):
        self.records.append((action, *extra, threading.get_ident()))

    def start_kernel(self, cwd=None, **kwargs):
        self.has_kernel = True
        self.record("start_kernel", cwd)
        if self.start_gate is not None:
            self.start_entered.set()
            self.start_gate.wait(5)

    def blocking_client(self):
        self.client = FakeClient(self)
        return self.client

    def is_alive(self):
        return self.has_kernel

    def interrupt_kernel(self):
        self.record("interrupt_kernel")
        if self.client is None or self.client.cancel is None:
            raise RuntimeError("no active cell")
        self.client.cancel.set()

    def shutdown_kernel(self, now=False):
        self.record("shutdown_kernel", now)
        self.has_kernel = False


class LiveRollTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "root"
        self.env = self.root / ".venv-live"
        (self.env / "Scripts").mkdir(parents=True)
        (self.env / "Scripts/python.exe").write_bytes(b"")
        spec_dir = self.env / "share/jupyter/kernels/python3"
        spec_dir.mkdir(parents=True)
        (spec_dir / "kernel.json").write_text("{}", encoding="utf8")
        self.course = FakeCourse()
        self.managers = []
        self.next_start_gate = None
        self.app = make_app()
        self.client = TestClient(self.app, base_url=BASE)

        def manager_factory(kernel_spec_manager=None):
            manager = FakeManager(kernel_spec_manager)
            manager.start_gate = self.next_start_gate
            self.managers.append(manager)
            return manager

        self.patches = [
            patch.object(live, "ROOT", self.root),
            patch.object(live, "ENV", self.env),
            patch.object(live, "live_course", self.course),
            patch.object(live, "KernelManager", manager_factory),
            patch.object(live, "KernelSpecManager", lambda **kwargs: object()),
        ]
        for p in self.patches:
            p.start()
        live.pool.submit(live.close).result()
        live.run_seq = 0

    def tearDown(self):
        try:
            live.pool.submit(live.close).result(timeout=10)
        finally:
            for p in reversed(self.patches):
                p.stop()
            self.client.close()
            self.tmp.cleanup()

    def post(self, path, body=None, **headers):
        return self.client.post(path, json=body if body is not None else {},
                                headers=api_headers(**headers))

    def test_catalog_installers_and_sources_without_kernel(self):
        self.assertEqual(set(live.LECTURES), set(range(15)))
        self.assertIs(live.LECTURES[1], live_l02)
        self.assertIs(live.LECTURES[2], live_l03)
        self.assertEqual(live.TIMEOUTS[1], 90)
        self.assertTrue(all(live.TIMEOUTS[i] == 1800 for i in range(15) if i != 1))

        with patch.object(live_l02, "sources", return_value={1: "print(1)"}), \
                patch.object(live_l03, "sources", return_value={2: "print(2)"}):
            for index in range(15):
                response = self.client.get(f"/api/live/{index}/cells")
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(set(data), {"codes", "notes", "explanations",
                                             "installed", "installer", "setup"})
                expected_setup_keys = {"packages", "files", "assets"}
                if index == 5:
                    expected_setup_keys.add("l06")
                self.assertEqual(set(data["setup"]), expected_setup_keys)
                self.assertEqual(data["setup"]["packages"], [])
                self.assertEqual(data["setup"]["files"], [])
                self.assertIsInstance(data["setup"]["assets"], list)
                if index == 5:
                    l06 = data["setup"]["l06"]
                    self.assertEqual(set(l06), {
                        "reserve_available", "reserve_ready", "reserve_accuracy",
                        "trained_file", "trained_accuracy", "dataset_ready",
                    })
                    for key in ("reserve_available", "reserve_ready", "dataset_ready"):
                        self.assertIsInstance(l06[key], bool)
                    for key in ("reserve_accuracy", "trained_accuracy"):
                        self.assertTrue(l06[key] is None or isinstance(l06[key], float))
                    self.assertTrue(l06["trained_file"] is None or isinstance(l06["trained_file"], str))
                else:
                    self.assertNotIn("l06", data["setup"])
                self.assertTrue(data["installed"])
                expected = ("install-live.bat" if index == 1 else
                            "install-live-l03.bat" if index == 2 else "install-live-roll.bat")
                self.assertEqual(data["installer"], expected)
                if index >= 3:
                    self.assertEqual(data["codes"], {"1": f"print({index})", "2": "x = 1"})
            legacy = self.client.get("/api/live/cells")
            self.assertEqual(legacy.status_code, 200)
            self.assertEqual(legacy.json(), {"1": "print(1)"})
        self.assertEqual(self.managers, [])

        (self.env / "Scripts/python.exe").unlink()
        with patch.object(live_l02, "sources", return_value={1: "print(1)"}):
            response = self.client.get("/api/live/3/cells")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["installed"])
        self.assertEqual(response.json()["installer"], "install-live-roll.bat")

        self.assertEqual(self.client.get("/api/live/15/cells").status_code, 404)
        self.assertEqual(self.client.get("/api/live/-1/cells").status_code, 404)
        self.assertEqual(self.post("/api/live/15/run", {"code": "print(1)"}).status_code, 404)
        self.assertEqual(self.post("/api/live/15/interrupt").status_code, 404)

    def test_origin_host_and_busy_free_checks(self):
        for headers in ({}, {"Origin": BASE}, {"Origin": BASE, "X-MLStudio": "wrong"},
                        {"Origin": "http://evil.test", "X-MLStudio": "live"},
                        {"Origin": "http://127.0.0.1:1", "X-MLStudio": "live"}):
            response = self.client.post("/api/live/3/run", json={"code": None}, headers=headers)
            self.assertEqual(response.status_code, 403, headers)
        self.assertEqual(self.client.get("/api/live/3/cells",
                                         headers={"Host": "evil.test"}).status_code, 403)
        with patch.object(live_l02, "sources", return_value={1: "print(1)"}):
            self.assertEqual(self.client.get("/api/live/cells",
                                             headers={"Host": "evil.test"}).status_code, 403)
        self.assertEqual(self.client.post("/api/live/3/run", json={"code": None},
                                          headers={**api_headers(), "Host": "evil.test"}).status_code, 403)
        self.assertEqual(self.client.post("/api/live/3/interrupt",
                                          headers={"Origin": "http://evil.test",
                                                   "X-MLStudio": "live"}).status_code, 403)
        self.assertEqual(self.client.post("/api/live/3/run", json={"code": None},
                                          headers={**api_headers(), "Host": "localhost:18765"}).status_code, 403)
        ok = self.client.post("/api/live/3/run", json={},
                              headers={"Host": "localhost:18765",
                                       "Origin": "http://localhost:18765",
                                       "X-MLStudio": "live"})
        self.assertEqual(ok.status_code, 200)
        self.assertIsNone(ok.json())
        self.assertEqual(self.managers, [])

    def test_execution_outputs_stream_workdir_isolation_and_reset(self):
        response = self.post("/api/live/3/run", {"code": "text"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["outputs"], [{"text": "again\n", "stderr": False}])
        failed = self.post("/api/live/3/run", {"code": "err"}).json()
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["outputs"], [{"text": "ValueError: bad", "stderr": True}])
        self.assertEqual(self.post("/api/live/3/run", {"code": "jpeg"}).json()["outputs"],
                         [{"image": "SlBHUA==", "mime": "image/jpeg"}])
        self.assertEqual(self.post("/api/live/3/run", {"code": "image"}).json()["outputs"],
                         [{"image": "UE5H", "mime": "image/png"},
                          {"image": "SlBHUA==", "mime": "image/jpeg"}])
        svg = "<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>"
        self.assertEqual(self.post("/api/live/3/run", {"code": "svg"}).json()["outputs"],
                         [{"image": base64.b64encode(svg.encode()).decode(),
                           "mime": "image/svg+xml"}])
        self.assertEqual(self.post("/api/live/3/run", {"code": "svg_huge"}).json()["outputs"],
                         [{"text": "Вывод сокращён."}])
        self.assertEqual(self.post("/api/live/3/run", {"code": "html"}).json()["outputs"], [])
        huge = self.post("/api/live/3/run", {"code": "huge"}).json()
        self.assertEqual(huge["outputs"], [{"text": "Вывод сокращён."}])

        streamed = self.post("/api/live/3/run?stream=true", {"code": "text"})
        self.assertEqual(streamed.status_code, 200)
        events = [json.loads(line) for line in streamed.text.splitlines() if line.strip()]
        self.assertTrue(any("result" in event and event["result"]["ok"] for event in events))
        self.assertTrue(any("text" in event for event in events))
        self.assertEqual(streamed.headers.get("cache-control"), "no-store")

        first = self.managers[0]
        work = self.root / "storage/live/L04"
        self.assertEqual(self.course.prepared[0], (3, work))
        self.assertTrue(work.is_dir())
        start = next(record for record in first.records if record[0] == "start_kernel")
        self.assertEqual(start[1], str(work))
        thread_ids = {record[-1] for record in first.records
                      if record[0] in ("start_kernel", "start_channels", "wait_for_ready",
                                       "execute_interactive", "execute")}
        self.assertEqual(len(thread_ids), 1)
        self.assertNotIn(threading.get_ident(), thread_ids)

        switched = self.post("/api/live/4/run", {"code": "text"})
        self.assertEqual(switched.status_code, 200)
        self.assertIn(("shutdown_kernel", True), [r[:2] for r in first.records])
        second = self.managers[1]
        start2 = next(record for record in second.records if record[0] == "start_kernel")
        self.assertEqual(start2[1], str(self.root / "storage/live/L05"))
        self.assertEqual(self.course.prepared[-1], (4, self.root / "storage/live/L05"))

        reset = self.post("/api/live/4/run", {})
        self.assertEqual(reset.status_code, 200)
        self.assertIsNone(reset.json())
        self.assertIn(("shutdown_kernel", True), [r[:2] for r in second.records])
        again = self.post("/api/live/4/run", {"code": "text"})
        self.assertEqual(again.status_code, 200)
        self.assertEqual(len(self.managers), 3)

    def test_interrupt_is_scoped_single_threaded_and_not_sticky(self):
        self.assertEqual(self.post("/api/live/3/interrupt").status_code, 409)
        result = {}

        def run_slow():
            with TestClient(self.app, base_url=BASE) as client:
                response = client.post("/api/live/3/run", json={"code": "slow"},
                                       headers=api_headers())
                result["status"] = response.status_code
                result["body"] = response.json()

        thread = threading.Thread(target=run_slow, daemon=True)
        thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with live.run_cond:
                state = live.current_run
            if state is not None and state.get("index") == 3 and not state.get("done"):
                manager = self.managers[-1]
                if manager.client is not None and manager.client.cancel is not None:
                    break
            time.sleep(0.01)
        else:
            self.fail("slow cell did not start")

        busy = self.post("/api/live/3/run", {"code": "text"})
        self.assertEqual(busy.status_code, 409)
        wrong = self.post("/api/live/4/interrupt")
        self.assertEqual(wrong.status_code, 409)
        bad = self.client.post("/api/live/3/interrupt",
                               headers={"Origin": "http://evil.test", "X-MLStudio": "live"})
        self.assertEqual(bad.status_code, 403)
        interrupted = self.post("/api/live/3/interrupt")
        self.assertEqual(interrupted.status_code, 200)
        self.assertEqual(interrupted.json(), {"ok": True, "run_id": 1})
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["status"], 200)
        self.assertFalse(result["body"]["ok"])
        self.assertTrue(any("KeyboardInterrupt" in output.get("text", "")
                            and output.get("stderr") for output in result["body"]["outputs"]))

        manager = self.managers[0]
        interrupts = [r for r in manager.records if r[0] == "interrupt_kernel"]
        self.assertEqual(len(interrupts), 1)
        execute_thread = next(r[-1] for r in manager.records if r[0] == "execute")
        self.assertEqual(interrupts[0][-1], execute_thread)
        self.assertNotEqual(execute_thread, threading.get_ident())

        after = self.post("/api/live/3/run", {"code": "text"})
        self.assertEqual(after.status_code, 200)
        self.assertTrue(after.json()["ok"])
        self.assertEqual(len([r for r in manager.records if r[0] == "interrupt_kernel"]), 1)
        self.assertEqual(self.post("/api/live/3/interrupt").status_code, 409)

    def test_interrupt_during_start_cancels_before_code_and_dead_kernel_fails_fast(self):
        self.next_start_gate = threading.Event()
        self.next_start_gate.clear()
        holder = {}

        def start_request():
            with TestClient(self.app, base_url=BASE) as client:
                response = client.post("/api/live/3/run", json={"code": "text"},
                                       headers=api_headers())
                holder["status"] = response.status_code
                holder["body"] = response.json()

        thread = threading.Thread(target=start_request, daemon=True)
        thread.start()
        deadline = time.monotonic() + 5
        while not self.managers and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.managers)
        self.assertTrue(self.managers[0].start_entered.wait(5))
        interrupted = self.post("/api/live/3/interrupt")
        self.assertEqual(interrupted.status_code, 200)
        self.assertEqual(interrupted.json(), {"ok": True, "run_id": 1})
        self.next_start_gate.set()
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(holder["status"], 200)
        self.assertFalse(holder["body"]["ok"])
        self.assertIn("KeyboardInterrupt", holder["body"]["outputs"][0]["text"])
        self.assertFalse(any(r[0] == "execute" for r in self.managers[0].records))
        self.assertIn(("shutdown_kernel", True), [r[:2] for r in self.managers[0].records])
        self.next_start_gate = None

        self.managers.clear()
        with patch.object(live, "LIVENESS_INTERVAL", 0.05):
            dead = self.post("/api/live/3/run", {"code": "dead"})
        self.assertEqual(dead.status_code, 503)
        self.assertIn("install-live-roll.bat", dead.json()["detail"])
        after = self.post("/api/live/3/run", {"code": "text"})
        self.assertEqual(after.status_code, 200)
        self.assertTrue(after.json()["ok"])


class RealKernelSmokeTests(unittest.TestCase):
    """One real ipykernel in a temporary .venv-live, with all writes under TEMP."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.base = Path(self.tmp.name)
        self.root = self.base / "root"
        self.env = self.root / ".venv-live"
        self.root.mkdir(parents=True)
        package_dirs = [Path(sysconfig.get_paths()["purelib"]),
                        ROOT / ".venv-live/Lib/site-packages"]
        site = next((path for path in package_dirs
                     if (path / "ipykernel").is_dir() and (path / "matplotlib").is_dir()), None)
        if site is None:
            self.skipTest("ipykernel/matplotlib are not available for the smoke kernel")
        try:
            venv.EnvBuilder(with_pip=False).create(self.env)
        except Exception as exc:
            self.skipTest(f"cannot create temporary venv: {exc}")
        env_site = self.env / "Lib/site-packages"
        (env_site / "live_smoke_packages.pth").write_text(str(site), encoding="utf8")
        spec_dir = self.env / "share/jupyter/kernels/python3"
        spec_dir.mkdir(parents=True)
        (spec_dir / "kernel.json").write_text(json.dumps({
            "argv": ["python", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 (smoke)",
            "language": "python",
            "interrupt_mode": "signal",
        }), encoding="utf8")
        runtime = self.base / "runtime"
        directories = {key: runtime / key for key in
                       ("mpl", "ipython", "jupyter-config", "jupyter-data", "jupyter-runtime")}
        for path in directories.values():
            path.mkdir(parents=True)
        self.course = FakeCourse()
        self.old_environ = os.environ.copy()
        os.environ.update({
            "MPLCONFIGDIR": str(directories["mpl"]),
            "IPYTHONDIR": str(directories["ipython"]),
            "JUPYTER_CONFIG_DIR": str(directories["jupyter-config"]),
            "JUPYTER_DATA_DIR": str(directories["jupyter-data"]),
            "JUPYTER_RUNTIME_DIR": str(directories["jupyter-runtime"]),
            "PYTHONNOUSERSITE": "1",
        })
        self.patches = [
            patch.object(live, "ROOT", self.root),
            patch.object(live, "ENV", self.env),
            patch.object(live, "live_course", self.course),
        ]
        for p in self.patches:
            p.start()
        self.app = make_app()
        self.client = TestClient(self.app, base_url=BASE)
        live.pool.submit(live.close).result()
        live.run_seq = 0

    def tearDown(self):
        try:
            live.pool.submit(live.close).result(timeout=20)
        finally:
            for p in reversed(self.patches):
                p.stop()
            self.client.close()
            os.environ.clear()
            os.environ.update(self.old_environ)
            self.tmp.cleanup()

    def post(self, path, body):
        return self.client.post(path, json=body, headers=api_headers())

    def test_smoke_print_and_interrupt_long_cell(self):
        self.assertTrue(live.installed())
        response = self.post("/api/live/3/run", {
            "code": "import os\nprint('smoke-ok')\nprint(os.getcwd())",
        })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertTrue(result["ok"], result)
        text = "".join(output.get("text", "") for output in result["outputs"])
        self.assertIn("smoke-ok", text)
        self.assertIn(str(self.root / "storage/live/L04"), text)
        self.assertEqual(self.course.prepared, [(3, self.root / "storage/live/L04")])

        holder = {}

        def run_long():
            with TestClient(self.app, base_url=BASE) as client:
                out = client.post("/api/live/3/run?stream=true", json={
                    "code": "import time\nprint('sleeping', flush=True)\nwhile True:\n    time.sleep(0.05)\n",
                }, headers=api_headers())
                holder["status"] = out.status_code
                holder["text"] = out.text

        thread = threading.Thread(target=run_long, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with live.run_cond:
                state = live.current_run
            if state is not None and state.get("index") == 3 and not state.get("done"):
                break
            time.sleep(0.02)
        else:
            self.fail("real long cell did not start")
        started = time.monotonic()
        interrupted = self.post("/api/live/3/interrupt", {})
        self.assertEqual(interrupted.status_code, 200, interrupted.text)
        self.assertEqual(interrupted.json(), {"ok": True, "run_id": 2})
        thread.join(timeout=20)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 20)
        self.assertEqual(holder["status"], 200)
        events = [json.loads(line) for line in holder["text"].splitlines() if line.strip()]
        result = next(event["result"] for event in events if "result" in event)
        self.assertFalse(result["ok"])
        text = "".join(output.get("text", "") for output in result["outputs"])
        self.assertIn("KeyboardInterrupt", text)

        after = self.post("/api/live/3/run", {"code": "print('after-interrupt')"})
        self.assertEqual(after.status_code, 200, after.text)
        self.assertTrue(after.json()["ok"])
        self.assertIn("after-interrupt",
                      "".join(output.get("text", "") for output in after.json()["outputs"]))


if __name__ == "__main__":
    unittest.main()
