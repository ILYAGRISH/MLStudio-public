# -*- coding: utf-8 -*-
"""End-to-end backend check for NAV-05..NAV-07.

The test never imports the project's ``backend`` package from the working tree
directly and never reads or writes the project's ``storage/``.  It prepares an
isolated temporary copy of ``backend/`` and ``tools/`` (same path patches and
AI/live gate as the isolated pilot stand), runs the real ``.venv-ml`` worker
there and talks to the copied FastAPI application through ``TestClient`` from
``.venv``.

Only small synthetic CSV/XLSX files are created inside the temporary folder.
Run from the repository root with::

    .venv\\Scripts\\python.exe -m unittest tests.test_navigation_flow -v
"""
from __future__ import annotations

import csv
import importlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

if find_spec("fastapi") is None:  # .venv-ml has no FastAPI.
    TestClient = None
else:
    from fastapi.testclient import TestClient

PROJECT = Path(__file__).resolve().parents[1]
ML_PYTHON = PROJECT / ".venv-ml" / "Scripts" / "python.exe"
RUN_ID = re.compile(r"^[0-9a-fA-F-]{32,36}$")

OLD_NOTEBOOKS = 'NOTEBOOKS = sorted((ROOT.parent / "MSU").glob("L*.ipynb"))'
OLD_ML = 'ML = ROOT / ".venv-ml" / "Scripts" / "python.exe"'
OLD_AI_STOP = '    ai_settings.llama_process.stop()'
OLD_AI_ROUTER = 'app.include_router(ai_settings.router)'

NEW_AI_ROUTER = '''# Test-only gate copied from the isolated navigation stand: no provider or
# live-kernel calls are possible from the isolated copy.
import hashlib as _stand_hashlib
from starlette.responses import JSONResponse as _StandJSON, Response as _StandResponse

_STAND_AI_ID = "stand-disabled"
_STAND_AI_INSTRUCTION = "ИИ-помощник отключён в демо-стенде."
_STAND_AI_HASH = _stand_hashlib.sha256(_STAND_AI_INSTRUCTION.encode("utf-8")).hexdigest()
_STAND_PERSONALIZATION = {
    "python_level": "basic", "ml_level": "basic", "language": "auto",
    "detail": "medium", "analogies": "auto", "math": "auto", "examples": "auto",
}
_STAND_AI_PROFILE = {
    "id": _STAND_AI_ID, "name": "ИИ отключён (демо-стенд)", "provider": "ollama",
    "url": "http://127.0.0.1:11434/v1", "model": "", "temperature": 0.3,
    "max_tokens": 512, "context_tokens": 8192, "llama_launch": None,
}
_STAND_LIVE_MESSAGE = "Выполнение кода отключено в демо-стенде. Показаны только сохранённые результаты."


def _stand_ai_settings():
    return {
        "enabled": False, "active_id": _STAND_AI_ID,
        "profiles": [dict(_STAND_AI_PROFILE)],
        "personalization": dict(_STAND_PERSONALIZATION),
    }


def _stand_ai_state():
    return {
        **_stand_ai_settings(),
        "instruction": _STAND_AI_INSTRUCTION, "instruction_hash": _STAND_AI_HASH,
        "profiles": [{**_STAND_AI_PROFILE, "mode": "local", "identity": "stand-disabled"}],
    }


async def _stand_assistant(request, path):
    method = request.method
    tail = path[len("/api/assistant"):].strip("/")
    if method in ("PUT", "POST", "PATCH"):
        try:
            await request.body()
        except Exception:
            pass
    if tail == "chat/state":
        return _StandJSON(_stand_ai_state())
    if tail == "settings":
        return _StandJSON(_stand_ai_settings())
    if tail == "usage":
        return _StandJSON({"cpu": 0.0, "ram": {"percent": 0.0, "used": 0, "total": 0}, "gpus": []})
    if tail == "credential":
        return _StandJSON({"configured": False, "available": False})
    if tail == "models":
        return _StandJSON({"models": []})
    if tail in ("loaded", "unload"):
        return _StandJSON({"models": [], "loaded": False} if tail == "unload" else {"models": []})
    if tail == "probe":
        return _StandJSON({"text": "ИИ-помощник отключён в демо-стенде; провайдеры не опрашиваются."})
    if tail.startswith("llama/"):
        return _StandJSON({"status": "stopped"})
    return _StandJSON({"disabled": True, "message": "ИИ-помощник отключён в демо-стенде."})


@app.middleware("http")
async def _stand_local_gate(request, call_next):
    path = request.url.path
    if path == "/api/assistant" or path.startswith("/api/assistant/"):
        return await _stand_assistant(request, path)
    if path == "/api/live/status":
        return _StandJSON({
            "enabled": False, "available": False, "running": False, "kernel": False,
            "reason": "Live-ядро отключено в демо-стенде; доступны только сохранённые результаты и подсветка кода.",
        })
    if request.method == "POST" and re.fullmatch(r"/api/live/(?:\\d+/)?run", path):
        try:
            body = await request.json()
        except Exception:
            body = {}
        code = body.get("code") if isinstance(body, dict) else None
        if code is None:
            return _StandJSON(None)
        result = {"ok": True, "count": 0,
                  "outputs": [{"text": _STAND_LIVE_MESSAGE, "stderr": False}], "code": code}
        if request.query_params.get("stream"):
            payload = (json.dumps({"text": _STAND_LIVE_MESSAGE}, ensure_ascii=False) + "\\n"
                       + json.dumps({"result": result}, ensure_ascii=False) + "\\n")
            return _StandResponse(payload, media_type="application/x-ndjson",
                                  headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        return _StandJSON(result)
    return await call_next(request)'''

WORKER_RUN_OLD = 'def run(req):\n    match req["op"]:'
WORKER_RUN_NEW = '''def run(req):
    _nav_log = os.environ.get("NAV_FLOW_WORKER_LOG")
    if _nav_log:
        try:
            _nav_cfg = req.get("config") or {}
            if "algorithm" in _nav_cfg:
                _nav_mode = ("comparison" if _nav_cfg.get("comparison") else "single") if _nav_cfg.get("algorithm") == "table" else "classic"
            else:
                _nav_mode = "other"
            with open(_nav_log, "a", encoding="utf8") as _nav_file:
                _nav_file.write(json.dumps({"op": req.get("op"), "mode": _nav_mode,
                                            "save": "save" in req, "run_id": req.get("run_id")}) + "\\n")
        except OSError:
            pass
    match req["op"]:'''


def replace_once(text, old, new, label):
    if old not in text:
        raise RuntimeError(f"prepare_stand-style patch failed, expected line not found ({label}): {old!r}")
    return text.replace(old, new, 1)


def patch_app(path):
    text = path.read_text(encoding="utf-8")
    notebooks = (
        f'SOURCE = Path(r"{PROJECT}")\n'
        f'SOURCE_MSU = SOURCE.parent / "MSU"\n'
        'NOTEBOOKS = [p for p in (SOURCE_MSU / name for name in (\n'
        '    "L01_Intro.ipynb", "L02_Linear_models.ipynb", "L03_Classic_ML.ipynb"\n'
        ')) if p.is_file()]'
    )
    ml = f'ML = Path(r"{PROJECT}") / ".venv-ml" / "Scripts" / "python.exe"'
    text = replace_once(text, OLD_NOTEBOOKS, notebooks, "NOTEBOOKS")
    text = replace_once(text, OLD_ML, ml, "ML")
    text = replace_once(text, OLD_AI_STOP, "    pass  # Test-only: AI / llama process management is disabled.", "AI stop")
    text = replace_once(text, OLD_AI_ROUTER, NEW_AI_ROUTER, "AI router")
    path.write_text(text, encoding="utf-8", newline="\n")


def patch_worker(path):
    text = path.read_text(encoding="utf-8")
    if "import os\n" not in text:
        text = replace_once(text, "import json\n", "import json\nimport os\n", "worker os import")
    text = replace_once(text, WORKER_RUN_OLD, WORKER_RUN_NEW, "worker run")
    path.write_text(text, encoding="utf-8", newline="\n")


def make_csv(version):
    rng = random.Random(42 if version == 1 else 4242)
    count = 60 if version == 1 else 66
    shift = 0.0 if version == 1 else 0.7
    amount_shift = 0.0 if version == 1 else 4.0
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["id", "x1", "x2", "cat", "label", "amount"])
    for index in range(count):
        x1 = round(rng.uniform(0.0, 10.0), 3)
        x2 = round(rng.uniform(-5.0, 5.0), 3)
        cat = "a" if index % 2 == 0 else "b"
        label = int(x1 + 0.4 * x2 + (1.0 if cat == "a" else -0.5) > 5.0 + shift)
        amount = round(2.5 * x1 - 1.2 * x2 + (3.0 if cat == "a" else 0.0)
                       + rng.uniform(-0.5, 0.5) + amount_shift, 3)
        writer.writerow([f"s{index + 1}", x1, x2, cat, label, amount])
    return stream.getvalue().encode("utf-8")


def normalize_cell(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def normalize_row(row):
    return [normalize_cell(value) for value in row]


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class NavigationFlowTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        if not ML_PYTHON.is_file():
            raise unittest.SkipTest(f"real worker interpreter not found: {ML_PYTHON}")
        cls.old_worker_log = os.environ.get("NAV_FLOW_WORKER_LOG")
        cls.temp = tempfile.TemporaryDirectory(prefix="mlstudio-nav-flow-", ignore_cleanup_errors=True)
        cls.root = Path(cls.temp.name)
        cls.worker_log = cls.root / "worker_calls.jsonl"
        os.environ["NAV_FLOW_WORKER_LOG"] = str(cls.worker_log)
        cls.mod = None
        cls.client = None
        cls.client_cm = None
        cls.compute_calls = []
        cls.prepare_tree()
        cls.boot()

    @classmethod
    def tearDownClass(cls):
        cls.stop()
        cls.purge_backend_modules()
        try:
            sys.path.remove(str(cls.root))
        except ValueError:
            pass
        if cls.old_worker_log is None:
            os.environ.pop("NAV_FLOW_WORKER_LOG", None)
        else:
            os.environ["NAV_FLOW_WORKER_LOG"] = cls.old_worker_log
        cls.temp.cleanup()

    @classmethod
    def prepare_tree(cls):
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
        shutil.copytree(PROJECT / "backend", cls.root / "backend", ignore=ignore)
        shutil.copytree(PROJECT / "tools", cls.root / "tools", ignore=ignore)
        (cls.root / "frontend" / "dist").mkdir(parents=True)
        (cls.root / "frontend" / "dist" / "index.html").write_text(
            "<!doctype html><title>ML Studio test copy</title>", encoding="utf-8")
        (cls.root / "storage").mkdir()
        (cls.root / "inputs").mkdir()
        patch_app(cls.root / "backend" / "app.py")
        patch_worker(cls.root / "backend" / "worker.py")

    @classmethod
    def purge_backend_modules(cls):
        for name in list(sys.modules):
            if name == "backend" or name.startswith("backend."):
                del sys.modules[name]
        importlib.invalidate_caches()

    @classmethod
    def boot(cls):
        cls.purge_backend_modules()
        while str(cls.root) in sys.path:
            sys.path.remove(str(cls.root))
        sys.path.insert(0, str(cls.root))
        cls.mod = importlib.import_module("backend.app")
        # Guard: the isolated copy must never resolve ROOT/STORE to real storage.
        if Path(cls.mod.ROOT).resolve() != cls.root.resolve():
            raise AssertionError(f"isolated ROOT mismatch: {cls.mod.ROOT}")
        if Path(cls.mod.STORE).resolve() != (cls.root / "storage").resolve():
            raise AssertionError(f"isolated STORE mismatch: {cls.mod.STORE}")
        cls.client_cm = TestClient(cls.mod.app)
        cls.client = cls.client_cm.__enter__()
        cls.compute_calls = []
        original = getattr(cls.mod, "compute", None)
        if callable(original):
            def spy(op, **kwargs):
                cls.compute_calls.append(dict(op=op, save=kwargs.get("save"), run_id=kwargs.get("run_id")))
                return original(op, **kwargs)
            cls.mod.compute = spy

    @classmethod
    def stop(cls):
        if cls.client_cm is not None:
            try:
                cls.client_cm.__exit__(None, None, None)
            finally:
                cls.client_cm = None
                cls.client = None
        worker = getattr(cls.mod, "worker", None) if cls.mod is not None else None
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except Exception:
                worker.kill()

    def restart(self):
        type(self).stop()
        type(self).boot()

    # ------------------------------ helpers ------------------------------
    def worker_calls(self):
        if not self.worker_log.exists():
            return []
        result = []
        for line in self.worker_log.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return result

    @staticmethod
    def is_training_call(entry):
        op = str(entry.get("op") or "").lower()
        if op in {"examples", "describe", "profile", "train", "save_comparison", "report", "predict",
                  "explain", "explore"}:
            return op == "train"
        return "train" in op or "fit" in op

    def snapshot_calls(self):
        return len(self.compute_calls), len(self.worker_calls())

    def assert_no_training_since(self, snapshot, label):
        calls = self.compute_calls[snapshot[0]:]
        bad_calls = [call for call in calls
                     if str(call.get("op", "")).lower() == "train"
                     or "train" in str(call.get("op", "")).lower()
                     or "fit" in str(call.get("op", "")).lower()]
        self.assertFalse(bad_calls, f"{label}: unexpected in-process training call(s): {bad_calls}")
        log = self.worker_calls()[snapshot[1]:]
        bad_log = [entry for entry in log if self.is_training_call(entry)]
        self.assertFalse(bad_log, f"{label}: real worker was asked to train again: {bad_log}; delta={log}")

    def assert_training_since(self, snapshot, label):
        log = self.worker_calls()[snapshot[1]:]
        trained = [entry for entry in log if self.is_training_call(entry)]
        self.assertTrue(trained, f"{label}: expected a real worker training call, got delta={log}")

    def expect(self, response, statuses, label):
        if isinstance(statuses, int):
            statuses = (statuses,)
        if response.status_code not in statuses:
            raise AssertionError(
                f"{label}: HTTP {response.status_code}, expected {statuses}; body={response.text[:1200]}")
        return response

    def json_response(self, response, label, statuses=200):
        self.expect(response, statuses, label)
        try:
            return response.json()
        except Exception as error:
            raise AssertionError(f"{label}: response is not JSON: {error}; body={response.text[:1200]}")

    def get_json(self, path, label):
        return self.json_response(self.client.get(path), label)

    def post_json(self, path, payload, label, statuses=200):
        return self.json_response(self.client.post(path, json=payload), label, statuses)

    def canonical_table(self, config):
        return self.mod.TableConfig(**config).model_dump()

    def canonical_classic(self, config):
        return self.mod.Config(**config).model_dump()

    def saved_models(self):
        studio = self.get_json("/api/studio", "GET /api/studio")
        self.assertIn("saved", studio)
        return studio["saved"]

    def saved_by_id(self):
        return {item["id"]: item for item in self.saved_models()}

    def datasets(self):
        studio = self.get_json("/api/studio", "GET /api/studio")
        self.assertIn("datasets", studio)
        return studio["datasets"]

    def tasks(self):
        data = self.get_json("/api/tasks", "GET /api/tasks")
        self.assertIsInstance(data, list, "GET /api/tasks must return Task[]")
        return data

    def upload_csv(self, filename, content, label):
        response = self.client.post("/api/upload", files={"file": (filename, content, "text/csv")})
        return self.json_response(response, label)

    def validate_task(self, task, label, name=None, config=None, modes=None):
        for key in ("id", "name", "config", "modes", "revision", "created_at", "updated_at"):
            self.assertIn(key, task, f"{label}: Task is missing {key!r}: {task}")
        self.assertIsInstance(task["id"], str)
        self.assertTrue(task["id"])
        if name is not None:
            self.assertEqual(task["name"], name, label)
        if config is not None:
            self.assertEqual(task["config"], self.canonical_table(config), f"{label}: config mismatch")
        if modes is not None:
            self.assertEqual(task["modes"], modes, f"{label}: modes mismatch")
        self.assertIsInstance(task["modes"], dict, label)
        self.assertIsInstance(task["revision"], int, label)
        self.assertGreaterEqual(task["revision"], 1, label)
        self.assertIsInstance(task["created_at"], str, label)
        self.assertTrue(task["created_at"], label)
        self.assertIsInstance(task["updated_at"], str, label)
        self.assertTrue(task["updated_at"], label)

    def create_task(self, name, config, modes, label):
        task = self.post_json("/api/tasks", {"name": name, "config": config, "modes": modes},
                              label, statuses=(200, 201))
        self.validate_task(task, label, name=name, config=config, modes=modes)
        return task

    def train_and_run(self, body, label):
        snapshot = self.snapshot_calls()
        report = self.post_json("/api/train", body, f"{label} POST /api/train")
        self.assert_training_since(snapshot, f"{label} POST /api/train")
        self.assertIn("run_id", report, f"{label}: train report has no run_id: {list(report)[:30]}")
        run_id = report["run_id"]
        self.assertIsInstance(run_id, str)
        self.assertRegex(run_id, RUN_ID, f"{label}: bad run_id")
        run = self.get_json(f"/api/runs/{run_id}", f"{label} GET /api/runs/{run_id}")
        self.assertEqual(set(run) >= {"run_id", "config", "report"}, True,
                         f"{label}: run payload keys {list(run)}")
        self.assertEqual(run["run_id"], run_id, label)
        self.assertEqual(run["report"], report, f"{label}: stored run report differs from train response")
        expected_cfg = (self.canonical_table(body) if body.get("algorithm") == "table"
                        else self.canonical_classic(body))
        self.assertEqual(run["config"], expected_cfg, f"{label}: stored run config mismatch")
        return report, run_id

    def save_via_run(self, run_id, task_id, body, label, train_report, expect_same_id=None,
                     expected_config=None):
        path = f"/api/save?run_id={run_id}" + (f"&task_id={task_id}" if task_id else "")
        before = self.saved_by_id()
        snapshot = self.snapshot_calls()
        response = self.client.post(path, json=body)
        model = self.json_response(response, f"{label} POST /api/save")
        self.assert_no_training_since(snapshot, f"{label} POST /api/save")
        self.assertIn("id", model)
        if expect_same_id is not None:
            self.assertEqual(model["id"], expect_same_id, f"{label}: repeated save must be idempotent")
            self.assertEqual(set(self.saved_by_id()), set(before), f"{label}: repeated save created a record")
        else:
            self.assertNotIn(model["id"], before, f"{label}: save overwrote an existing model id")
            self.assertNotEqual(model["id"], run_id, f"{label}: model id must differ from run id")
            after = self.saved_by_id()
            self.assertIn(model["id"], after, f"{label}: saved model absent from /api/studio")
        expected = expected_config if expected_config is not None else (
            self.canonical_table(body) if body.get("algorithm") == "table" else self.canonical_classic(body))
        self.assertEqual(model["config"], expected, f"{label}: saved config mismatch")
        self.assertEqual(model["scores"], train_report["scores"], f"{label}: saved scores differ from run report")
        if "run_id" in model:
            self.assertEqual(model["run_id"], run_id, label)
        report = self.get_json(f"/api/report/{model['id']}", f"{label} GET /api/report/{model['id']}")
        self.assertEqual(report, train_report, f"{label}: saved report differs from the train report")
        if "run_id" in report:
            self.assertEqual(report["run_id"], run_id, f"{label}: report.run_id mismatch")
        return model

    def run_ml(self, code, args, label):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        completed = subprocess.run(
            [str(ML_PYTHON), "-X", "utf8", "-c", code, *map(str, args)],
            cwd=str(self.root), env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=180,
        )
        if completed.returncode != 0:
            raise AssertionError(f"{label}: .venv-ml helper failed ({completed.returncode}):\n"
                                 f"STDOUT: {completed.stdout[-2000:]}\nSTDERR: {completed.stderr[-4000:]}")
        return completed.stdout

    def make_xlsx(self, name, header, rows):
        path = self.root / "inputs" / name
        data = [header, *rows]
        code = (
            "import sys, json, openpyxl\n"
            "path, rows = sys.argv[1], json.loads(sys.argv[2])\n"
            "wb = openpyxl.Workbook()\n"
            "ws = wb.active\n"
            "ws.title = 'Rows'\n"
            "for row in rows:\n"
            "    ws.append(row)\n"
            "wb.save(path)\n"
        )
        self.run_ml(code, [path, json.dumps(data, ensure_ascii=False)], f"create {name}")
        return path.read_bytes()

    def read_prediction_xlsx(self, content, model_id, input_path, label):
        out = self.root / "inputs" / f"out-{uuid4().hex}.xlsx"
        out.write_bytes(content)
        code = (
            "import sys, json, joblib, pandas as pd, openpyxl\n"
            "root, out_path, artifact_path, input_path = sys.argv[1:5]\n"
            "sys.path.insert(0, root)\n"
            "from backend import practice\n"
            "artifact = joblib.load(artifact_path)\n"
            "if not isinstance(artifact, dict) or 'model' not in artifact or 'config' not in artifact:\n"
            "    raise SystemExit('UNEXPECTED_ARTIFACT: ' + type(artifact).__name__)\n"
            "df = pd.read_excel(input_path)\n"
            "expected = [str(value) for value in practice.predict_table(artifact['model'], df, artifact['config'])]\n"
            "wb = openpyxl.load_workbook(out_path, data_only=True)\n"
            "ws = wb.active\n"
            "rows = [list(row) for row in ws.iter_rows(values_only=True)]\n"
            "print(json.dumps({'expected': expected, 'rows': rows}, ensure_ascii=False, default=str))\n"
        )
        artifact = self.root / "storage" / f"{model_id}.joblib"
        if not artifact.is_file():
            raise AssertionError(f"{label}: artifact missing: {artifact}")
        parsed = json.loads(self.run_ml(code, [self.root, out, artifact, input_path], label))
        return parsed["rows"], parsed["expected"]

    def storage_files(self):
        storage = self.root / "storage"
        return {path.relative_to(storage).as_posix() for path in storage.rglob("*") if path.is_file()}

    def wait_storage_files(self, expected, label):
        deadline = time.time() + 2.0
        while True:
            actual = self.storage_files()
            if actual == expected:
                return
            if time.time() >= deadline:
                self.fail(f"{label}: temporary files left in storage: added={sorted(actual - expected)}, "
                          f"removed={sorted(expected - actual)}")
            time.sleep(0.05)

    def predict_xlsx(self, model_id, filename, content, label, input_path, target):
        before_files = self.storage_files()
        before_models = set(self.saved_by_id())
        before_datasets = {item["id"] for item in self.datasets()}
        snapshot = self.snapshot_calls()
        response = self.client.post(
            f"/api/predict/{model_id}",
            files={"file": (filename, content,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
        self.expect(response, 200, f"{label}: POST /api/predict/{model_id}")
        self.assert_no_training_since(snapshot, f"{label}: prediction must not train")
        self.assertTrue(response.content.startswith(b"PK"), f"{label}: response is not an XLSX archive")
        self.assertEqual(set(self.saved_by_id()), before_models, f"{label}: prediction changed saved models")
        self.assertEqual({item["id"] for item in self.datasets()}, before_datasets,
                         f"{label}: prediction changed datasets")
        rows, expected_predictions = self.read_prediction_xlsx(response.content, model_id, input_path, label)
        self.assertGreaterEqual(len(rows), 2, f"{label}: XLSX has no data rows")
        self.assertEqual(len(expected_predictions), len(rows) - 1,
                         f"{label}: saved pipeline prediction count differs from XLSX row count")
        self.wait_storage_files(before_files, label)
        return rows, expected_predictions

    # ------------------------------ journal helpers ------------------------------
    def experiments(self, label="GET /api/experiments"):
        data = self.get_json("/api/experiments", label)
        self.assertIn("items", data, label)
        self.assertIn("warnings", data, label)
        self.assertIsInstance(data["items"], list, label)
        self.assertIsInstance(data["warnings"], list, label)
        for warning in data["warnings"]:
            self.assertIsInstance(warning, str, f"{label}: warning must be a string")
        keys = []
        for entry in data["items"]:
            for field in ("source", "id", "model_ids", "href"):
                self.assertIn(field, entry, f"{label}: Entry missing {field}: {entry}")
            self.assertIsInstance(entry["source"], str, label)
            self.assertTrue(entry["source"], label)
            self.assertIsInstance(entry["id"], str, label)
            self.assertTrue(entry["id"], label)
            # task_id may be omitted when a record is not linked to a task.
            self.assertTrue(entry.get("task_id") is None or isinstance(entry.get("task_id"), str),
                            f"{label}: {entry}")
            self.assertIsInstance(entry["model_ids"], list, f"{label}: {entry}")
            for model_id in entry["model_ids"]:
                self.assertIsInstance(model_id, str, f"{label}: {entry}")
            self.assertIsInstance(entry["href"], str, f"{label}: {entry}")
            self.assertTrue(entry["href"], f"{label}: empty href in {entry}")
            keys.append((entry["source"], entry["id"]))
        self.assertEqual(len(keys), len(set(keys)), f"{label}: duplicate journal entries (source, id): {keys}")
        return data

    def model_entries(self, data, model_id):
        return [entry for entry in data["items"] if model_id in entry["model_ids"]]

    def assert_journal_links(self, model_id, task_id, label, data=None):
        data = data or self.experiments(label)
        entries = self.model_entries(data, model_id)
        self.assertTrue(entries, f"{label}: model {model_id} is not present in /api/experiments")
        if task_id is not None:
            self.assertTrue(any(entry.get("task_id") == task_id for entry in entries),
                            f"{label}: no journal entry links model {model_id} to task {task_id}: {entries}")
        else:
            self.assertTrue(all(entry.get("task_id") is None for entry in entries),
                            f"{label}: model without a task got a task link: {entries}")
        for entry in entries:
            if entry.get("task_id") is not None:
                self.assertEqual(entry.get("task_id"), task_id, f"{label}: wrong task link in {entry}")
        return entries

    # ------------------------------ comparison helpers ------------------------------
    def assert_compare_metrics(self, compare, left_model, right_model, label):
        metrics = compare.get("metrics")
        self.assertIsInstance(metrics, list, f"{label}: metrics must be a list: {compare}")
        expected_keys = (["accuracy", "f1"] if left_model["config"].get("algorithm") == "table"
                         else ["r2", "mae", "rmse"])
        self.assertEqual([item.get("key") for item in metrics], expected_keys, label)
        for item in metrics:
            self.assertIn("label", item, label)
            self.assertTrue(item["label"], label)
            key = item["key"]
            left = left_model["scores"].get(key)
            right = right_model["scores"].get(key)
            if left is None or right is None:
                self.assertIsNone(item.get("left"), label)
                self.assertIsNone(item.get("right"), label)
            else:
                self.assertAlmostEqual(float(item["left"]), float(left), places=9,
                                       msg=f"{label}: left {key} mismatch")
                self.assertAlmostEqual(float(item["right"]), float(right), places=9,
                                       msg=f"{label}: right {key} mismatch")

    # ------------------------------ the scenario ------------------------------
    def test_nav05_07_full_flow(self):
        base_features = ["x1", "x2", "cat"]

        def table_config(dataset, **changes):
            return {
                "version": 2, "algorithm": "table", "dataset": dataset,
                "task": "classification", "target": "label", "features": list(base_features),
                "categorical": ["cat"], "impute": "median", "category_impute": "most_frequent",
                "scale": True, "interactions": False, "top_k": 0, "estimator": "tree",
                "comparison": None, "tuning": None, "depth": 4, "test": 20, "seed": 42,
            } | changes

        # 1. Version 1 upload and two independent named tasks on the same table.
        ds1_info = self.upload_csv("sales.csv", make_csv(1), "upload sales.csv v1")
        ds1 = ds1_info["id"]
        self.assertRegex(ds1, r"^[0-9a-f]{32}\.csv$")
        self.assertEqual(ds1_info["name"], "sales.csv")
        cfg_a = table_config(ds1, estimator="tree", depth=4)
        cfg_b = table_config(ds1, task="regression", target="amount", estimator="linear")
        task_a = self.create_task("Задача A: классификация", cfg_a, {}, "create task A")
        task_b = self.create_task("Задача B: регрессия", cfg_b, {}, "create task B")
        self.assertNotEqual(task_a["id"], task_b["id"])
        listed = {task["id"]: task for task in self.tasks()}
        self.assertEqual(set(listed), {task_a["id"], task_b["id"]})
        self.validate_task(listed[task_a["id"]], "GET tasks A", name=task_a["name"], config=cfg_a, modes={})
        self.validate_task(listed[task_b["id"]], "GET tasks B", name=task_b["name"], config=cfg_b, modes={})

        # 2. Optimistic update of task A through revision, stale revision refused.
        new_a_name = "Задача A: обновлённая"
        new_modes = {"comparison": {"metric": "f1", "folds": 3}}
        put = self.client.put(f"/api/tasks/{task_a['id']}", json={
            "name": new_a_name, "config": cfg_a, "modes": new_modes, "revision": task_a["revision"]})
        updated_a = self.json_response(put, "PUT /api/tasks/{id}")
        self.validate_task(updated_a, "PUT task A", name=new_a_name, config=cfg_a, modes=new_modes)
        self.assertEqual(updated_a["id"], task_a["id"])
        self.assertEqual(updated_a["revision"], task_a["revision"] + 1)
        stale_put = self.client.put(f"/api/tasks/{task_a['id']}", json={
            "name": "устаревшая запись", "config": cfg_a, "modes": {}, "revision": task_a["revision"]})
        self.expect(stale_put, (409, 412), "stale PUT task A")
        task_a = updated_a
        listed = {task["id"]: task for task in self.tasks()}
        self.assertEqual(listed[task_a["id"]]["name"], new_a_name)
        self.assertEqual(listed[task_a["id"]]["revision"], task_a["revision"])
        self.assertEqual(listed[task_b["id"]]["config"]["dataset"], ds1)

        # 3. Same-name upload of a modified table version: new id, old tasks stay on ds1.
        ds2_info = self.upload_csv("sales.csv", make_csv(2), "upload sales.csv v2")
        ds2 = ds2_info["id"]
        self.assertRegex(ds2, r"^[0-9a-f]{32}\.csv$")
        self.assertNotEqual(ds2, ds1)
        self.assertEqual(ds2_info["name"], "sales.csv")
        same_name = [item for item in self.datasets() if item["name"] == "sales.csv"]
        self.assertEqual({item["id"] for item in same_name}, {ds1, ds2})
        self.assertTrue((self.root / "storage" / ds1).is_file())
        self.assertTrue((self.root / "storage" / ds2).is_file())
        listed = {task["id"]: task for task in self.tasks()}
        self.assertEqual(listed[task_a["id"]]["config"]["dataset"], ds1)
        self.assertEqual(listed[task_b["id"]]["config"]["dataset"], ds1)

        # 4. Explicit trains and exact saves by run_id without any refit.
        #    The real worker keeps only the last few temporary runs, so each pair is
        #    trained and saved through the API in a realistic order.
        classic_body = {"dataset": ds1, "algorithm": "tree", "x": "x1", "y": "x2",
                        "target": "label", "test": 25, "depth": 3}
        report_classic, run_classic = self.train_and_run(classic_body, "classic tree")
        self.assertIn("scores", report_classic)
        self.assertIn("accuracy", report_classic["scores"])
        self.assertIn("run_id", report_classic)
        model_classic = self.save_via_run(run_classic, task_a["id"], classic_body, "save classic",
                                          report_classic)
        self.save_via_run(run_classic, task_a["id"], classic_body, "repeat save classic",
                          report_classic, expect_same_id=model_classic["id"])

        # Single A and single B: training B happens after A; saving A must still take A's
        # stored run and report, not the latest temporary result.
        single_a_cfg = task_a["config"]
        report_a, run_a = self.train_and_run(single_a_cfg, "single A (tree)")
        self.assertIn("preview", report_a)
        self.assertIn("scores", report_a)
        single_b_cfg = table_config(ds1, estimator="linear", depth=7)
        report_b, run_b = self.train_and_run(single_b_cfg, "single B (linear)")
        self.assertNotEqual(report_b["run_id"], report_a["run_id"])
        self.assertEqual(self.get_json(f"/api/runs/{run_a}", "run A after training B")["report"], report_a)
        self.assertEqual(self.get_json(f"/api/runs/{run_b}", "run B after training B")["report"], report_b)
        model_a = self.save_via_run(run_a, task_a["id"], single_a_cfg, "save single A", report_a)
        self.save_via_run(run_a, task_a["id"], single_a_cfg, "repeat save single A", report_a,
                          expect_same_id=model_a["id"])
        model_linear = self.save_via_run(run_b, task_a["id"], single_b_cfg, "save single B", report_b)
        self.assertNotEqual(model_linear["id"], model_a["id"])

        # Comparison run: save preserves the winner and the full report without refitting.
        comp_cfg = table_config(ds1, estimator="linear", depth=4,
                                comparison={"metric": "f1", "folds": 3})
        report_comp, run_comp = self.train_and_run(comp_cfg, "comparison")
        self.assertIn("comparison", report_comp)
        self.assertEqual(len(report_comp["comparison"]["ranking"]), 5)
        winner = report_comp["comparison"]["winner"]
        self.assertIn(winner, {"baseline", "linear", "tree", "forest", "boost"})
        expected_comp_cfg = {**self.canonical_table(comp_cfg), "estimator": winner}
        model_comp = self.save_via_run(run_comp, task_a["id"], comp_cfg, "save comparison", report_comp,
                                       expected_config=expected_comp_cfg)
        self.assertEqual(model_comp.get("original_estimator"), "linear")
        self.save_via_run(run_comp, task_a["id"], comp_cfg, "repeat save comparison", report_comp,
                          expect_same_id=model_comp["id"])
        comp_report = self.get_json(f"/api/report/{model_comp['id']}", "comparison report")
        self.assertEqual(comp_report, report_comp)

        # Regression for task B and a single on data version 2 saved without task_id.
        reg_cfg = task_b["config"]
        report_reg, run_reg = self.train_and_run(reg_cfg, "single regression B")
        self.assertIn("mae", report_reg["scores"])
        model_reg = self.save_via_run(run_reg, task_b["id"], reg_cfg, "save regression B", report_reg)

        v2_cfg = table_config(ds2, estimator="tree", depth=4)
        report_v2, run_v2 = self.train_and_run(v2_cfg, "single on v2")
        self.assertEqual(report_v2["run_id"], run_v2)
        model_v2 = self.save_via_run(run_v2, None, v2_cfg, "save v2 without task_id", report_v2)
        self.assertIn(model_v2.get("task_id"), (None, ""))

        # 6. Copy of task settings; a second model copy is saved from an independent run of A.
        task_copy = self.create_task("Копия задачи A", task_a["config"], task_a["modes"], "copy task A")
        self.assertNotEqual(task_copy["id"], task_a["id"])
        self.assertEqual(task_copy["revision"], 1)
        report_copy, run_copy = self.train_and_run(single_a_cfg, "single A copy run")
        self.assertNotEqual(run_copy, run_a)
        model_copy = self.save_via_run(run_copy, task_copy["id"], single_a_cfg, "save model copy",
                                       report_copy)
        self.assertNotEqual(model_copy["id"], model_a["id"])
        self.assertEqual(model_copy["config"], model_a["config"])

        # A temporary run that is deliberately not saved: after a restart it must be lost
        # and must never be substituted by another run or by refitting.
        lost_cfg = table_config(ds1, estimator="forest", depth=3, seed=7)
        report_lost, run_lost = self.train_and_run(lost_cfg, "unsaved temporary run")
        self.assertEqual(report_lost["run_id"], run_lost)

        # 7. Delete the copied task (stale revision refused), models must survive.
        before_delete_models = set(self.saved_by_id())
        stale_delete = self.client.delete(f"/api/tasks/{task_copy['id']}?revision={task_copy['revision'] + 5}")
        self.expect(stale_delete, (409, 412), "stale DELETE task copy")
        self.assertIn(task_copy["id"], {task["id"] for task in self.tasks()})
        delete_copy = self.client.delete(
            f"/api/tasks/{task_copy['id']}?revision={task_copy['revision']}")
        self.expect(delete_copy, (200, 204), "DELETE task copy")
        remaining_tasks = {task["id"]: task for task in self.tasks()}
        self.assertEqual(set(remaining_tasks), {task_a["id"], task_b["id"]})
        self.assertEqual(set(self.saved_by_id()), before_delete_models)
        self.assertIn(model_copy["id"], before_delete_models)
        self.assertTrue((self.root / "storage" / ds1).is_file())

        # 8. Restart (fresh module import + fresh TestClient + fresh real worker process).
        reports_before = {
            model["id"]: self.get_json(f"/api/report/{model['id']}", f"pre-restart report {model['id']}")
            for model in (model_classic, model_a, model_linear, model_comp, model_reg, model_v2, model_copy)
        }
        saved_before = self.saved_by_id()
        self.restart()
        self.assertEqual(Path(self.mod.ROOT).resolve(), self.root.resolve())
        listed = {task["id"]: task for task in self.tasks()}
        self.assertEqual(set(listed), {task_a["id"], task_b["id"]})
        self.assertEqual(listed[task_a["id"]], task_a)
        self.assertEqual(listed[task_b["id"]], task_b)
        for model_id, expected in reports_before.items():
            after = self.get_json(f"/api/report/{model_id}", f"post-restart report {model_id}")
            self.assertEqual(after, expected, f"report {model_id} changed after restart")
        saved_after = self.saved_by_id()
        self.assertEqual({key: saved_after[key] for key in saved_before if key in saved_after}, saved_before)
        for task_id, present in ((task_a["id"], True), (task_b["id"], True), (task_copy["id"], False)):
            self.assertEqual(task_id in listed, present)
        # Repeated save after restart still returns the same model and never retrains.
        self.save_via_run(run_a, task_a["id"], single_a_cfg, "post-restart repeat save A", report_a,
                          expect_same_id=model_a["id"])

        # The unsaved temporary run did not survive the restart: reading it or saving it
        # must fail honestly, without training and without substituting another run.
        lost_read = self.client.get(f"/api/runs/{run_lost}")
        self.expect(lost_read, (404, 409, 422), "GET lost run after restart")
        before_models = set(self.saved_by_id())
        snapshot = self.snapshot_calls()
        lost_save = self.client.post(f"/api/save?run_id={run_lost}&task_id={task_a['id']}",
                                     json=lost_cfg)
        self.expect(lost_save, (404, 409, 422), "save lost run after restart")
        self.assert_no_training_since(snapshot, "save lost run after restart")
        self.assertEqual(set(self.saved_by_id()), before_models)

        # An unknown run must also fail honestly, not retrain and not substitute another run.
        unknown_run = "0" * 32
        snapshot = self.snapshot_calls()
        unknown = self.client.post(f"/api/save?run_id={unknown_run}&task_id={task_a['id']}",
                                   json=single_a_cfg)
        self.expect(unknown, (404, 409, 422), "save with unknown run_id")
        self.assert_no_training_since(snapshot, "save with unknown run_id")
        self.assertEqual(set(self.saved_by_id()), before_models)

        # 9. Unified journal: entries are well-formed and link models to their tasks/runs.
        journal = self.experiments("journal after restart")
        self.assert_journal_links(model_classic["id"], task_a["id"], "journal classic", journal)
        self.assert_journal_links(model_a["id"], task_a["id"], "journal single A", journal)
        self.assert_journal_links(model_linear["id"], task_a["id"], "journal single B", journal)
        self.assert_journal_links(model_comp["id"], task_a["id"], "journal comparison", journal)
        self.assert_journal_links(model_reg["id"], task_b["id"], "journal regression", journal)
        self.assert_journal_links(model_v2["id"], None, "journal v2 without task", journal)
        # Model copy was saved under the now deleted task: it must still be readable in the journal.
        copy_entries = self.model_entries(journal, model_copy["id"])
        self.assertTrue(copy_entries, "journal lost the model whose task was deleted")
        self.assert_journal_links(model_copy["id"], task_copy["id"], "journal copy", journal)
        # Journal search by task, model and run references finds the expected records.
        by_task = [entry for entry in journal["items"] if entry.get("task_id") == task_a["id"]]
        self.assertTrue(by_task)
        self.assertTrue(all(model_a["id"] in entry["model_ids"] or entry["id"] != model_a["id"]
                            for entry in by_task))

        # 10. XLSX prediction on reordered columns without target + comparison with saved pipeline.
        input_header = ["cat", "x2", "note", "x1"]
        input_rows = [
            ["a", 1.5, "row-1", 2.0],
            ["b", -2.25, "row-2", 7.5],
            ["a", 0.0, "row-3", 5.25],
            ["b", 3.75, "row-4", 1.0],
            ["a", -1.0, "row-5", 9.5],
        ]
        input_xlsx = self.make_xlsx("predict_reordered.xlsx", input_header, input_rows)
        input_path = self.root / "inputs" / "predict_reordered.xlsx"
        rows, expected_predictions = self.predict_xlsx(
            model_a["id"], "predict_reordered.xlsx", input_xlsx, "predict reordered", input_path, "label")
        self.assertEqual(len(rows), len(input_rows) + 1, "XLSX row count must be input rows + header")
        self.assertEqual(rows[0], input_header + [f"Прогноз: {'label'}"],
                         "XLSX header names/order must preserve input and append prediction column")
        for index, (actual, expected) in enumerate(zip(rows[1:], input_rows), start=1):
            self.assertEqual(normalize_row(actual[:len(input_header)]), normalize_row(expected),
                             f"XLSX row {index} columns/order changed")
        predictions = [normalize_cell(row[-1]) for row in rows[1:]]
        self.assertEqual([str(value) for value in predictions], expected_predictions,
                         "XLSX predictions differ from the saved pipeline")
        self.assertTrue(all(prediction in {"0", "1"} for prediction in expected_predictions),
                        f"unexpected prediction values: {expected_predictions}")

        # Missing required feature gives a clear error naming the column, without training.
        missing_xlsx = self.make_xlsx("predict_missing.xlsx", ["cat", "x2"], [["a", 1.5], ["b", -2.25]])
        before_files = self.storage_files()
        before_models = set(self.saved_by_id())
        before_datasets = {item["id"] for item in self.datasets()}
        snapshot = self.snapshot_calls()
        missing = self.client.post(
            f"/api/predict/{model_a['id']}",
            files={"file": ("predict_missing.xlsx", missing_xlsx,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
        self.assertNotEqual(missing.status_code, 200, "prediction without required column must fail")
        self.expect(missing, (400, 409, 422), "predict with missing column")
        self.assertIn("x1", missing.text, "error must name the missing column x1")
        self.assert_no_training_since(snapshot, "predict with missing column")
        self.assertEqual(set(self.saved_by_id()), before_models)
        self.assertEqual({item["id"] for item in self.datasets()}, before_datasets)
        self.wait_storage_files(before_files, "predict with missing column")

        # 11. Rename the model copy, verify persistence and that data/report are unchanged.
        new_name = "Копия дерева решений — продажи"
        rename_report = reports_before[model_copy["id"]]
        rename_snapshot = self.snapshot_calls()
        patch = self.client.patch(f"/api/models/{model_copy['id']}", json={"name": new_name})
        patched = self.json_response(patch, "PATCH /api/models/{id}")
        self.assert_no_training_since(rename_snapshot, "PATCH model name")
        if isinstance(patched, dict) and "name" in patched:
            self.assertEqual(patched["name"], new_name)
        saved = self.saved_by_id()
        self.assertIn(model_copy["id"], saved)
        self.assertEqual(saved[model_copy["id"]].get("name"), new_name,
                         "renamed model must expose its new name in /api/studio saved")
        self.assertEqual(saved[model_copy["id"]]["config"], model_copy["config"])
        self.assertEqual(saved[model_copy["id"]]["scores"], model_copy["scores"])
        self.assertEqual(self.get_json(f"/api/report/{model_copy['id']}", "renamed report"), rename_report)

        # 12. Compatible and incompatible comparisons.
        compare_ok = self.get_json(
            f"/api/models/{model_a['id']}/compare/{model_linear['id']}", "compare compatible")
        self.assertEqual(set(compare_ok) >= {"compatible", "reasons", "metrics"}, True,
                         f"compare keys: {list(compare_ok)}")
        self.assertIs(compare_ok["compatible"], True, f"compatible models rejected: {compare_ok}")
        self.assertEqual(compare_ok["reasons"], [], f"compatible comparison must have no reasons: {compare_ok}")
        self.assert_compare_metrics(compare_ok, model_a, model_linear, "compare compatible")
        compare_rev = self.get_json(
            f"/api/models/{model_linear['id']}/compare/{model_a['id']}", "compare compatible reversed")
        self.assertIs(compare_rev["compatible"], True, compare_rev)
        self.assert_compare_metrics(compare_rev, model_linear, model_a, "compare compatible reversed")

        for other, label in ((model_reg, "different task/target"), (model_v2, "different data version")):
            compare_bad = self.get_json(
                f"/api/models/{model_a['id']}/compare/{other['id']}", f"compare incompatible ({label})")
            self.assertEqual(set(compare_bad) >= {"compatible", "reasons", "metrics"}, True,
                             f"compare keys: {list(compare_bad)}")
            self.assertIs(compare_bad["compatible"], False,
                          f"incompatible models ({label}) reported compatible: {compare_bad}")
            self.assertIsInstance(compare_bad["reasons"], list, compare_bad)
            self.assertTrue(compare_bad["reasons"], f"incompatible comparison ({label}) has no reasons")
            self.assertTrue(all(isinstance(reason, str) and reason for reason in compare_bad["reasons"]),
                            compare_bad["reasons"])

        # 13. Deleting one copy: confirmation is required; the other copy and shared data survive.
        wrong_confirm = self.client.delete(f"/api/models/{model_a['id']}?confirm=wrong")
        self.expect(wrong_confirm, (400, 409, 422, 428), "DELETE model with malformed confirm")
        foreign_confirm = self.client.delete(f"/api/models/{model_a['id']}?confirm={'f' * 32}")
        self.expect(foreign_confirm, (400, 409, 422, 428), "DELETE model with foreign confirm")
        no_confirm = self.client.delete(f"/api/models/{model_a['id']}")
        self.expect(no_confirm, (400, 409, 422, 428), "DELETE model without confirm")
        self.assertIn(model_a["id"], self.saved_by_id())
        delete_snapshot = self.snapshot_calls()
        deleted = self.client.delete(f"/api/models/{model_a['id']}?confirm={model_a['id']}")
        self.expect(deleted, (200, 204), "DELETE model with matching confirm")
        self.assert_no_training_since(delete_snapshot, "DELETE model")
        self.assertNotIn(model_a["id"], self.saved_by_id(), "deleted model still in /api/studio")
        self.assertFalse((self.root / "storage" / f"{model_a['id']}.joblib").exists(),
                         "deleted model artifact still on disk")
        self.assertTrue((self.root / "storage" / ds1).is_file(), "shared dataset file was deleted")
        self.assertTrue((self.root / "storage" / f"{model_copy['id']}.joblib").is_file(),
                        "remaining copy artifact was deleted")
        self.assertTrue((self.root / "storage" / ds2).is_file(), "other dataset version was deleted")
        gone_report = self.client.get(f"/api/report/{model_a['id']}")
        self.expect(gone_report, 404, "report of deleted model")
        listed_tasks = {task["id"] for task in self.tasks()}
        self.assertEqual(listed_tasks, {task_a["id"], task_b["id"]})
        self.assertIn(model_copy["id"], self.saved_by_id())
        journal_after_delete = self.experiments("journal after model delete")
        self.assertFalse(self.model_entries(journal_after_delete, model_a["id"]),
                         "deleted model still linked in /api/experiments")
        self.assertTrue(self.model_entries(journal_after_delete, model_copy["id"]),
                        "remaining copy disappeared from /api/experiments")
        self.assert_journal_links(model_copy["id"], task_copy["id"], "journal copy after delete",
                                  journal_after_delete)
        # Other records and their reports/predictions are intact.
        self.assertEqual(self.get_json(f"/api/report/{model_comp['id']}", "comparison report after delete"),
                         report_comp)
        self.assertEqual(self.get_json(f"/api/report/{model_copy['id']}", "copy report after delete"),
                         rename_report)

        # 14. Prediction on the remaining copy (its task was already deleted).
        rows_copy, expected_copy = self.predict_xlsx(
            model_copy["id"], "predict_reordered.xlsx", input_xlsx, "predict remaining copy",
            input_path, "label")
        self.assertEqual(rows_copy[0], input_header + ["Прогноз: label"])
        for index, (actual, expected) in enumerate(zip(rows_copy[1:], input_rows), start=1):
            self.assertEqual(normalize_row(actual[:len(input_header)]), normalize_row(expected),
                             f"remaining copy XLSX row {index} changed")
        self.assertEqual(expected_copy, expected_predictions,
                         "copy of the same config/pipeline produced different predictions")

        # 15. Final restart: deletions and rename persist; the remaining model still predicts.
        self.restart()
        self.assertEqual({task["id"] for task in self.tasks()}, {task_a["id"], task_b["id"]})
        saved = self.saved_by_id()
        self.assertNotIn(model_a["id"], saved)
        self.assertEqual(saved[model_copy["id"]].get("name"), new_name)
        self.assertEqual(self.client.get(f"/api/report/{model_a['id']}").status_code, 404)
        self.assertEqual(self.get_json(f"/api/report/{model_copy['id']}", "final copy report"), rename_report)
        self.expect(self.client.get(f"/api/runs/{run_lost}"), (404, 409, 422), "GET lost run after final restart")
        final_journal = self.experiments("final journal")
        self.assertFalse(self.model_entries(final_journal, model_a["id"]))
        self.assertTrue(self.model_entries(final_journal, model_copy["id"]))
        rows_final, expected_final = self.predict_xlsx(
            model_copy["id"], "predict_reordered.xlsx", input_xlsx, "final predict remaining copy",
            input_path, "label")
        self.assertEqual(rows_final[0], input_header + ["Прогноз: label"])
        self.assertEqual(expected_final, expected_predictions)
        self.assertEqual(len(rows_final), len(input_rows) + 1)
        self.assertTrue((self.root / "storage" / ds1).is_file())

        # No training was triggered by reads, saves, comparisons, rename, delete or prediction:
        # every real worker training entry seen so far must belong to the explicit train steps.
        explicit_train_calls = [entry for entry in self.worker_calls() if self.is_training_call(entry)]
        self.assertGreaterEqual(len(explicit_train_calls), 8)
        self.assertTrue(all(entry.get("op") == "train" for entry in explicit_train_calls),
                        f"unexpected worker training ops: {explicit_train_calls}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
