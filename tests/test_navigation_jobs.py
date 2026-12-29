"""Isolated acceptance test for NAV-08 item 4 (tuning flow).

Run from the repository root with the FastAPI environment::

    .venv\\Scripts\\python.exe -m unittest tests.test_navigation_jobs -v

The test never uses the production ``backend/`` or ``storage/``.  It copies the
backend to a temporary workspace and runs the copied FastAPI application through
``TestClient`` (no HTTP server) in two separate processes to simulate a real
restart.  A small Iris grid search is executed by the real ``SearchQueue`` and
the real ``.venv-ml`` search worker.  Cancelled, timed-out, failed and
interrupted search states are written as temporary ``status.json`` files, so no
timing races or provider/GPU calls are involved.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ML_PYTHON = PROJECT / ".venv-ml" / "Scripts" / "python.exe"
HEX32 = re.compile(r"^[0-9a-f]{32}$")

# Fixed synthetic IDs are valid lowercase hex32 values and never collide with
# the random UUID of the real search.
CANCELLED_ID = "a" * 32
TIMEOUT_ID = "b" * 32
INTERRUPTED_ID = "d" * 32
ERROR_ID = "e" * 32
SYNTHETIC_TRIAL = {
    "params": {"model__max_depth": 2, "model__min_samples_leaf": 1},
    "mean": 0.88,
    "std": 0.01,
    "values": [0.87, 0.89],
    "seconds": 0.05,
}


def iris_config(**changes):
    base = {
        "version": 2,
        "algorithm": "table",
        "dataset": "iris",
        "task": "classification",
        "target": "target",
        "features": ["sepal length (cm)", "petal width (cm)"],
        "categorical": [],
        "impute": "median",
        "category_impute": "most_frequent",
        "scale": True,
        "interactions": False,
        "top_k": 0,
        "estimator": "tree",
        "comparison": None,
        "tuning": None,
        "depth": 5,
        "test": 20,
        "seed": 42,
    }
    return base | changes


def tuning_settings(trials=2, timeout=120):
    return {
        "metric": "f1",
        "folds": 2,
        "method": "grid",
        "trials": trials,
        "timeout": timeout,
    }


def write_job(root, job_id, state, log=None):
    folder = root / "storage" / "jobs" / job_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(
        json.dumps(state, ensure_ascii=False, allow_nan=False), encoding="utf8")
    if log is not None:
        (folder / "error.log").write_text(log, encoding="utf8")


def load_studio(root, project):
    while str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    os.chdir(root)
    from backend import app as studio
    studio.ML = str(project / ".venv-ml" / "Scripts" / "python.exe")
    if Path(studio.ROOT).resolve() != root.resolve():
        raise AssertionError(f"isolated ROOT mismatch: {studio.ROOT}")
    if Path(studio.STORE).resolve() != (root / "storage").resolve():
        raise AssertionError(f"isolated STORE mismatch: {studio.STORE}")
    return studio


def assert_status(response, expected, label):
    if isinstance(expected, int):
        expected = (expected,)
    if response.status_code not in expected:
        raise AssertionError(
            f"{label}: HTTP {response.status_code}, expected {expected}; "
            f"body={response.text[:1200]}")


def get_json(client, path, expected=200):
    response = client.get(path)
    assert_status(response, expected, f"GET {path}")
    return response.json()


def post_json(client, path, payload=None, params=None, expected=200):
    kwargs = {}
    if payload is not None:
        kwargs["json"] = payload
    if params is not None:
        kwargs["params"] = params
    response = client.post(path, **kwargs)
    assert_status(response, expected, f"POST {path}")
    return response.json()


def wait_job(client, job_id, expected, timeout=180):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert_status(response, 200, f"GET /api/jobs/{job_id}")
        last = response.json()
        if last["status"] == expected:
            return last
        if last["status"] in ("error", "cancelled", "timeout"):
            log = client.get(f"/api/jobs/{job_id}/log")
            raise AssertionError(
                f"job {job_id} ended with {last['status']}: {last.get('error')}; "
                f"log={log.text[:1200]}")
        time.sleep(0.1)
    raise AssertionError(f"timeout waiting for job {job_id} to become {expected}: {last}")


def journal_entries(client):
    data = get_json(client, "/api/experiments")
    assert isinstance(data, dict), data
    assert isinstance(data.get("items"), list), data
    assert isinstance(data.get("warnings"), list), data
    keys = [(entry["source"], entry["id"]) for entry in data["items"]]
    assert len(keys) == len(set(keys)), f"duplicate journal entries: {keys}"
    return data["items"], data["warnings"]


def assert_synthetic_entries(client):
    items, _ = journal_entries(client)
    jobs = {entry["id"]: entry for entry in items if entry["source"] == "job"}

    cancelled = jobs[CANCELLED_ID]
    assert cancelled["status"] == "cancelled", cancelled
    assert cancelled["available"] is True, cancelled
    assert cancelled.get("task_id") is None, cancelled
    assert cancelled["model_ids"] == [], cancelled
    assert cancelled["href"] == f"#practice/job/{CANCELLED_ID}", cancelled
    assert cancelled["metric"]["value"] == SYNTHETIC_TRIAL["mean"], cancelled

    timeout = jobs[TIMEOUT_ID]
    assert timeout["status"] == "stopped", timeout
    assert timeout["available"] is True, timeout
    assert timeout["error"] == "Время подбора истекло.", timeout
    assert timeout["metric"]["value"] == 0.86, timeout

    failed = jobs[ERROR_ID]
    assert failed["status"] == "error", failed
    assert failed["available"] is True, failed
    assert "error.log" in failed.get("error", ""), failed
    assert failed["model_ids"] == [], failed

    for job_id, state in (
            (CANCELLED_ID, "cancelled"),
            (TIMEOUT_ID, "timeout"),
            (ERROR_ID, "error")):
        job = get_json(client, f"/api/jobs/{job_id}")
        assert job["status"] == state, (job_id, job)
        assert isinstance(job["trials"], list), job
    assert len(get_json(client, f"/api/jobs/{CANCELLED_ID}")["trials"]) == 1
    assert len(get_json(client, f"/api/jobs/{TIMEOUT_ID}")["trials"]) == 1
    assert get_json(client, f"/api/jobs/{ERROR_ID}")["trials"] == []
    log = get_json(client, f"/api/jobs/{ERROR_ID}/log")
    assert "synthetic failure" in log["text"], log


def phase_run(root, project):
    from fastapi.testclient import TestClient

    studio = load_studio(root, project)
    base_config = iris_config()
    synthetic_config = iris_config(tuning=tuning_settings())
    write_job(root, CANCELLED_ID, {
        "id": CANCELLED_ID,
        "config": synthetic_config,
        "status": "cancelled",
        "trials": [dict(SYNTHETIC_TRIAL)],
        "seconds": 1.25,
        "total": 2,
        "date": "2026-12-27T10:00:00",
    })
    write_job(root, TIMEOUT_ID, {
        "id": TIMEOUT_ID,
        "config": synthetic_config,
        "status": "timeout",
        "trials": [dict(SYNTHETIC_TRIAL, mean=0.86)],
        "seconds": 5.0,
        "total": 2,
        "date": "2026-12-27T10:01:00",
    })
    write_job(root, ERROR_ID, {
        "id": ERROR_ID,
        "config": synthetic_config,
        "status": "error",
        "error": "Ошибка расчёта. Подробнее в error.log.",
        "trials": [],
        "seconds": 0.2,
        "total": 2,
        "date": "2026-12-27T10:02:00",
    }, log="Traceback: synthetic failure in Iris tuning\n")

    with TestClient(studio.app) as client:
        assert_synthetic_entries(client)

        task = post_json(client, "/api/tasks", {
            "name": "Iris grid NAV-08.4",
            "config": base_config,
            "modes": {"tuning": tuning_settings()},
        }, expected=(200, 201))
        task_id = task["id"]
        assert HEX32.fullmatch(task_id), task
        assert task["modes"]["tuning"] == tuning_settings(), task

        job_config = dict(task["config"])
        job_config["tuning"] = task["modes"]["tuning"]
        created = post_json(client, "/api/jobs", job_config, params={"task_id": task_id})
        job_id = created["id"]
        assert HEX32.fullmatch(job_id), created
        assert created["task_id"] == task_id, created
        assert created["status"] in ("queued", "running", "ready"), created

        ready = wait_job(client, job_id, "ready")
        assert ready["status"] == "ready", ready
        assert ready["task_id"] == task_id, ready
        assert len(ready["trials"]) == 2, ready
        assert ready["total"] == 2, ready
        assert ready.get("selected") is None, ready
        assert re.fullmatch(r"[0-9a-f]{64}", ready["data_hash"]), ready
        assert isinstance(ready.get("versions"), dict), ready

        history = get_json(client, "/api/jobs")
        matches = [entry for entry in history if entry["id"] == job_id]
        assert len(matches) == 1, matches
        assert matches[0]["status"] == "ready", matches[0]
        assert matches[0]["completed"] == 2, matches[0]
        assert matches[0]["total"] == 2, matches[0]
        assert matches[0].get("task_id") == task_id, matches[0]

        before = client.get(f"/api/jobs/{job_id}/report")
        assert before.status_code == 409, before.text

        selected = post_json(client, f"/api/jobs/{job_id}/select/1")
        assert selected["selected"] == 1, selected
        assert selected["task_id"] == task_id, selected
        done = wait_job(client, job_id, "complete")
        assert done["selected"] == 1, done
        assert done["task_id"] == task_id, done
        assert len(done["trials"]) == 2, done
        assert len(done["trials"][1]["values"]) == 2, done

        report = get_json(client, f"/api/jobs/{job_id}/report")
        assert report["run_id"] == job_id, report
        assert report["tuning"]["selected"] == 1, report["tuning"]
        assert len(report["tuning"]["trials"]) == 2, report["tuning"]
        assert report["tuning"]["data_hash"] == ready["data_hash"], report["tuning"]
        assert {"accuracy", "f1", "correct", "total"} <= set(report["scores"]), report
        assert report["preview"], report
        log = get_json(client, f"/api/jobs/{job_id}/log")
        assert isinstance(log.get("text"), str), log

        saved = post_json(client, "/api/save", done["config"], params={"run_id": job_id})
        model_id = saved["id"]
        assert HEX32.fullmatch(model_id), saved
        assert model_id != job_id, saved
        assert saved["run_id"] == job_id, saved
        assert saved["job_id"] == job_id, saved
        assert saved["task_id"] == task_id, saved
        assert saved["config"] == done["config"], saved
        assert saved["scores"] == report["scores"], saved
        job_artifact = root / "storage" / "jobs" / job_id / "model.joblib"
        model_artifact = root / "storage" / f"{model_id}.joblib"
        assert job_artifact.is_file() and model_artifact.is_file()
        assert model_artifact.read_bytes() == job_artifact.read_bytes(), "tuning save must copy the artifact"

        saved_report = get_json(client, f"/api/report/{model_id}")
        assert saved_report["run_id"] == job_id, saved_report
        assert saved_report["scores"] == report["scores"], saved_report

        items, _ = journal_entries(client)
        assert_synthetic_entries(client)
        job_entries = [entry for entry in items
                       if entry["source"] == "job" and entry["id"] == job_id]
        assert len(job_entries) == 1, job_entries
        job_entry = job_entries[0]
        assert job_entry["status"] == "complete", job_entry
        assert job_entry["task_id"] == task_id, job_entry
        assert job_entry["model_ids"] == [model_id], job_entry
        assert job_entry["href"] == f"#practice/job/{job_id}", job_entry
        assert job_entry["metric"]["sample"] == "тест", job_entry

        job_detail = get_json(client, f"/api/experiments/job/{job_id}")
        assert job_detail["task_id"] == task_id, job_detail
        assert job_detail["config"]["tuning"] == done["config"]["tuning"], job_detail
        model_detail = get_json(client, f"/api/experiments/tuning/{model_id}")
        assert model_detail["task_id"] == task_id, model_detail
        assert model_detail["config"]["tuning"] == done["config"]["tuning"], model_detail

        assert get_json(client, f"/api/tasks/{task_id}")["config"] == task["config"]

        interrupted = {
            "id": INTERRUPTED_ID,
            "config": done["config"],
            "status": "running",
            "trials": [dict(done["trials"][0])],
            "seconds": 1.5,
            "total": done["total"],
            "date": "2026-12-27T10:03:00",
            "data_hash": done["data_hash"],
            "versions": done.get("versions", {}),
        }
        if done.get("train") is not None:
            interrupted["train"] = done["train"]
        write_job(root, INTERRUPTED_ID, interrupted)
        (root / "_nav_jobs_state.json").write_text(json.dumps({
            "job_id": job_id,
            "model_id": model_id,
            "task_id": task_id,
            "config": done["config"],
            "scores": report["scores"],
            "data_hash": done["data_hash"],
            "trial": interrupted["trials"][0],
            "synthetic": [CANCELLED_ID, TIMEOUT_ID, ERROR_ID],
        }, ensure_ascii=False, allow_nan=False), encoding="utf8")


def phase_restart(root, project):
    from fastapi.testclient import TestClient

    studio = load_studio(root, project)
    state = json.loads((root / "_nav_jobs_state.json").read_text(encoding="utf8"))
    job_id, model_id, task_id = state["job_id"], state["model_id"], state["task_id"]

    with TestClient(studio.app) as client:
        job = get_json(client, f"/api/jobs/{job_id}")
        assert job["status"] == "complete", job
        assert job["selected"] == 1, job
        assert job["task_id"] == task_id, job
        assert len(job["trials"]) == 2, job
        assert job["data_hash"] == state["data_hash"], job

        report = get_json(client, f"/api/jobs/{job_id}/report")
        assert report["run_id"] == job_id, report
        assert report["scores"] == state["scores"], report
        assert report["tuning"]["selected"] == 1, report
        assert len(report["tuning"]["trials"]) == 2, report

        model_report = get_json(client, f"/api/report/{model_id}")
        assert model_report["run_id"] == job_id, model_report
        assert model_report["scores"] == state["scores"], model_report
        assert model_report["tuning"]["selected"] == 1, model_report
        assert model_report["tuning"]["data_hash"] == state["data_hash"], model_report

        studio_data = get_json(client, "/api/studio")
        saved_models = [item for item in studio_data["saved"] if item["id"] == model_id]
        assert len(saved_models) == 1, studio_data["saved"]
        saved_model = saved_models[0]
        assert saved_model["job_id"] == job_id, saved_model
        assert saved_model["run_id"] == job_id, saved_model
        assert saved_model["task_id"] == task_id, saved_model
        assert saved_model["config"] == state["config"], saved_model
        assert saved_model["scores"] == state["scores"], saved_model
        assert saved_model["available"] is True, saved_model
        assert len(studio.records("model")) == 1

        task = get_json(client, f"/api/tasks/{task_id}")
        assert task["name"] == "Iris grid NAV-08.4", task
        assert task["config"]["dataset"] == "iris", task

        assert_synthetic_entries(client)
        items, _ = journal_entries(client)
        jobs = {entry["id"]: entry for entry in items if entry["source"] == "job"}

        real_entry = jobs[job_id]
        assert real_entry["status"] == "complete", real_entry
        assert real_entry["task_id"] == task_id, real_entry
        assert real_entry["model_ids"] == [model_id], real_entry
        assert real_entry["href"] == f"#practice/job/{job_id}", real_entry

        interrupted = get_json(client, f"/api/jobs/{INTERRUPTED_ID}")
        assert interrupted["status"] == "cancelled", interrupted
        assert interrupted["error"] == "Сервер был остановлен.", interrupted
        assert len(interrupted["trials"]) == 1, interrupted
        assert interrupted["trials"][0]["mean"] == state["trial"]["mean"], interrupted
        assert interrupted["trials"][0]["params"] == state["trial"]["params"], interrupted
        assert interrupted.get("selected") is None, interrupted
        interrupted_entry = jobs[INTERRUPTED_ID]
        assert interrupted_entry["status"] == "cancelled", interrupted_entry
        assert interrupted_entry["error"] == "Сервер был остановлен.", interrupted_entry
        assert interrupted_entry["available"] is True, interrupted_entry
        assert interrupted_entry["model_ids"] == [], interrupted_entry
        assert interrupted_entry["metric"]["value"] == state["trial"]["mean"], interrupted_entry
        pending_report = client.get(f"/api/jobs/{INTERRUPTED_ID}/report")
        assert pending_report.status_code == 409, pending_report.text

        chosen = post_json(client, f"/api/jobs/{INTERRUPTED_ID}/select/0")
        assert chosen["selected"] == 0, chosen
        finalized = wait_job(client, INTERRUPTED_ID, "complete")
        assert finalized["selected"] == 0, finalized
        assert len(finalized["trials"]) == 1, finalized
        assert finalized["status"] == "complete", finalized
        final_report = get_json(client, f"/api/jobs/{INTERRUPTED_ID}/report")
        assert final_report["run_id"] == INTERRUPTED_ID, final_report
        assert final_report["tuning"]["selected"] == 0, final_report
        assert len(final_report["tuning"]["trials"]) == 1, final_report
        assert final_report["tuning"]["data_hash"] == state["data_hash"], final_report
        assert (root / "storage" / "jobs" / INTERRUPTED_ID / "model.joblib").is_file()

        items, _ = journal_entries(client)
        jobs = {entry["id"]: entry for entry in items if entry["source"] == "job"}
        assert jobs[INTERRUPTED_ID]["status"] == "complete", jobs[INTERRUPTED_ID]
        assert jobs[INTERRUPTED_ID]["model_ids"] == [], jobs[INTERRUPTED_ID]
        assert jobs[INTERRUPTED_ID]["metric"]["sample"] == "тест", jobs[INTERRUPTED_ID]
        assert jobs[job_id]["model_ids"] == [model_id], jobs[job_id]
        assert jobs[job_id]["status"] == "complete", jobs[job_id]

        folders = {path.name for path in (root / "storage" / "jobs").iterdir() if path.is_dir()}
        assert folders == {job_id, CANCELLED_ID, TIMEOUT_ID, ERROR_ID, INTERRUPTED_ID}, folders
        assert not list((root / "storage" / "jobs").glob("*/*.tmp")), "temporary job files left behind"
        artifacts = {path.name for path in (root / "storage").glob("*.joblib")}
        assert artifacts == {f"{model_id}.joblib"}, artifacts
        listed = get_json(client, "/api/jobs")
        assert len(listed) == 5, listed
        assert len({item["id"] for item in listed}) == 5, listed
        assert {item["status"] for item in listed if item["id"] == job_id} == {"complete"}


@unittest.skipIf(find_spec("fastapi") is None, "requires FastAPI (.venv)")
class NavigationJobsTests(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        if not ML_PYTHON.is_file():
            self.skipTest(f"real worker interpreter not found: {ML_PYTHON}")
        self.temp = tempfile.TemporaryDirectory(
            prefix="mlstudio-nav-jobs-", ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
        shutil.copytree(PROJECT / "backend", self.root / "backend", ignore=ignore)
        if (PROJECT / "tools").is_dir():
            shutil.copytree(PROJECT / "tools", self.root / "tools", ignore=ignore)
        (self.root / "storage").mkdir()
        (self.root / "frontend" / "dist").mkdir(parents=True)
        (self.root / "frontend" / "dist" / "index.html").write_text(
            "<!doctype html><title>isolated test</title>", encoding="utf8")

    def run_phase(self, phase):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.root)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
             "--nav-jobs-child", phase, str(self.root), str(PROJECT)],
            cwd=str(self.root), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=240)
        if completed.returncode != 0:
            self.fail(
                f"isolated phase {phase!r} failed (exit {completed.returncode})\n"
                f"STDOUT:\n{completed.stdout[-4000:]}\nSTDERR:\n{completed.stderr[-6000:]}")
        return completed.stdout

    def test_real_tuning_flow_save_restart_and_interrupted_states(self):
        self.run_phase("run")
        self.run_phase("restart")

        # The parent process only sees temporary files; production storage was
        # never touched and the isolated workspace contains the expected job set.
        state = json.loads((self.root / "_nav_jobs_state.json").read_text(encoding="utf8"))
        self.assertRegex(state["job_id"], r"^[0-9a-f]{32}$")
        self.assertRegex(state["model_id"], r"^[0-9a-f]{32}$")
        jobs = {path.name for path in (self.root / "storage" / "jobs").iterdir() if path.is_dir()}
        self.assertEqual(
            jobs,
            {state["job_id"], CANCELLED_ID, TIMEOUT_ID, ERROR_ID, INTERRUPTED_ID})


if __name__ == "__main__" and len(sys.argv) >= 5 and sys.argv[1] == "--nav-jobs-child":
    _phase, _root, _project = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    if _phase == "run":
        phase_run(_root, _project)
    elif _phase == "restart":
        phase_restart(_root, _project)
    else:
        raise SystemExit(f"unknown phase: {_phase}")
