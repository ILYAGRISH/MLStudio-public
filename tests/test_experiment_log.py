import hashlib
import json
import re
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from unittest.mock import patch

if find_spec("fastapi") is None:  # .venv-ml has no FastAPI.
    TestClient = studio = tuning_links = None
else:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import app as studio
    from backend import experiment_log, tuning_links

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "navigation"
REQUIRED = {"source", "id", "date", "status", "title", "tool", "href", "model_ids", "available"}
SOURCES = {"classic", "single", "comparison", "job", "neural", "tuning"}
STATUSES = {"running", "queued", "choice", "complete", "cancelled", "error", "stopped", "unknown"}
CNN = "10000000000000000000000000000001"
FORECAST = "40000000000000000000000000000004"
CHAR = "50000000000000000000000000000005"
NEWS = "60000000000000000000000000000006"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf8"))


def has_cyrillic(text):
    return bool(re.search(r"[А-Яа-яЁё]", text or ""))


class ExperimentLogHttpTests(unittest.TestCase):
    @unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "storage"
        self.store.mkdir()
        self.write_db(fixture("studio_library.json"))
        self.write_jobs(fixture("jobs.json"))
        self.write_neural(fixture("neural_runs.json"))
        image = fixture("image_datasets.json")["datasets"][0]
        dataset_dir = self.store / "datasets" / image["id"]
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "source.json").write_text(
            json.dumps(image["source.json"], ensure_ascii=False), encoding="utf8")
        store_patch = patch.object(studio, "STORE", self.store)
        store_patch.start()
        self.addCleanup(store_patch.stop)
        compute_patch = patch.object(studio, "compute", side_effect=AssertionError("hidden computation"))
        compute_patch.start()
        self.addCleanup(compute_patch.stop)
        # Working NeuralRuns (not None): active statuses stay active; lazy restart tested separately.
        runs_patch = patch.object(studio.neural, "runs", object())
        runs_patch.start()
        self.addCleanup(runs_patch.stop)
        self.links = tuning_links
        self.lookup_patch = patch.object(self.links, "lookup", return_value={})
        self.lookup_mock = self.lookup_patch.start()
        self.addCleanup(self.lookup_patch.stop)
        experiment_log._CACHE.clear()
        app = FastAPI()
        experiment_log.register(app)
        self.client = TestClient(app)

    def write_db(self, library):
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
            for kind in ("datasets", "models"):
                for record in library[kind]:
                    con.execute("INSERT INTO library VALUES (?, ?, ?)",
                                (record["kind"], record["id"],
                                 json.dumps(record["body"], ensure_ascii=False)))
                    if record["kind"] == "model":
                        (self.store / f"{record['id']}.joblib").write_bytes(b"not-a-joblib")

    def write_jobs(self, document):
        for job in document["jobs"]:
            folder = self.store / "jobs" / job["id"]
            folder.mkdir(parents=True)
            for name, content in job["files"].items():
                if content == "absent" or content is None:
                    continue
                path = folder / name
                if name == "model.joblib":
                    # Deliberately invalid bytes: the journal must never load weights.
                    path.write_bytes(b"not-a-joblib")
                elif isinstance(content, str):
                    path.write_text(content, encoding="utf8")
                else:
                    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf8")

    def write_neural(self, document):
        for run in document["runs"] + document["degraded"]:
            folder = self.store / "neural" / run["id"]
            folder.mkdir(parents=True)
            for name, content in run["files"].items():
                if content in ("absent", None):
                    continue
                path = folder / name
                if content == "present":
                    path.write_bytes(b"not-a-checkpoint")
                elif isinstance(content, str):
                    path.write_text(content, encoding="utf8")
                else:
                    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf8")

    def insert(self, kind, item_id, body):
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("INSERT INTO library VALUES (?, ?, ?)",
                        (kind, item_id, json.dumps(body, ensure_ascii=False)))

    def get_items(self):
        response = self.client.get("/api/experiments")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"items", "warnings"})
        return data

    def by_key(self, items):
        return {(item["source"], item["id"]): item for item in items}

    def assert_schema(self, item, detail=False):
        self.assertTrue(REQUIRED.issubset(item), item)
        if detail:
            self.assertIn("config", item)
            self.assertIsInstance(item["config"], dict)
        self.assertIn(item["source"], SOURCES)
        self.assertIn(item["status"], STATUSES)
        self.assertIsInstance(item["id"], str)
        self.assertTrue(item["id"])
        self.assertIsInstance(item["date"], str)
        datetime.fromisoformat(item["date"].replace("Z", "+00:00"))
        self.assertIsInstance(item["title"], str)
        self.assertTrue(has_cyrillic(item["title"]), item["title"])
        self.assertIsInstance(item["tool"], str)
        self.assertTrue(item["tool"])
        self.assertFalse(item["tool"].startswith("#"))
        self.assertNotIn("?", item["tool"])
        self.assertTrue(item["href"].startswith("#"), item["href"])
        self.assertNotIn("?run=", item["href"].split("?")[0])
        self.assertIsInstance(item["model_ids"], list)
        self.assertTrue(all(isinstance(value, str) for value in item["model_ids"]))
        self.assertIsInstance(item["available"], bool)
        if "datasetId" in item:
            raise AssertionError("unexpected camelCase key")
        if "dataset" in item:
            self.assertIsInstance(item["dataset"], str)
        if "method" in item:
            self.assertIsInstance(item["method"], str)
        if "progress" in item:
            self.assertIsInstance(item["progress"], str)
            self.assertTrue(has_cyrillic(item["progress"]), item["progress"])
        if "task_id" in item:
            self.assertIsInstance(item["task_id"], str)
        if "error" in item:
            self.assertIsInstance(item["error"], str)
            self.assertTrue(item["error"])
        if "metric" in item:
            metric = item["metric"]
            self.assertEqual(set(metric), {"label", "value", "sample"})
            self.assertIsInstance(metric["label"], str)
            self.assertIsInstance(metric["value"], float)
            self.assertIsInstance(metric["sample"], str)

    def test_full_fixture_listing_links_and_statuses(self):
        data = self.get_items()
        self.assertEqual(data["warnings"], [])
        items = data["items"]
        for item in items:
            self.assert_schema(item)
        keys = self.by_key(items)
        self.assertEqual(len(items), len(keys))
        self.assertEqual(len(items), 17)

        aaaa = "a" * 32
        bbbb = "b" * 32
        cccc = "c" * 32
        dddd = "d" * 32
        eeee = "e" * 32 + ".csv"
        job_complete = "1" * 32
        job_ready = "2" * 32
        job_cancelled = "3" * 32

        classic = keys[("classic", aaaa)]
        self.assertEqual(classic["href"], f"#models/classic/{aaaa}")
        self.assertEqual(classic["tool"], "lab/tree")
        self.assertEqual(classic["status"], "complete")
        self.assertEqual(classic["dataset"], "iris")
        self.assertEqual(classic["target"], "target")
        self.assertEqual(classic["model_ids"], [aaaa])
        self.assertTrue(classic["available"])
        self.assertEqual(classic["metric"]["sample"], "тест")

        single = keys[("single", bbbb)]
        self.assertEqual(single["href"], f"#practice/saved/{bbbb}")
        self.assertEqual(single["tool"], "practice")
        self.assertEqual(single["dataset"], eeee)
        self.assertEqual(single["target"], "churn")
        self.assertEqual(single["method"], "Дерево решений")
        self.assertTrue(single["available"])
        self.assertEqual(single["metric"], {"label": "F1 macro", "value": 1.0, "sample": "тест"})

        comparison = keys[("comparison", cccc)]
        self.assertEqual(comparison["href"], f"#practice/saved/{cccc}")
        self.assertEqual(comparison["metric"], {"label": "F1 macro", "value": 0.83, "sample": "тест"})
        self.assertNotIn(("job", cccc), keys)

        # Старый подбор без job_id/run_id не читает joblib и показан отдельно.
        tuning = keys[("tuning", dddd)]
        self.assertEqual(tuning["href"], f"#practice/saved/{dddd}")
        self.assertEqual(tuning["metric"]["value"], 1.0)
        self.assertEqual(tuning["model_ids"], [dddd])

        complete = keys[("job", job_complete)]
        self.assertEqual(complete["href"], f"#practice/job/{job_complete}")
        self.assertEqual(complete["tool"], "practice")
        self.assertEqual(complete["status"], "complete")
        self.assertEqual(complete["model_ids"], [])
        self.assertEqual(complete["metric"], {"label": "F1 macro", "value": 1.0, "sample": "тест"})
        self.assertEqual(complete["dataset"], eeee)

        ready = keys[("job", job_ready)]
        self.assertEqual(ready["status"], "choice")
        self.assertEqual(ready["metric"], {"label": "F1 macro", "value": 0.85, "sample": "кросс-валидация"})
        self.assertIn("2", ready["progress"])
        self.assertIn("из", ready["progress"])

        cancelled = keys[("job", job_cancelled)]
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertIn("Сервер был остановлен", cancelled["error"])
        self.assertEqual(cancelled["metric"]["value"], 0.8)
        self.assertEqual(cancelled["metric"]["sample"], "кросс-валидация")

        expected_neural = {
            "10000000000000000000000000000001": ("lab/l06/cnn", "#lab/l06/cnn?run=10000000000000000000000000000001", "complete"),
            "40000000000000000000000000000004": ("lab/l09/forecast", "#lab/l09/forecast?run=40000000000000000000000000000004", "complete"),
            "50000000000000000000000000000005": ("lab/l09/text", "#lab/l09/text?run=50000000000000000000000000000005", "complete"),
            "60000000000000000000000000000006": ("lab/l10/news", "#lab/l10/news?run=60000000000000000000000000000006", "complete"),
            "70000000000000000000000000000007": ("lab/l12/vae", "#lab/l12/vae?run=70000000000000000000000000000007", "complete"),
            "80000000000000000000000000000008": ("lab/l13/ddpm", "#lab/l13/ddpm?run=80000000000000000000000000000008", "complete"),
            "20000000000000000000000000000002": ("lab/l13/images", "#lab/l13/images?run=20000000000000000000000000000002", "complete"),
            "30000000000000000000000000000003": ("lab/l15/cartpole", "#lab/l15/cartpole?run=30000000000000000000000000000003", "complete"),
            "30000000000000000000000000000013": ("lab/l15/cartpole", "#lab/l15/cartpole?run=30000000000000000000000000000013", "cancelled"),
        }
        for run_id, (tool, href, status) in expected_neural.items():
            entry = keys[("neural", run_id)]
            self.assertEqual(entry["tool"], tool)
            self.assertEqual(entry["href"], href)
            self.assertEqual(entry["status"], status)
            self.assertTrue(entry["available"])
            self.assertEqual(entry["model_ids"], [])
        cnn = keys[("neural", "10000000000000000000000000000001")]
        self.assertEqual(cnn["metric"], {"label": "Точность", "value": 0.96, "sample": "тест"})
        lora = keys[("neural", "20000000000000000000000000000002")]
        self.assertEqual(lora["dataset"], "images-ffffffffffffffffffffffffffffffff")
        self.assertIn("Sanitized shapes", lora["title"])
        cancelled_rl = keys[("neural", "30000000000000000000000000000013")]
        self.assertIn("Сервер был остановлен", cancelled_rl["error"])

        degraded = keys[("neural", "90000000000000000000000000000009")]
        self.assertTrue(degraded["available"])
        self.assertEqual(degraded["status"], "cancelled")
        self.assertNotIn("error", degraded)
        self.assertNotIn("metric", degraded)

        dates = [datetime.fromisoformat(item["date"]) for item in items]
        self.assertEqual(dates, sorted(dates, reverse=True))

    def test_detail_config_and_secret_redaction(self):
        job_id = "1" * 32
        response = self.client.get(f"/api/experiments/job/{job_id}")
        self.assertEqual(response.status_code, 200, response.text)
        detail = response.json()
        self.assert_schema(detail, detail=True)
        raw = fixture("jobs.json")["jobs"][0]["files"]["status.json"]["config"]
        self.assertEqual(detail["config"], raw)
        self.assertEqual(detail["href"], f"#practice/job/{job_id}")

        model_id = "f" * 32
        body = {
            "id": model_id,
            "date": "2026-02-01T12:00:00",
            "name": "Моё дерево",
            "task_id": "task-secret-check",
            "config": {
                "algorithm": "tree", "dataset": "iris", "x": "a", "y": "b",
                "target": "target", "api_key": "TOP-SECRET", "token": "TOP-TOKEN",
                "nested": {"password": "PASSWORD", "keep": 7},
            },
            "scores": {"accuracy": 0.5, "f1": None, "correct": 5, "total": 10},
        }
        self.insert("model", model_id, body)
        response = self.client.get(f"/api/experiments/classic/{model_id}")
        self.assertEqual(response.status_code, 200, response.text)
        detail = response.json()
        self.assert_schema(detail, detail=True)
        self.assertEqual(detail["title"], "Моё дерево")
        self.assertEqual(detail["task_id"], "task-secret-check")
        self.assertEqual(detail["config"], {
            "algorithm": "tree", "dataset": "iris", "x": "a", "y": "b",
            "target": "target", "nested": {"keep": 7},
        })
        self.assertNotIn("TOP-SECRET", response.text)
        self.assertNotIn("TOP-TOKEN", response.text)
        self.assertNotIn("PASSWORD", response.text)

        self.assertEqual(self.client.get("/api/experiments/job/" + "0" * 32).status_code, 404)
        self.assertEqual(self.client.get("/api/experiments/unknown/" + model_id).status_code, 404)
        self.assertEqual(self.client.get(f"/api/experiments/single/{model_id}").status_code, 404)

    def test_verified_tuning_links_only_by_id_and_job_task_id(self):
        job_id = "1" * 32
        # job.task_id from top-level status.json (and exposed by SearchQueue.history/get).
        status_path = self.store / "jobs" / job_id / "status.json"
        status = json.loads(status_path.read_text(encoding="utf8"))
        status["task_id"] = "task-42"
        status_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf8")
        # A second job with top-level task_id.
        ready_path = self.store / "jobs" / ("2" * 32) / "status.json"
        ready = json.loads(ready_path.read_text(encoding="utf8"))
        ready["task_id"] = "task-ready"
        ready_path.write_text(json.dumps(ready, ensure_ascii=False), encoding="utf8")

        base = fixture("studio_library.json")["models"][3]["body"]
        linked = "e" * 32
        self.insert("model", linked, dict(base, id=linked, job_id=job_id, name="Новый подбор"))
        by_run = "f" * 32
        self.insert("model", by_run, dict(base, id=by_run, run_id=job_id))
        mismatched_run = "1" * 31 + "a"
        self.insert("model", mismatched_run, dict(
            base, id=mismatched_run, run_id=job_id, config=dict(base["config"], depth=4)))
        untrusted = {
            "a" * 31 + "1": dict(base, id="a" * 31 + "1", job_id=job_id,
                                 config=dict(base["config"], depth=4)),
            "a" * 31 + "2": dict(base, id="a" * 31 + "2", job_id=job_id, task_id="other-task"),
            "a" * 31 + "3": dict(base, id="a" * 31 + "3", job_id=job_id, run_id="9" * 32),
            "a" * 31 + "4": dict(base, id="a" * 31 + "4", job_id=job_id, dataset="other.csv"),
            "a" * 31 + "5": dict(base, id="a" * 31 + "5", job_id=job_id, target="other"),
            "a" * 31 + "6": dict(base, id="a" * 31 + "6", job_id="2" * 32),  # ready, не complete
        }
        for model_id, body in untrusted.items():
            self.insert("model", model_id, body)
        # status.json id не совпадает с папкой задания.
        mismatch_folder = self.store / "jobs" / ("4" * 32)
        mismatch_folder.mkdir(parents=True)
        mismatch_raw = fixture("jobs.json")["jobs"][0]["files"]["status.json"]
        mismatch_raw = dict(mismatch_raw, id="5" * 32)
        (mismatch_folder / "status.json").write_text(
            json.dumps(mismatch_raw, ensure_ascii=False), encoding="utf8")
        folder_mismatch = "a" * 31 + "7"
        self.insert("model", folder_mismatch, dict(
            base, id=folder_mismatch, job_id="5" * 32))
        comparison_collision = "c" * 31 + "e"
        comparison_body = fixture("studio_library.json")["models"][2]["body"]
        self.insert("model", comparison_collision, dict(
            comparison_body, id=comparison_collision, run_id=job_id))
        self.insert("model", "b" * 31 + "c", {
            "id": "b" * 31 + "c", "date": "2026-02-02T10:00:00",
            "available": False, "config": {"algorithm": "table", "dataset": "iris",
                                          "task": "classification", "target": "species"},
            "scores": {"accuracy": 0.7, "f1": 0.7},
        })
        (self.store / ("b" * 31 + "c.joblib")).write_bytes(b"not-a-joblib")

        data = self.get_items()
        keys = self.by_key(data["items"])
        job_entry = keys[("job", job_id)]
        self.assertEqual(job_entry["task_id"], "task-42")
        self.assertEqual(keys[("job", "2" * 32)]["task_id"], "task-ready")
        self.assertEqual(set(job_entry["model_ids"]), {linked, by_run})
        self.assertNotIn(("tuning", linked), keys)
        self.assertNotIn(("tuning", by_run), keys)
        self.assertIn(("tuning", mismatched_run), keys)
        for model_id in list(untrusted) + [folder_mismatch]:
            self.assertIn(("tuning", model_id), keys)
            self.assertNotIn(model_id, job_entry["model_ids"])
        self.assertIn(("comparison", comparison_collision), keys)
        # The old fixture tuning model without any id remains separate.
        self.assertIn(("tuning", "d" * 32), keys)
        self.assertNotIn("d" * 32, job_entry["model_ids"])

        unavailable = keys[("single", "b" * 31 + "c")]
        self.assertFalse(unavailable["available"])
        self.assertEqual(unavailable["error"], "Модель недоступна.")
        self.assertEqual(unavailable["metric"]["value"], 0.7)

        detail = self.client.get(f"/api/experiments/tuning/{linked}")
        self.assertEqual(detail.status_code, 200, detail.text)
        self.assertEqual(detail.json()["title"], "Новый подбор")
        self.assertEqual(detail.json()["config"], base["config"])

    def test_partial_source_failures_keep_other_sources(self):
        # Corrupt one library row and one neural config, and break one job status.json.
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("INSERT INTO library VALUES ('model', 'bad', '{broken')")
        (self.store / "neural" / NEWS / "config.json").write_text("{broken", encoding="utf8")
        (self.store / "jobs" / ("2" * 32) / "status.json").write_text("{broken", encoding="utf8")

        data = self.get_items()
        self.assertTrue(data["warnings"])
        self.assertTrue(any("bad" in warning for warning in data["warnings"]))
        self.assertTrue(any("2" * 32 in warning for warning in data["warnings"]))
        self.assertTrue(any(NEWS in warning for warning in data["warnings"]))
        keys = self.by_key(data["items"])
        self.assertIn(("classic", "a" * 32), keys)
        self.assertIn(("job", "1" * 32), keys)
        self.assertIn(("neural", CHAR), keys)
        self.assertNotIn(("neural", NEWS), keys)
        # Broken object is skipped with a warning, not shown as another variant.
        self.assertNotIn(("job", "2" * 32), keys)
        for item in data["items"]:
            self.assert_schema(item)

    def test_whole_library_failure_keeps_jobs_and_neural(self):
        (self.store / "studio.db").write_bytes(b"this is not sqlite")
        data = self.get_items()
        self.assertTrue(any("модел" in warning.lower() or "таблиц" in warning.lower()
                            for warning in data["warnings"]))
        keys = self.by_key(data["items"])
        self.assertFalse(any(source in {"classic", "single", "comparison", "tuning"}
                             for source, _ in keys))
        self.assertIn(("job", "1" * 32), keys)
        self.assertIn(("neural", CNN), keys)
        self.assertEqual(keys[("job", "1" * 32)]["metric"]["value"], 1.0)

    def test_missing_weights_and_incomplete_records_keep_ready_metrics(self):
        for folder in self.store.glob("jobs/*"):
            (folder / "model.joblib").unlink(missing_ok=True)
        for folder in self.store.glob("neural/*"):
            (folder / "checkpoint.pt").unlink(missing_ok=True)
        # Complete job keeps report metrics even without model weights.
        data = self.get_items()
        keys = self.by_key(data["items"])
        complete = keys[("job", "1" * 32)]
        self.assertEqual(complete["metric"], {"label": "F1 macro", "value": 1.0, "sample": "тест"})
        self.assertFalse(complete["available"])
        self.assertIn("model.joblib", complete["error"])
        # Neural run without checkpoint still exposes result metrics.
        cnn = keys[("neural", CNN)]
        self.assertEqual(cnn["metric"]["value"], 0.96)
        self.assertTrue(cnn["available"])

        # Even report.json missing: saved trials remain a usable CV metric.
        (self.store / "jobs" / ("1" * 32) / "report.json").unlink()
        # Partial neural result.json missing: run still listed with status/date.
        (self.store / "neural" / FORECAST / "result.json").unlink()
        data = self.get_items()
        keys = self.by_key(data["items"])
        fallback = keys[("job", "1" * 32)]
        self.assertEqual(fallback["status"], "complete")
        self.assertFalse(fallback["available"])
        self.assertIn("report.json", fallback["error"])
        self.assertEqual(fallback["metric"], {"label": "F1 macro", "value": 0.85,
                                              "sample": "кросс-валидация"})
        forecast = keys[("neural", FORECAST)]
        self.assertEqual(forecast["status"], "complete")
        self.assertTrue(forecast["available"])
        self.assertNotIn("metric", forecast)

        # Missing library artifact: available=false, but metrics/profile data stay in the item.
        classic_id = "a" * 32
        (self.store / f"{classic_id}.joblib").unlink()
        data = self.get_items()
        classic = self.by_key(data["items"])[("classic", classic_id)]
        self.assertFalse(classic["available"])
        self.assertEqual(classic["error"], "Файл модели не найден.")
        self.assertEqual(classic["metric"]["value"], 0.95)
        self.assertEqual(classic["dataset"], "iris")

    def test_all_l08_architectures_and_widths_have_exact_links(self):
        base_config = {"architecture": "vision", "epochs": 2, "rate": 0.001}
        families = ["vgg", "inception", "resnet", "resnext"]
        widths = [16, 32, 64]
        expected_ids = []
        for family in families:
            for width in widths:
                run_id = hashlib.md5(f"{family}-{width}".encode()).hexdigest()
                expected_ids.append((run_id, family, width))
                folder = self.store / "neural" / run_id
                folder.mkdir(parents=True)
                config = dict(base_config, family=family, hidden=width)
                (folder / "config.json").write_text(json.dumps(config), encoding="utf8")
                (folder / "status.json").write_text(json.dumps(
                    {"created": "2026-03-01T10:00:00", "status": "done", "error": ""}), encoding="utf8")
                (folder / "result.json").write_text(json.dumps(
                    {"history": [{"epoch": 1, "val_accuracy": 0.8}], "test": None}), encoding="utf8")
        data = self.get_items()
        keys = self.by_key(data["items"])
        for run_id, family, width in expected_ids:
            entry = keys[("neural", run_id)]
            self.assert_schema(entry)
            self.assertEqual(entry["tool"], "lab/l08")
            self.assertEqual(entry["href"], f"#lab/l08/training/{family}/{width}?run={run_id}")
            self.assertEqual(entry["status"], "complete")
            self.assertTrue(entry["available"])
            self.assertEqual(entry["metric"]["value"], 0.8)

    def test_cached_tuning_links_are_an_alternative_to_job_id(self):
        job_id = "1" * 32
        calls = []

        def lookup(studio_module, models):
            calls.append((studio_module, models))
            return {"d" * 32: job_id}

        self.lookup_mock.side_effect = lookup
        data = self.get_items()
        self.assertEqual(data["warnings"], [])
        keys = self.by_key(data["items"])
        self.assertTrue(calls)
        self.assertIs(calls[0][0], studio)
        self.assertTrue(all(isinstance(model, dict) and "id" in model for model in calls[0][1]))
        self.assertEqual(keys[("job", job_id)]["model_ids"], ["d" * 32])
        self.assertNotIn(("tuning", "d" * 32), keys)
        # The model still remains available through its own detail (and /studio.saved).
        detail = self.client.get(f"/api/experiments/tuning/{'d' * 32}")
        self.assertEqual(detail.status_code, 200, detail.text)

    def test_schema_breaks_and_nan_do_not_crash_or_fall_back_to_mlp(self):
        # Model with algorithm=[] and NaN metric.
        self.insert("model", "1" * 31 + "1", {
            "id": "1" * 31 + "1", "date": "2026-02-03T10:00:00",
            "config": {"algorithm": [], "dataset": "iris"},
            "scores": {"accuracy": 0.9},
        })
        nan_model = "1" * 31 + "2"
        self.insert("model", nan_model, {
            "id": nan_model, "date": "2026-02-03T10:00:00",
            "config": {"algorithm": "tree", "dataset": "iris", "x": "a", "y": "b",
                       "target": "target"},
            "scores": {"accuracy": float("nan"), "f1": float("nan")},
        })
        (self.store / f"{nan_model}.joblib").write_bytes(b"not-a-joblib")
        # Job with status=[] and another with config.algorithm=[].
        for job_id, mutate in (("2" * 32, "status"), ("3" * 32, "algo")):
            path = self.store / "jobs" / job_id / "status.json"
            raw = json.loads(path.read_text(encoding="utf8"))
            if mutate == "status":
                raw["status"] = []
            else:
                raw["config"]["algorithm"] = []
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf8")
        # Job with NaN in report scores falls back to finite trial metric.
        report_path = self.store / "jobs" / ("1" * 32) / "report.json"
        report = json.loads(report_path.read_text(encoding="utf8"))
        report["scores"]["accuracy"] = float("nan")
        report["scores"]["f1"] = float("nan")
        report_path.write_text(json.dumps(report, allow_nan=True), encoding="utf8")
        # Neural: unknown architecture, architecture=[], missing architecture (historical MLP),
        # and NaN metric in result.
        cases = {
            "2" * 31 + "1": {"architecture": "bogus", "epochs": 2},
            "2" * 31 + "2": {"architecture": [], "epochs": 2},
            "2" * 31 + "3": {"epochs": 2, "hidden": 16, "rate": 0.01, "batch": 32, "seed": 42, "limit": 1000},
            "2" * 31 + "4": {"architecture": "cnn", "epochs": 2},
        }
        for run_id, config in cases.items():
            folder = self.store / "neural" / run_id
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps(config), encoding="utf8")
            (folder / "status.json").write_text(json.dumps(
                {"created": "2026-03-01T10:00:00", "status": "done", "error": ""}), encoding="utf8")
            result = {"history": [{"epoch": 1, "val_accuracy": 0.5}], "test": None}
            if run_id.endswith("4"):
                result["test"] = {"accuracy": float("nan")}
                result["validation"] = {"accuracy": float("nan")}
            (folder / "result.json").write_text(json.dumps(result, allow_nan=True), encoding="utf8")

        data = self.get_items()
        self.assertNotIn("NaN", self.client.get("/api/experiments").text)
        keys = self.by_key(data["items"])
        self.assertNotIn(("classic", "1" * 31 + "1"), keys)
        self.assertNotIn(("single", "1" * 31 + "1"), keys)
        self.assertIn(("classic", nan_model), keys)
        self.assertNotIn("metric", keys[("classic", nan_model)])
        self.assertNotIn(("job", "2" * 32), keys)
        self.assertNotIn(("job", "3" * 32), keys)
        complete = keys[("job", "1" * 32)]
        self.assertEqual(complete["metric"], {"label": "F1 macro", "value": 0.85,
                                              "sample": "кросс-валидация"})
        self.assertNotIn(("neural", "2" * 31 + "1"), keys)
        self.assertNotIn(("neural", "2" * 31 + "2"), keys)
        mlp = keys[("neural", "2" * 31 + "3")]
        self.assertEqual(mlp["tool"], "lab/l05")
        self.assertIn("MLP", mlp["title"])
        nan_neural = keys[("neural", "2" * 31 + "4")]
        self.assertEqual(nan_neural["metric"]["value"], 0.5)
        self.assertTrue(any("алгоритм" in warning for warning in data["warnings"]))
        self.assertTrue(any("2" * 32 in warning for warning in data["warnings"]))
        self.assertTrue(any("3" * 32 in warning for warning in data["warnings"]))
        self.assertTrue(any("2" * 31 + "1" in warning for warning in data["warnings"]))
        self.assertTrue(any("2" * 31 + "2" in warning for warning in data["warnings"]))

    def test_collect_temp_store_does_not_touch_studio_or_lookup(self):
        calls = []

        def lookup(studio_module, models):
            calls.append((studio_module, models))
            raise AssertionError("lookup must not be called for another store")

        self.lookup_mock.side_effect = lookup
        other_root = Path(self.temp.name) / "other"
        other_store = other_root / "storage"
        other_store.mkdir(parents=True)
        with closing(sqlite3.connect(other_store / "studio.db")) as con, con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
        # studio.STORE is self.store, so collect(other_store) and explicit studio must skip lookup.
        items, _, _ = experiment_log.collect(other_store)
        self.assertEqual(items, [])
        items, _, _ = experiment_log.collect(other_store, studio)
        self.assertEqual(items, [])
        self.assertEqual(calls, [])
        # Same-store direct collect with explicit restart flag is independent of HTTP.
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("DELETE FROM library WHERE kind='model'")
        items, _, _ = experiment_log.collect(self.store)
        self.assertEqual(calls, [])
        self.assertTrue(any(entry["source"] == "job" for entry in items))
        # HTTP request still uses same studio and calls the (mocked) real module lookup.
        self.lookup_mock.side_effect = None
        self.lookup_mock.return_value = {}
        data = self.get_items()
        self.assertEqual(len(data["items"]), 13)

    def test_lazy_neural_restart_converts_running_without_disk_writes(self):
        running_id = "3" * 31 + "1"
        tested_id = "3" * 31 + "2"
        for run_id, result in ((running_id, {"history": [{"epoch": 1}]}),
                               (tested_id, {"history": [{"epoch": 1}], "test": {"accuracy": 0.7}})):
            folder = self.store / "neural" / run_id
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps(
                {"architecture": "cnn", "epochs": 5}), encoding="utf8")
            (folder / "status.json").write_text(json.dumps(
                {"created": "2026-03-02T10:00:00", "status": "running", "error": ""}), encoding="utf8")
            (folder / "result.json").write_text(json.dumps(result), encoding="utf8")
        before = {path.relative_to(self.store): path.read_bytes()
                  for path in self.store.rglob("*") if path.is_file()}
        # Working NeuralRuns keeps active statuses as running.
        data = self.get_items()
        keys = self.by_key(data["items"])
        self.assertEqual(keys[("neural", running_id)]["status"], "running")
        self.assertEqual(keys[("neural", tested_id)]["status"], "running")
        # Lazy restore not run (runs is None): running/testing from disk are stale.
        with patch.object(studio.neural, "runs", None):
            data = self.get_items()
        keys = self.by_key(data["items"])
        stale = keys[("neural", running_id)]
        self.assertEqual(stale["status"], "stopped")
        self.assertIn("Сервер был остановлен", stale["error"])
        self.assertNotIn("progress", stale)
        tested = keys[("neural", tested_id)]
        self.assertEqual(tested["status"], "complete")
        self.assertNotIn("error", tested)
        # Direct fixtures can request restart explicitly.
        items, _, _ = experiment_log.collect(self.store, restart=True)
        keys = self.by_key(items)
        self.assertEqual(keys[("neural", running_id)]["status"], "stopped")
        self.assertEqual(keys[("neural", tested_id)]["status"], "complete")
        after = {path.relative_to(self.store): path.read_bytes()
                 for path in self.store.rglob("*") if path.is_file()}
        self.assertEqual(before, after)

    def test_summary_cache_avoids_rereading_unchanged_report_and_result(self):
        data = self.get_items()
        keys = self.by_key(data["items"])
        self.assertEqual(keys[("job", "1" * 32)]["metric"]["value"], 1.0)
        self.assertEqual(keys[("neural", CNN)]["metric"]["value"], 0.96)
        calls = []
        original = experiment_log._read_json

        def counting(path):
            calls.append(path)
            return original(path)

        with patch.object(experiment_log, "_read_json", side_effect=counting):
            self.get_items()
        self.assertFalse(any(path.name in ("report.json", "result.json") for path in calls))
        # Unchanged heavy files were served from the bounded compact-summary cache.
        self.assertLessEqual(len(experiment_log._CACHE), experiment_log._CACHE_LIMIT)
        # Changing a cached file (size/mtime) invalidates its summary.
        report_path = self.store / "jobs" / ("1" * 32) / "report.json"
        report = json.loads(report_path.read_text(encoding="utf8"))
        report["scores"]["f1"] = 0.42
        report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
        data = self.get_items()
        self.assertEqual(self.by_key(data["items"])[("job", "1" * 32)]["metric"]["value"], 0.42)

    def test_summary_lru_is_thread_safe_and_bounded(self):
        folder = self.root / "summaries"
        folder.mkdir()
        paths = []
        for index in range(40):
            path = folder / f"{index}.json"
            path.write_text(json.dumps({"scores": {"accuracy": index / 100}}), encoding="utf8")
            paths.append(path)
        experiment_log._CACHE.clear()
        calls, guard = [], Lock()

        def builder(path):
            with guard:
                calls.append(path.name)
            return {"scores": {"accuracy": json.loads(path.read_text(encoding="utf8"))["scores"]["accuracy"]}}

        def worker(index):
            return experiment_log._summary("thread-test", paths[index % len(paths)], builder)

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(worker, range(400)))
        self.assertTrue(all(result is not None for result in results))
        # Every key is computed once even when many FastAPI threads hit the same files.
        self.assertEqual(len(calls), len(paths))
        cached = experiment_log._summary("thread-test", paths[-1], builder)
        self.assertEqual(cached["scores"]["accuracy"], 0.39)
        self.assertEqual(len(calls), len(paths))
        # Bounded LRU evicts old keys when more distinct files arrive.
        for index in range(40, 180):
            path = folder / f"{index}.json"
            path.write_text(json.dumps({"scores": {"accuracy": index / 100}}), encoding="utf8")
            self.assertEqual(experiment_log._summary("thread-test", path, builder)
                             ["scores"]["accuracy"], index / 100)
        self.assertEqual(len(experiment_log._CACHE), experiment_log._CACHE_LIMIT)

    def test_read_only_listing_does_not_modify_storage_or_load_weights(self):
        before = {path.relative_to(self.store): path.read_bytes()
                  for path in self.store.rglob("*") if path.is_file()}
        self.get_items()
        self.client.get("/api/experiments/job/" + "1" * 32)
        after = {path.relative_to(self.store): path.read_bytes()
                 for path in self.store.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        # The deliberately invalid .joblib/checkpoint bytes were never deserialized.
        self.assertEqual((self.store / "jobs" / ("1" * 32) / "model.joblib").read_bytes(),
                         b"not-a-joblib")


if __name__ == "__main__":
    unittest.main()
