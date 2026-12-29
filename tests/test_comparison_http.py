import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from uuid import uuid4

if find_spec("fastapi") is None:  # .venv-ml has no FastAPI.
    HTTPException = TestClient = studio = None
else:
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    from backend import app as studio


def body(**changes):
    return dict(version=2, algorithm="table", dataset="iris", task="classification",
                target="species", features=["sepal length (cm)"], categorical=[],
                impute="median", category_impute="most_frequent", scale=True,
                estimator="linear", comparison={"metric": "f1", "folds": 3},
                depth=5, test=20, seed=42) | changes


class FakeWorker:
    def __init__(self, store):
        self.store = store
        self.pending = {}
        self.reports = {}
        self.save_calls = 0
        self.train_calls = 0
        self.predict_calls = []
        self.delay = 0

    def prepare(self, config_body, winner, score, run_id=None):
        run_id = run_id or uuid4().hex
        cfg = studio.TableConfig(**config_body).model_dump()
        scores = dict(accuracy=score, f1=score, correct=8, total=10, train_accuracy=score)
        report = dict(run_id=run_id, scores=scores, preview=[],
                      comparison=dict(winner=winner, ranking=[dict(estimator=winner, mean=score)]))
        self.pending[run_id] = dict(config=cfg, report=report, winner=winner, scores=scores)
        return run_id, cfg, report

    def __call__(self, op, **kwargs):
        if op == "save_comparison":
            self.save_calls += 1
            run_id = kwargs.get("run_id")
            entry = self.pending.get(run_id)
            if entry is None or entry["config"] != kwargs.get("config"):
                raise HTTPException(422, "Этот запуск больше не в памяти. Выполните сравнение ещё раз.")
            if self.delay:
                time.sleep(self.delay)
            key = kwargs["save"]
            self.reports[key] = entry["report"]
            (self.store / (key + ".joblib")).write_text("fake-artifact", encoding="utf8")
            return dict(scores=entry["scores"], winner=entry["winner"])
        if op == "train":
            self.train_calls += 1
            raise HTTPException(500, "Обучение не должно вызываться при сохранении сравнения.")
        if op == "report":
            return self.reports[kwargs["model"]]
        if op == "predict":
            self.predict_calls.append(kwargs)
            (self.store / (kwargs["file"] + ".xlsx")).write_bytes(b"fake-xlsx")
            return None
        raise AssertionError(f"unexpected operation: {op}")


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class ComparisonSaveHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name)
        patcher = patch.object(studio, "STORE", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        with closing(studio.db()) as con, con:
            con.execute("CREATE TABLE IF NOT EXISTS library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
        self.worker = FakeWorker(self.store)
        compute_patcher = patch.object(studio, "compute", self.worker)
        compute_patcher.start()
        self.addCleanup(compute_patcher.stop)
        self.client = TestClient(studio.app)

    def save(self, config, run_id=None):
        url = "/api/save" + (f"?run_id={run_id}" if run_id else "")
        return self.client.post(url, json=config)

    def test_two_runs_repeat_config_guard_report_predict_and_metadata(self):
        body_a = body(estimator="linear", depth=4, seed=1)
        body_b = body(estimator="tree", depth=7, seed=2, comparison={"metric": "accuracy", "folds": 5})
        run_a, cfg_a, report_a = self.worker.prepare(body_a, "forest", .91)
        run_b, cfg_b, report_b = self.worker.prepare(body_b, "linear", .73)

        response_a = self.save(body_a, run_a)
        self.assertEqual(response_a.status_code, 200, response_a.text)
        model_a = response_a.json()
        self.assertEqual(model_a["config"], {**cfg_a, "estimator": "forest"})
        self.assertEqual(model_a["run_id"], run_a)
        self.assertEqual(model_a["original_estimator"], "linear")
        self.assertEqual(model_a["scores"], report_a["scores"])
        response_b = self.save(body_b, run_b)
        self.assertEqual(response_b.status_code, 200, response_b.text)
        model_b = response_b.json()
        self.assertNotEqual(model_a["id"], model_b["id"])
        self.assertEqual(model_b["config"], {**cfg_b, "estimator": "linear"})
        self.assertEqual(model_b["run_id"], run_b)
        self.assertEqual(model_b["original_estimator"], "tree")
        self.assertEqual(model_b["scores"], report_b["scores"])
        self.assertEqual(self.worker.save_calls, 2)
        records = studio.records("model")
        self.assertEqual({item["run_id"] for item in records}, {run_a, run_b})
        self.assertEqual(sorted(path.name for path in self.store.glob("*.joblib")),
                         sorted(model["id"] + ".joblib" for model in (model_a, model_b)))

        # A repeated request carries the original estimator, not the saved winner.
        repeat = self.save(body_a, run_a)
        self.assertEqual(repeat.status_code, 200, repeat.text)
        self.assertEqual(repeat.json(), model_a)
        repeat_saved = self.save({**body_a, "estimator": "forest"}, run_a)
        self.assertEqual(repeat_saved.status_code, 200, repeat_saved.text)
        self.assertEqual(repeat_saved.json(), model_a)
        self.assertEqual(self.worker.save_calls, 2)
        self.assertEqual(len(studio.records("model")), 2)
        for changed in ({**body_a, "depth": 9},
                        {**body_a, "comparison": {"metric": "accuracy", "folds": 5}}):
            conflict = self.save(changed, run_a)
            self.assertEqual(conflict.status_code, 409, conflict.text)
            self.assertIn("Конфигурация не совпадает", conflict.json()["detail"])
        foreign = self.save({**body_a, "estimator": "boost"}, run_a)
        self.assertEqual(foreign.status_code, 409, foreign.text)
        self.assertIn("Алгоритм не совпадает", foreign.json()["detail"])
        self.assertEqual(self.worker.save_calls, 2)
        self.assertEqual(len(studio.records("model")), 2)

        report_response = self.client.get(f"/api/report/{model_a['id']}")
        self.assertEqual(report_response.status_code, 200, report_response.text)
        self.assertEqual(report_response.json(), report_a)
        report_response = self.client.get(f"/api/report/{model_b['id']}")
        self.assertEqual(report_response.status_code, 200, report_response.text)
        self.assertEqual(report_response.json(), report_b)
        for model in (model_a, model_b):
            prediction = self.client.post(
                f"/api/predict/{model['id']}",
                files={"file": ("new.csv", b"sepal length (cm)\n5.1\n", "text/csv")})
            self.assertEqual(prediction.status_code, 200, prediction.text)
            self.assertEqual(prediction.content, b"fake-xlsx")
        self.assertEqual([call["model"] for call in self.worker.predict_calls],
                         [model_a["id"], model_b["id"]])

    def test_duplicate_after_restart_and_honest_missing_run(self):
        config = body(estimator="linear", depth=3)
        run_id, _, report = self.worker.prepare(config, "boost", .8)
        first = self.save(config, run_id)
        self.assertEqual(first.status_code, 200, first.text)
        existing = first.json()
        self.worker.pending.clear()  # Worker memory is gone after a restart.
        repeat = self.save(config, run_id)
        self.assertEqual(repeat.status_code, 200, repeat.text)
        self.assertEqual(repeat.json(), existing)
        self.assertEqual(self.worker.save_calls, 1)
        self.assertEqual(len(studio.records("model")), 1)

        missing_run, _, _ = self.worker.prepare(body(depth=8), "tree", .5)
        self.worker.pending.clear()
        for query in (missing_run, None):
            failed = self.save(body(depth=8) if query else config, query)
            self.assertEqual(failed.status_code, 422, failed.text)
            self.assertIn("памят", failed.json()["detail"])
        self.assertEqual(self.worker.train_calls, 0)
        self.assertEqual(len(studio.records("model")), 1)
        self.assertEqual(len(list(self.store.glob("*.joblib"))), 1)

    def test_record_failure_cleans_archive_and_retry_does_not_train(self):
        config = body(estimator="linear", depth=3, seed=21)
        run_id, _, _ = self.worker.prepare(config, "forest", .84)
        real_record = studio.record
        attempts = []

        def fail_once(kind, obj):
            if not attempts:
                attempts.append(obj["id"])
                raise RuntimeError("database is locked")
            return real_record(kind, obj)

        with patch.object(studio, "record", side_effect=fail_once):
            failed = TestClient(studio.app, raise_server_exceptions=False).post(
                f"/api/save?run_id={run_id}", json=config)
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(studio.records("model"), [])
        self.assertEqual(list(self.store.glob("*.joblib")), [])
        self.assertEqual(self.worker.save_calls, 1)
        repeated = self.save(config, run_id)
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertEqual(repeated.json()["original_estimator"], "linear")
        self.assertEqual(self.worker.save_calls, 2)
        self.assertEqual(self.worker.train_calls, 0)
        self.assertEqual(len(studio.records("model")), 1)
        self.assertEqual(len(list(self.store.glob("*.joblib"))), 1)

    def test_concurrent_http_saves_create_one_archive(self):
        self.worker.delay = .15
        config = body(estimator="linear", depth=5, seed=11)
        run_id, _, _ = self.worker.prepare(config, "boost", .88)
        barrier = Barrier(2)

        def send(_):
            barrier.wait()
            client = TestClient(studio.app)
            return client.post(f"/api/save?run_id={run_id}", json=config)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(send, range(2)))
        for response in responses:
            self.assertEqual(response.status_code, 200, response.text)
        payloads = [response.json() for response in responses]
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[0]["run_id"], run_id)
        self.assertEqual(self.worker.save_calls, 1)
        self.assertEqual(len(studio.records("model")), 1)
        self.assertEqual(len(list(self.store.glob("*.joblib"))), 1)

    def test_old_record_without_run_id_still_opens_and_predicts(self):
        old_id = uuid4().hex
        old_config = studio.TableConfig(**body(estimator="linear")).model_dump()
        old_config["estimator"] = "forest"
        old_report = dict(run_id=uuid4().hex, scores=dict(accuracy=.6), preview=[],
                          comparison=dict(winner="forest", ranking=[]))
        studio.record("model", dict(id=old_id, date="2025-01-01T00:00:00",
                                    config=old_config, scores=old_report["scores"]))
        self.worker.reports[old_id] = old_report
        self.assertNotIn("run_id", studio.records("model")[0])
        response = self.client.get(f"/api/report/{old_id}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), old_report)
        prediction = self.client.post(
            f"/api/predict/{old_id}",
            files={"file": ("old.csv", b"sepal length (cm)\n5.1\n", "text/csv")})
        self.assertEqual(prediction.status_code, 200, prediction.text)
        self.assertEqual(prediction.content, b"fake-xlsx")
        self.assertEqual(self.worker.predict_calls[-1]["model"], old_id)

        config = body(estimator="linear", depth=3, seed=12)
        run_id, cfg, report = self.worker.prepare(config, "tree", .7)
        created = self.save(config, run_id)
        self.assertEqual(created.status_code, 200, created.text)
        self.assertEqual(created.json()["config"], {**cfg, "estimator": "tree"})
        self.assertEqual(created.json()["run_id"], run_id)
        self.assertEqual(len(studio.records("model")), 2)