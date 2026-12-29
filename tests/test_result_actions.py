import json
import shutil
import tempfile
import unittest
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

if find_spec("fastapi") is None:  # .venv-ml has no FastAPI.
    FastAPI = TestClient = studio = result_actions = split_id = None
else:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import app as studio
    from backend import result_actions
    from backend.split_identity import split_id

HASH_A = "a" * 64
HASH_B = "b" * 64
DATASET = "d" * 32 + ".csv"


def table_config(**changes):
    base = dict(
        version=2, algorithm="table", dataset=DATASET, task="classification",
        target="churn", features=["age", "months"], categorical=[],
        impute="median", category_impute="most_frequent", scale=True,
        interactions=False, top_k=0, estimator="tree", comparison=None,
        tuning=None, depth=5, test=20, seed=42,
    )
    base.update(changes)
    return base


def classic_config(**changes):
    base = dict(
        algorithm="tree", dataset="iris", x="petal length", y="petal width",
        target="species", k=5, metric="euclidean", scale=True, test=20,
        depth=3, leaf=1, criterion="gini", rate=0.1, steps=25,
    )
    base.update(changes)
    return base


def classification_scores(accuracy=0.9, f1=0.88, total=10, **extra):
    return dict(accuracy=accuracy, f1=f1, correct=9, total=total,
                train_accuracy=1.0) | extra


def regression_scores(r2=0.8, mae=0.1, rmse=0.2, total=10):
    return dict(r2=r2, mae=mae, rmse=rmse, total=total)


class FakeWorker:
    def __init__(self, store):
        self.store = store
        self.predict_calls = []

    def __call__(self, op, **kwargs):
        if op == "predict":
            self.predict_calls.append(kwargs)
            (self.store / (kwargs["file"] + ".xlsx")).write_bytes(b"fake-xlsx")
            return None
        raise AssertionError(f"unexpected operation: {op}")


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class SplitIdTests(unittest.TestCase):
    def test_table_split_identity_is_deterministic_and_sensitive(self):
        cfg = table_config()
        base = split_id(cfg, HASH_A)
        self.assertEqual(base, split_id(table_config(), HASH_A))
        self.assertNotEqual(base, split_id(cfg, HASH_B))
        self.assertNotEqual(base, split_id(table_config(seed=7), HASH_A))
        self.assertNotEqual(base, split_id(table_config(test=30), HASH_A))
        self.assertNotEqual(base, split_id(table_config(target="y"), HASH_A))
        self.assertNotEqual(base, split_id(table_config(task="regression"), HASH_A))
        self.assertNotEqual(base, split_id(classic_config(), HASH_A))
        self.assertEqual(base, split_id(
            table_config(estimator="forest", features=["age"]), HASH_A))
        with self.assertRaises(ValueError):
            split_id(dict(cfg, version=1), HASH_A)

    def test_classic_split_identity_groups(self):
        tree = classic_config()
        knn = classic_config(algorithm="knn", k=7)
        self.assertEqual(split_id(tree, HASH_A), split_id(knn, HASH_A))
        self.assertNotEqual(split_id(tree, HASH_A),
                            split_id(classic_config(x="other"), HASH_A))
        self.assertNotEqual(split_id(tree, HASH_A),
                            split_id(classic_config(y="other"), HASH_A))
        linear = classic_config(algorithm="linear", y="")
        gd = classic_config(algorithm="gd", y="", rate=0.2)
        self.assertEqual(split_id(linear, HASH_A), split_id(gd, HASH_A))
        self.assertNotEqual(split_id(linear, HASH_A), split_id(tree, HASH_A))
        self.assertNotEqual(split_id(linear, HASH_A), split_id(linear, HASH_B))


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class ResultActionsTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name)
        patcher = patch.object(studio, "STORE", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        with closing(studio.db()) as con, con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS library("
                "kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
        runs_patcher = patch.object(studio.neural, "runs", None)
        runs_patcher.start()
        self.addCleanup(runs_patcher.stop)
        self.api = FastAPI()
        result_actions.register(self.api)
        self.client = TestClient(self.api)

    def add_model(self, config=None, scores=None, model_id=None, **extra):
        model_id = model_id or uuid4().hex
        record = dict(
            id=model_id, date="2026-12-27T10:00:00",
            config=table_config() if config is None else config,
            scores=classification_scores() if scores is None else scores,
        )
        record.update(extra)
        studio.record("model", record)
        return model_id

    def add_joblib(self, model_id, content=b"fake-weights"):
        path = self.store / f"{model_id}.joblib"
        path.write_bytes(content)
        return path

    def add_dataset(self, dataset_id=DATASET, content=b"age,months,churn\n1,2,no\n"):
        path = self.store / dataset_id
        path.write_bytes(content)
        studio.record("dataset", dict(
            id=dataset_id, name="clients.csv", columns=["age", "months", "churn"]))
        return path

    def add_job(self, job_id, status, config=None):
        folder = self.store / "jobs" / job_id
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps({
            "id": job_id, "date": "2026-12-27T11:00:00", "status": status,
            "config": config or table_config(
                tuning=dict(metric="f1", method="grid", trials=2, timeout=60, folds=3)),
            "trials": [], "total": 2,
        }, ensure_ascii=False), encoding="utf8")
        (folder / "model.joblib").write_bytes(b"job-weights")
        return folder

    def model_body(self, model_id):
        with closing(studio.db()) as con:
            row = con.execute(
                "SELECT body FROM library WHERE kind='model' AND id=?",
                (model_id,)).fetchone()
        return json.loads(row[0])


class CompareModelsTests(ResultActionsTestCase):
    def compare(self, left, right):
        return self.client.get(f"/api/models/{left}/compare/{right}")

    def test_compatible_table_models_compare_without_loading_weights(self):
        left_cfg = table_config(estimator="tree", features=["age"])
        right_cfg = table_config(estimator="forest", features=["age", "months"])
        stored = split_id(left_cfg, HASH_A)
        left = self.add_model(
            left_cfg, classification_scores(.91, .90), data_hash=HASH_A,
            split_id=stored)
        right = self.add_model(
            right_cfg, classification_scores(.81, .80), data_hash=HASH_A,
            split_id=stored)
        self.add_joblib(left, b"not a real joblib")
        self.add_joblib(right, b"corrupted")
        response = self.compare(left, right)
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload["compatible"], payload)
        self.assertEqual(payload["reasons"], [])
        self.assertEqual([item["key"] for item in payload["metrics"]],
                         ["accuracy", "f1"])
        self.assertEqual(payload["metrics"][0]["left"], .91)
        self.assertEqual(payload["metrics"][0]["right"], .81)
        self.assertEqual(payload["metrics"][1]["left"], .90)
        self.assertTrue(all(item["label"] for item in payload["metrics"]))

    def test_contradictory_split_id_and_missing_proofs_are_rejected(self):
        left = self.add_model(
            table_config(), data_hash=HASH_A,
            split_id=split_id(table_config(), HASH_A))

        def assert_rejected(other, fragment):
            response = self.compare(left, other)
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
            self.assertFalse(payload["compatible"], payload)
            self.assertEqual(payload["metrics"], [])
            self.assertTrue(any(fragment in reason for reason in payload["reasons"]),
                            payload["reasons"])

        assert_rejected(self.add_model(table_config()), "data_hash")
        assert_rejected(self.add_model(table_config(), data_hash=HASH_B), "data_hash")
        assert_rejected(self.add_model(
            table_config(dataset="e" * 32 + ".csv"), data_hash=HASH_A),
            "Версии данных")
        assert_rejected(self.add_model(
            table_config(target="other"), data_hash=HASH_A), "Целевые столбцы")
        assert_rejected(self.add_model(table_config(seed=7), data_hash=HASH_A), "Seed")
        assert_rejected(self.add_model(table_config(test=30), data_hash=HASH_A),
                        "Доли тестовой")
        assert_rejected(self.add_model(
            table_config(), classification_scores(total=11), data_hash=HASH_A),
            "Размер тестовой")
        assert_rejected(self.add_model(
            table_config(task="regression"), regression_scores(), data_hash=HASH_A),
            "Задачи")
        assert_rejected(self.add_model(
            table_config(), {"accuracy": .9, "total": 10}, data_hash=HASH_A),
            "отсутствует f1")
        assert_rejected(self.add_model(
            table_config(comparison=dict(metric="mae", folds=3)),
            data_hash=HASH_A), "не подходит задаче")
        assert_rejected(self.add_model(
            table_config(), data_hash=HASH_A, split_id="forged"), "противоречит")
        assert_rejected(self.add_model(
            table_config(), data_hash=HASH_A,
            split_id=split_id(table_config(), HASH_A) + "x"), "противоречит")
        # Equal stored ids still contradict the configuration when they are wrong.
        forged = "f" * 64
        left_forged = self.add_model(
            table_config(), data_hash=HASH_A, split_id=forged)
        right_forged = self.add_model(
            table_config(), data_hash=HASH_A, split_id=forged)
        response = self.compare(left_forged, right_forged)
        self.assertFalse(response.json()["compatible"])
        self.assertTrue(any("противоречит" in reason
                            for reason in response.json()["reasons"]))
        classic = self.add_model(classic_config(), data_hash=HASH_A)
        assert_rejected(classic, "табличную и классическую")

    def test_classic_comparison_requires_same_group_and_data_hash(self):
        tree_cfg = classic_config()
        stored = split_id(tree_cfg, HASH_A)
        tree = self.add_model(tree_cfg, data_hash=HASH_A, split_id=stored)
        knn = self.add_model(classic_config(algorithm="knn", k=7),
                             data_hash=HASH_A, split_id=stored)
        third = self.add_model(classic_config(depth=8), data_hash=HASH_A)
        for other in (knn, third):
            response = self.compare(tree, other)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["compatible"], response.json())

        other_x = self.add_model(classic_config(x="other"), data_hash=HASH_A)
        response = self.compare(tree, other_x)
        self.assertFalse(response.json()["compatible"])
        self.assertTrue(any("Признаки x" in reason for reason in response.json()["reasons"]))

        no_hash = self.add_model(classic_config(depth=9))
        response = self.compare(tree, no_hash)
        self.assertFalse(response.json()["compatible"])
        self.assertTrue(any("data_hash" in reason for reason in response.json()["reasons"]))

        linear = self.add_model(classic_config(algorithm="linear", y=""),
                                regression_scores(), data_hash=HASH_A)
        gd = self.add_model(classic_config(algorithm="gd", y="", rate=.2),
                            regression_scores(.7, .2, .3), data_hash=HASH_A)
        response = self.compare(linear, gd)
        self.assertTrue(response.json()["compatible"], response.json())
        self.assertEqual([item["key"] for item in response.json()["metrics"]],
                         ["r2", "mae", "rmse"])
        table = self.add_model(table_config(), data_hash=HASH_A)
        self.assertFalse(self.compare(linear, table).json()["compatible"])

    def test_compare_validates_uuids_and_missing_models(self):
        model = self.add_model(table_config(), data_hash=HASH_A)
        self.assertEqual(self.compare("not-a-uuid", model).status_code, 422)
        self.assertEqual(self.compare(model, "not-a-uuid").status_code, 422)
        self.assertEqual(self.compare(uuid4().hex, model).status_code, 404)
        self.assertEqual(self.compare(model, uuid4().hex).status_code, 404)
        self.assertTrue(self.compare(model, model).json()["compatible"])


class ModelActionsTests(ResultActionsTestCase):
    def test_rename_preserves_all_metadata_and_other_models(self):
        cfg = table_config()
        model = self.add_model(
            cfg, data_hash=HASH_A, task_id="task-1", split_id=split_id(cfg, HASH_A))
        other = self.add_model(table_config(seed=7), data_hash=HASH_B)
        before = self.model_body(model)
        other_before = self.model_body(other)
        response = self.client.patch(
            f"/api/models/{model}", json={"name": "  Отток · декабрь  "})
        self.assertEqual(response.status_code, 200, response.text)
        renamed = response.json()
        self.assertEqual(renamed["name"], "Отток · декабрь")
        for key in ("id", "date", "config", "scores", "data_hash", "task_id", "split_id"):
            self.assertEqual(renamed[key], before[key])
        self.assertEqual(self.model_body(model)["name"], "Отток · декабрь")
        self.assertEqual(self.model_body(other), other_before)
        for payload in ({"name": ""}, {"name": "   "}, {"name": "x" * 201},
                        {"name": "bad\nname"}):
            failed = self.client.patch(f"/api/models/{model}", json=payload)
            self.assertEqual(failed.status_code, 422, failed.text)
        self.assertEqual(self.model_body(model), renamed)
        self.assertEqual(self.client.patch(
            "/api/models/not-a-uuid", json={"name": "ok"}).status_code, 422)
        self.assertEqual(self.client.patch(
            f"/api/models/{uuid4().hex}", json={"name": "ok"}).status_code, 404)

    def test_rename_db_failure_leaves_record_unchanged(self):
        model = self.add_model(table_config(), data_hash=HASH_A)
        before = self.model_body(model)
        with patch.object(studio, "db", side_effect=RuntimeError("db locked")):
            response = self.client.patch(f"/api/models/{model}", json={"name": "new"})
        self.assertEqual(response.status_code, 500, response.text)
        self.assertEqual(self.model_body(model), before)

    def test_delete_only_selected_model_and_its_file(self):
        dataset = self.add_dataset()
        job_id, neural_id = uuid4().hex, uuid4().hex
        job_folder = self.add_job(job_id, "complete")
        job_report = (job_folder / "status.json").read_bytes()
        neural_folder = self.store / "neural" / neural_id
        neural_folder.mkdir(parents=True)
        (neural_folder / "config.json").write_text("{}", encoding="utf8")
        model = self.add_model(task_id="task-1", data_hash=HASH_A)
        sibling = self.add_model(task_id="task-1", data_hash=HASH_A)
        model_file = self.add_joblib(model, b"target-weights")
        sibling_file = self.add_joblib(sibling, b"sibling-weights")

        for url, expected in (
                (f"/api/models/{model}", 422),
                (f"/api/models/{model}?confirm={uuid4().hex}", 409),
                (f"/api/models/{model}?confirm=not-a-uuid", 422)):
            response = self.client.delete(url)
            self.assertEqual(response.status_code, expected, response.text)
            self.assertTrue(model_file.is_file())
            self.assertIn(model, {item["id"] for item in studio.records("model")})

        response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"deleted": model})
        remaining = {item["id"] for item in studio.records("model")}
        self.assertNotIn(model, remaining)
        self.assertIn(sibling, remaining)
        self.assertFalse(model_file.exists())
        self.assertEqual(sibling_file.read_bytes(), b"sibling-weights")
        self.assertTrue(dataset.is_file())
        self.assertTrue(any(item["id"] == DATASET for item in studio.records("dataset")))
        self.assertEqual((job_folder / "status.json").read_bytes(), job_report)
        self.assertEqual((job_folder / "model.joblib").read_bytes(), b"job-weights")
        self.assertEqual((neural_folder / "config.json").read_text(encoding="utf8"), "{}")
        self.assertEqual(self.client.delete(
            f"/api/models/{model}?confirm={model}").status_code, 404)

    def test_delete_db_or_file_failure_preserves_model_and_artifact(self):
        model = self.add_model(table_config(), data_hash=HASH_A)
        model_file = self.add_joblib(model, b"weights")
        before = self.model_body(model)
        with patch.object(studio, "db", side_effect=RuntimeError("db down")):
            response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 500, response.text)
        self.assertEqual(self.model_body(model), before)
        self.assertEqual(model_file.read_bytes(), b"weights")

        real_unlink = Path.unlink

        def fail_model_unlink(path, *args, **kwargs):
            if path == model_file:
                raise PermissionError("file is locked")
            return real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_model_unlink):
            response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 500, response.text)
        self.assertEqual(self.model_body(model), before)
        self.assertEqual(model_file.read_bytes(), b"weights")
        self.assertEqual(list(self.store.glob("*.bak")), [])

        with patch("backend.result_actions.shutil.copy2", side_effect=OSError("disk")), \
                patch("backend.result_actions.os.link", side_effect=OSError("disk")):
            response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 500, response.text)
        self.assertEqual(self.model_body(model), before)
        self.assertEqual(model_file.read_bytes(), b"weights")

    def test_delete_refuses_active_foreign_and_referenced_objects(self):
        model = self.add_model(table_config(), data_hash=HASH_A)
        model_file = self.add_joblib(model, b"weights")
        model_folder = self.add_job(model, "running")
        response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 409, response.text)
        self.assertTrue(model_file.is_file())
        self.assertTrue((model_folder / "status.json").is_file())
        shutil.rmtree(model_folder)

        neural_folder = self.store / "neural" / model
        neural_folder.mkdir(parents=True)
        (neural_folder / "status.json").write_text(
            json.dumps({"status": "testing"}), encoding="utf8")
        response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 409, response.text)
        self.assertTrue((neural_folder / "status.json").is_file())
        shutil.rmtree(neural_folder)

        foreign_id = uuid4().hex
        foreign_folder = self.store / "neural" / foreign_id
        foreign_folder.mkdir(parents=True)
        (foreign_folder / "config.json").write_text("{}", encoding="utf8")
        response = self.client.delete(
            f"/api/models/{foreign_id}?confirm={foreign_id}")
        self.assertEqual(response.status_code, 404, response.text)
        self.assertTrue((foreign_folder / "config.json").is_file())

        studio.record("task", {"id": uuid4().hex, "model_id": model})
        response = self.client.delete(f"/api/models/{model}?confirm={model}")
        self.assertEqual(response.status_code, 409, response.text)
        self.assertTrue(model_file.is_file())

    def test_remaining_model_still_predicts_after_sibling_delete(self):
        worker = FakeWorker(self.store)
        remaining = self.add_model(table_config(), data_hash=HASH_A)
        deleted = self.add_model(table_config(seed=7), data_hash=HASH_B)
        self.add_joblib(remaining, b"remaining")
        self.add_joblib(deleted, b"deleted")
        with patch.object(studio, "compute", worker):
            removed = self.client.delete(f"/api/models/{deleted}?confirm={deleted}")
            self.assertEqual(removed.status_code, 200, removed.text)
            studio_client = TestClient(studio.app)
            predicted = studio_client.post(
                f"/api/predict/{remaining}",
                files={"file": ("new.csv", b"age,months\n1,2\n", "text/csv")})
            self.assertEqual(predicted.status_code, 200, predicted.text)
            self.assertEqual(predicted.content, b"fake-xlsx")
            gone = studio_client.post(
                f"/api/predict/{deleted}",
                files={"file": ("new.csv", b"age,months\n1,2\n", "text/csv")})
            self.assertEqual(gone.status_code, 404, gone.text)
        self.assertEqual([call["model"] for call in worker.predict_calls], [remaining])
