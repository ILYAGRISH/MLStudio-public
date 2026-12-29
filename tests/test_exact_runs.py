import hashlib
import json
import tempfile
import tracemalloc
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from backend import practice, worker


def table_config(dataset="sample.csv", **overrides):
    return dict(version=2, algorithm="table", dataset=dataset, task="regression",
                features=["x", "group"], categorical=["group"], target="y", seed=42,
                test=20, estimator="linear", depth=4, scale=True, impute="mean",
                category_impute="most_frequent", comparison=None, tuning=None,
                interactions=False, top_k=0) | overrides


def classic_config(dataset="sample.csv", **overrides):
    return dict(dataset=dataset, algorithm="tree", x="x", y="y", target="target",
                k=5, metric="euclidean", scale=True, test=20, depth=3, leaf=1,
                criterion="gini", rate=0.1, steps=25) | overrides


def sample():
    x = np.arange(60, dtype=float)
    return pd.DataFrame({"x": x, "y": 3 * x + 2,
                         "group": ["a", "b", None] * 20,
                         "target": ["low" if value < 30 else "high" for value in x]})


def expected_split_id(config, data_hash):
    algorithm = config["algorithm"]
    if algorithm == "table":
        identity = {
            "schema": "result-actions-split-v1", "procedure": "practice.split_table.v1",
            "dataset": config["dataset"], "data_hash": data_hash,
            "task": config["task"], "target": config["target"],
            "test": config["test"], "seed": config["seed"],
        }
    elif algorithm in ("knn", "tree"):
        identity = {
            "schema": "result-actions-split-v1", "procedure": "classic.classification.v1",
            "dataset": config["dataset"], "data_hash": data_hash, "task": "classification",
            "target": config["target"], "test": config["test"], "seed": 42,
            "x": config["x"], "y": config["y"],
        }
    else:
        identity = {
            "schema": "result-actions-split-v1", "procedure": "classic.regression.v1",
            "dataset": config["dataset"], "data_hash": data_hash, "task": "regression",
            "target": config["target"], "test": config["test"], "seed": 42,
            "x": config["x"],
        }
    payload = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


class ExactRunWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name)
        patcher = patch.object(worker, "STORE", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = sample()
        self.data.to_csv(self.store / "sample.csv", index=False)
        self.reset_caches()

    def reset_caches(self):
        worker.pending_comparisons.clear()
        worker.pending_classic.clear()
        worker.pending_table = OrderedDict()

    def test_plain_table_exact_run_report_save_predict_and_explain(self):
        cfg = table_config()
        run_id = "a" * 32
        report = worker.train(dict(config=cfg, run_id=run_id))
        self.assertEqual(report["run_id"], run_id)
        expected_hash = practice.table_hash(self.data)
        self.assertEqual(report["data_hash"], expected_hash)
        self.assertEqual(report["split_id"], expected_split_id(cfg, expected_hash))
        state = worker.run(dict(op="get_run", run_id=run_id))
        self.assertEqual(state, dict(run_id=run_id, config=cfg, report=report))
        row = report["preview"][0]["row"]
        explanation = worker.explain(dict(row=row, run_id=run_id))
        self.assertIn("factors", explanation)
        with patch.object(practice, "evaluate_table") as evaluate, \
                patch.object(practice, "compare_table") as compare, \
                patch.object(worker, "train_table") as train_table:
            saved = worker.save_run(dict(config=cfg, run_id=run_id, save="plain", meta=True))
            evaluate.assert_not_called()
            compare.assert_not_called()
            train_table.assert_not_called()
        self.assertEqual(saved["scores"], report["scores"])
        self.assertEqual(saved["data_hash"], expected_hash)
        self.assertEqual(saved["split_id"], report["split_id"])
        artifact = joblib.load(self.store / "plain.joblib")
        self.assertEqual(artifact["report"], report)
        self.assertEqual(artifact["config"], cfg)
        self.assertEqual(worker.run(dict(op="report", model="plain")), report)
        self.data[["group", "x"]].to_csv(self.store / "new.csv", index=False)
        worker.run(dict(op="predict", model="plain", file="new.csv"))
        predicted = pd.read_excel(self.store / "new.csv.xlsx")
        self.assertEqual(len(predicted), len(self.data))
        self.assertIn("Прогноз: y", predicted.columns)

    def test_classic_exact_run_save_predict_errors_query_and_report(self):
        cfg = classic_config()
        run_id = "b" * 32
        report = worker.train(dict(config=cfg, run_id=run_id))
        self.assertEqual(report["run_id"], run_id)
        expected_hash = practice.table_hash(self.data)
        self.assertEqual(report["data_hash"], expected_hash)
        self.assertEqual(report["split_id"], expected_split_id(cfg, expected_hash))
        self.assertEqual(worker.run(dict(op="get_run", run_id=run_id)),
                         dict(run_id=run_id, config=cfg, report=report))
        with patch.object(worker, "fit") as fit, patch.object(worker, "fit_line") as fit_line:
            saved = worker.save_run(dict(config=cfg, run_id=run_id, save="classic"))
            fit.assert_not_called()
            fit_line.assert_not_called()
        self.assertEqual(saved["scores"], report["scores"])
        self.assertEqual(saved["data_hash"], expected_hash)
        artifact = joblib.load(self.store / "classic.joblib")
        self.assertEqual(artifact["report"], report)
        self.assertEqual(artifact["config"], cfg)
        self.assertEqual(worker.run(dict(op="report", model="classic")), report)
        new = self.data[["x", "y"]].head(5).copy()
        new.to_csv(self.store / "new-classic.csv", index=False)
        worker.run(dict(op="predict", model="classic", file="new-classic.csv"))
        self.assertTrue((self.store / "new-classic.csv.xlsx").is_file())
        # Missing and non-numeric columns are named explicitly.
        self.data[["x"]].head(5).to_csv(self.store / "missing.csv", index=False)
        with self.assertRaises(ValueError) as missing:
            worker.run(dict(op="predict", model="classic", file="missing.csv"))
        self.assertIn("y", str(missing.exception))
        bad = self.data[["x", "y"]].head(5).copy()
        bad["y"] = ["not-a-number", 1, 2, 3, 4]
        bad.to_csv(self.store / "bad.csv", index=False)
        with self.assertRaises(ValueError) as invalid:
            worker.run(dict(op="predict", model="classic", file="bad.csv"))
        self.assertIn("y", str(invalid.exception))
        nan_frame = self.data[["x", "y"]].head(5).copy()
        nan_frame.loc[1, "x"] = np.nan
        nan_frame.to_csv(self.store / "nan.csv", index=False)
        with self.assertRaises(ValueError) as nonfinite:
            worker.run(dict(op="predict", model="classic", file="nan.csv"))
        self.assertIn("x", str(nonfinite.exception))

        # k-NN query by run_id and saved model_id works without fitting.
        knn_cfg = classic_config(algorithm="knn", k=3, scale=False)
        knn_run = "c" * 32
        knn_report = worker.train(dict(config=knn_cfg, run_id=knn_run))
        self.assertIsInstance(knn_report["neighbors"] if "neighbors" in knn_report else None, type(None))
        point = [5.0, 17.0]
        with patch.object(worker, "fit") as fit, patch.object(worker, "fit_line") as fit_line:
            by_run = worker.run(dict(op="query", run_id=knn_run, point=point, config=knn_cfg))
            worker.save_run(dict(config=knn_cfg, run_id=knn_run, save="knn"))
            by_model = worker.run(dict(op="query", model="knn", point=point, config=knn_cfg))
            fit.assert_not_called()
            fit_line.assert_not_called()
        self.assertEqual(by_run, by_model)
        self.assertTrue(by_run["neighbors"])
        # Legacy tuple artifacts keep querying without retraining.
        worker.train(dict(config=knn_cfg, save="legacy-knn"))
        legacy = worker.run(dict(op="query", model="legacy-knn", point=point, config=knn_cfg))
        self.assertEqual(legacy, by_run)

    def test_exercise_train_has_no_run_id_and_does_not_touch_cache(self):
        cfg = table_config()
        first = worker.train(dict(config=cfg, run_id="d" * 32))
        pending_before = list(worker.pending_table)
        exercise = worker.run(dict(op="train", config=cfg, exercise=True))
        self.assertNotIn("run_id", exercise)
        self.assertNotIn("data_hash", exercise)
        self.assertNotIn("split_id", exercise)
        self.assertEqual(list(worker.pending_table), pending_before)
        self.assertIn("d" * 32, worker.pending_table)
        self.assertEqual(first["run_id"], "d" * 32)

    def test_bounded_run_caches_and_memory_measurement(self):
        self.reset_caches()
        ids = []
        for index in range(worker.RUN_CACHE_LIMIT + 2):
            cfg = table_config(seed=index)
            run_id = f"{index:032x}"
            ids.append(run_id)
            worker.train(dict(config=cfg, run_id=run_id))
        self.assertEqual(list(worker.pending_table), ids[-worker.RUN_CACHE_LIMIT:])
        with self.assertRaisesRegex(ValueError, "не найден"):
            worker.run(dict(op="get_run", run_id=ids[0]))
        with self.assertRaisesRegex(ValueError, "памяти"):
            worker.save_run(dict(config=table_config(seed=0), run_id=ids[0], save="gone"))
        self.assertFalse((self.store / "gone.joblib").exists())

        classic_ids = []
        for index in range(worker.RUN_CACHE_LIMIT + 2):
            cfg = classic_config(algorithm="linear", y="", rate=0.1,
                                 dataset="sample.csv")
            # Make regression target numeric for linear.
            frame = self.data.copy()
            frame["target"] = frame["y"]
            frame.to_csv(self.store / "sample.csv", index=False)
            run_id = f"1{index:031x}"
            classic_ids.append(run_id)
            worker.train(dict(config=cfg, run_id=run_id))
        self.assertEqual(list(worker.pending_classic), classic_ids[-worker.RUN_CACHE_LIMIT:])
        self.assertNotIn(classic_ids[0], worker.pending_classic)

        # Simple memory measurement of all bounded caches after warm-up.
        self.reset_caches()
        tracemalloc.start()
        base_current, _ = tracemalloc.get_traced_memory()
        for index in range(worker.COMPARISON_CACHE_LIMIT + 1):
            cfg = table_config(comparison={"metric": "mae", "folds": 2}, seed=index)
            worker.train(dict(config=cfg, run_id=f"2{index:031x}"))
        for index in range(worker.RUN_CACHE_LIMIT + 1):
            cfg = table_config(seed=100 + index)
            worker.train(dict(config=cfg, run_id=f"3{index:031x}"))
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        retained = current - base_current
        self.assertLess(retained, 64 * 1024 * 1024)
        self.assertGreaterEqual(retained, 0)
        worker.last_memory_measurement = dict(retained_bytes=retained, peak_bytes=peak)


if __name__ == "__main__":
    unittest.main()
