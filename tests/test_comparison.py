import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend import practice, worker


def settings(**overrides):
    return dict(version=2, algorithm="table", dataset="sample.csv", task="regression",
                features=["x", "group"], categorical=["group"], target="y", seed=42,
                test=20, estimator="linear", depth=4, scale=True, impute="mean",
                category_impute="most_frequent", comparison={"metric": "mae", "folds": 3}) | overrides


def sample():
    x = np.arange(60, dtype=float)
    return pd.DataFrame({"x": x, "group": ["a", "b", None] * 20, "y": 3 * x + 2})


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        worker.pending_comparisons.clear()
        worker.pending_table = None

    def test_test_targets_cannot_change_winner_or_fold_scores(self):
        data = sample()
        _, test = train_test_split(data.index, random_state=42, test_size=0.2)
        _, scores, _, _, original = practice.compare_table(data, settings())
        data.loc[test, "y"] += 1000
        _, changed_scores, _, _, changed = practice.compare_table(data, settings())
        self.assertEqual(original["winner"], "linear")
        self.assertEqual(original["importance"][0]["name"], "x")
        self.assertGreater(changed_scores["mae"], scores["mae"] + 999)
        self.assertEqual(len(original["ranking"]), 5)
        for row, other in zip(original["ranking"], changed["ranking"]):
            self.assertEqual(row["estimator"], other["estimator"])
            self.assertEqual(len(row["values"]), 3)
            np.testing.assert_allclose(row["values"], other["values"])
        self.assertNotEqual(original["data_hash"], changed["data_hash"])

    def test_stratification_requires_enough_examples(self):
        data = sample()
        data["y"] = [1] * 3 + [0] * 57
        cfg = settings(task="classification", comparison={"metric": "f1", "folds": 5})
        with self.assertRaisesRegex(ValueError, "каждого класса"):
            practice.compare_table(data, cfg)

    def test_save_winner_without_refit_and_reproduce_export(self):
        cfg = settings(task="classification", comparison={"metric": "accuracy", "folds": 3})
        data = sample()
        data["y"] = (data.x > 32).astype(int)
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "STORE", Path(tmp)):
            store = Path(tmp)
            data.to_csv(store / cfg["dataset"], index=False)
            result = worker.train(dict(config=cfg))
            comparison = result["comparison"]
            means = [row["mean"] for row in comparison["ranking"]]
            self.assertEqual(means, sorted(means, reverse=True))
            self.assertEqual(comparison["winner"], comparison["ranking"][0]["estimator"])
            script = store / "export.py"
            script.write_text(result["code"] + "\nimport json\nprint(json.dumps([comparison['winner'], scores]))\n",
                              encoding="utf8")
            output = subprocess.check_output([sys.executable, "-X", "utf8", script], encoding="utf8")
            self.assertEqual(json.loads(output.splitlines()[-1]), [comparison["winner"], result["scores"]])
            (store / cfg["dataset"]).unlink()
            request = dict(config=cfg, run_id=result["run_id"], save="best")
            with self.assertRaises(ValueError):
                worker.save_comparison({**request, "run_id": "stale"})
            worker.save_comparison(request)
            self.assertEqual(worker.run(dict(op="report", model="best")), result)
            data[["group", "x"]].to_csv(store / "new.csv", index=False)
            worker.predict(dict(model="best", file="new.csv"))
            predictions = pd.read_excel(store / "new.csv.xlsx")
            for row in result["preview"]:
                self.assertEqual(str(predictions.loc[row["row"]-1, "Прогноз: y"]), row["prediction"])

    def test_two_comparisons_keep_explanations_and_save_exact_runs(self):
        data_a = sample()
        x = np.arange(60, dtype=float)
        data_b = pd.DataFrame({"x": x, "group": ["a", "b", None] * 20,
                               "label": ["up" if value > 29 else "down" for value in x]})
        cfg_a = settings(dataset="a.csv", estimator="tree",
                         comparison={"metric": "mae", "folds": 3}, seed=42)
        cfg_b = settings(dataset="b.csv", task="classification", target="label",
                         estimator="baseline", comparison={"metric": "f1", "folds": 3}, seed=7)
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "STORE", Path(tmp)):
            store = Path(tmp)
            data_a.to_csv(store / "a.csv", index=False)
            data_b.to_csv(store / "b.csv", index=False)
            report_a = worker.train(dict(config=cfg_a))
            report_b = worker.train(dict(config=cfg_b))
            self.assertNotEqual(report_a["run_id"], report_b["run_id"])
            self.assertEqual(report_a["comparison"]["winner"], "linear")
            self.assertEqual(report_b["comparison"]["winner"], "linear")
            self.assertNotEqual(cfg_a["estimator"], report_a["comparison"]["winner"])
            self.assertNotEqual(cfg_b["estimator"], report_b["comparison"]["winner"])
            row_a, row_b = report_a["preview"][0]["row"], report_b["preview"][0]["row"]
            explain_a = worker.explain(dict(row=row_a, run_id=report_a["run_id"]))
            explain_b = worker.explain(dict(row=row_b, run_id=report_b["run_id"]))
            self.assertFalse(explain_a["probability"])
            self.assertTrue(explain_b["probability"])
            self.assertEqual({f["name"] for f in explain_a["factors"]}, {"x", "group"})
            self.assertEqual({f["name"] for f in explain_b["factors"]}, {"x", "group"})

            wrong = {**cfg_a, "depth": cfg_a["depth"] + 1}
            with self.assertRaisesRegex(ValueError, "Конфигурация не совпадает"):
                worker.save_comparison(dict(config=wrong, run_id=report_a["run_id"], save="wrong"))
            self.assertFalse((store / "wrong.joblib").exists())
            self.assertIn(report_a["run_id"], worker.pending_comparisons)

            saved_a = worker.save_comparison(dict(config=cfg_a, run_id=report_a["run_id"], save="model-a"))
            self.assertEqual(saved_a, dict(scores=report_a["scores"], winner="linear"))
            artifact_a = joblib.load(store / "model-a.joblib")
            self.assertEqual(artifact_a["config"], {**cfg_a, "estimator": "linear"})
            self.assertEqual(artifact_a["report"], report_a)
            # Kept until natural eviction so a failed library write can be retried.
            self.assertIn(report_a["run_id"], worker.pending_comparisons)
            self.assertIn(report_b["run_id"], worker.pending_comparisons)
            self.assertEqual(worker.explain(dict(row=row_a, model="model-a")), explain_a)
            self.assertEqual(worker.explain(dict(row=row_b, run_id=report_b["run_id"])), explain_b)

            saved_b = worker.save_comparison(dict(config=cfg_b, run_id=report_b["run_id"], save="model-b"))
            self.assertEqual(saved_b, dict(scores=report_b["scores"], winner="linear"))
            artifact_b = joblib.load(store / "model-b.joblib")
            self.assertEqual(artifact_b["config"], {**cfg_b, "estimator": "linear"})
            self.assertEqual(artifact_b["report"], report_b)
            self.assertEqual(worker.explain(dict(row=row_b, model="model-b")), explain_b)

            # Simulate a process restart: only saved artifacts and closed reports remain.
            worker.pending_comparisons.clear()
            worker.pending_table = None
            self.assertEqual(worker.run(dict(op="report", model="model-a")), report_a)
            self.assertEqual(worker.run(dict(op="report", model="model-b")), report_b)
            self.assertEqual(worker.explain(dict(row=row_a, model="model-a")), explain_a)
            self.assertEqual(worker.explain(dict(row=row_b, model="model-b")), explain_b)

            for name, data, cfg, report, model in (
                ("a", data_a, cfg_a, report_a, "model-a"),
                ("b", data_b, cfg_b, report_b, "model-b"),
            ):
                preview = report["preview"][:3]
                rows = data.iloc[[item["row"] - 1 for item in preview]]
                filename = f"new-{name}.csv"
                rows[list(reversed(cfg["features"]))].to_csv(store / filename, index=False)
                worker.predict(dict(model=model, file=filename))
                predicted = pd.read_excel(store / (filename + ".xlsx"))
                column = f"Прогноз: {cfg['target']}"
                self.assertEqual(len(predicted), len(preview))
                for index, item in enumerate(preview):
                    if cfg["task"] == "regression":
                        self.assertAlmostEqual(float(predicted.iloc[index][column]),
                                               float(item["prediction"]), places=9)
                    else:
                        self.assertEqual(str(predicted.iloc[index][column]), str(item["prediction"]))

    def test_comparison_save_validates_config_and_run_without_retraining(self):
        cfg = settings(estimator="tree")
        data = sample()
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "STORE", Path(tmp)):
            store = Path(tmp)
            data.to_csv(store / cfg["dataset"], index=False)
            report = worker.train(dict(config=cfg))
            run_id = report["run_id"]
            with patch.object(practice, "compare_table") as compare, \
                    patch.object(practice, "evaluate_table") as evaluate, \
                    patch.object(worker, "train_table") as train_table:
                for request in (
                    dict(config={**cfg, "depth": cfg["depth"] + 1}, run_id=run_id, save="bad-depth"),
                    dict(config={**cfg, "seed": cfg["seed"] + 1}, run_id=run_id, save="bad-seed"),
                ):
                    with self.subTest(request=request):
                        with self.assertRaisesRegex(ValueError, "Конфигурация не совпадает"):
                            worker.save_comparison(request)
                for request in (
                    dict(config=cfg, save="missing-run"),
                    dict(config=cfg, run_id="absent", save="absent-run"),
                ):
                    with self.subTest(request=request):
                        with self.assertRaisesRegex(ValueError, "больше не в памяти"):
                            worker.save_comparison(request)
                compare.assert_not_called()
                evaluate.assert_not_called()
                train_table.assert_not_called()
            for filename in ("bad-depth.joblib", "bad-seed.joblib", "missing-run.joblib", "absent-run.joblib"):
                self.assertFalse((store / filename).exists())
            self.assertIn(run_id, worker.pending_comparisons)
            saved = worker.save_comparison(dict(config=cfg, run_id=run_id, save="good"))
            self.assertEqual(saved["winner"], report["comparison"]["winner"])
            self.assertEqual(joblib.load(store / "good.joblib")["report"], report)

    def test_bounded_comparison_cache_reports_eviction_honestly(self):
        cfg = settings(estimator="tree", comparison={"metric": "mae", "folds": 2})
        data = sample()
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "STORE", Path(tmp)):
            store = Path(tmp)
            data.to_csv(store / cfg["dataset"], index=False)
            reports = [worker.train(dict(config={**cfg, "seed": seed})) for seed in (1, 2, 3, 4)]
            ids = [report["run_id"] for report in reports]
            self.assertEqual(len(set(ids)), 4)
            self.assertEqual(list(worker.pending_comparisons), ids[-3:])
            with patch.object(practice, "compare_table") as compare, \
                    patch.object(practice, "evaluate_table") as evaluate, \
                    patch.object(worker, "train_table") as train_table:
                with self.assertRaisesRegex(ValueError, "памяти"):
                    worker.save_comparison(dict(config={**cfg, "seed": 1}, run_id=ids[0], save="evicted"))
                with self.assertRaisesRegex(ValueError, "недоступен"):
                    worker.explain(dict(row=reports[0]["preview"][0]["row"], run_id=ids[0]))
                compare.assert_not_called()
                evaluate.assert_not_called()
                train_table.assert_not_called()
            self.assertFalse((store / "evicted.joblib").exists())
            self.assertEqual(worker.pending_comparisons[ids[3]]["report"], reports[3])
            saved = worker.save_comparison(dict(config={**cfg, "seed": 2}, run_id=ids[1], save="second"))
            self.assertEqual(saved["winner"], reports[1]["comparison"]["winner"])
            self.assertEqual(joblib.load(store / "second.joblib")["report"], reports[1])

    def test_dump_failure_removes_partial_file_and_keeps_run(self):
        cfg = settings(estimator="tree")
        data = sample()
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "STORE", Path(tmp)):
            store = Path(tmp)
            data.to_csv(store / cfg["dataset"], index=False)
            report = worker.train(dict(config=cfg))
            request = dict(config=cfg, run_id=report["run_id"], save="retry")

            def fail_dump(artifact, path):
                Path(path).write_bytes(b"partial")
                raise OSError("disk full")

            with patch.object(worker.joblib, "dump", side_effect=fail_dump):
                with self.assertRaisesRegex(OSError, "disk full"):
                    worker.save_comparison(request)
                self.assertFalse((store / "retry.joblib").exists())
                self.assertIn(report["run_id"], worker.pending_comparisons)
            saved = worker.save_comparison(request)
            self.assertEqual(saved["winner"], report["comparison"]["winner"])
            self.assertEqual(joblib.load(store / "retry.joblib")["report"], report)
