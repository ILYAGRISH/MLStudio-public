import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend import practice, search_worker


def settings(method="grid", task="regression"):
    return dict(version=2, algorithm="table", dataset="students", task=task, target="Scores",
                features=["Hours"], categorical=[], seed=42, test=20, scale=True, depth=5,
                impute="median", category_impute="most_frequent", estimator="tree",
                tuning=dict(metric="mae" if task == "regression" else "accuracy",
                            method=method, trials=3, folds=3, timeout=60))


def run_trials(frame, cfg):
    events = []
    search_worker.search(frame, cfg, lambda **event: events.append(event))
    return dict(id="test", config=cfg, **events[0], trials=[e["trial"] for e in events[1:]],
                selected=1, seconds=1)


class TuningTests(unittest.TestCase):
    def test_holdout_is_not_part_of_search(self):
        df = search_worker.worker.dataset("students")
        changed = df.copy()
        changed.loc[practice.split_table(df, settings())[1].index, "Scores"] += 500
        for method in ("grid", "random", "optuna"):
            with self.subTest(method=method):
                cfg = settings(method)
                a, b = run_trials(df, cfg), run_trials(changed, cfg)
                self.assertEqual(len(a["trials"]), 3)
                for trial, other in zip(a["trials"], b["trials"]):
                    self.assertEqual(trial["params"], other["params"])
                    self.assertEqual(trial["values"], other["values"])
                    self.assertGreater(trial["mean"], 0)
                with self.assertRaisesRegex(ValueError, "изменились"):
                    search_worker.finalize(changed, a, None)

    def test_selected_trial_export_and_explanation(self):
        df = search_worker.worker.dataset("students")
        state = run_trials(df, settings())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            search_worker.finalize(df, state, folder)
            report = json.loads((folder / "report.json").read_text(encoding="utf8"))
            artifact = joblib.load(folder / "model.joblib")
        model = artifact["model"]
        for name, value in state["trials"][1]["params"].items():
            self.assertEqual(model.get_params()[name], value)
        namespace = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(report["code"], namespace)
        self.assertEqual(report["scores"], namespace["scores"])
        row = report["preview"][0]
        explanation = practice.explain_row(model, artifact["sample"], row["row"])
        self.assertAlmostEqual(explanation["base"] + sum(f["effect"] for f in explanation["factors"]),
                               row["prediction"])

    def test_shap_groups_categories_and_preserves_missing_values(self):
        cfg = dict(settings(task="classification"), features=["Hours", "city"], categorical=["city"])
        df = pd.DataFrame({"Hours": np.arange(60), "city": [None, "a", "b"] * 20,
                           "Scores": ["да", "нет", "нет"] * 20})
        split = practice.split_table(df, cfg)
        model, *_ = practice.evaluate_table(split, cfg)
        sample = practice.explanation_sample(split, cfg)
        idx = sample[1].loc[sample[1].city.isna()].index[0]
        result = practice.explain_row(model, sample, idx + 1)
        self.assertTrue(result["probability"])
        self.assertEqual({f["name"] for f in result["factors"]}, {"Hours", "city"})
        self.assertAlmostEqual(result["base"] + sum(f["effect"] for f in result["factors"]),
                               model.predict_proba(sample[1].loc[[idx]])[0].max())
