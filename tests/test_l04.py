import contextlib
import io
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend import exploration, l04_data, practice, worker


class L04Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = dict(l04_data.examples())

    def test_moons_and_noise_only(self):
        moon = self.frames["moons04"]
        cfg = dict(dataset="moons04", method="dbscan", features=["x", "y"], target="",
                   minimum=5, eps=.15, scale=False)
        result = exploration.explore(moon, cfg)
        self.assertEqual(result["metrics"]["Кластеров"], 2)
        self.assertEqual(len(result["points"]), len(moon))
        noise = exploration.explore(moon, cfg | dict(minimum=100, eps=.01))
        self.assertEqual(noise["metrics"]["Шум"], len(moon))
        self.assertIsNone(noise["metrics"]["Силуэт без шума"])

    def test_balance_does_not_resample_test(self):
        frame = self.frames["wine_skew"]
        for method, counts in (("over", [56, 56, 56]), ("under", [8, 8, 8]), ("weights", [8, 56, 32])):
            report = exploration.explore(frame, dict(features=["alcohol", "malic_acid"], target="target",
                                                      method="balance", sampling=method))
            self.assertEqual([r["test"] for r in report["rows"]], [2, 14, 8])
            self.assertEqual([r["after"] for r in report["rows"]], counts)

    def test_feature_selection_never_sees_holdout(self):
        frame = self.frames["wine_skew"].copy()
        train, test = train_test_split(frame.index, test_size=.2, random_state=42, stratify=frame.target)
        cfg = dict(method="selection", target="target", features=["alcohol", "ash", "hue"],
                   generate=True, keep=2)
        first = exploration.explore(frame, cfg)
        frame.loc[test, "ash"] = frame.loc[test, "target"] * 1e5
        self.assertEqual(first["rows"], exploration.explore(frame, cfg)["rows"])
        self.assertEqual(len(first["rows"]), 6)
        with self.assertRaises(ValueError):
            exploration.explore(frame, cfg | dict(features=["ash", "target"]))
        frame.loc[train, "ash"] = np.nan
        with self.assertRaisesRegex(ValueError, "обучающей"):
            exploration.explore(frame, cfg)

    def test_export_and_color_independence(self):
        cfg = dict(dataset="iris", method="pca", features=list(worker.dataset("iris").columns[:-1]),
                   target="target", scale=True)
        report = worker.run(dict(op="explore", config=cfg))
        namespace = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(report["code"], namespace)
        self.assertEqual(report["points"], namespace["result"]["points"])
        plain = exploration.explore(worker.dataset("iris"), cfg | dict(target=""))
        np.testing.assert_allclose([p[:2] for p in plain["points"]], [p[:2] for p in report["points"]])
        self.assertEqual(len(set(p[2] for p in plain["points"])), 1)

    def test_interaction_pipeline_predicts_from_original_schema(self):
        rng = np.random.default_rng(42)
        a, b = rng.normal(size=(2, 150))
        df = pd.DataFrame(dict(a=a, b=b, group=["a", "b"] * 75, y=a*b))
        cfg = dict(features=["a", "b", "group"], categorical=["group"], target="y", task="regression",
                   test=20, seed=42, scale=True, impute="median", category_impute="most_frequent",
                   estimator="linear", interactions=True, top_k=1)
        model, scores, *_ = practice.fit_table(df, cfg)
        self.assertAlmostEqual(scores["r2"], 1.)
        new = pd.DataFrame(dict(b=[4, 7], group=["new", None], a=[2, -1]))
        np.testing.assert_allclose(practice.predict_table(model, new, cfg), [8, -7])
