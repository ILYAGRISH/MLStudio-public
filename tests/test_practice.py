import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.practice import fit_table, predict_table


def config(**changes):
    return dict(version=2, algorithm="table", dataset="mixed.csv", target="цель",
                features=["площадь", "район", "этаж"], categorical=["район"],
                estimator="linear", task="regression", seed=42, test=20, depth=4,
                impute="median", category_impute="most_frequent", scale=True) | changes


def mixed():
    return pd.DataFrame({
        "площадь": np.arange(30, 80, dtype=float),
        "район": ["Север", "Юг", "Центр", "Юг", None] * 10,
        "этаж": [1, 4, 2, 3, 5] * 10,
        "цель": np.arange(50) * 3.5,
    })


class PracticeTests(unittest.TestCase):
    def test_holdout_does_not_affect_imputation_or_vocabulary(self):
        frame = mixed()
        train, test = train_test_split(frame.index, test_size=.2, random_state=42)
        frame.loc[train[0], "площадь"] = np.nan
        frame.loc[test, "площадь"] = 10000
        frame.loc[test, "район"] = "Только в тесте"
        model, _, observed, _ = fit_table(frame, config())
        self.assertEqual(set(observed.index), set(test))
        prep = model["prepare"].named_transformers_
        self.assertEqual(prep["numbers"][0].statistics_[0], frame.loc[train, "площадь"].median())
        self.assertNotIn("Только в тесте", prep["categories"][-1].categories_[0])

    def test_reject_bad_schema(self):
        frame = mixed()
        with self.assertRaisesRegex(ValueError, "цель"):
            fit_table(frame, config(features=["район", "цель"]))
        model, *_ = fit_table(frame, config())
        with self.assertRaisesRegex(ValueError, "этаж"):
            predict_table(model, frame.drop(columns="этаж"), config())
        with self.assertRaisesRegex(ValueError, "площадь"):
            predict_table(model, frame.assign(площадь="ошибка"), config())

    def test_predict_handles_reordering_extras_nan_and_unseen_categories(self):
        frame = mixed()
        model, *_ = fit_table(frame, config())
        canonical = pd.DataFrame({
            "площадь": [41.0, np.nan, 55.0, np.nan],
            "район": ["Север", "Неизвестный", None, np.nan],
            "этаж": [3.0, np.nan, 5.0, np.nan],
        })
        expected = predict_table(model, canonical, config())
        self.assertTrue(np.isfinite(expected).all())
        variants = [
            canonical[["этаж", "район", "площадь"]],
            canonical.assign(номер=[10, 11, 12, 13], лишний=["a", "b", "c", "d"])
                     [["лишний", "этаж", "номер", "район", "площадь"]],
            canonical.assign(цель=["другое", 1, None, 2])[["этаж", "район", "площадь", "цель"]],
        ]
        for variant in variants:
            np.testing.assert_allclose(predict_table(model, variant, config()), expected)
        real_nan = pd.DataFrame({
            "площадь": pd.Series([np.nan, 41.0], dtype=object),
            "район": pd.Series([np.nan, "Неизвестный"], dtype=object),
            "этаж": pd.Series([None, 3], dtype=object),
        })
        self.assertTrue(np.isfinite(predict_table(model, real_nan, config())).all())

    def test_reject_bad_schema_lists_all_columns(self):
        frame = mixed()
        model, *_ = fit_table(frame, config())
        with self.assertRaises(ValueError) as caught:
            predict_table(model, frame.drop(columns=["площадь", "этаж"]), config())
        for name in ("площадь", "этаж"):
            self.assertIn(name, str(caught.exception))
        bad = frame.iloc[:4].copy()
        bad["площадь"] = ["ошибка", "1", "2", None]
        bad["этаж"] = ["?", 1, 2, 3]
        with self.assertRaises(ValueError) as caught:
            predict_table(model, bad, config())
        message = str(caught.exception)
        for name in ("площадь", "этаж"):
            self.assertIn(name, message)
        missing_and_bad = frame.iloc[:4].drop(columns="этаж").assign(площадь=["ошибка", 1, 2, 3])
        with self.assertRaises(ValueError) as caught:
            predict_table(model, missing_and_bad, config())
        message = str(caught.exception)
        for name in ("площадь", "этаж"):
            self.assertIn(name, message)

    def test_new_worker_and_export_predict_unseen_categories(self):
        worker = Path(__file__).resolve().parents[1] / "backend" / "worker.py"
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "storage"
            store.mkdir()
            frame = mixed()
            frame["цель"] = ["да", "нет"] * 25
            frame.loc[:2, "цель"] = None
            frame.loc[10, "площадь"] = np.nan
            frame.to_csv(store / "mixed.csv", index=False)
            new = pd.DataFrame({"этаж": [np.nan, 4], "район": ["Восток", None],
                                "площадь": [41, np.nan], "номер": [16, 17]})
            new.to_excel(store / "new.xlsx", index=False)
            cfg = config(task="classification")

            def run(*jobs):
                result = subprocess.run(
                    [sys.executable, "-X", "utf8", worker], cwd=directory,
                    input="".join(json.dumps(job) + "\n" for job in jobs),
                    capture_output=True, encoding="utf8", check=True)
                responses = [json.loads(line) for line in result.stdout.splitlines()]
                self.assertEqual(len(responses), len(jobs))
                for response in responses:
                    self.assertNotIn("error", response, result.stderr)
                return [r["data"] for r in responses]

            report, scores = run(dict(op="train", config=cfg), dict(op="train", config=cfg, save="table"))
            self.assertEqual(report["excluded"], 3)
            self.assertEqual(report["train"] + scores["total"], 47)
            self.assertEqual(report["scores"], scores)
            script = store / "practice.py"
            script.write_text(report["code"] + """
import json
new = pd.read_excel('new.xlsx')
new_order = new[['площадь','район','этаж']]
print(json.dumps(predict_table(model, new_order, config).tolist()))
""", encoding="utf8")
            exported = subprocess.check_output([sys.executable, "-X", "utf8", script],
                                               cwd=store, encoding="utf8")
            expected = json.loads(exported.splitlines()[-1])
            (store / "mixed.csv").unlink()
            run(dict(op="predict", model="table", file="new.xlsx"))
            predicted = pd.read_excel(store / "new.xlsx.xlsx")
            self.assertEqual(predicted["номер"].tolist(), [16, 17])
            self.assertEqual(predicted["Прогноз: цель"].tolist(), expected)
