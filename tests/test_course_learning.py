import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from backend import (architecture_exercises, bookmarks, convolution_exercises, exercises,
                     exploration, l04_data, neural_exercises, optimization_exercises, progress,
                     recurrent_exercises, representation_exercises, segmentation_exercises,
                     transformer_exercises, worker)


class ExerciseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frames = dict(l04_data.examples())
        cls.exercises = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 4}
        cls.reports = {}
        for key, item in cls.exercises.items():
            cls.reports[key] = []
            for run in item["runs"]:
                config = run["config"]
                cls.reports[key].append(exploration.explore(frames[config["dataset"]], config))

    def test_all_exercises_run_on_example_data(self):
        self.assertEqual(set(self.reports), {"moons", "radius", "outliers", "balance", "pca"})

        kmeans, dbscan = self.reports["moons"]
        self.assertEqual(kmeans["used"], 600)
        self.assertEqual(kmeans["metrics"]["Кластеров"], 2)
        self.assertEqual(kmeans["metrics"]["Шум"], 0)
        self.assertEqual(dbscan["used"], 600)
        self.assertEqual(dbscan["metrics"]["Кластеров"], 2)
        self.assertEqual(dbscan["metrics"]["Шум"], 1)

        radius = self.reports["radius"][0]
        self.assertEqual(radius["used"], 600)
        self.assertEqual(radius["metrics"]["Шум"], 509)

        outliers = self.reports["outliers"][0]
        self.assertEqual(outliers["used"], 260)
        self.assertEqual(outliers["metrics"]["Найдено из 20"], 19)
        self.assertEqual(outliers["metrics"]["Ложных из 40"], 6)

        balance = self.reports["balance"][0]
        self.assertEqual(balance["used"], 120)
        self.assertEqual([row["label"] for row in balance["rows"]], ["0", "1", "2"])
        rare = balance["rows"][0]
        self.assertEqual(rare["test"], 2)
        self.assertEqual(rare["recall_before"], .5)
        self.assertEqual(rare["recall_after"], 1.0)

        pca = self.reports["pca"][0]
        self.assertEqual(pca["used"], 1797)
        self.assertEqual(len(pca["points"]), 1797)
        self.assertAlmostEqual(pca["metrics"]["PC1, %"] + pca["metrics"]["PC2, %"],
                               pca["metrics"]["Дисперсия, %"], places=10)

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        answers = {
            "moons": ("1", "0"),
            "radius": ("509", "15"),
            "outliers": ("1", "19"),
            "balance": ("0", "2"),
            "pca": ("29", "28"),
        }
        for key, (correct_answer, wrong_answer) in answers.items():
            with self.subTest(exercise=key, answer=correct_answer):
                correct, message = exercises.grade(key, self.reports[key], correct_answer)
                self.assertTrue(correct)
                self.assertTrue(message)
            with self.subTest(exercise=key, answer=wrong_answer):
                correct, message = exercises.grade(key, self.reports[key], wrong_answer)
                self.assertFalse(correct)
                self.assertEqual(message, self.exercises[key]["hint"])

    def test_grade_uses_report_metrics_instead_of_constants(self):
        cases = [
            ("moons", [{"metrics": {"Шум": 3}}, {"metrics": {"Шум": 4}}], "2", "1"),
            ("moons", [{"metrics": {"Шум": 2}}, {"metrics": {"Шум": 0}}], "0", "1"),
            ("radius", [{"metrics": {"Шум": 7}, "used": 10}], "7", "509"),
            ("outliers", [{"metrics": {"Найдено из 20": 4, "Ложных из 40": 2}}], "16", "1"),
            ("balance", [{"metrics": {}, "rows": [{"label": "0", "recall_before": .8, "recall_after": .2, "test": 3}]}],
             "2", "0"),
            ("pca", [{"metrics": {"Дисперсия, %": 71.6}}], "72", "29"),
        ]
        for key, fake_reports, changed_answer, old_answer in cases:
            with self.subTest(exercise=key, expected=changed_answer):
                correct, message = exercises.grade(key, fake_reports, changed_answer)
                self.assertTrue(correct, message)
                correct, _ = exercises.grade(key, fake_reports, old_answer)
                self.assertFalse(correct)


class CourseExercisesTests(unittest.TestCase):
    REFERENCE = {"errors": 5, "recall": 79, "neighbors": 1, "prediction": 51, "residual": 3,
                 "descent": 20, "branch": 0, "leaves": 7, "depth": 1}

    @classmethod
    def setUpClass(cls):
        cls.items = [i for i in exercises.EXERCISES if i["lecture"] in (1, 2, 3)]
        cls.reports = {i["id"]: [worker.train({"config": r["config"]}) for r in i["runs"]]
                       for i in cls.items}

    def test_registry_contract_and_l04_l05_preserved(self):
        items = exercises.EXERCISES
        ids = [item["id"] for item in items]
        expected = {"moons", "radius", "outliers", "balance", "pca", "errors", "recall",
                    "neighbors", "prediction", "residual", "descent", "branch", "leaves", "depth",
                    "parameters", "validation", "digit", "convsum", "stride", "pooling",
                    "inertia", "decay", "stopping", "concat", "residual-block", "groups",
                    "windows", "memory", "next-char",
                    "attention-weights", "padding-mask", "nucleus", "patches",
                    "mask-iou", "dice", "nms", "detection-recall",
                    "triplet-loss", "cosine-search", "reconstruction", "reparameterization",
                     "gan-loss", "mode-coverage", "frechet", "forward-noise",
                     "l14-permutation", "l14-shap", "l14-surrogate", "l14-ig",
                     "l15-epsilon-greedy", "l15-return", "l15-bellman", "l15-q-learning"}
        self.assertEqual(len(ids), 53)
        self.assertEqual(set(ids), expected)
        self.assertTrue(all(isinstance(i["lecture"], int) and isinstance(i["chapter"], int)
                            and i["chapter"] >= 0 for i in items))
        self.assertEqual({n: sum(i["lecture"] == n for i in items)
                          for n in range(1, 16)},
                         {1: 3, 2: 3, 3: 3, 4: 5, 5: 3, 6: 3, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4, 12: 4,
                          13: 4, 14: 4, 15: 4})
        for key in ("parameters", "validation", "digit"):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (5, 3))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "mnist", "dataset": "mnist"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("convsum", 1), ("stride", 2), ("pooling", 2)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (6, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "convolution"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("inertia", 7), ("decay", 8), ("stopping", 8)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (7, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "optimization"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("concat", 4), ("residual-block", 6), ("groups", 7)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (8, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "architecture"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("windows", 0), ("memory", 2), ("next-char", 4)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (9, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "recurrent"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("attention-weights", 2), ("padding-mask", 3),
                             ("nucleus", 4), ("patches", 5)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (10, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "transformer"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("mask-iou", 1), ("dice", 1), ("nms", 2),
                             ("detection-recall", 2)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (11, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "segmentation"})
            self.assertTrue(item["runs"][0]["title"])
        for key, chapter in (("triplet-loss", 1), ("cosine-search", 1),
                             ("reconstruction", 2), ("reparameterization", 3)):
            item = exercises.BY_ID[key]
            self.assertEqual((item["lecture"], item["chapter"]), (12, chapter))
            self.assertEqual(item["options"], [])
            self.assertEqual(len(item["runs"]), 1)
            self.assertEqual(item["runs"][0]["config"], {"method": "representation"})
            self.assertTrue(item["runs"][0]["title"])

    def test_new_exercises_match_training_reports(self):
        for item in self.items:
            key, reports = item["id"], self.reports[item["id"]]
            answer = self.REFERENCE[key]
            wrong = (answer + 1) % len(item["options"]) if item["options"] else answer + 1
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(answer))
                self.assertTrue(correct, message)
                self.assertTrue(message)
                correct, message = exercises.grade(key, reports, str(wrong))
                self.assertFalse(correct)
                self.assertEqual(message, item["hint"])

    def test_new_grades_depend_on_reports(self):
        tree = [{"axis": 0, "cut": 2.0, "left": 1, "right": 2, "winner": 0},
                {"axis": -2, "cut": -2.0, "left": -1, "right": -1, "winner": 0},
                {"axis": -2, "cut": -2.0, "left": -1, "right": -1, "winner": 2}]
        cases = {
            "errors": ([{"matrix": [[2, 1], [1, 0]]}], 2),
            "recall": ([{"matrix": [[3, 1], [1, 1]], "labels": ["1", "0"]}], 75),
            "neighbors": ([{"scores": {"correct": 4, "total": 6}},
                           {"scores": {"correct": 4, "total": 6}}], 2),
            "prediction": ([{"slope": 2, "bias": 1}], 11),
            "residual": ([{"slope": 1, "bias": 0,
                           "points": [[2, 10, 0], [2, 5, 1], [3, 5, 1], [4, 1, 1]]}], 2),
            "descent": ([{"history": [[0, 0, 1000.0], [0, 0, 100.0]]}], 10),
            "branch": ([{"labels": ["0", "1", "2"], "nodes": tree}], 2),
            "leaves": ([{"nodes": [{"left": 1}, {"left": -1}, {"left": -1}]}], 2),
            "depth": ([{"scores": {"accuracy": .7, "train_accuracy": .7}},
                       {"scores": {"accuracy": .8, "train_accuracy": 1.0}}], 0),
        }
        for key, (reports, answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(answer))
                self.assertTrue(correct, message)
                correct, message = exercises.grade(key, reports, str(self.REFERENCE[key]))
                self.assertFalse(correct)
                self.assertEqual(message, exercises.BY_ID[key]["hint"])


class NeuralExerciseTests(unittest.TestCase):
    KEYS = ("parameters", "validation", "digit")
    ANSWERS = {"parameters": (407050, 407051), "validation": (2, 1), "digit": (3, 5)}

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 5}
        cls.reports = {key: [neural_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            self.assertEqual(set(report), {"kind", "task", "hidden", "history", "sample", "code"})
            self.assertEqual(report["kind"], "mnist")
            self.assertEqual(report["task"], key)
            self.assertEqual(report["hidden"], 512)
            self.assertEqual(len(report["history"]), 3)
            self.assertEqual([row["epoch"] for row in report["history"]], [1, 2, 3])
            self.assertEqual(set(report["history"][0]),
                             {"epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "seconds"})
            sample = report["sample"]
            self.assertEqual(set(sample), {"pixels", "actual", "probabilities"})
            self.assertEqual(sample["actual"], 5)
            self.assertIsInstance(sample["pixels"], str)
            self.assertGreater(len(sample["pixels"]), 100)
            self.assertEqual(len(sample["probabilities"]), 10)
            self.assertNotIn("predicted", sample)
            self.assertEqual(neural_exercises.report(key), report)

    def test_snapshot_is_clean_and_offline(self):
        path = Path(__file__).resolve().parents[1] / "backend" / "mnist_example.json"
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(set(data), {"config", "history", "sample"})
        self.assertEqual(data["config"], {"epochs": 3, "hidden": 512, "rate": .1, "batch": 128,
                                          "seed": 42, "device": "auto", "limit": 50000})
        self.assertEqual(len(data["history"]), 3)
        self.assertEqual(set(data["history"][0]),
                         {"epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "seconds"})
        self.assertEqual(set(data["sample"]), {"pixels", "actual", "probabilities"})
        self.assertEqual(data["sample"]["actual"], 5)
        self.assertEqual(len(data["sample"]["probabilities"]), 10)
        text = json.dumps(data)
        for private in ("predicted", "storage", "df73d7f5", '"test"'):
            self.assertNotIn(private, text)

    def test_report_code_is_executable(self):
        expected = {"parameters": "407050", "validation": "2", "digit": "3"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertTrue(message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        parameters = [{"hidden": 64}]
        validation = [{"history": [{"epoch": 1, "val_accuracy": .80},
                                   {"epoch": 2, "val_accuracy": .949},
                                   {"epoch": 3, "val_accuracy": .96}]}]
        digit = [{"sample": {"actual": 5,
                             "probabilities": [.01, .02, .03, .04, .05, .06, .07, .70, .01, .01]}}]
        cases = {
            "parameters": (parameters, 28 * 28 * 64 + 64 + 64 * 10 + 10),
            "validation": (validation, 3),
            "digit": (digit, 7),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])


class ConvolutionExerciseTests(unittest.TestCase):
    KEYS = ("convsum", "stride", "pooling")
    ANSWERS = {"convsum": (4, 5), "stride": (4, 5), "pooling": (9, 8)}
    FIELDS = {"kind", "task", "image", "kernel", "window", "stride", "padding", "code"}

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 6}
        cls.reports = {key: [convolution_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS)
                self.assertEqual(report["kind"], "convolution")
                self.assertEqual(report["task"], key)
                self.assertTrue(report["image"])
                self.assertTrue(all(isinstance(value, int) for row in report["image"] for value in row))
                self.assertEqual(convolution_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        convsum = self.reports["convsum"][0]
        self.assertEqual((len(convsum["image"]), len(convsum["image"][0])), (5, 5))
        self.assertEqual((len(convsum["kernel"]), len(convsum["kernel"][0])), (3, 3))
        self.assertEqual(convsum["window"], {"row": 0, "col": 0, "size": 3})
        self.assertEqual((convsum["stride"], convsum["padding"]), (1, 0))
        stride = self.reports["stride"][0]
        self.assertEqual((len(stride["image"]), len(stride["image"][0])), (7, 7))
        self.assertEqual((len(stride["kernel"]), len(stride["kernel"][0])), (3, 3))
        self.assertIsNone(stride["window"])
        self.assertEqual((stride["stride"], stride["padding"]), (2, 1))
        pooling = self.reports["pooling"][0]
        self.assertEqual((len(pooling["image"]), len(pooling["image"][0])), (4, 4))
        self.assertIsNone(pooling["kernel"])
        self.assertEqual(pooling["window"], {"row": 1, "col": 1, "size": 2})

    def test_report_code_is_executable_and_does_not_print_the_answer(self):
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            lines = output.getvalue().strip().splitlines()
            with self.subTest(exercise=key):
                self.assertTrue(lines)
                self.assertNotEqual(lines[-1].strip(), str(self.ANSWERS[key][0]))

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        convsum = [{"image": [[1, 2], [3, 4]], "kernel": [[1, 0], [0, 1]],
                    "window": {"row": 0, "col": 0, "size": 2}}]
        stride = [{"image": [[0] * 8 for _ in range(8)], "kernel": [[0] * 3 for _ in range(3)],
                   "stride": 2, "padding": 0}]
        pooling = [{"image": [[1, 2], [3, 7]], "window": {"row": 0, "col": 0, "size": 2}}]
        cases = {"convsum": (convsum, 5), "stride": (stride, 3), "pooling": (pooling, 7)}
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])


class OptimizationExerciseTests(unittest.TestCase):
    KEYS = ("inertia", "decay", "stopping")
    ANSWERS = {"inertia": (4, 3), "decay": (25, 50), "stopping": (7, 6)}
    FIELDS = {
        "inertia": {"kind", "task", "surface", "rate", "momentum", "steps", "points", "code"},
        "decay": {"kind", "task", "rate", "gamma", "step_size", "epoch", "history", "code"},
        "stopping": {"kind", "task", "patience", "val_loss", "code"},
    }

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 7}
        cls.reports = {key: [optimization_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS[key])
                self.assertEqual(report["kind"], "optimization")
                self.assertEqual(report["task"], key)
                self.assertEqual(optimization_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        inertia = self.reports["inertia"][0]
        self.assertEqual(inertia["surface"], "bowl")
        self.assertEqual((inertia["rate"], inertia["momentum"], inertia["steps"]), (.2, .9, 10))
        self.assertEqual(len(inertia["points"]), 11)
        self.assertEqual(inertia["points"][0]["x"], 3.0)
        self.assertLess(inertia["points"][4]["x"], 0)
        decay = self.reports["decay"][0]
        self.assertEqual((decay["rate"], decay["gamma"], decay["step_size"], decay["epoch"]),
                         (.1, .5, 3, 8))
        self.assertEqual(len(decay["history"]), 12)
        self.assertEqual([row["epoch"] for row in decay["history"][:4]], [1, 2, 3, 4])
        stopping = self.reports["stopping"][0]
        self.assertEqual(stopping["patience"], 3)
        self.assertEqual(len(stopping["val_loss"]), 10)
        self.assertEqual(min(stopping["val_loss"]), stopping["val_loss"][3])

    def test_report_code_is_executable(self):
        expected = {"inertia": "4", "decay": "25", "stopping": "7"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            with self.subTest(exercise=key):
                self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        inertia = [{"points": [{"x": 3.0}, {"x": 2.0}, {"x": .5}, {"x": -.2}]}]
        decay = [{"rate": .2, "gamma": .5, "step_size": 2, "epoch": 6}]
        stopping = [{"val_loss": [.5, .4, .45, .46, .47], "patience": 2}]
        cases = {
            "inertia": (inertia, 3),
            "decay": (decay, 50),
            "stopping": (stopping, 4),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_stopping_uses_shared_early_stop_semantics(self):
        from backend.mnist_study import early_stop
        history = [{"val_loss": v} for v in (.8, .7, .7, .7, .7)]
        self.assertTrue(early_stop(history, 3))
        report = [{"val_loss": [.8, .7, .7, .7, .7], "patience": 3}]
        correct, message = exercises.grade("stopping", report, "5")
        self.assertTrue(correct, message)
        self.assertIn("эпохе 2", message)


class ArchitectureExerciseTests(unittest.TestCase):
    KEYS = ("concat", "residual-block", "groups")
    ANSWERS = {"concat": (60, 56), "residual-block": (4, 3), "groups": (144, 576)}
    FIELDS = {
        "concat": {"kind", "task", "branches", "code"},
        "residual-block": {"kind", "task", "x", "residual", "cell", "code"},
        "groups": {"kind", "task", "in_channels", "out_channels", "kernel", "groups", "bias", "code"},
    }

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 8}
        cls.reports = {key: [architecture_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS[key])
                self.assertEqual(report["kind"], "architecture")
                self.assertEqual(report["task"], key)
                self.assertEqual(architecture_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        concat = self.reports["concat"][0]
        self.assertEqual(len(concat["branches"]), 4)
        self.assertEqual([branch["channels"] for branch in concat["branches"]], [16, 24, 8, 12])
        self.assertTrue(all(set(branch) == {"name", "channels"} for branch in concat["branches"]))
        residual = self.reports["residual-block"][0]
        self.assertEqual((len(residual["x"]), len(residual["x"][0])), (3, 3))
        self.assertEqual((len(residual["residual"]), len(residual["residual"][0])), (3, 3))
        self.assertEqual(residual["cell"], {"row": 1, "col": 1})
        groups = self.reports["groups"][0]
        self.assertEqual((groups["in_channels"], groups["out_channels"], groups["kernel"],
                          groups["groups"], groups["bias"]), (16, 16, 3, 4, False))

    def test_report_code_is_executable(self):
        expected = {"concat": "60", "residual-block": "4", "groups": "144"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            with self.subTest(exercise=key):
                self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        concat = [{"branches": [{"name": "a", "channels": 3}, {"name": "b", "channels": 5}]}]
        residual = [{"x": [[1, -5]], "residual": [[2, 1]], "cell": {"row": 0, "col": 1}}]
        groups = [{"in_channels": 8, "out_channels": 16, "kernel": 5, "groups": 2, "bias": False}]
        cases = {
            "concat": (concat, 8),
            "residual-block": (residual, 0),
            "groups": (groups, 800),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])
        correct, message = exercises.grade(
            "residual-block", [{"x": [[1, -1]], "residual": [[2, 4]], "cell": {"row": 0, "col": 1}}], "3")
        self.assertTrue(correct, message)
        self.assertIn("ReLU", message)


class RecurrentExerciseTests(unittest.TestCase):
    KEYS = ("windows", "memory", "next-char")
    ANSWERS = {"windows": (9, 8), "memory": (68, 60), "next-char": (4, 3)}
    FIELDS = {
        "windows": {"kind", "task", "sequence", "window", "stride", "code"},
        "memory": {"kind", "task", "f", "c_prev", "i", "g", "code"},
        "next-char": {"kind", "task", "text", "prefix", "char", "code"},
    }

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 9}
        cls.reports = {key: [recurrent_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS[key])
                self.assertEqual(report["kind"], "recurrent")
                self.assertEqual(report["task"], key)
                self.assertEqual(recurrent_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        windows = self.reports["windows"][0]
        self.assertEqual(len(windows["sequence"]), 12)
        self.assertEqual((windows["window"], windows["stride"]), (3, 1))
        memory = self.reports["memory"][0]
        self.assertEqual((memory["f"], memory["c_prev"], memory["i"], memory["g"]),
                         (.8, .6, .25, .8))
        next_char = self.reports["next-char"][0]
        self.assertEqual((next_char["prefix"], next_char["char"]), ("ана", "с"))
        self.assertIn("ананасы", next_char["text"])
        self.assertIn("ананасовый", next_char["text"])

    def test_report_code_is_executable(self):
        expected = {"windows": "9", "memory": "68", "next-char": "4"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            with self.subTest(exercise=key):
                self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        windows = [{"sequence": [1, 2, 3, 4, 5, 6, 7], "window": 2, "stride": 1}]
        memory = [{"f": .5, "c_prev": .8, "i": .25, "g": .4}]
        next_char = [{"text": "мамама", "prefix": "мам", "char": "а"}]
        cases = {
            "windows": (windows, 5),
            "memory": (memory, 50),
            "next-char": (next_char, 2),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(changed_answer), message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])


class TransformerExerciseTests(unittest.TestCase):
    KEYS = ("attention-weights", "padding-mask", "nucleus", "patches")
    ANSWERS = {"attention-weights": (64, 63), "padding-mask": (27, 26),
               "nucleus": (3, 4), "patches": (197, 196)}
    FIELDS = {
        "attention-weights": {"kind", "task", "tokens", "scores", "target", "code"},
        "padding-mask": {"kind", "task", "tokens", "scores", "mask", "target", "code"},
        "nucleus": {"kind", "task", "tokens", "probabilities", "top_p", "code"},
        "patches": {"kind", "task", "image_size", "patch_size", "cls", "code"},
    }

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 10}
        cls.reports = {key: [transformer_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS[key])
                self.assertEqual(report["kind"], "transformer")
                self.assertEqual(report["task"], key)
                self.assertEqual(transformer_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        attention = self.reports["attention-weights"][0]
        self.assertEqual(attention["tokens"], ["кот", "спит", "на", "коврике"])
        self.assertEqual(attention["scores"], [2.0, 1.0, 0.0, -1.0])
        self.assertEqual(attention["target"], 0)
        padding = self.reports["padding-mask"][0]
        self.assertEqual(padding["tokens"], ["кот", "спит", "<pad>", "<pad>"])
        self.assertEqual(padding["scores"], [1.0, 2.0, 3.0, 0.5])
        self.assertEqual(padding["mask"], [True, True, False, False])
        self.assertEqual(padding["target"], 0)
        nucleus = self.reports["nucleus"][0]
        self.assertEqual(len(nucleus["tokens"]), 5)
        self.assertEqual(nucleus["probabilities"], [0.07, 0.45, 0.15, 0.30, 0.03])
        self.assertEqual(nucleus["top_p"], 0.85)
        patches = self.reports["patches"][0]
        self.assertEqual((patches["image_size"], patches["patch_size"], patches["cls"]),
                         (224, 16, True))

    def test_report_code_is_executable(self):
        expected = {"attention-weights": "64", "padding-mask": "27",
                    "nucleus": "3", "patches": "197"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            with self.subTest(exercise=key):
                self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        attention = [{"tokens": ["а", "б"], "scores": [0.0, 0.0], "target": 0}]
        padding = [{"tokens": ["а", "б", "<pad>"], "scores": [0.0, 0.0, 5.0],
                    "mask": [True, True, False], "target": 0}]
        nucleus = [{"tokens": ["а", "б", "в"], "probabilities": [0.2, 0.5, 0.3],
                    "top_p": 0.8}]
        patches = [{"image_size": 32, "patch_size": 8, "cls": True}]
        cases = {
            "attention-weights": (attention, 50),
            "padding-mask": (padding, 50),
            "nucleus": (nucleus, 2),
            "patches": (patches, 17),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(changed_answer), message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])


class SegmentationExerciseTests(unittest.TestCase):
    KEYS = ("mask-iou", "dice", "nms", "detection-recall")
    ANSWERS = {"mask-iou": (67, 66), "dice": (77, 76),
               "nms": (3, 4), "detection-recall": (75, 76)}
    FIELDS = {
        "mask-iou": {"kind", "task", "height", "width", "gt", "pred", "code"},
        "dice": {"kind", "task", "height", "width", "gt", "pred", "code"},
        "nms": {"kind", "task", "iou_threshold", "width", "height", "boxes", "code"},
        "detection-recall": {"kind", "task", "iou_threshold", "width", "height", "gt",
                             "predictions", "code"},
    }

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 11}
        cls.reports = {key: [segmentation_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS[key])
                self.assertEqual(report["kind"], "segmentation")
                self.assertEqual(report["task"], key)
                self.assertEqual(segmentation_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        mask_iou = self.reports["mask-iou"][0]
        self.assertEqual((mask_iou["height"], mask_iou["width"]), (6, 6))
        self.assertEqual(sum(map(sum, mask_iou["gt"])), 16)
        self.assertEqual(sum(map(sum, mask_iou["pred"])), 19)
        overlap = sum(truth and guess for row_gt, row_pred in zip(mask_iou["gt"], mask_iou["pred"])
                      for truth, guess in zip(row_gt, row_pred))
        self.assertEqual(overlap, 14)
        dice = self.reports["dice"][0]
        self.assertEqual((dice["height"], dice["width"]), (6, 6))
        self.assertEqual(sum(map(sum, dice["gt"])), 14)
        self.assertEqual(sum(map(sum, dice["pred"])), 17)
        overlap = sum(truth and guess for row_gt, row_pred in zip(dice["gt"], dice["pred"])
                      for truth, guess in zip(row_gt, row_pred))
        self.assertEqual(overlap, 12)
        nms = self.reports["nms"][0]
        self.assertEqual(nms["iou_threshold"], .5)
        self.assertEqual(len(nms["boxes"]), 6)
        self.assertEqual({box["id"] for box in nms["boxes"]}, {"A", "B", "C", "D", "E", "F"})
        self.assertEqual({key for box in nms["boxes"] for key in box},
                         {"id", "x1", "y1", "x2", "y2", "score"})
        self.assertEqual(nms["boxes"][0]["id"], "C")
        recall = self.reports["detection-recall"][0]
        self.assertEqual(recall["iou_threshold"], .5)
        self.assertEqual([box["id"] for box in recall["gt"]], ["G1", "G2", "G3", "G4"])
        self.assertEqual([box["id"] for box in recall["predictions"]],
                         ["P1", "P5", "P3", "P2", "P4"])

    def test_report_code_is_executable(self):
        expected = {"mask-iou": "67", "dice": "77", "nms": "3", "detection-recall": "75"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            with self.subTest(exercise=key):
                self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        mask_iou = [{"gt": [[1, 0], [0, 0]], "pred": [[1, 1], [0, 0]]}]
        dice = [{"gt": [[1, 1], [1, 0]], "pred": [[1, 0], [0, 1]]}]
        nms = [{"iou_threshold": .5, "boxes": [
            {"id": "A", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": .9},
            {"id": "B", "x1": 1, "y1": 1, "x2": 11, "y2": 11, "score": .8},
            {"id": "C", "x1": 50, "y1": 50, "x2": 60, "y2": 60, "score": .7},
        ]}]
        recall = [{"iou_threshold": .5,
                   "gt": [{"id": "G1", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
                          {"id": "G2", "x1": 20, "y1": 0, "x2": 30, "y2": 10}],
                   "predictions": [
                       {"id": "P1", "x1": 0, "y1": 0, "x2": 10, "y2": 10, "score": .9},
                       {"id": "P2", "x1": 1, "y1": 1, "x2": 11, "y2": 11, "score": .8},
                       {"id": "P3", "x1": 27, "y1": 0, "x2": 30, "y2": 10, "score": .7},
                   ]}]
        cases = {
            "mask-iou": (mask_iou, 50),
            "dice": (dice, 40),
            "nms": (nms, 2),
            "detection-recall": (recall, 50),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(changed_answer), message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])
        correct, message = exercises.grade("dice", dice[0], "40")
        self.assertTrue(correct, message)


class RepresentationExerciseTests(unittest.TestCase):
    KEYS = ("triplet-loss", "cosine-search", "reconstruction", "reparameterization")
    ANSWERS = {"triplet-loss": (25, 24), "cosine-search": (98, 97),
               "reconstruction": (44, 43), "reparameterization": (207, 206)}
    FIELDS = {
        "triplet-loss": {"kind", "task", "anchor", "positive", "negative", "margin", "code"},
        "cosine-search": {"kind", "task", "image", "texts", "code"},
        "reconstruction": {"kind", "task", "height", "width", "image", "logits", "code"},
        "reparameterization": {"kind", "task", "mu", "log_var", "epsilon", "target", "code"},
    }

    @classmethod
    def setUpClass(cls):
        cls.items = {item["id"]: item for item in exercises.EXERCISES if item["lecture"] == 12}
        cls.reports = {key: [representation_exercises.report(key)] for key in cls.KEYS}

    def test_report_contract_is_stable_and_has_no_answer(self):
        for key in self.KEYS:
            report = self.reports[key][0]
            with self.subTest(exercise=key):
                self.assertEqual(set(report), self.FIELDS[key])
                self.assertEqual(report["kind"], "representation")
                self.assertEqual(report["task"], key)
                self.assertEqual(representation_exercises.report(key), report)
                self.assertFalse({"answer", "expected", "solution", "output"} & set(report))
                self.assertIsInstance(report["code"], str)
        triplet = self.reports["triplet-loss"][0]
        self.assertEqual(len(triplet["anchor"]), 3)
        self.assertEqual(triplet["margin"], 1.0)
        clip = self.reports["cosine-search"][0]
        self.assertEqual([item["label"] for item in clip["texts"]], ["кот", "собака", "птица"])
        self.assertTrue(all(len(item["vector"]) == len(clip["image"]) for item in clip["texts"]))
        ae = self.reports["reconstruction"][0]
        self.assertEqual((ae["height"], ae["width"]), (4, 4))
        self.assertEqual(len(ae["image"]), 4)
        self.assertEqual(len(ae["logits"][0]), 4)
        vae = self.reports["reparameterization"][0]
        self.assertEqual(len(vae["mu"]), 3)
        self.assertEqual(len(vae["log_var"]), 3)
        self.assertEqual(len(vae["epsilon"]), 3)
        self.assertEqual(vae["target"], 0)

    def test_report_code_is_executable(self):
        expected = {"triplet-loss": "25", "cosine-search": "98",
                    "reconstruction": "44", "reparameterization": "207"}
        for key in self.KEYS:
            code = self.reports[key][0]["code"]
            compile(code, "<exercise>", "exec")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(code, {})
            with self.subTest(exercise=key):
                self.assertEqual(output.getvalue().strip(), expected[key])

    def test_grade_accepts_correct_and_rejects_wrong_answers(self):
        for key, (correct_answer, wrong_answer) in self.ANSWERS.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, self.reports[key], str(correct_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(correct_answer), message)
                correct, message = exercises.grade(key, self.reports[key], str(wrong_answer))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])

    def test_grade_uses_changed_reports(self):
        triplet = [{"anchor": [1, 0], "positive": [1, 0], "negative": [0, 1], "margin": 1.5}]
        clip = [{"image": [1, 0], "texts": [{"label": "A", "vector": [1, 0]},
                                             {"label": "B", "vector": [0, 1]}]}]
        ae = [{"image": [[0.0]], "logits": [[0.0]]}]
        vae = [{"mu": [1.0], "log_var": [0.0], "epsilon": [2.0], "target": 0}]
        cases = {
            "triplet-loss": (triplet, 50),
            "cosine-search": (clip, 100),
            "reconstruction": (ae, 250),
            "reparameterization": (vae, 300),
        }
        for key, (reports, changed_answer) in cases.items():
            with self.subTest(exercise=key):
                correct, message = exercises.grade(key, reports, str(changed_answer))
                self.assertTrue(correct, message)
                self.assertIn(str(changed_answer), message)
                correct, message = exercises.grade(key, reports, str(self.ANSWERS[key][0]))
                self.assertFalse(correct)
                self.assertEqual(message, self.items[key]["hint"])


class PersistenceTests(unittest.TestCase):
    def test_progress_persists_on_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "studio.db"
            with closing(sqlite3.connect(path)) as con, con:
                progress.init(con)
                progress.init(con)
                first = progress.record(con, "pca", "28", False)
                self.assertEqual((first["attempts"], first["solved"], first["answer"]), (1, False, "28"))
                second = progress.record(con, "pca", "29", True)
                self.assertEqual((second["attempts"], second["solved"], second["answer"]), (2, True, "29"))
                third = progress.record(con, "pca", "30", False)
                self.assertEqual((third["attempts"], third["solved"], third["answer"]), (3, True, "30"))
                self.assertEqual(progress.read(con), {"pca": third})

            with closing(sqlite3.connect(path)) as con, con:
                progress.init(con)
                self.assertEqual(progress.read(con), {"pca": third})

    def test_bookmarks_are_idempotent_persistent_and_deletable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "studio.db"
            with closing(sqlite3.connect(path)) as con, con:
                bookmarks.init(con)
                bookmarks.init(con)
                bookmarks.set_bookmark(con, 1, 2, True)
                bookmarks.set_bookmark(con, 1, 2, True)
                self.assertEqual(bookmarks.read(con), [{"lecture": 1, "chapter": 2}])
                bookmarks.set_bookmark(con, 0, 3, True)
                self.assertEqual(bookmarks.read(con),
                                 [{"lecture": 0, "chapter": 3}, {"lecture": 1, "chapter": 2}])
                bookmarks.set_bookmark(con, 1, 2, True)
                self.assertEqual(bookmarks.read(con),
                                 [{"lecture": 0, "chapter": 3}, {"lecture": 1, "chapter": 2}])

            with closing(sqlite3.connect(path)) as con, con:
                bookmarks.init(con)
                self.assertEqual(bookmarks.read(con),
                                 [{"lecture": 0, "chapter": 3}, {"lecture": 1, "chapter": 2}])
                bookmarks.set_bookmark(con, 0, 3, False)
                bookmarks.set_bookmark(con, 0, 3, False)
                self.assertEqual(bookmarks.read(con), [{"lecture": 1, "chapter": 2}])
                bookmarks.set_bookmark(con, 1, 2, False)
                self.assertEqual(bookmarks.read(con), [])

            with closing(sqlite3.connect(path)) as con:
                self.assertEqual(bookmarks.read(con), [])


if __name__ == "__main__":
    unittest.main()
