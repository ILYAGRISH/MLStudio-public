import io
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
REAL_ZIP = ROOT / "storage" / "datasets" / "bbc" / "raw" / "bbc-fulltext.zip"
CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
BASE_CONFIG = dict(architecture="news", hidden=32, heads=2, length=32,
                   epochs=1, rate=0.003, seed=42, positions=True)
SHORT_TEXT = ("The government said the new technology company — based in London — "
              "will create jobs and invest in sport and entertainment.")
LONG_TEXT = ("Business leaders said on Monday that the new technology company will invest "
             "more money in research and development across the country this year while "
             "the government prepares new rules for banks and other financial firms "
             "after the election.")


@unittest.skipIf(torch is None, "PyTorch не установлен; запустите тесты в .venv-nn")
@unittest.skipUnless(REAL_ZIP.is_file(), "архив BBC не найден: storage/datasets/bbc/raw/bbc-fulltext.zip")
class NewsWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, folder, cfg):
        (folder / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False), encoding="utf8")

    def new_run(self, name, **overrides):
        folder = self.root / name
        folder.mkdir()
        cfg = dict(BASE_CONFIG)
        cfg.update(overrides)
        self.write_config(folder, cfg)
        return folder

    def run_main(self, folder, *flags, stdin=None, check=True):
        from backend import news_worker

        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(stdin or "")), redirect_stdout(out), redirect_stderr(err):
            code = news_worker.main([str(folder), *flags])
        stdout, stderr = out.getvalue(), err.getvalue()
        self.assertIs(type(code), int, f"main() должен вернуть int, получено {code!r}")
        if check and code != 0:
            self.fail(f"worker завершился с кодом {code}\n"
                      f"stdout:\n{stdout}\nstderr:\n{stderr}")
        return code, stdout, stderr

    def run_cli(self, folder, *flags, stdin=None, check=True, timeout=240):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "backend.news_worker", str(folder), *flags],
            cwd=ROOT, input=stdin, capture_output=True, encoding="utf8",
            errors="replace", timeout=timeout)
        if check and result.returncode != 0:
            self.fail(f"CLI завершился с кодом {result.returncode}\n"
                      f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        return result

    def predict_main(self, folder, text):
        request = json.dumps({"text": text}, ensure_ascii=False)
        _, stdout, _ = self.run_main(folder, "--predict", stdin=request)
        return json.loads(stdout)

    def predict_cli(self, folder, text):
        request = json.dumps({"text": text}, ensure_ascii=False)
        result = self.run_cli(folder, "--predict", stdin=request)
        self.assertNotIn("\n", result.stdout.strip())
        return json.loads(result.stdout)

    def read_result(self, folder):
        return json.loads((folder / "result.json").read_text(encoding="utf8"))

    def read_checkpoint(self, folder):
        return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)

    def snapshot(self, folder, names=None):
        if names is None:
            names = sorted(path.name for path in folder.iterdir() if path.is_file())
        return {name: (folder / name).read_bytes() for name in names}

    def assert_metrics(self, metrics, expected_total):
        self.assertEqual(set(metrics), {"accuracy", "macro_f1", "confusion"})
        for key in ("accuracy", "macro_f1"):
            value = metrics[key]
            self.assertNotIsInstance(value, bool)
            self.assertIsInstance(value, (int, float))
            self.assertTrue(math.isfinite(value))
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        confusion = metrics["confusion"]
        self.assertIsInstance(confusion, list)
        self.assertEqual(len(confusion), 5)
        for row in confusion:
            self.assertEqual(len(row), 5)
            for cell in row:
                self.assertIs(type(cell), int)
                self.assertGreaterEqual(cell, 0)
        total = sum(map(sum, confusion))
        self.assertEqual(total, expected_total)
        if total:
            correct = sum(confusion[index][index] for index in range(5))
            self.assertAlmostEqual(metrics["accuracy"], correct / total, places=9)

    def assert_report(self, report, expected_total):
        self.assertEqual(set(report), {"transformer", "tfidf"})
        for name in ("transformer", "tfidf"):
            self.assert_metrics(report[name], expected_total)

    def assert_result(self, result, epochs, test=False):
        self.assertEqual(set(result), {"history", "params", "best_epoch", "vocab_size",
                                       "classes", "sizes", "validation", "test"})
        history = result["history"]
        self.assertIsInstance(history, list)
        self.assertEqual(len(history), epochs)
        for epoch, entry in enumerate(history, start=1):
            self.assertEqual(set(entry), {"epoch", "loss", "accuracy", "macro_f1"})
            self.assertEqual(entry["epoch"], epoch)
            self.assertIs(type(entry["loss"]), float)
            self.assertTrue(math.isfinite(entry["loss"]))
            self.assertGreaterEqual(entry["loss"], 0.0)
            for key in ("accuracy", "macro_f1"):
                self.assertIs(type(entry[key]), float)
                self.assertGreaterEqual(entry[key], 0.0)
                self.assertLessEqual(entry[key], 1.0)

        best_epoch = result["best_epoch"]
        self.assertIs(type(best_epoch), int)
        scores = [entry["macro_f1"] for entry in history]
        # On a tie the first epoch with the best macro F1 stays selected.
        self.assertEqual(best_epoch, scores.index(max(scores)) + 1)
        self.assertEqual(result["classes"], CLASSES)
        self.assertIs(type(result["params"]), int)
        self.assertGreater(result["params"], 0)
        self.assertIs(type(result["vocab_size"]), int)
        self.assertGreater(result["vocab_size"], 2)
        sizes = result["sizes"]
        self.assertEqual(set(sizes), {"train", "validation", "test"})
        for key in ("train", "validation", "test"):
            self.assertIs(type(sizes[key]), int)
            self.assertGreater(sizes[key], 0)

        self.assert_report(result["validation"], sizes["validation"])
        best_entry = history[best_epoch - 1]
        for key in ("accuracy", "macro_f1"):
            self.assertAlmostEqual(result["validation"]["transformer"][key],
                                   best_entry[key], places=9)
        if test:
            self.assert_report(result["test"], sizes["test"])
        else:
            self.assertIsNone(result["test"])

    def assert_prediction(self, payload, text):
        self.assertEqual(set(payload), {"tokens", "total", "known", "transformer",
                                        "tfidf", "attention"})
        tokens = payload["tokens"]
        self.assertIsInstance(tokens, list)
        self.assertTrue(all(isinstance(token, str) for token in tokens))
        words = re.findall(r"[a-z0-9]+", text.lower())
        length = BASE_CONFIG["length"]
        self.assertIs(type(payload["total"]), int)
        self.assertEqual(payload["total"], len(words))
        self.assertEqual(tokens, words[:length])
        self.assertEqual(len(tokens), min(payload["total"], length))
        self.assertIs(type(payload["known"]), int)
        self.assertGreater(payload["known"], 0)
        self.assertLessEqual(payload["known"], len(tokens))

        transformer = payload["transformer"]
        self.assertEqual(len(transformer), 5)
        self.assertTrue(all(math.isfinite(value) and 0.0 <= value <= 1.0
                            for value in transformer))
        self.assertAlmostEqual(sum(transformer), 1.0, delta=1e-5)

        tfidf = payload["tfidf"]
        self.assertEqual(len(tfidf), 5)
        self.assertTrue(all(math.isfinite(value) and -1.0 <= value <= 1.0
                            for value in tfidf))

        attention = payload["attention"]
        self.assertEqual(len(attention), BASE_CONFIG["heads"])
        for row in attention:
            self.assertIsInstance(row, list)
            # Padding is excluded, so short news has fewer columns than cfg.length.
            self.assertEqual(len(row), len(tokens))
            self.assertTrue(all(math.isfinite(value) and 0.0 <= value <= 1.0
                                for value in row))
            self.assertAlmostEqual(sum(row), 1.0, delta=1e-5)

    def assert_predictions_close(self, left, right):
        for key in ("tokens", "total", "known"):
            self.assertEqual(left[key], right[key], key)
        for key in ("transformer", "tfidf"):
            self.assertEqual(len(left[key]), len(right[key]))
            for a, b in zip(left[key], right[key]):
                self.assertAlmostEqual(a, b, delta=1e-6)
        self.assertEqual(len(left["attention"]), len(right["attention"]))
        for left_row, right_row in zip(left["attention"], right["attention"]):
            self.assertEqual(len(left_row), len(right_row))
            for a, b in zip(left_row, right_row):
                self.assertAlmostEqual(a, b, delta=1e-6)

    def test_resume_one_plus_one_matches_two_epochs_and_saves(self):
        resumed = self.new_run("resumed", epochs=1)
        direct = self.new_run("direct", epochs=2)

        self.run_main(resumed)
        initial = self.read_result(resumed)
        self.assert_result(initial, 1)
        self.assertEqual(sorted(self.snapshot(resumed)),
                         ["checkpoint.pt", "config.json", "result.json"])
        self.assertIsInstance(self.read_checkpoint(resumed), dict)

        # config.json still says epochs=1, so --resume adds exactly one epoch.
        self.run_main(resumed, "--resume")
        self.run_main(direct)

        left, right = self.read_result(resumed), self.read_result(direct)
        self.assert_result(left, 2)
        self.assert_result(right, 2)
        self.assertEqual(left, right)
        saved = self.read_checkpoint(resumed)["latest"]
        for name, tensor in self.read_checkpoint(direct)["latest"].items():
            torch.testing.assert_close(saved[name], tensor, atol=0, rtol=0)

    def test_best_weights_prediction_test_report_and_lock(self):
        folder = self.new_run("predict_test", epochs=3)
        self.run_main(folder)
        before = self.read_result(folder)
        self.assert_result(before, 3)
        saved = self.snapshot(folder)

        # Real CLI: UTF-8 JSON stdin -> JSON stdout, without touching run files.
        short_before = self.predict_cli(folder, SHORT_TEXT)
        self.assert_prediction(short_before, SHORT_TEXT)
        self.assertLess(short_before["total"], BASE_CONFIG["length"])
        self.assertEqual(len(short_before["attention"][0]), short_before["total"])
        long_before = self.predict_main(folder, LONG_TEXT)
        self.assert_prediction(long_before, LONG_TEXT)
        self.assertGreater(long_before["total"], BASE_CONFIG["length"])
        self.assertEqual(len(long_before["tokens"]), BASE_CONFIG["length"])
        self.assertEqual(self.snapshot(folder), saved)

        # If the best epoch is not the last one, prediction must match a run
        # stopped exactly at the best epoch rather than use the final weights.
        best_epoch = before["best_epoch"]
        if best_epoch < 3:
            reference = self.new_run("best_weights", epochs=best_epoch)
            self.run_main(reference)
            self.assert_result(self.read_result(reference), best_epoch)
            self.assert_predictions_close(
                short_before, self.predict_main(reference, SHORT_TEXT))
            self.assert_predictions_close(
                long_before, self.predict_main(reference, LONG_TEXT))

        self.run_main(folder, "--test")
        after = self.read_result(folder)
        self.assert_result(after, 3, test=True)
        for key in ("history", "params", "best_epoch", "vocab_size", "classes",
                    "sizes", "validation"):
            self.assertEqual(after[key], before[key], key)

        locked = self.snapshot(folder)
        short_after = self.predict_main(folder, SHORT_TEXT)
        long_after = self.predict_main(folder, LONG_TEXT)
        self.assert_prediction(short_after, SHORT_TEXT)
        self.assert_prediction(long_after, LONG_TEXT)
        self.assert_predictions_close(short_before, short_after)
        self.assert_predictions_close(long_before, long_after)
        self.assertEqual(self.snapshot(folder), locked)

        for flag in ("--test", "--resume"):
            code, stdout, stderr = self.run_main(folder, flag, check=False)
            self.assertEqual(code, 1, f"{flag}: {stdout}\n{stderr}")
            self.assertTrue(stderr.strip())
            self.assertNotIn("Traceback", stderr)
            self.assertEqual(self.snapshot(folder), locked)

    def test_resume_rejects_changed_config_without_touching_artifacts(self):
        folder = self.new_run("changed", epochs=1)
        self.run_main(folder)
        self.assert_result(self.read_result(folder), 1)
        artifacts = ("checkpoint.pt", "result.json")
        before = self.snapshot(folder, artifacts)

        changes = ({"hidden": 64}, {"heads": 4}, {"length": 64},
                   {"rate": 0.004}, {"seed": 43}, {"positions": False})
        for change in changes:
            with self.subTest(change=change):
                self.write_config(folder, dict(BASE_CONFIG, epochs=1, **change))
                code, stdout, stderr = self.run_main(folder, "--resume", check=False)
                self.assertEqual(code, 1, f"{change}: {stdout}\n{stderr}")
                self.assertTrue(stderr.strip())
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(self.snapshot(folder, artifacts), before)


if __name__ == "__main__":
    unittest.main()
