import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
REAL_CSV = ROOT / "storage" / "datasets" / "airline" / "raw" / "airline-passengers.csv"


def months(count=144):
    result = []
    year, month = 1949, 1
    for _ in range(count):
        result.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            month = 1
            year += 1
    return result


def make_values():
    return [100.0 + 2.0 * i + 15.0 * math.sin(2.0 * math.pi * i / 12.0) + 0.03 * i * i
            for i in range(144)]


def write_csv(path, values):
    lines = ['"Month","Passengers"']
    for month, value in zip(months(len(values)), values):
        lines.append(f'"{month}",{value}')
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def base_config(**overrides):
    cfg = dict(architecture="forecast", cell="rnn", hidden=4, window=3,
               epochs=1, rate=0.01, seed=7, log=False, detrend=False)
    cfg.update(overrides)
    return cfg


def expected_params(cell, hidden):
    if cell == "rnn":
        core = hidden * hidden + 3 * hidden
    elif cell == "lstm":
        core = 4 * hidden * hidden + 12 * hidden
    elif cell == "gru":
        core = 3 * hidden * hidden + 9 * hidden
    else:
        raise AssertionError(cell)
    return core + hidden + 1


def calc_rmse(actual, predicted):
    diff = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    return math.sqrt(float(np.mean(diff ** 2)))


@unittest.skipIf(torch is None, "PyTorch не установлен (.venv-nn или .venv-course)")
class ForecastWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.values = make_values()
        self.csv = self.root / "airline.csv"
        write_csv(self.csv, self.values)
        self.corrupt_csv = self.root / "airline_corrupt_future.csv"
        lines = self.csv.read_text(encoding="utf8").splitlines()
        lines = lines[:121] + [f'"{month}","NOT_A_NUMBER"' for month in months(144)[120:]]
        self.corrupt_csv.write_text("\n".join(lines) + "\n", encoding="utf8")

    def tearDown(self):
        self.temporary.cleanup()

    def new_run(self, name, epochs, **overrides):
        folder = self.root / name
        folder.mkdir()
        cfg = base_config(epochs=epochs, **overrides)
        (folder / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        return folder

    def worker_env(self, csv_path):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        if csv_path is None:
            env.pop("MLSTUDIO_AIRLINE_PATH", None)
        else:
            env["MLSTUDIO_AIRLINE_PATH"] = str(csv_path)
        return env

    def run_worker(self, folder, *flags, csv_path=None, check=True, timeout=240):
        selected = self.csv if csv_path is None else csv_path
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "backend.forecast_worker", str(folder), *flags],
            cwd=ROOT, env=self.worker_env(selected), capture_output=True,
            encoding="utf8", errors="replace", timeout=timeout)
        if check and result.returncode:
            self.fail(f"worker завершился с кодом {result.returncode}\n"
                      f"{result.stdout}\n{result.stderr}")
        return result

    def run_worker_real_default(self, folder, *flags):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "backend.forecast_worker", str(folder), *flags],
            cwd=ROOT, env=self.worker_env(None), capture_output=True,
            encoding="utf8", errors="replace", timeout=240)
        if result.returncode:
            self.fail(f"worker завершился с кодом {result.returncode}\n"
                      f"{result.stdout}\n{result.stderr}")
        return result

    def read_result(self, folder):
        return json.loads((folder / "result.json").read_text(encoding="utf8"))

    def read_checkpoint(self, folder):
        return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)

    def test_config_validation(self):
        from backend.forecast_worker import WorkerError, load_config

        valid = base_config(cell="lstm", hidden=16, window=12, epochs=500,
                            rate=0.0001, seed=1000000, log=True, detrend=True)
        folder = self.root / "cfg"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(valid), encoding="utf8")
        cfg = load_config(folder)
        self.assertEqual(cfg["architecture"], "forecast")
        self.assertEqual(cfg["cell"], "lstm")
        self.assertEqual(cfg["epochs"], 500)

        invalid = [
            dict(architecture="mlp"), dict(cell="transformer"), dict(hidden=5),
            dict(hidden=True), dict(window=4), dict(epochs=0), dict(epochs=501),
            dict(rate=0.0), dict(rate=0.10001), dict(rate=float("nan")),
            dict(seed=-1), dict(seed=1000001), dict(log="yes"), dict(detrend=1),
            dict(rate=True),
        ]
        for index, change in enumerate(invalid):
            broken = base_config()
            broken.update(change)
            (folder / "config.json").write_text(json.dumps(broken), encoding="utf8")
            with self.assertRaises(WorkerError, msg=f"изменение {change} должно отклоняться"):
                load_config(folder)
        broken = base_config()
        broken.pop("window")
        (folder / "config.json").write_text(json.dumps(broken), encoding="utf8")
        with self.assertRaises(WorkerError):
            load_config(folder)

    def test_preprocessing_fits_only_on_train_part(self):
        from backend import forecast_model as fm

        raw = np.asarray(self.values[:120], dtype=np.float64)
        for log in (False, True):
            for detrend in (False, True):
                cfg = fm.validate_config(base_config(log=log, detrend=detrend))
                first = fm.prepare_data(raw, cfg)
                altered = raw.copy()
                altered[84:] += 700.0
                second = fm.prepare_data(altered, cfg)
                self.assertTrue(np.array_equal(first["z"][:84], second["z"][:84]))
                self.assertTrue(torch.equal(first["train_x"], second["train_x"]))
                for name in ("slope", "intercept", "mean", "scale"):
                    self.assertEqual(first[name], second[name], name)
                self.assertFalse(np.array_equal(first["z"][84:], second["z"][84:]))

    def test_chronology_checks_only_the_requested_period(self):
        from backend import forecast_model as fm

        text = self.csv.read_text(encoding="utf8")
        self.csv.write_text(text.replace("1959-01", "1959-02"), encoding="utf8")
        self.assertEqual(len(fm.load_series(self.csv)), 120)
        with self.assertRaisesRegex(fm.ForecastError, "1959-01"):
            fm.load_series(self.csv, include_test=True)
        self.csv.write_text(text.replace("1955-12", "1955-11"), encoding="utf8")
        with self.assertRaisesRegex(fm.ForecastError, "1955-12"):
            fm.load_series(self.csv)

    def test_seasonal_baseline_is_recursive_repeat_of_last_12(self):
        from backend import forecast_model as fm

        history = np.arange(1.0, 25.0)
        expected = [float(v) for v in range(13, 25)] * 3
        self.assertEqual(fm.seasonal_baseline(history, 36).tolist(), expected)
        self.assertEqual(fm.seasonal_baseline(history, 24).tolist(), expected[:24])

    def test_all_cells_structure_and_metrics(self):
        from backend.forecast_worker import config_hash, load_config

        options = {
            "rnn": dict(),
            "lstm": dict(log=True, window=6, rate=0.005),
            "gru": dict(detrend=True, window=12, hidden=8),
        }
        for cell, extra in options.items():
            with self.subTest(cell=cell):
                folder = self.new_run(f"cell_{cell}", epochs=1, cell=cell, **extra)
                self.run_worker(folder)
                result = self.read_result(folder)
                self.assertEqual(set(result), {"device", "history", "best_epoch", "params",
                                               "validation", "test"})
                self.assertEqual(result["device"], "cpu")
                self.assertIsNone(result["test"])
                self.assertEqual(result["best_epoch"], 1)
                self.assertEqual(len(result["history"]), 1)
                entry = result["history"][0]
                self.assertEqual(set(entry), {"epoch", "train_loss", "val_rmse"})
                self.assertEqual(entry["epoch"], 1)
                self.assertGreaterEqual(entry["train_loss"], 0.0)
                self.assertTrue(math.isfinite(entry["val_rmse"]))

                cfg = load_config(folder)
                hidden = cfg["hidden"]
                self.assertEqual(result["params"], expected_params(cell, hidden))

                validation = result["validation"]
                self.assertEqual(set(validation), {"actual", "forced", "rolling", "seasonal",
                                                   "forced_rmse", "rolling_rmse", "seasonal_rmse"})
                actual = self.values[84:120]
                seasonal = self.values[72:84] * 3
                self.assertEqual(validation["actual"], actual)
                self.assertEqual(validation["seasonal"], seasonal)
                for key in ("forced", "rolling", "seasonal"):
                    self.assertEqual(len(validation[key]), 36)
                    self.assertTrue(all(math.isfinite(v) for v in validation[key]))
                self.assertAlmostEqual(validation["forced_rmse"],
                                       calc_rmse(actual, validation["forced"]), places=7)
                self.assertAlmostEqual(validation["rolling_rmse"],
                                       calc_rmse(actual, validation["rolling"]), places=7)
                self.assertAlmostEqual(validation["seasonal_rmse"],
                                       calc_rmse(actual, seasonal), places=7)
                self.assertAlmostEqual(entry["val_rmse"], validation["rolling_rmse"], places=7)

                state = self.read_checkpoint(folder)
                self.assertEqual(state["epoch"], 1)
                self.assertEqual(len(state["history"]), 1)
                self.assertEqual(state["config_hash"], config_hash(cfg))
                self.assertIn("optimizer", state)
                self.assertIn("best_model", state)
                self.assertFalse(state["test_done"])
                for name, tensor in state["model"].items():
                    self.assertTrue(torch.equal(tensor, state["best_model"][name]), name)

    def test_future_isolation_and_single_test_lock(self):
        changed = list(self.values)
        changed[120:] = [value * 2.0 + 30.0 for value in changed[120:]]
        csv_future = self.root / "airline_future_changed.csv"
        write_csv(csv_future, changed)

        first = self.new_run("future_a", epochs=2, window=6, seed=5)
        second = self.new_run("future_b", epochs=2, window=6, seed=5)
        self.run_worker(first)
        self.run_worker(second, csv_path=csv_future)
        result_a = self.read_result(first)
        result_b = self.read_result(second)
        self.assertEqual(result_a["history"], result_b["history"])
        self.assertEqual(result_a["validation"], result_b["validation"])
        self.assertEqual(result_a["best_epoch"], result_b["best_epoch"])
        self.assertEqual(result_a["params"], result_b["params"])
        self.assertIsNone(result_a["test"])
        state_a = self.read_checkpoint(first)
        state_b = self.read_checkpoint(second)
        for name in state_a["model"]:
            self.assertTrue(torch.equal(state_a["model"][name], state_b["model"][name]), name)
            self.assertTrue(torch.equal(state_a["best_model"][name], state_b["best_model"][name]), name)

        # Corrupted future values must not break training (future is not read).
        corrupt = self.new_run("future_corrupt", epochs=1)
        self.run_worker(corrupt, csv_path=self.corrupt_csv)
        self.assertIsNone(self.read_result(corrupt)["test"])

        before_result = (first / "result.json").read_text(encoding="utf8")
        model_before = {k: v.clone() for k, v in state_a["model"].items()}
        self.run_worker(first, "--test")
        tested_a = self.read_result(first)
        self.run_worker(second, "--test", csv_path=csv_future)
        tested_b = self.read_result(second)
        self.assertEqual(tested_a["validation"], result_a["validation"])
        self.assertEqual(tested_a["history"], result_a["history"])
        self.assertNotEqual(before_result, (first / "result.json").read_text(encoding="utf8"))
        report_a = tested_a["test"]
        report_b = tested_b["test"]
        self.assertEqual(set(report_a), {"actual", "rolling", "seasonal",
                                         "rolling_rmse", "seasonal_rmse"})
        self.assertEqual(report_a["actual"], self.values[120:144])
        self.assertEqual(report_b["actual"], changed[120:144])
        self.assertEqual(report_a["rolling"], report_b["rolling"])
        self.assertEqual(report_a["seasonal"], report_b["seasonal"])
        self.assertEqual(report_a["seasonal"], self.values[108:120] * 2)
        self.assertAlmostEqual(report_a["rolling_rmse"],
                               calc_rmse(report_a["actual"], report_a["rolling"]), places=7)
        self.assertAlmostEqual(report_a["seasonal_rmse"],
                               calc_rmse(report_a["actual"], report_a["seasonal"]), places=7)

        after_state = self.read_checkpoint(first)
        self.assertTrue(after_state["test_done"])
        for name, tensor in model_before.items():
            self.assertTrue(torch.equal(tensor, after_state["model"][name]), name)
            self.assertTrue(torch.equal(tensor, after_state["best_model"][name]), name)
        self.assertEqual(after_state["epoch"], state_a["epoch"])

        result_text = (first / "result.json").read_text(encoding="utf8")
        checkpoint_bytes = (first / "checkpoint.pt").read_bytes()
        for flag in ("--test", "--resume"):
            failed = self.run_worker(first, flag, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("заблокир", failed.stderr)
            self.assertEqual((first / "result.json").read_text(encoding="utf8"), result_text)
            self.assertEqual((first / "checkpoint.pt").read_bytes(), checkpoint_bytes)

        missing = self.new_run("missing", epochs=1)
        for flag in ("--test", "--resume"):
            failed = self.run_worker(missing, flag, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Контрольная точка", failed.stderr)
            self.assertFalse((missing / "result.json").exists())

    def test_resume_matches_uninterrupted_and_saves_on_tenth_epoch(self):
        resumed = self.new_run("resumed", epochs=10, window=3, seed=11)
        continuous = self.new_run("continuous", epochs=11, window=3, seed=11)
        self.run_worker(resumed)
        staged = self.read_result(resumed)
        self.assertEqual([entry["epoch"] for entry in staged["history"]], list(range(1, 11)))
        self.assertIsNone(staged["test"])
        state = self.read_checkpoint(resumed)
        self.assertEqual(state["epoch"], 10)
        self.assertEqual(len(state["history"]), 10)

        cfg_path = resumed / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
        cfg["hidden"] = 8
        cfg_path.write_text(json.dumps(cfg), encoding="utf8")
        before = (resumed / "checkpoint.pt").read_bytes()
        failed = self.run_worker(resumed, "--resume", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("hidden", failed.stderr)
        self.assertEqual((resumed / "checkpoint.pt").read_bytes(), before)

        cfg["hidden"] = 4
        cfg["epochs"] = 1
        cfg_path.write_text(json.dumps(cfg), encoding="utf8")
        self.run_worker(resumed, "--resume")
        self.run_worker(continuous)

        final = self.read_result(resumed)
        direct = self.read_result(continuous)
        self.assertEqual([entry["epoch"] for entry in final["history"]], list(range(1, 12)))
        self.assertIsNone(final["test"])
        for left, right in zip(final["history"], direct["history"]):
            self.assertEqual(left["epoch"], right["epoch"])
            self.assertAlmostEqual(left["train_loss"], right["train_loss"], places=9)
            self.assertAlmostEqual(left["val_rmse"], right["val_rmse"], places=9)
        self.assertEqual(final["best_epoch"], direct["best_epoch"])
        self.assertEqual(final["params"], direct["params"])
        self.assertEqual(final["validation"]["actual"], direct["validation"]["actual"])
        for key in ("forced_rmse", "rolling_rmse", "seasonal_rmse"):
            self.assertAlmostEqual(final["validation"][key], direct["validation"][key], places=9)

        resumed_state = self.read_checkpoint(resumed)
        direct_state = self.read_checkpoint(continuous)
        self.assertEqual(resumed_state["epoch"], 11)
        self.assertEqual(len(resumed_state["history"]), 11)
        self.assertEqual(resumed_state["best_epoch"], direct_state["best_epoch"])
        self.assertAlmostEqual(resumed_state["best_rmse"], direct_state["best_rmse"], places=12)
        for name, tensor in direct_state["model"].items():
            self.assertTrue(torch.equal(resumed_state["model"][name], tensor), name)
            self.assertTrue(torch.equal(resumed_state["best_model"][name],
                                       direct_state["best_model"][name]), name)

    def test_demo_prints_metrics_without_test_and_uses_cpu_thread(self):
        from backend import forecast_model as fm

        cfg = base_config(epochs=2, hidden=4, window=3, seed=3)
        cfg.pop("architecture")
        stream = io.StringIO()
        with redirect_stdout(stream):
            summary = fm.demo(cfg, str(self.corrupt_csv))
        output = stream.getvalue()
        for key in ("best_epoch", "forced_rmse", "rolling_rmse", "seasonal_rmse"):
            self.assertIn(key, output)
        self.assertIsNone(summary["test"])
        self.assertEqual(len(summary["history"]), 2)
        self.assertEqual(len(summary["validation"]["rolling"]), 36)
        self.assertEqual(torch.get_num_threads(), 1)

    def test_cpu_speed_sanity_for_many_epochs(self):
        folder = self.new_run("speed", epochs=20, hidden=8, window=12, seed=2)
        started = time.monotonic()
        self.run_worker(folder)
        elapsed = time.monotonic() - started
        result = self.read_result(folder)
        self.assertEqual(len(result["history"]), 20)
        self.assertEqual(result["device"], "cpu")
        self.assertEqual([entry["epoch"] for entry in result["history"]], list(range(1, 21)))
        self.assertTrue(all(math.isfinite(entry["train_loss"]) and math.isfinite(entry["val_rmse"])
                            for entry in result["history"]))
        self.assertLess(elapsed, 30.0)

    @unittest.skipUnless(REAL_CSV.is_file(), "реальный CSV авиапассажиров ещё не загружен")
    def test_real_airline_csv_default_path(self):
        from backend import forecast_model as fm

        folder = self.new_run("real", epochs=1, hidden=4, window=3, seed=1)
        self.run_worker_real_default(folder)
        result = self.read_result(folder)
        raw = fm.load_series(REAL_CSV, include_test=False)
        self.assertEqual(result["validation"]["actual"], [float(v) for v in raw[84:120]])
        self.assertIsNone(result["test"])


if __name__ == "__main__":
    unittest.main()
