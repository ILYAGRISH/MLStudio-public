"""Isolated tests for L06 weights reserve/training helpers (TEMP only)."""
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import l06_weights


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class L06WeightsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "root"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write_file(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def write_pair(self, directory, stem, payload, accuracy=0.8, correct=8000,
                   total=10000, extra=None):
        folder = self.root / directory
        folder.mkdir(parents=True, exist_ok=True)
        pt = folder / (stem + ".pt")
        meta = folder / (stem + ".json")
        pt.write_bytes(payload)
        document = {
            "sha256": sha256(payload),
            "test_accuracy": accuracy,
            "correct": correct,
            "total": total,
            "bytes": len(payload),
        }
        if extra:
            document.update(extra)
        meta.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        return pt, meta

    def write_reserve(self, payload=b"reserve-weights", accuracy=0.8,
                      correct=8000, total=10000, extra=None):
        return self.write_pair("course-reserve/examples/L06", "2layer-mlstudio",
                               payload, accuracy, correct, total, extra)

    def make_venv_torch(self, with_torch=True):
        self.write_file(".venv-live/Scripts/python.exe", b"")
        site = self.root / ".venv-live/Lib/site-packages"
        site.mkdir(parents=True, exist_ok=True)
        if with_torch:
            torch_dir = site / "torch"
            torch_dir.mkdir()
            (torch_dir / "__init__.py").write_text("", encoding="utf-8")

    def make_archive(self, size=None):
        data_size = l06_weights.CIFAR10_BYTES if size is None else size
        path = self.root / "storage/datasets/cifar10/raw/cifar-10-binary.tar.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            handle.truncate(data_size)
        return path

    def test_status_initial_and_dataset_ready_by_size(self):
        self.assertEqual(l06_weights.CIFAR10_BYTES, 170052171)
        data = l06_weights.status(self.root)
        self.assertEqual(set(data), {
            "reserve_available", "reserve_ready", "reserve_accuracy",
            "trained_file", "trained_accuracy", "dataset_ready",
        })
        self.assertEqual(data, {
            "reserve_available": False,
            "reserve_ready": False,
            "reserve_accuracy": None,
            "trained_file": None,
            "trained_accuracy": None,
            "dataset_ready": False,
        })
        self.assertIs(data["reserve_available"], False)
        self.assertIs(data["reserve_ready"], False)
        self.assertIs(data["dataset_ready"], False)
        with patch.object(l06_weights, "CIFAR10_BYTES", 32):
            self.assertFalse(l06_weights.status(self.root)["dataset_ready"])
            self.make_archive(size=31)
            self.assertFalse(l06_weights.status(self.root)["dataset_ready"])
            self.make_archive(size=32)
            self.assertTrue(l06_weights.status(self.root)["dataset_ready"])
            self.assertEqual(l06_weights.status(self.root)["trained_file"], None)

    def test_reserve_status_copy_and_no_overwrite(self):
        self.write_reserve(payload=b"reserve-data", accuracy=0.8123)
        original = l06_weights.status(self.root)
        self.assertEqual(original["reserve_available"], True)
        self.assertEqual(original["reserve_ready"], False)
        self.assertAlmostEqual(original["reserve_accuracy"], 0.8123)
        self.assertFalse((self.root / "storage/live/L06/2layer.pt").exists())

        progress = []
        message = l06_weights.perform(self.root, "weights:reserve", progress.append)
        self.assertIn("81.23%", message)
        dest = self.root / "storage/live/L06/2layer-mlstudio.pt"
        self.assertTrue(dest.is_file())
        self.assertEqual(dest.read_bytes(), b"reserve-data")
        self.assertFalse((self.root / "storage/live/L06/2layer.pt").exists())
        done = l06_weights.status(self.root)
        self.assertEqual(done["reserve_available"], True)
        self.assertEqual(done["reserve_ready"], True)
        self.assertAlmostEqual(done["reserve_accuracy"], 0.8123)

        # Repeated explicit action is idempotent and does not overwrite.
        message2 = l06_weights.perform(self.root, "weights:reserve", progress.append)
        self.assertIn("уже установлены", message2)
        self.assertEqual(dest.read_bytes(), b"reserve-data")

        # Existing different file is never replaced.
        dest.write_bytes(b"custom-user-file")
        self.assertFalse(l06_weights.status(self.root)["reserve_ready"])
        with self.assertRaises(l06_weights.WeightsError) as ctx:
            l06_weights.perform(self.root, "weights:reserve", progress.append)
        self.assertIn("не перезаписан", str(ctx.exception))
        self.assertNotIn(str(self.root), str(ctx.exception))
        self.assertEqual(dest.read_bytes(), b"custom-user-file")

    def test_reserve_validation_rejects_bad_metadata_and_missing_files(self):
        pt, meta = self.write_reserve()
        bad_cases = [
            {"test_accuracy": 1.5},
            {"test_accuracy": -0.1},
            {"test_accuracy": True},
            {"correct": -1},
            {"correct": True},
            {"total": 9999},
            {"correct": 10001},
            {"bytes": 1},
            {"sha256": "not-a-hash"},
        ]
        base = json.loads(meta.read_text(encoding="utf-8"))
        for change in bad_cases:
            document = dict(base)
            document.update(change)
            meta.write_text(json.dumps(document), encoding="utf-8")
            data = l06_weights.status(self.root)
            self.assertFalse(data["reserve_available"], change)
            self.assertIsNone(data["reserve_accuracy"], change)
            with self.assertRaises(l06_weights.WeightsError):
                l06_weights.perform(self.root, "weights:reserve", lambda _: None)
        meta.write_text(json.dumps(base), encoding="utf-8")
        pt.write_bytes(b"tampered")
        self.assertFalse(l06_weights.status(self.root)["reserve_available"])
        with self.assertRaises(l06_weights.WeightsError):
            l06_weights.perform(self.root, "weights:reserve", lambda _: None)
        meta.unlink()
        self.assertFalse(l06_weights.status(self.root)["reserve_available"])

    def test_invalid_action_and_reserve_never_writes_2layer(self):
        with self.assertRaises(l06_weights.WeightsError) as ctx:
            l06_weights.perform(self.root, "weights:other", lambda _: None)
        self.assertIn("Неизвестное действие", str(ctx.exception))
        existing = self.write_file("storage/live/L06/2layer.pt", b"original")
        self.write_reserve(payload=b"reserve-data")
        l06_weights.perform(self.root, "weights:reserve", lambda _: None)
        self.assertEqual(existing.read_bytes(), b"original")
        self.assertTrue((self.root / "storage/live/L06/2layer-mlstudio.pt").exists())

    def test_train_requires_venv_with_torch_before_download(self):
        progress = []
        with patch.object(l06_weights, "_ensure_archive",
                          side_effect=AssertionError("must not download")):
            with self.assertRaises(l06_weights.WeightsError):
                l06_weights.perform(self.root, "weights:train", progress.append)
        self.assertEqual(progress, [])
        self.make_venv_torch(with_torch=False)
        with patch.object(l06_weights, "_ensure_archive",
                          side_effect=AssertionError("must not download")):
            with self.assertRaises(l06_weights.WeightsError):
                l06_weights.perform(self.root, "weights:train", progress.append)

    def test_train_download_progress_argv_stdout_validation_and_publish(self):
        self.make_venv_torch()
        archive = self.root / "storage/datasets/cifar10/raw/cifar-10-binary.tar.gz"
        calls = {}
        progress = []

        class FakePopen:
            def __init__(self, argv, **kwargs):
                calls["argv"] = list(argv)
                calls["kwargs"] = kwargs
                output = Path(argv[argv.index("--output") + 1])
                calls["output"] = output
                payload = b"trained-weights"
                output.write_bytes(payload)
                meta = {
                    "sha256": sha256(payload),
                    "test_accuracy": 0.8123,
                    "correct": 8123,
                    "total": 10000,
                    "bytes": len(payload),
                }
                output.with_suffix(".json").write_text(
                    json.dumps(meta), encoding="utf-8"
                )
                self.stdout = io.StringIO(
                    '{"epoch":1,"epochs":2,"loss":0.5,"train_accuracy":0.75}\n'
                    'not json\n'
                    '{"epoch":2,"epochs":2,"loss":0.3,"train_accuracy":0.8}\n'
                    '{"test_accuracy":0.8123,"correct":8123,"total":10000}\n'
                )
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        def fake_ensure(root):
            calls["ensure_root"] = root
            archive.parent.mkdir(parents=True, exist_ok=True)
            with open(archive, "wb") as handle:
                handle.truncate(64)
            return str(archive)

        with patch.object(l06_weights, "CIFAR10_BYTES", 64), \
                patch.object(l06_weights, "_ensure_archive", side_effect=fake_ensure), \
                patch.object(l06_weights.subprocess, "Popen", FakePopen):
            result = l06_weights.perform(self.root, "weights:train", progress.append)

        self.assertEqual(calls["ensure_root"], self.root)
        self.assertEqual(progress[0], "Загрузка CIFAR-10…")
        self.assertIn("Эпоха 1 из 2 · точность на обучении 75.0%", progress)
        self.assertIn("Эпоха 2 из 2 · точность на обучении 80.0%", progress)
        self.assertIn("81.23%", result)
        argv = calls["argv"]
        self.assertEqual(argv[:7], [
            str(self.root / ".venv-live/Scripts/python.exe"),
            "-B", "-X", "utf8", "-m", "tools.train_l06", "--archive",
        ])
        self.assertEqual(argv[7], str(archive))
        self.assertEqual(argv[8:10], ["--output", str(calls["output"])])
        self.assertEqual(argv[10], "--seed")
        self.assertEqual(argv[11], str(l06_weights.TRAIN_SEED))
        self.assertRegex(calls["output"].name, r"^2layer-trained-[0-9a-f]{12}\.pt$")
        self.assertEqual(calls["kwargs"]["shell"], False)
        self.assertEqual(Path(calls["kwargs"]["cwd"]), self.root)
        self.assertFalse(calls["output"].parent.exists())  # temp dir was cleaned

        status = l06_weights.status(self.root)
        self.assertRegex(status["trained_file"], r"^2layer-trained-[0-9a-f]{12}\.pt$")
        self.assertAlmostEqual(status["trained_accuracy"], 0.8123)
        final_pt = self.root / "storage/live/L06" / status["trained_file"]
        final_json = final_pt.with_suffix(".json")
        self.assertTrue(final_pt.is_file() and final_json.is_file())
        self.assertEqual(final_pt.read_bytes(), b"trained-weights")
        self.assertFalse((self.root / "storage/live/L06/2layer.pt").exists())

    def test_train_skips_download_when_dataset_ready(self):
        self.make_venv_torch()
        self.make_archive(size=64)
        progress = []

        class FakePopen:
            def __init__(self, argv, **kwargs):
                output = Path(argv[argv.index("--output") + 1])
                payload = b"weights"
                output.write_bytes(payload)
                output.with_suffix(".json").write_text(json.dumps({
                    "sha256": sha256(payload), "test_accuracy": 0.5,
                    "correct": 5000, "total": 10000,
                }), encoding="utf-8")
                self.stdout = io.StringIO(
                    '{"test_accuracy":0.5,"correct":5000,"total":10000}\n'
                )
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        with patch.object(l06_weights, "CIFAR10_BYTES", 64), \
                patch.object(l06_weights, "_ensure_archive",
                             side_effect=AssertionError("must not download")), \
                patch.object(l06_weights.subprocess, "Popen", FakePopen):
            result = l06_weights.perform(self.root, "weights:train", progress.append)
        self.assertFalse(any("Загрузка" in item for item in progress))
        self.assertIn("50.00%", result)

    def test_train_errors_are_safe_and_leave_no_partial_pair(self):
        self.make_venv_torch()

        def download_error(_root):
            raise RuntimeError("secret C:\\private\\token")

        with patch.object(l06_weights, "_ensure_archive", side_effect=download_error):
            with self.assertRaises(l06_weights.WeightsError) as ctx:
                l06_weights.perform(self.root, "weights:train", lambda _: None)
        self.assertNotIn("secret", str(ctx.exception))
        self.assertNotIn("private", str(ctx.exception))

        archive = self.make_archive(size=64)
        with patch.object(l06_weights, "CIFAR10_BYTES", 64), \
                patch.object(l06_weights, "_ensure_archive", return_value=str(archive)):
            class BadOutput:
                def __init__(self, argv, **kwargs):
                    output = Path(argv[argv.index("--output") + 1])
                    output.write_bytes(b"bad")
                    output.with_suffix(".json").write_text('{"sha256": "bad"}',
                                                           encoding="utf-8")
                    self.stdout = io.StringIO(
                        '{"test_accuracy":0.5,"correct":5000,"total":10000}\n'
                    )
                    self.returncode = 0

                def wait(self, timeout=None):
                    return 0

                def kill(self):
                    pass

            with patch.object(l06_weights.subprocess, "Popen", BadOutput):
                with self.assertRaises(l06_weights.WeightsError):
                    l06_weights.perform(self.root, "weights:train", lambda _: None)

            class FailingProcess:
                def __init__(self, argv, **kwargs):
                    self.stdout = io.StringIO("")

                def wait(self, timeout=None):
                    return 1

                def kill(self):
                    pass

            with patch.object(l06_weights.subprocess, "Popen", FailingProcess):
                with self.assertRaises(l06_weights.WeightsError):
                    l06_weights.perform(self.root, "weights:train", lambda _: None)
        live = self.root / "storage/live/L06"
        self.assertEqual(
            sorted(p.name for p in live.iterdir() if p.is_file()), []
        )

    def test_status_picks_latest_valid_trained_pair(self):
        old_pt, old_json = self.write_pair("storage/live/L06", "2layer-trained-aaaaaaaaaaaa",
                                           b"old", accuracy=0.7, correct=7000)
        new_pt, new_json = self.write_pair("storage/live/L06", "2layer-trained-bbbbbbbbbbbb",
                                           b"new", accuracy=0.9, correct=9000)
        os.utime(old_pt, ns=(1_000_000_000, 1_000_000_000))
        os.utime(new_pt, ns=(2_000_000_000, 2_000_000_000))
        data = l06_weights.status(self.root)
        self.assertEqual(data["trained_file"], "2layer-trained-bbbbbbbbbbbb.pt")
        self.assertAlmostEqual(data["trained_accuracy"], 0.9)
        # A corrupted newest pair is skipped; arbitrary names are ignored.
        self.write_file("storage/live/L06/2layer-trained-cccccccccccc.pt", b"oops")
        new_pt.write_bytes(b"corrupted")
        self.write_file("storage/live/L06/random.pt", b"x")
        data = l06_weights.status(self.root)
        self.assertEqual(data["trained_file"], "2layer-trained-aaaaaaaaaaaa.pt")
        self.assertAlmostEqual(data["trained_accuracy"], 0.7)


if __name__ == "__main__":
    unittest.main()
