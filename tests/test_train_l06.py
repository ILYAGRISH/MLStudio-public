"""Synthetic TEMP-only tests for tools.train_l06 (no real data, storage or network)."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tools import train_l06


def make_batch(count: int, *, seed: int = 0, labels: list[int] | None = None) -> bytes:
    rng = np.random.default_rng(seed)
    records = np.empty((count, train_l06.RECORD_BYTES), dtype=np.uint8)
    chosen = np.arange(count, dtype=np.uint8) % train_l06.NUM_CLASSES if labels is None else np.asarray(labels, dtype=np.uint8)
    records[:, 0] = chosen
    records[:, 1:] = rng.integers(0, 256, size=(count, 3072), dtype=np.uint8)
    return records.tobytes()


def make_tar(path: Path, batches: dict[str, bytes], *, prefix: str = "cifar-10-batches-bin/",
             extra: dict[str, bytes] | None = None) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, raw in batches.items():
            info = tarfile.TarInfo(prefix + name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        for name, raw in (extra or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))


def small_arrays(count_train: int = 32, count_test: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    train_images = rng.integers(0, 256, size=(count_train, 3, 32, 32), dtype=np.uint8)
    test_images = rng.integers(0, 256, size=(count_test, 3, 32, 32), dtype=np.uint8)
    train_labels = np.arange(count_train, dtype=np.int64) % train_l06.NUM_CLASSES
    test_labels = np.arange(count_test, dtype=np.int64) % train_l06.NUM_CLASSES
    return train_images, train_labels, test_images, test_labels


class TrainL06Tests(unittest.TestCase):
    def test_fcnet_exact_architecture_and_weights_only_roundtrip(self):
        model = train_l06.FCNet()
        self.assertEqual(tuple(model.state_dict().keys()), train_l06.FCNET_KEYS)
        for key, value in model.state_dict().items():
            self.assertEqual(tuple(value.shape), train_l06.FCNET_SHAPES[key])
            self.assertEqual(value.dtype, torch.float32)
            self.assertEqual(value.device.type, "cpu")
        out = model(torch.zeros(2, 3 * 32 * 32, dtype=torch.float32))
        self.assertEqual(tuple(out.shape), (2, 10))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            torch.save(model.state_dict(), path)
            loaded, state, digest = train_l06.load_weights(path)
            self.assertEqual(tuple(state.keys()), train_l06.FCNET_KEYS)
            self.assertEqual(digest, train_l06.sha256_file(path))
            for key in train_l06.FCNET_KEYS:
                self.assertTrue(torch.equal(loaded.state_dict()[key], model.state_dict()[key]))

    def test_state_dict_validation_rejects_extra_keys_and_wrong_dtype(self):
        state = {key: value.detach().clone() for key, value in train_l06.FCNet().state_dict().items()}
        train_l06.validate_state_dict(state)
        bad = dict(state)
        bad["extra"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            train_l06.validate_state_dict(bad)
        bad = dict(state)
        bad["layers_stack.0.weight"] = bad["layers_stack.0.weight"].double()
        with self.assertRaises(ValueError):
            train_l06.validate_state_dict(bad)
        bad = dict(state)
        bad["layers_stack.0.bias"] = bad["layers_stack.0.bias"][:10]
        with self.assertRaises(ValueError):
            train_l06.validate_state_dict(bad)
        bad = dict(state)
        bad["layers_stack.0.bias"] = torch.zeros(64, dtype=torch.float32)
        bad["layers_stack.0.bias"][0] = float("nan")
        with self.assertRaises(ValueError):
            train_l06.validate_state_dict(bad)

    def test_parse_batch_layout_shapes_and_validation(self):
        raw = make_batch(4, labels=[0, 3, 9, 1], seed=11)
        images, labels = train_l06.parse_batch(raw, expected_count=4)
        self.assertEqual(images.shape, (4, 3, 32, 32))
        self.assertEqual(images.dtype, np.uint8)
        self.assertEqual(labels.tolist(), [0, 3, 9, 1])
        records = np.frombuffer(raw, dtype=np.uint8).reshape(4, 3073)
        self.assertTrue(np.array_equal(images[2].reshape(-1), records[2, 1:]))
        with self.assertRaises(ValueError):
            train_l06.parse_batch(raw[:-1], expected_count=4)
        with self.assertRaises(ValueError):
            train_l06.parse_batch(make_batch(4, labels=[0, 10, 1, 2], seed=1), expected_count=4)

    def test_verify_archive_checks_size_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / train_l06.ARCHIVE_NAME
            raw = b"synthetic-archive-placeholder"
            path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(
                train_l06.verify_archive(path, expected_size=len(raw), expected_sha256=digest),
                digest,
            )
            with self.assertRaises(ValueError):
                train_l06.verify_archive(path, expected_size=len(raw) + 1, expected_sha256=digest)
            with self.assertRaises(ValueError):
                train_l06.verify_archive(path, expected_size=len(raw), expected_sha256="0" * 64)
            with self.assertRaises(FileNotFoundError):
                train_l06.verify_archive(Path(tmp) / "missing.tar.gz")

    def test_read_tar_batches_ignores_extra_members_and_reads_only_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / train_l06.ARCHIVE_NAME
            count = 3
            batches = {name: make_batch(count, seed=index) for index, name in enumerate(train_l06.BATCH_FILES)}
            make_tar(archive, batches, extra={"cifar-10-batches-bin/readme.html": b"<html>ignored</html>"})
            result = train_l06.read_tar_batches(
                archive, train_l06.BATCH_FILES, expected_count=count, verify=False,
            )
            self.assertEqual(set(result), set(train_l06.BATCH_FILES))
            for name, (images, labels) in result.items():
                self.assertEqual(images.shape, (count, 3, 32, 32))
                self.assertEqual(images.dtype, np.uint8)
                self.assertEqual(labels.shape, (count,))
                expected = np.frombuffer(batches[name], dtype=np.uint8).reshape(count, 3073)[:, 0]
                self.assertTrue(np.array_equal(labels, expected.astype(np.int64)))
            test_only = train_l06.read_tar_batches(
                archive, (train_l06.TEST_BATCH,), expected_count=count, verify=False,
            )
            self.assertEqual(set(test_only), {train_l06.TEST_BATCH})

    def test_read_tar_batches_rejects_missing_duplicate_and_links(self):
        count = 2
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.tar.gz"
            batches = {name: make_batch(count, seed=1) for name in train_l06.BATCH_FILES}
            make_tar(base, batches)
            partial = {name: raw for name, raw in batches.items() if name != train_l06.TEST_BATCH}
            missing = Path(tmp) / "missing.tar.gz"
            make_tar(missing, partial)
            with self.assertRaises(ValueError):
                train_l06.read_tar_batches(missing, train_l06.BATCH_FILES, expected_count=count, verify=False)
            duplicate = Path(tmp) / "duplicate.tar.gz"
            with tarfile.open(duplicate, "w:gz") as tar:
                for name in train_l06.BATCH_FILES:
                    raw = batches[name]
                    info = tarfile.TarInfo("cifar-10-batches-bin/" + name)
                    info.size = len(raw)
                    tar.addfile(info, io.BytesIO(raw))
                info = tarfile.TarInfo("other/data_batch_1.bin")
                info.size = len(batches["data_batch_1.bin"])
                tar.addfile(info, io.BytesIO(batches["data_batch_1.bin"]))
            with self.assertRaises(ValueError):
                train_l06.read_tar_batches(duplicate, train_l06.BATCH_FILES, expected_count=count, verify=False)
            linked = Path(tmp) / "linked.tar.gz"
            with tarfile.open(linked, "w:gz") as tar:
                for name in train_l06.BATCH_FILES:
                    if name == "data_batch_1.bin":
                        info = tarfile.TarInfo("cifar-10-batches-bin/" + name)
                        info.type = tarfile.SYMTYPE
                        info.linkname = "test_batch.bin"
                        tar.addfile(info)
                    else:
                        raw = batches[name]
                        info = tarfile.TarInfo("cifar-10-batches-bin/" + name)
                        info.size = len(raw)
                        tar.addfile(info, io.BytesIO(raw))
            with self.assertRaises(ValueError):
                train_l06.read_tar_batches(linked, train_l06.BATCH_FILES, expected_count=count, verify=False)

    def test_train_model_reports_progress_and_evaluates_test_once(self):
        train_images, train_labels, test_images, test_labels = small_arrays(count_train=24, count_test=10)
        progress: list[dict] = []
        calls: list[int] = []
        original = train_l06.evaluate_model

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with patch.object(train_l06, "evaluate_model", side_effect=counted):
            model, history, metrics, mean, std = train_l06.train_model(
                train_images, train_labels, test_images, test_labels,
                epochs=2, batch_size=8, seed=7, on_progress=progress.append,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(progress), 2)
        self.assertEqual(len(history), 2)
        for epoch, record in enumerate(progress, 1):
            self.assertEqual(set(record), {"epoch", "epochs", "loss", "train_accuracy"})
            self.assertEqual(record["epoch"], epoch)
            self.assertEqual(record["epochs"], 2)
            self.assertTrue(np.isfinite(record["loss"]) and record["loss"] >= 0)
            self.assertTrue(0.0 <= record["train_accuracy"] <= 1.0)
        self.assertEqual(history[1]["epoch"], 2)
        self.assertEqual(metrics["total"], 10)
        self.assertIsInstance(metrics["correct"], int)
        self.assertGreaterEqual(metrics["correct"], 0)
        self.assertLessEqual(metrics["correct"], 10)
        self.assertAlmostEqual(metrics["test_accuracy"], metrics["correct"] / 10)
        self.assertEqual(len(mean), 3)
        self.assertEqual(len(std), 3)
        self.assertEqual(tuple(model.state_dict().keys()), train_l06.FCNET_KEYS)
        train_l06.validate_state_dict(model.state_dict())

    def test_main_synthetic_training_metadata_and_no_overwrite(self):
        train_images, train_labels, test_images, test_labels = small_arrays(count_train=24, count_test=10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = (root / train_l06.ARCHIVE_NAME).resolve()
            archive.write_bytes(b"synthetic")
            output = root / "model.pt"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with patch.object(train_l06, "load_cifar10", return_value=(train_images, train_labels, test_images, test_labels)), \
                 patch.object(train_l06, "EPOCHS", 2), \
                 redirect_stdout(stdout), redirect_stderr(stderr):
                rc = train_l06.main(["--archive", str(archive), "--output", str(output), "--seed", "7"])
            self.assertEqual(rc, 0, stderr.getvalue())
            lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0], {"epoch": 1, "epochs": 2, "loss": lines[0]["loss"], "train_accuracy": lines[0]["train_accuracy"]})
            self.assertEqual(lines[1]["epoch"], 2)
            self.assertEqual(set(lines[2]), {"test_accuracy", "correct", "total"})
            self.assertEqual(lines[2]["total"], 10)
            self.assertTrue(output.is_file())
            metadata_path = output.with_suffix(".json")
            self.assertTrue(metadata_path.is_file())
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["sha256"], train_l06.sha256_file(output))
            self.assertEqual(metadata["test_accuracy"], lines[2]["test_accuracy"])
            self.assertEqual(metadata["correct"], lines[2]["correct"])
            self.assertEqual(metadata["total"], 10)
            self.assertEqual(metadata["epochs"], 2)
            self.assertEqual(metadata["seed"], 7)
            self.assertEqual(metadata["train"], 24)
            self.assertEqual(metadata["dataset"]["name"], "CIFAR-10")
            self.assertEqual(metadata["dataset"]["sha256"], train_l06.ARCHIVE_SHA256)
            self.assertEqual(metadata["dataset_sha256"], train_l06.ARCHIVE_SHA256)
            self.assertIn("torch", metadata["versions"])
            self.assertTrue(metadata["versions"]["torch"])
            self.assertEqual(len(metadata["history"]), 2)
            self.assertIn("source", metadata)
            self.assertIn("preprocessing", metadata)
            self.assertIn("training", metadata)
            self.assertIn("hyperparameters", metadata)
            dumped = json.dumps(metadata, ensure_ascii=False)
            self.assertNotIn(str(root), dumped)
            self.assertNotIn(str(archive), dumped)
            self.assertNotIn(str(output), dumped)
            loaded, state, digest = train_l06.load_weights(output)
            self.assertEqual(tuple(state.keys()), train_l06.FCNET_KEYS)
            self.assertEqual(digest, metadata["sha256"])
            first_bytes = output.read_bytes()
            second_stdout = io.StringIO()
            second_stderr = io.StringIO()
            with redirect_stdout(second_stdout), redirect_stderr(second_stderr):
                rc2 = train_l06.main(["--archive", str(archive), "--output", str(output)])
            self.assertNotEqual(rc2, 0)
            self.assertEqual(output.read_bytes(), first_bytes)
            self.assertIn("перезапись", second_stderr.getvalue().lower())

    def test_main_evaluate_modes_and_adjacent_metadata_check(self):
        train_images, train_labels, test_images, test_labels = small_arrays(count_train=24, count_test=10)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = (root / train_l06.ARCHIVE_NAME).resolve()
            archive.write_bytes(b"synthetic")
            output = root / "model.pt"
            with patch.object(train_l06, "load_cifar10", return_value=(train_images, train_labels, test_images, test_labels)), \
                 patch.object(train_l06, "EPOCHS", 1), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(train_l06.main(["--archive", str(archive), "--output", str(output), "--seed", "3"]), 0)
            stdout = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                self.assertEqual(train_l06.main(["--evaluate", str(output)]), 0)
            payload = json.loads(stdout.getvalue().strip())
            self.assertTrue(payload["weights_ok"])
            self.assertEqual(payload["sha256"], train_l06.sha256_file(output))
            self.assertEqual(tuple(payload["keys"]), train_l06.FCNET_KEYS)
            stdout = io.StringIO()
            with patch.object(train_l06, "load_test_batch", return_value=(test_images, test_labels)), \
                 redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                self.assertEqual(train_l06.main(["--evaluate", str(output), "--archive", str(archive)]), 0)
            measured = json.loads(stdout.getvalue().strip())
            self.assertEqual(set(measured), {"test_accuracy", "correct", "total"})
            self.assertEqual(measured["total"], 10)
            metadata = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(measured["test_accuracy"], metadata["test_accuracy"])
            self.assertEqual(measured["correct"], metadata["correct"])
            bad = root / "bad.pt"
            bad_state = {key: value.detach().clone() for key, value in train_l06.FCNet().state_dict().items()}
            bad_state["extra"] = torch.zeros(1)
            torch.save(bad_state, bad)
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertNotEqual(train_l06.main(["--evaluate", str(bad)]), 0)
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train_l06.main(["--evaluate", str(output), "--output", str(root / "x.pt")])

    def test_main_rejects_relative_archive_and_preexisting_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "model.pt"
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertNotEqual(train_l06.main(["--archive", "relative.tar.gz", "--output", str(output)]), 0)
            archive = (root / train_l06.ARCHIVE_NAME).resolve()
            archive.write_bytes(b"synthetic")
            output.with_suffix(".json").write_text("{}", encoding="utf-8")
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                self.assertNotEqual(train_l06.main(["--archive", str(archive), "--output", str(output)]), 0)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
