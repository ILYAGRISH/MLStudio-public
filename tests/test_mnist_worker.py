import base64
import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def write_images(path, images):
    count, rows, cols = images.shape
    with gzip.open(path, "wb") as stream:
        stream.write(struct.pack(">IIII", 2051, count, rows, cols))
        stream.write(images.tobytes())


def write_labels(path, labels):
    with gzip.open(path, "wb") as stream:
        stream.write(struct.pack(">II", 2049, len(labels)))
        stream.write(labels.tobytes())


def make_split(directory, prefix, count):
    rng = np.random.default_rng(3)
    images = rng.integers(0, 64, size=(count, 28, 28), dtype=np.uint8)
    labels = (np.arange(count, dtype=np.uint8) % 10)
    for index, label in enumerate(labels):
        row, col = int(label) % 5, int(label) // 5
        images[index, 3 + row * 5:8 + row * 5, 3 + col * 5:8 + col * 5] = 220
    write_images(directory / f"{prefix}-images-idx3-ubyte.gz", images)
    write_labels(directory / f"{prefix}-labels-idx1-ubyte.gz", labels)


@unittest.skipIf(torch is None, "PyTorch отсутствует (.venv-ml); запустите тесты в .venv-course или .venv-nn")
class MnistWorkerTests(unittest.TestCase):
    def test_repeating_a_batch_does_not_multiply_the_gradient(self):
        from backend.mnist_worker import train_epoch

        def update(copies):
            model = torch.nn.Linear(2, 2, bias=False)
            torch.nn.init.zeros_(model.weight)
            x = torch.eye(2).repeat(copies, 1)
            y = torch.tensor([0, 1]).repeat(copies)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            train_epoch(model, optimizer, x, y, len(y), "cpu", 42, 1)
            return model.weight.detach()

        small = update(1)
        self.assertGreater(small[0, 0].item(), 0)
        torch.testing.assert_close(small, update(64))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "raw"
        self.data.mkdir()
        make_split(self.data, "train", 1500)
        make_split(self.data, "t10k", 300)

    def tearDown(self):
        self.temporary.cleanup()

    def new_run(self, name, epochs, **overrides):
        folder = self.root / name
        folder.mkdir()
        cfg = dict(epochs=epochs, hidden=8, rate=0.05, batch=64, seed=11, device="cpu", limit=1000)
        cfg.update(overrides)
        (folder / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        return folder

    def run_worker(self, folder, *flags, check=True):
        env = os.environ.copy()
        env["MLSTUDIO_MNIST_DIR"] = str(self.data)
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "backend.mnist_worker", str(folder), *flags],
            cwd=ROOT, env=env, capture_output=True, encoding="utf8", timeout=240)
        if check and result.returncode:
            self.fail(f"worker завершился с кодом {result.returncode}\n{result.stdout}\n{result.stderr}")
        return result

    def read_result(self, folder):
        return json.loads((folder / "result.json").read_text(encoding="utf8"))

    def read_checkpoint(self, folder):
        return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)

    def assert_valid_sample(self, sample):
        png = base64.b64decode(sample["pixels"])
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", png[16:24]), (28, 28))
        probabilities = sample["probabilities"]
        self.assertEqual(len(probabilities), 10)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=5)
        self.assertEqual(sample["predicted"], max(range(10), key=probabilities.__getitem__))
        self.assertIn(sample["actual"], range(10))

    def test_study_resume_with_dropout_and_schedule(self):
        options = dict(architecture="study", optimizer="adam", rate=.002, momentum=.9,
                       dropout=.2, batchnorm=True, weight_decay=.0001, schedule="step",
                       gamma=.5, step_size=1, patience=0, limit=1025)
        resumed = self.new_run("resumed", 1, **options)
        continuous = self.new_run("continuous", 2, **options)
        self.run_worker(resumed)
        self.run_worker(resumed, "--resume")
        self.run_worker(continuous)
        result = self.read_result(resumed)
        self.assertEqual([r["lr"] for r in result["history"]], [.002, .001])
        self.assertIsNone(result["test"])
        expected = self.read_checkpoint(continuous)["model"]
        for name, value in self.read_checkpoint(resumed)["model"].items():
            self.assertTrue(torch.equal(value, expected[name]), name)

    def test_checkpoint_and_resume_match_uninterrupted_run(self):
        folder = self.new_run("resume", epochs=2)
        self.run_worker(folder)
        result = self.read_result(folder)
        self.assertEqual([entry["epoch"] for entry in result["history"]], [1, 2])
        self.assertIsNone(result["test"])
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(len(result["samples"]), 10)
        self.assertEqual(sorted(sample["actual"] for sample in result["samples"]), list(range(10)))
        for sample in result["samples"]:
            self.assert_valid_sample(sample)
        state = self.read_checkpoint(folder)
        self.assertEqual(state["epoch"], 2)
        self.assertEqual(len(state["history"]), 2)
        self.assertIn("optimizer", state)

        cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
        cfg["epochs"] = 1
        (folder / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        self.run_worker(folder, "--resume")
        resumed = self.read_result(folder)
        self.assertEqual([entry["epoch"] for entry in resumed["history"]], [1, 2, 3])
        self.assertIsNone(resumed["test"])

        direct_folder = self.new_run("direct", epochs=3)
        self.run_worker(direct_folder)
        direct = self.read_result(direct_folder)
        self.assertEqual(len(direct["history"]), 3)
        for left, right in zip(resumed["history"], direct["history"]):
            for name in ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"):
                self.assertAlmostEqual(left[name], right[name], places=9)
        resumed_state = self.read_checkpoint(folder)
        direct_state = self.read_checkpoint(direct_folder)
        for name, tensor in direct_state["model"].items():
            self.assertTrue(torch.equal(resumed_state["model"][name], tensor), name)

    def test_test_files_are_isolated_until_test_flag(self):
        for name in ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
            (self.data / name).unlink()
        folder = self.new_run("isolated", epochs=1)
        self.run_worker(folder)
        before = self.read_result(folder)
        self.assertIsNone(before["test"])
        self.assertEqual(len(before["history"]), 1)
        checkpoint = (folder / "checkpoint.pt").read_bytes()

        make_split(self.data, "t10k", 300)
        self.run_worker(folder, "--test")
        after = self.read_result(folder)
        self.assertEqual(after["history"], before["history"])
        self.assertEqual(len(after["samples"]), 10)
        self.assertIsNotNone(after["test"])
        self.assertEqual(after["test"]["total"], 300)
        self.assertGreaterEqual(after["test"]["accuracy"], 0.0)
        self.assertLessEqual(after["test"]["accuracy"], 1.0)
        self.assertGreaterEqual(after["test"]["loss"], 0.0)
        self.assertEqual((folder / "checkpoint.pt").read_bytes(), checkpoint)

    def test_resume_rejects_changed_configuration(self):
        folder = self.new_run("mismatch", epochs=1)
        self.run_worker(folder)
        before = self.read_checkpoint(folder)
        cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
        cfg["hidden"] = 12
        (folder / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        failed = self.run_worker(folder, "--resume", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Конфигурация", failed.stderr)
        self.assertIn("hidden", failed.stderr)
        self.assertEqual(self.read_checkpoint(folder)["epoch"], before["epoch"])

        missing = self.new_run("missing", epochs=1)
        failed = self.run_worker(missing, "--resume", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Контрольная точка", failed.stderr)
        failed = self.run_worker(missing, "--test", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Контрольная точка", failed.stderr)


    def assert_valid_cnn_sample(self, sample):
        self.assert_valid_sample(sample)
        maps = sample["maps"]
        self.assertIsInstance(maps, list)
        self.assertEqual(len(maps), 8)
        pixels = []
        for encoded in maps:
            self.assertNotIn("data:image", encoded)
            png = base64.b64decode(encoded, validate=True)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(struct.unpack(">II", png[16:24]), (26, 26))
            pixels.append(png)
        self.assertEqual(len(set(pixels)), 8)

    def test_cnn_checkpoint_maps_isolation_and_mlp_guard(self):
        from backend.mnist_worker import config_hash, load_config

        for name in ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
            (self.data / name).unlink()
        folder = self.new_run("cnn", epochs=1, architecture="cnn", batch=128)
        self.run_worker(folder)
        result = self.read_result(folder)
        self.assertIsNone(result["test"])
        self.assertEqual([entry["epoch"] for entry in result["history"]], [1])
        self.assertEqual(len(result["samples"]), 10)
        for sample in result["samples"]:
            self.assert_valid_cnn_sample(sample)
        state = self.read_checkpoint(folder)
        cfg = load_config(folder)
        self.assertEqual(cfg["architecture"], "cnn")
        self.assertEqual(state["config"]["architecture"], "cnn")
        self.assertEqual(state["config_hash"], config_hash(cfg))
        checkpoint = (folder / "checkpoint.pt").read_bytes()

        make_split(self.data, "t10k", 300)
        self.run_worker(folder, "--test")
        tested = self.read_result(folder)
        self.assertEqual(tested["history"], result["history"])
        self.assertEqual(tested["test"]["total"], 300)
        for sample in tested["samples"]:
            self.assert_valid_cnn_sample(sample)
        self.assertEqual((folder / "checkpoint.pt").read_bytes(), checkpoint)

        mlp_folder = self.new_run("mlp", epochs=1, architecture="mlp")
        self.run_worker(mlp_folder)
        mlp_state = self.read_checkpoint(mlp_folder)
        mlp_cfg = load_config(mlp_folder)
        self.assertNotIn("architecture", mlp_cfg)
        self.assertNotIn("architecture", mlp_state["config"])
        self.assertEqual(mlp_state["config_hash"], config_hash(mlp_cfg))

        raw = json.loads((mlp_folder / "config.json").read_text(encoding="utf8"))
        raw["architecture"] = "cnn"
        (mlp_folder / "config.json").write_text(json.dumps(raw), encoding="utf8")
        for flag in ("--resume", "--test"):
            failed = self.run_worker(mlp_folder, flag, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("architecture", failed.stderr)
            self.assertEqual(self.read_checkpoint(mlp_folder)["epoch"], 1)


    def assert_valid_vision_sample(self, sample):
        self.assert_valid_sample(sample)
        maps = sample["maps"]
        self.assertIsInstance(maps, list)
        self.assertEqual(len(maps), 8)
        pixels = []
        for encoded in maps:
            self.assertNotIn("data:image", encoded)
            png = base64.b64decode(encoded, validate=True)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(struct.unpack(">II", png[16:24]), (28, 28))
            pixels.append(png)
        self.assertEqual(len(set(pixels)), 8)

    def test_vision_checkpoint_maps_resume_and_family(self):
        from backend.mnist_export import training_script
        from backend.mnist_worker import config_hash, load_config

        options = dict(architecture="vision", family="vgg", hidden=16, rate=0.001, batch=128)
        resumed = self.new_run("vision_resumed", 1, **options)
        continuous = self.new_run("vision_continuous", 2, **options)
        for family in ("vgg", "resnet", "resnext", "inception"):
            folder = self.new_run(f"vision_cfg_{family}", 1,
                                  architecture="vision", family=family, hidden=16)
            self.assertEqual(load_config(folder)["family"], family)
        invalid = self.new_run("vision_bad_width", 1, architecture="vision", family="vgg", hidden=32)
        raw = json.loads((invalid / "config.json").read_text(encoding="utf8"))
        raw["hidden"] = 24
        (invalid / "config.json").write_text(json.dumps(raw), encoding="utf8")
        failed = self.run_worker(invalid, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("hidden", failed.stderr)

        self.run_worker(resumed)
        result = self.read_result(resumed)
        self.assertIsNone(result["test"])
        self.assertEqual([entry["epoch"] for entry in result["history"]], [1])
        self.assertEqual(len(result["samples"]), 10)
        for sample in result["samples"]:
            self.assert_valid_vision_sample(sample)
        state = self.read_checkpoint(resumed)
        cfg = load_config(resumed)
        self.assertEqual(cfg["architecture"], "vision")
        self.assertEqual(cfg["family"], "vgg")
        self.assertEqual(cfg["hidden"], 16)
        self.assertEqual(state["config"]["architecture"], "vision")
        self.assertEqual(state["config"]["family"], "vgg")
        self.assertEqual(state["config_hash"], config_hash(cfg))
        try:
            from backend.vision import summary
        except ModuleNotFoundError:
            self.skipTest("backend/vision.py ещё не создан")
        info = summary("vgg", 16)
        self.assertEqual(result["params"], info["params"])
        self.assertEqual(result["macs"], info["macs"])
        self.assertEqual(set(result) - {"device", "history", "samples", "test", "params", "macs"}, set())
        checkpoint = (resumed / "checkpoint.pt").read_bytes()

        self.run_worker(resumed, "--test")
        tested = self.read_result(resumed)
        self.assertEqual(tested["history"], result["history"])
        self.assertEqual(tested["test"]["total"], 300)
        self.assertEqual(tested["params"], info["params"])
        self.assertEqual(tested["macs"], info["macs"])
        for sample in tested["samples"]:
            self.assert_valid_vision_sample(sample)
        self.assertEqual((resumed / "checkpoint.pt").read_bytes(), checkpoint)

        self.run_worker(resumed, "--resume")
        self.run_worker(continuous)
        resumed_result = self.read_result(resumed)
        continuous_result = self.read_result(continuous)
        self.assertEqual([entry["epoch"] for entry in resumed_result["history"]], [1, 2])
        for left, right in zip(resumed_result["history"], continuous_result["history"]):
            for name in ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"):
                self.assertAlmostEqual(left[name], right[name], places=9)
        resumed_state = self.read_checkpoint(resumed)
        continuous_state = self.read_checkpoint(continuous)
        for name, tensor in continuous_state["model"].items():
            self.assertTrue(torch.equal(resumed_state["model"][name], tensor), name)

        changed = json.loads((resumed / "config.json").read_text(encoding="utf8"))
        changed["family"] = "resnet"
        (resumed / "config.json").write_text(json.dumps(changed), encoding="utf8")
        failed = self.run_worker(resumed, "--resume", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("family", failed.stderr)
        self.assertEqual(self.read_checkpoint(resumed)["epoch"], 2)

        code = training_script(dict(epochs=1, hidden=16, rate=0.001, batch=128, seed=11,
                                    device="cpu", limit=1000, architecture="vision", family="vgg"))
        source = (ROOT / "backend" / "vision_models.py").read_text(encoding="utf8")
        self.assertIn(source, code)
        self.assertIn("VisionNet('vgg', HIDDEN)", code)
        self.assertIn("torch.optim.Adam(model.parameters(), lr=RATE)", code)
        self.assertIn("mnist_vision_training.py", code)


if __name__ == "__main__":
    unittest.main()
