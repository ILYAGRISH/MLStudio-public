import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - depends on the interpreter
    np = torch = F = None

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "storage" / "datasets" / "mnist" / "raw"
BASE_CONFIG = dict(architecture="latent", variant="vae", latent=8, limit=1000,
                   epochs=1, rate=0.003, seed=42, beta=0.005, noise=0.2,
                   device="cpu")


@unittest.skipIf(torch is None or np is None, "Нужны PyTorch и NumPy; запустите в .venv-nn")
@unittest.skipUnless((RAW / "train-images-idx3-ubyte.gz").is_file(),
                     "реальные файлы MNIST не найдены в storage/datasets/mnist/raw")
class LatentWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend import latent_model as lm
        cls.lm = lm
        # One real-data preparation shared by numerical checks (train files only).
        base = lm.validate_config(BASE_CONFIG)
        cls.shared = lm.prepare(base, RAW)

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
        from backend import latent_worker

        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(stdin or "")), \
                redirect_stdout(out), redirect_stderr(err):
            code = latent_worker.main([str(folder), *flags])
        stdout, stderr = out.getvalue(), err.getvalue()
        self.assertIs(type(code), int, f"main() должен вернуть int, получено {code!r}")
        if check and code != 0:
            self.fail(f"worker завершился с кодом {code}\nstdout:\n{stdout}\nstderr:\n{stderr}")
        return code, stdout, stderr

    def run_cli(self, folder, *flags, stdin=None, check=True, timeout=240):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "backend.latent_worker", str(folder), *flags],
            cwd=ROOT, input=stdin, capture_output=True, encoding="utf8",
            errors="replace", timeout=timeout)
        if check and result.returncode != 0:
            self.fail(f"CLI завершился с кодом {result.returncode}\n"
                      f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        return result

    def predict_main(self, folder, request):
        _, stdout, _ = self.run_main(
            folder, "--predict", stdin=json.dumps(request, ensure_ascii=False))
        return json.loads(stdout)

    def read_result(self, folder):
        return json.loads((folder / "result.json").read_text(encoding="utf8"))

    def read_checkpoint(self, folder):
        return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)

    def snapshot(self, folder, names=None):
        if names is None:
            names = sorted(path.name for path in folder.iterdir() if path.is_file())
        return {name: (folder / name).read_bytes() for name in names}

    def assert_metrics(self, metrics, variant, beta):
        self.assertEqual(set(metrics), {"loss", "bce", "kl", "mse"})
        for key in ("loss", "bce", "kl", "mse"):
            value = metrics[key]
            self.assertIs(type(value), float, key)
            self.assertTrue(math.isfinite(value), key)
            self.assertGreaterEqual(value, 0.0, key)
        if variant == "ae":
            self.assertEqual(metrics["kl"], 0.0)
            self.assertAlmostEqual(metrics["loss"], metrics["bce"], places=9)
        else:
            self.assertGreater(metrics["kl"], 0.0)
            self.assertAlmostEqual(metrics["loss"],
                                   metrics["bce"] + beta * metrics["kl"], places=6)

    def assert_result(self, result, cfg, epochs, test=False):
        self.assertEqual(set(result), {"params", "device", "sizes", "history",
                                       "best_epoch", "validation", "test", "preview"})
        self.assertIs(type(result["params"]), int)
        self.assertGreater(result["params"], 0)
        self.assertEqual(result["device"], "cpu")
        sizes = result["sizes"]
        self.assertEqual(set(sizes), {"train", "validation", "test"})
        for key in ("train", "validation", "test"):
            self.assertIs(type(sizes[key]), int, key)
            self.assertGreater(sizes[key], 0)
        self.assertEqual(sizes["train"], cfg["limit"])
        self.assertEqual(sizes["validation"], 10_000)
        self.assertEqual(sizes["test"], 10_000)

        history = result["history"]
        self.assertIsInstance(history, list)
        self.assertEqual(len(history), epochs)
        for number, entry in enumerate(history, start=1):
            self.assertEqual(set(entry), {"epoch", "loss", "validation", "bce", "kl", "mse"})
            self.assertEqual(entry["epoch"], number)
            self.assertIs(type(entry["epoch"]), int)
            self.assertIs(type(entry["loss"]), float)
            self.assertTrue(math.isfinite(entry["loss"]))
            self.assertGreaterEqual(entry["loss"], 0.0)
            for key in ("bce", "kl", "mse"):
                self.assertIs(type(entry[key]), float)
                self.assertTrue(math.isfinite(entry[key]))
                self.assertGreaterEqual(entry[key], 0.0)
            self.assertIs(type(entry["validation"]), float)
            if cfg["variant"] == "ae":
                self.assertEqual(entry["kl"], 0.0)
                self.assertAlmostEqual(entry["validation"], entry["bce"], places=9)
            else:
                self.assertAlmostEqual(entry["validation"],
                                       entry["bce"] + cfg["beta"] * entry["kl"], places=6)

        losses = [entry["validation"] for entry in history]
        best_epoch = result["best_epoch"]
        self.assertIs(type(best_epoch), int)
        self.assertEqual(best_epoch, losses.index(min(losses)) + 1)
        self.assert_metrics(result["validation"], cfg["variant"], cfg["beta"])
        best_entry = history[best_epoch - 1]
        self.assertAlmostEqual(result["validation"]["loss"], best_entry["validation"], places=9)
        for key in ("bce", "kl", "mse"):
            self.assertAlmostEqual(result["validation"][key], best_entry[key], places=9)

        preview = result["preview"]
        self.assertIsInstance(preview, list)
        self.assertEqual(len(preview), 10)
        for label, row in enumerate(preview):
            self.assertEqual(set(row), {"label", "image", "reconstruction", "z", "mse"})
            self.assertEqual(row["label"], label)
            self.assertIs(type(row["label"]), int)
            for key in ("image", "reconstruction"):
                pixels = row[key]
                self.assertEqual(len(pixels), 784)
                self.assertTrue(all(type(value) is int and 0 <= value <= 255 for value in pixels))
            self.assertIsInstance(row["z"], list)
            self.assertEqual(len(row["z"]), cfg["latent"])
            self.assertTrue(all(math.isfinite(value) for value in row["z"]))
            self.assertIs(type(row["mse"]), float)
            self.assertTrue(math.isfinite(row["mse"]) and row["mse"] >= 0.0)
            manual = float(np.mean(
                ((np.asarray(row["reconstruction"], dtype=np.float64) / 255.0
                  - np.asarray(row["image"], dtype=np.float64) / 255.0) ** 2)))
            self.assertAlmostEqual(row["mse"], manual, places=6)

        if test:
            self.assert_metrics(result["test"], cfg["variant"], cfg["beta"])
        else:
            self.assertIsNone(result["test"])

    def test_arithmetic_identity_and_slope(self):
        lm = self.lm
        net = lm.build_model(BASE_CONFIG).eval()
        result = lm.arithmetic(net, self.shared)
        original = np.array(result['originals'])
        self.assertLess(abs(lm.slant(original[1])[0]), .03)
        self.assertGreater(lm.slant(original[-1])[0], .4)
        # Для единицы при α=1 перенос должен дать код второй единицы,
        # при α=0 — обычную реконструкцию первой.
        with torch.no_grad():
            pair = torch.tensor(original[[1, 10]], dtype=torch.float32) / 255
            expected = (net(pair).sigmoid().reshape(2, -1) * 255).round().numpy()
        actual = [result['decoded'][1][result['scales'].index(a)] for a in (0, 1)]
        np.testing.assert_allclose(actual, expected, atol=1)

    def test_config_validation_and_split(self):
        lm = self.lm
        normalized = lm.validate_config(dict(BASE_CONFIG, variant="AE", device="CPU",
                                             architecture=" Latent "))
        self.assertEqual(normalized["variant"], "ae")
        self.assertEqual(normalized["device"], "cpu")
        self.assertEqual(normalized["architecture"], "latent")
        self.assertEqual(normalized["latent"], 8)
        accepted = dict(BASE_CONFIG, variant="cvae", latent=32, limit=50_000,
                        epochs=30, rate=0.01, seed=1_000_000, beta=0.0,
                        noise=0.0, device="auto")
        self.assertEqual(lm.validate_config(accepted)["latent"], 32)
        self.assertEqual(lm.validate_config(dict(accepted, rate=0.0001, beta=0.05,
                                                 noise=0.8, seed=0))["noise"], 0.8)
        invalid = [
            {"architecture": "news"}, {"variant": "gan"}, {"variant": 1},
            {"latent": 4}, {"latent": True}, {"latent": 8.5}, {"limit": 999},
            {"limit": 50_001}, {"epochs": 0}, {"epochs": 31}, {"epochs": True},
            {"rate": 0.00009}, {"rate": 0.0101}, {"rate": True}, {"seed": -1},
            {"seed": 1_000_001}, {"beta": -0.001}, {"beta": 0.051},
            {"noise": -0.1}, {"noise": 0.81}, {"device": "tpu"}, {"device": None},
        ]
        for change in invalid:
            with self.subTest(change=change):
                with self.assertRaises((ValueError, lm.LatentError)):
                    lm.validate_config(dict(BASE_CONFIG, **change))
        missing = dict(BASE_CONFIG)
        missing.pop("beta")
        with self.assertRaises(ValueError):
            lm.validate_config(missing)

        lm.configure_cpu(42)
        self.assertLessEqual(torch.get_num_threads(), lm.THREADS)
        self.assertEqual(lm.resolve_device("cpu"), torch.device("cpu"))
        if not torch.cuda.is_available():
            with self.assertRaises(ValueError):
                lm.resolve_device("cuda")

        cfg = lm.validate_config(BASE_CONFIG)
        seen = []
        original_read_images = lm.read_images

        def spy(path):
            seen.append(Path(path).name)
            return original_read_images(path)

        with patch.object(lm, "read_images", side_effect=spy):
            data = lm.prepare(cfg, RAW)
        self.assertEqual(seen, [lm.TRAIN_FILES[0]])
        self.assertEqual(data["train_x"].shape, (1000, 784))
        self.assertEqual(data["train_y"].shape, (1000,))
        self.assertEqual(data["val_x"].shape, (10_000, 784))
        self.assertEqual(data["val_y"].shape, (10_000,))
        self.assertEqual(data["sizes"], {"train": 1000, "validation": 10_000, "test": 10_000})
        self.assertTrue(torch.isfinite(data["train_x"]).all())
        self.assertGreaterEqual(float(data["train_x"].min()), 0.0)
        self.assertLessEqual(float(data["train_x"].max()), 1.0)
        self.assertEqual(set(int(v) for v in data["val_y"].tolist()), set(range(10)))

        images = original_read_images(RAW / lm.TRAIN_FILES[0])
        labels = lm.read_labels(RAW / lm.TRAIN_FILES[1])
        order = np.random.default_rng(lm.SPLIT_SEED).permutation(len(images))
        train_index = order[:50_000][:1000]
        val_index = order[50_000:60_000]
        np.testing.assert_array_equal(data["train_images"],
                                      images[train_index].reshape(1000, -1))
        np.testing.assert_array_equal(data["val_images"],
                                      images[val_index].reshape(10_000, -1))
        np.testing.assert_array_equal(data["train_y"].numpy(), labels[train_index])
        np.testing.assert_array_equal(data["val_y"].numpy(), labels[val_index])

        test_seen = []
        original_load_split = lm.load_split

        def test_spy(raw, names, title):
            test_seen.append(tuple(names))
            return original_load_split(raw, names, title)

        with patch.object(lm, "load_split", side_effect=test_spy):
            test_data = lm.load_test(cfg, RAW)
        self.assertEqual(test_seen, [lm.TEST_FILES])
        self.assertEqual(test_data["test_x"].shape, (10_000, 784))
        self.assertEqual(test_data["test_y"].shape, (10_000,))

    def test_loss_formulas_noise_and_clean_validation(self):
        lm = self.lm
        shared = self.shared
        tiny = {
            "train_x": shared["train_x"][:64],
            "train_y": shared["train_y"][:64],
            "train_images": shared["train_images"][:64],
            "val_x": shared["val_x"][:64],
            "val_y": shared["val_y"][:64],
            "val_images": shared["val_images"][:64],
        }
        for variant in ("ae", "vae", "cvae"):
            with self.subTest(variant=variant):
                cfg = lm.validate_config(dict(BASE_CONFIG, variant=variant, latent=8,
                                              beta=0.01, noise=0.5, rate=0.005))
                lm.configure_cpu(123)
                net = lm.build_model(cfg)
                metrics = lm.evaluate(net, tiny, cfg, "validation")
                self.assert_metrics(metrics, variant, cfg["beta"])

                net.eval()
                with torch.inference_mode():
                    x = tiny["val_x"]
                    y = tiny["val_y"]
                    mu, logvar = net.encode(x)
                    if variant == "ae":
                        self.assertIsNone(logvar)
                    logits = net.decode(mu, y if variant == "cvae" else None)
                    flat = logits.reshape(len(x), -1)
                    target = x.reshape(len(x), -1)
                    bce = float(F.binary_cross_entropy_with_logits(flat, target).item())
                    mse = float(((torch.sigmoid(flat) - target) ** 2).mean().item())
                    self.assertAlmostEqual(metrics["bce"], bce, places=5)
                    self.assertAlmostEqual(metrics["mse"], mse, places=5)
                    if variant != "ae":
                        kl = float((-0.5 * torch.sum(
                            1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean().item())
                        self.assertAlmostEqual(metrics["kl"], kl, places=5)

                # Validation never uses cfg["noise"].
                quiet = lm.evaluate(net, tiny, dict(cfg, noise=0.0), "validation")
                loud = lm.evaluate(net, tiny, dict(cfg, noise=0.8), "validation")
                self.assertEqual(quiet, loud)

                # Same seed gives identical epoch and weights; noise changes the update.
                lm.configure_cpu(7)
                first = lm.build_model(cfg)
                lm.configure_cpu(7)
                second = lm.build_model(cfg)
                second.load_state_dict({name: value.clone()
                                        for name, value in first.state_dict().items()})
                opt1 = torch.optim.Adam(first.parameters(), lr=cfg["rate"])
                opt2 = torch.optim.Adam(second.parameters(), lr=cfg["rate"])
                loss1 = lm.train_epoch(first, opt1, tiny, cfg, 1)
                loss2 = lm.train_epoch(second, opt2, tiny, cfg, 1)
                self.assertIs(type(loss1), float)
                self.assertTrue(math.isfinite(loss1) and loss1 > 0.0)
                self.assertEqual(loss1, loss2)
                for name, value in first.state_dict().items():
                    torch.testing.assert_close(value, second.state_dict()[name],
                                               atol=0, rtol=0)

                lm.configure_cpu(7)
                third = lm.build_model(cfg)
                third.load_state_dict({name: value.clone()
                                       for name, value in first.state_dict().items()})
                opt3 = torch.optim.Adam(third.parameters(), lr=cfg["rate"])
                clean_cfg = dict(cfg, noise=0.0)
                changed = lm.train_epoch(third, opt3, tiny, clean_cfg, 1)
                self.assertTrue(math.isfinite(changed))
                self.assertNotEqual(changed, loss1)

                if variant == "cvae":
                    net.eval()
                    with torch.inference_mode():
                        mu, _ = net.encode(tiny["val_x"][:2])
                        out0 = net.decode(mu, torch.tensor([0, 0]))
                        out1 = net.decode(mu, torch.tensor([1, 1]))
                    self.assertFalse(torch.allclose(out0, out1))
                    with self.assertRaises(ValueError):
                        net.decode(mu, None)

    def test_vae_resume_matches_direct_and_test_lock(self):
        resumed = self.new_run("resumed", epochs=1, latent=8)
        direct = self.new_run("direct", epochs=2, latent=8)
        cfg = self.lm.validate_config(dict(BASE_CONFIG, epochs=2))

        self.run_main(resumed)
        initial = self.read_result(resumed)
        self.assert_result(initial, dict(cfg, epochs=1), 1)
        self.assertEqual(sorted(self.snapshot(resumed)),
                         ["checkpoint.pt", "config.json", "result.json"])
        checkpoint = self.read_checkpoint(resumed)
        self.assertEqual(checkpoint["version"], 1)
        for key in ("latest", "best", "optimizer", "result", "config", "dataset"):
            self.assertIn(key, checkpoint)

        self.run_main(resumed, "--resume")
        self.run_main(direct)
        left, right = self.read_result(resumed), self.read_result(direct)
        self.assert_result(left, cfg, 2)
        self.assert_result(right, cfg, 2)
        self.assertEqual(left, right)
        left_state = self.read_checkpoint(resumed)["latest"]
        right_state = self.read_checkpoint(direct)["latest"]
        self.assertEqual(set(left_state), set(right_state))
        for name, tensor in right_state.items():
            torch.testing.assert_close(left_state[name], tensor, atol=0, rtol=0)

        # Preview images really are the first validation examples of each class.
        data = self.lm.prepare(cfg, RAW)
        for row in left["preview"]:
            position = int((data["val_y"] == row["label"]).nonzero(as_tuple=False)[0, 0])
            self.assertEqual(row["image"], data["val_images"][position].tolist())

        # Config changes are rejected without touching artifacts.
        artifacts = ("checkpoint.pt", "result.json")
        before = self.snapshot(direct, artifacts)
        for change in ({"beta": 0.02}, {"noise": 0.3}, {"latent": 16}, {"epochs": 3}):
            with self.subTest(change=change):
                changed = dict(BASE_CONFIG, epochs=2)
                changed.update(change)
                self.write_config(direct, changed)
                code, _, stderr = self.run_main(direct, "--resume", check=False)
                self.assertEqual(code, 1)
                self.assertIn("Ошибка", stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(self.snapshot(direct, artifacts), before)
        self.write_config(direct, dict(BASE_CONFIG, epochs=2))

        # --test uses the best model once, then both --test and --resume are locked.
        before = self.read_result(resumed)
        self.run_main(resumed, "--test")
        after = self.read_result(resumed)
        self.assert_result(after, cfg, 2, test=True)
        for key in ("params", "device", "sizes", "history", "best_epoch",
                    "validation", "preview"):
            self.assertEqual(after[key], before[key], key)
        locked = self.snapshot(resumed)
        for flag in ("--test", "--resume"):
            code, _, stderr = self.run_main(resumed, flag, check=False)
            self.assertEqual(code, 1)
            self.assertIn("Ошибка", stderr)
            self.assertNotIn("Traceback", stderr)
            self.assertEqual(self.snapshot(resumed), locked)

    def assert_payload(self, payload, cfg, expected_transfer):
        self.assertEqual(set(payload), {"input", "reconstruction", "mu", "sigma",
                                        "decoded", "interpolation", "generated",
                                        "transfer", "neighbors", "mse"})
        for key in ("input", "reconstruction", "decoded"):
            pixels = payload[key]
            self.assertEqual(len(pixels), 784, key)
            self.assertTrue(all(type(value) is int and 0 <= value <= 255
                                for value in pixels), key)
        self.assertEqual(len(payload["mu"]), cfg["latent"])
        self.assertTrue(all(math.isfinite(value) for value in payload["mu"]))
        if cfg["variant"] == "ae":
            self.assertEqual(payload["sigma"], [])
        else:
            self.assertEqual(len(payload["sigma"]), cfg["latent"])
            self.assertTrue(all(math.isfinite(value) and value > 0.0
                                for value in payload["sigma"]))
        self.assertIs(type(payload["mse"]), float)
        self.assertTrue(math.isfinite(payload["mse"]) and payload["mse"] >= 0.0)
        interpolation = payload["interpolation"]
        self.assertEqual(len(interpolation), 9)
        for image in interpolation:
            self.assertEqual(len(image), 784)
            self.assertTrue(all(type(value) is int and 0 <= value <= 255
                                for value in image))
        generated = payload["generated"]
        self.assertEqual(len(generated), 10)
        for image in generated:
            self.assertEqual(len(image), 784)
            self.assertTrue(all(type(value) is int and 0 <= value <= 255
                                for value in image))
        transfer = payload["transfer"]
        if expected_transfer:
            self.assertEqual(len(transfer), 10)
            for image in transfer:
                self.assertEqual(len(image), 784)
                self.assertTrue(all(type(value) is int and 0 <= value <= 255
                                    for value in image))
        else:
            self.assertEqual(transfer, [])
        neighbors = payload["neighbors"]
        self.assertEqual(len(neighbors), 5)
        distances = []
        for row in neighbors:
            self.assertEqual(set(row), {"label", "image", "distance"})
            self.assertIs(type(row["label"]), int)
            self.assertTrue(0 <= row["label"] <= 9)
            self.assertEqual(len(row["image"]), 784)
            self.assertTrue(all(type(value) is int and 0 <= value <= 255
                                for value in row["image"]))
            self.assertIs(type(row["distance"]), float)
            self.assertTrue(math.isfinite(row["distance"]) and row["distance"] >= 0.0)
            distances.append(row["distance"])
        self.assertEqual(distances, sorted(distances))

    def test_ae_worker_cli_predict_and_request_validation(self):
        cfg_dict = dict(BASE_CONFIG, variant="ae", beta=0.01, noise=0.2)
        cfg = self.lm.validate_config(cfg_dict)
        folder = self.new_run("ae", variant="ae", beta=0.01, noise=0.2)
        self.run_main(folder)
        result = self.read_result(folder)
        self.assert_result(result, cfg, 1)
        preview = result["preview"]
        saved = self.snapshot(folder)

        request = {"a": 0, "b": 1, "label": 2, "noise": 0.0, "seed": 7,
                   "image": None, "z": None}
        payload = self.predict_main(folder, request)
        self.assert_payload(payload, cfg, expected_transfer=False)
        self.assertEqual(payload["input"], preview[0]["image"])
        self.assertEqual(payload["reconstruction"], preview[0]["reconstruction"])
        self.assertEqual(payload["decoded"], payload["reconstruction"])
        self.assertEqual(payload["interpolation"][0], payload["decoded"])
        for left, right in zip(payload["mu"], preview[0]["z"]):
            self.assertAlmostEqual(left, right, delta=1e-6)
        self.assertAlmostEqual(payload["mse"], preview[0]["mse"], delta=1e-6)
        manual = float(np.mean(
            ((np.asarray(payload["reconstruction"], dtype=np.float64) / 255.0
              - np.asarray(preview[0]["image"], dtype=np.float64) / 255.0) ** 2)))
        self.assertAlmostEqual(payload["mse"], manual, places=6)
        self.assertEqual(self.snapshot(folder), saved)

        # Real CLI JSON stdin -> single-line JSON stdout, artifacts untouched.
        cli = self.run_cli(folder, "--predict", stdin=json.dumps(request))
        self.assertNotIn("\n", cli.stdout.strip())
        self.assertEqual(json.loads(cli.stdout), payload)
        self.assertEqual(self.snapshot(folder), saved)

        # Image override replaces example a.
        override = dict(request, image=preview[3]["image"], a=0, b=3)
        replaced = self.predict_main(folder, override)
        self.assertEqual(replaced["input"], preview[3]["image"])
        self.assertEqual(replaced["reconstruction"], preview[3]["reconstruction"])

        # Noise changes only the input stream; same seed is reproducible.
        noisy = dict(request, noise=0.5, seed=11)
        first = self.predict_main(folder, noisy)
        second = self.predict_main(folder, noisy)
        self.assertEqual(first, second)
        self.assertNotEqual(first["input"], preview[0]["image"])
        self.assert_payload(first, cfg, expected_transfer=False)
        other = self.predict_main(folder, dict(noisy, seed=12))
        self.assertNotEqual(other["input"], first["input"])

        # Manual z decoding replaces only decoded/interpolation input is unchanged.
        manual_z = [0.25] * cfg["latent"]
        decoded = self.predict_main(folder, dict(request, z=manual_z))
        self.assert_payload(decoded, cfg, expected_transfer=False)
        self.assertNotEqual(decoded["decoded"], payload["decoded"])
        self.assertEqual(decoded["reconstruction"], payload["reconstruction"])
        self.assertEqual(decoded["interpolation"], payload["interpolation"])

        # Invalid requests fail cleanly and do not touch artifacts.
        bad_requests = [
            dict(request, a=10), dict(request, b=-1), dict(request, label=10),
            dict(request, noise=0.9), dict(request, seed=True),
            dict(request, image=[0] * 783), dict(request, image=[256] + [0] * 783),
            dict(request, z=[0.0] * (cfg["latent"] - 1)),
            dict(request, z=[True] * cfg["latent"]),
        ]
        for bad in bad_requests:
            with self.subTest(bad=bad):
                code, _, stderr = self.run_main(
                    folder, "--predict", stdin=json.dumps(bad), check=False)
                self.assertEqual(code, 1)
                self.assertIn("Ошибка", stderr)
                self.assertNotIn("Traceback", stderr)
                self.assertEqual(self.snapshot(folder), saved)

    def test_cvae_conditioning_transfer_generation_and_test(self):
        cfg_dict = dict(BASE_CONFIG, variant="cvae", latent=8, beta=0.01,
                        noise=0.1, seed=19)
        cfg = self.lm.validate_config(cfg_dict)
        folder = self.new_run("cvae", variant="cvae", latent=8, beta=0.01,
                              noise=0.1, seed=19)
        self.run_main(folder)
        result = self.read_result(folder)
        self.assert_result(result, cfg, 1)
        preview = result["preview"]

        request = {"a": 1, "b": 2, "label": 5, "noise": 0.0, "seed": 3,
                   "image": None, "z": None}
        payload = self.predict_main(folder, request)
        self.assert_payload(payload, cfg, expected_transfer=True)
        # Reconstruction is conditioned on a; decoded/interpolation on label.
        self.assertEqual(payload["reconstruction"], preview[1]["reconstruction"])
        self.assertAlmostEqual(payload["mse"], preview[1]["mse"], delta=1e-6)
        self.assertEqual(payload["decoded"], payload["transfer"][5])
        self.assertEqual(payload["interpolation"][0], payload["decoded"])
        self.assertNotEqual(payload["decoded"], payload["reconstruction"])
        self.assertGreater(len({tuple(image) for image in payload["generated"]}), 1)

        same = self.predict_main(folder, dict(request, label=1))
        self.assertEqual(same["reconstruction"], preview[1]["reconstruction"])
        self.assertEqual(same["decoded"], same["reconstruction"])
        self.assertEqual(same["decoded"], same["transfer"][1])
        self.assertEqual(same["reconstruction"], preview[1]["reconstruction"])

        manual = self.predict_main(folder, dict(request, z=[0.5] * cfg["latent"]))
        self.assertEqual(manual["reconstruction"], payload["reconstruction"])
        self.assertEqual(manual["transfer"], payload["transfer"])
        self.assertNotEqual(manual["decoded"], payload["decoded"])
        repeat = self.predict_main(folder, dict(request, z=[0.5] * cfg["latent"]))
        self.assertEqual(manual["decoded"], repeat["decoded"])
        self.assertNotEqual(payload["generated"],
                            self.predict_main(folder, dict(request, seed=4))["generated"])

        self.run_main(folder, "--test")
        tested = self.read_result(folder)
        self.assert_result(tested, cfg, 1, test=True)
        for key in ("params", "device", "sizes", "history", "best_epoch",
                    "validation", "preview"):
            self.assertEqual(tested[key], result[key], key)


if __name__ == "__main__":
    unittest.main()
