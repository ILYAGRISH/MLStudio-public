import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
TEXT = ("Съешь же ещё этих мягких французских булок, да выпей чаю. "
        "Широкая электрификация южных губерний даст мощный толчок подъёму сельского хозяйства. "
        "Берегите чистоту родного языка и красоту русской речи. ")
OTHER_TEXT = ("В чащах юга жил бы цитрус? Да, но фальшивый экземпляр! "
              "Весело и дружно ребята шагают по широкой дороге к школе. "
              "Каждый новый день приносит интересные встречи и добрые дела. ")


def base_config(epochs=1, **overrides):
    cfg = dict(architecture="char", text=TEXT, context=8, hidden=32,
               epochs=epochs, rate=0.01, seed=11)
    cfg.update(overrides)
    return cfg


@unittest.skipIf(torch is None, "PyTorch не установлен; запустите тесты в .venv-nn или .venv-course")
class CharWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def new_run(self, name, epochs=1, config=None, **overrides):
        folder = self.root / name
        folder.mkdir()
        cfg = base_config(epochs, **overrides) if config is None else config
        (folder / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False), encoding="utf8")
        return folder

    def write_config(self, folder, cfg):
        (folder / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False), encoding="utf8")

    def run_worker(self, folder, *flags, stdin=None, check=True):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "backend.char_worker", str(folder), *flags],
            cwd=ROOT, input=stdin, capture_output=True, encoding="utf8", timeout=240)
        if check and result.returncode:
            self.fail(f"worker завершился с кодом {result.returncode}\n"
                      f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        return result

    def generate(self, folder, request, check=True):
        payload = request if isinstance(request, str) else json.dumps(request, ensure_ascii=False)
        return self.run_worker(folder, "--generate", stdin=payload, check=check)

    def read_result(self, folder):
        return json.loads((folder / "result.json").read_text(encoding="utf8"))

    def read_checkpoint(self, folder):
        return torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)

    def folder_snapshot(self, folder):
        return {path.name: path.read_bytes() for path in sorted(folder.iterdir()) if path.is_file()}

    def test_reproducible_runs_result_schema_and_demo(self):
        from backend import char_model

        cfg = base_config(epochs=2)
        first = self.new_run("first", config=dict(cfg))
        second = self.new_run("second", config=dict(cfg))
        self.run_worker(first)
        self.run_worker(second)
        left = self.read_result(first)
        right = self.read_result(second)
        self.assertEqual(left, right)
        self.assertEqual(set(left), {"device", "history", "params", "alphabet", "example"})
        self.assertEqual(left["device"], "cpu")
        self.assertEqual([entry["epoch"] for entry in left["history"]], [1, 2])
        for entry in left["history"]:
            self.assertEqual(set(entry), {"epoch", "loss"})
            self.assertTrue(isinstance(entry["loss"], float))
            self.assertGreater(entry["loss"], 0.0)
        alphabet = "".join(sorted(set(TEXT)))
        self.assertEqual(left["alphabet"], alphabet)
        self.assertEqual(left["example"][0], TEXT[0])
        self.assertTrue(set(left["example"]) <= set(alphabet))
        vocab, hidden = len(alphabet), cfg["hidden"]
        expected_params = (vocab * 16 + 3 * (16 * hidden + hidden * hidden + 2 * hidden)
                           + hidden * vocab + vocab)
        self.assertEqual(left["params"], expected_params)

        state = self.read_checkpoint(first)
        self.assertEqual(state["epoch"], 2)
        self.assertEqual(len(state["history"]), 2)
        self.assertIn("optimizer", state)
        self.assertEqual(state["config"]["text"], TEXT)
        other_state = self.read_checkpoint(second)
        for name, tensor in state["model"].items():
            self.assertTrue(torch.equal(tensor, other_state["model"][name]), name)
        self.assertEqual(sorted(path.name for path in first.iterdir()),
                         ["checkpoint.pt", "config.json", "result.json"])

        demo = char_model.demo(dict(cfg))
        self.assertEqual(demo["device"], "cpu")
        self.assertEqual(demo["params"], left["params"])
        self.assertEqual(demo["alphabet"], left["alphabet"])
        self.assertEqual(demo["example"], left["example"])
        self.assertEqual([e["epoch"] for e in demo["history"]], [1, 2])
        for expected, actual in zip(left["history"], demo["history"]):
            self.assertAlmostEqual(expected["loss"], actual["loss"], places=12)

    def test_generate_length_distribution_context_and_no_file_changes(self):
        folder = self.new_run("gen", epochs=1)
        self.run_worker(folder)
        before = self.folder_snapshot(folder)
        prompt = TEXT[:16]
        request = dict(prompt=prompt, temperature=1.0, length=37, seed=5)
        response = self.generate(folder, request)
        self.assertNotIn("\n", response.stdout.strip())
        data = json.loads(response.stdout)
        self.assertEqual(set(data), {"continuation", "top"})
        continuation = data["continuation"]
        self.assertEqual(len(continuation), 37)
        self.assertTrue(set(continuation) <= set(self.read_result(folder)["alphabet"]))
        top = data["top"]
        self.assertEqual(len(top), 8)
        self.assertEqual(len({item["char"] for item in top}), 8)
        probabilities = [item["prob"] for item in top]
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probabilities))
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertLessEqual(sum(probabilities), 1.0 + 1e-6)
        for item in top:
            self.assertEqual(set(item), {"char", "prob"})
            self.assertTrue(isinstance(item["char"], str) and len(item["char"]) == 1)
            self.assertTrue(isinstance(item["prob"], float))

        # Same request is deterministic, and temperature changes probabilities.
        repeated = json.loads(self.generate(folder, request).stdout)
        self.assertEqual(repeated, data)
        cold = json.loads(self.generate(folder, dict(request, temperature=0.2)).stdout)
        hot = json.loads(self.generate(folder, dict(request, temperature=1.8)).stdout)
        self.assertGreaterEqual(cold["top"][0]["prob"], hot["top"][0]["prob"])
        self.assertEqual(len(cold["continuation"]), 37)
        self.assertEqual(len(hot["continuation"]), 37)

        # Only the last context characters of a long prompt matter.
        context = 8
        suffix = TEXT[10:10 + context]
        first_prompt = TEXT[0:8] + suffix
        second_prompt = TEXT[20:28] + suffix
        self.assertNotEqual(first_prompt, second_prompt)
        left = json.loads(self.generate(folder, dict(
            prompt=first_prompt, temperature=0.9, length=21, seed=9)).stdout)
        right = json.loads(self.generate(folder, dict(
            prompt=second_prompt, temperature=0.9, length=21, seed=9)).stdout)
        self.assertEqual(left, right)

        # Invalid requests fail in Russian without a traceback and change nothing.
        bad = self.generate(folder, dict(prompt="Ω", temperature=1.0, length=5, seed=1), check=False)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("prompt", bad.stderr)
        self.assertNotIn("Traceback", bad.stderr)
        self.assertEqual(bad.stdout.strip(), "")
        bad_temp = self.generate(folder, dict(
            prompt=TEXT[0], temperature=3.0, length=5, seed=1), check=False)
        self.assertNotEqual(bad_temp.returncode, 0)
        self.assertIn("temperature", bad_temp.stderr)
        self.assertNotIn("Traceback", bad_temp.stderr)
        bad_length = self.generate(folder, dict(
            prompt=TEXT[0], temperature=1.0, length=0, seed=1), check=False)
        self.assertNotEqual(bad_length.returncode, 0)
        self.assertIn("length", bad_length.stderr)
        bad_json = self.generate(folder, "{not json", check=False)
        self.assertNotEqual(bad_json.returncode, 0)
        self.assertNotIn("Traceback", bad_json.stderr)
        self.assertEqual(self.folder_snapshot(folder), before)

    def test_cyrillic_corpus_alphabet_example_and_generation(self):
        folder = self.new_run("cyrillic", epochs=1)
        self.run_worker(folder)
        result = self.read_result(folder)
        alphabet = result["alphabet"]
        self.assertTrue(any("А" <= char <= "я" for char in alphabet))
        self.assertEqual(alphabet, "".join(sorted(set(TEXT))))
        self.assertTrue(set(result["example"]) <= set(alphabet))
        self.assertEqual(result["example"][0], TEXT[0])
        prompt = "Съешь"
        self.assertTrue(set(prompt) <= set(alphabet))
        data = json.loads(self.generate(folder, dict(
            prompt=prompt, temperature=0.8, length=25, seed=3)).stdout)
        self.assertEqual(len(data["continuation"]), 25)
        self.assertTrue(set(data["continuation"]) <= set(alphabet))
        self.assertEqual(len(data["top"]), 8)
        self.assertTrue(all(item["char"] in alphabet for item in data["top"]))

    def test_resume_equals_continuous_training_and_saves_every_five_epochs(self):
        resumed = self.new_run("resumed", epochs=2)
        self.run_worker(resumed)
        state = self.read_checkpoint(resumed)
        self.assertEqual(state["epoch"], 2)
        self.assertEqual(self.read_result(resumed)["history"][-1]["epoch"], 2)

        cfg = base_config(epochs=1)
        self.write_config(resumed, cfg)
        self.run_worker(resumed, "--resume")
        result = self.read_result(resumed)
        self.assertEqual([entry["epoch"] for entry in result["history"]], [1, 2, 3])

        direct = self.new_run("direct", epochs=3)
        self.run_worker(direct)
        expected = self.read_result(direct)
        self.assertEqual(result["example"], expected["example"])
        self.assertEqual(result["params"], expected["params"])
        self.assertEqual(result["alphabet"], expected["alphabet"])
        for left, right in zip(result["history"], expected["history"]):
            self.assertEqual(left["epoch"], right["epoch"])
            self.assertAlmostEqual(left["loss"], right["loss"], places=9)
        resumed_state = self.read_checkpoint(resumed)
        direct_state = self.read_checkpoint(direct)
        for name, tensor in direct_state["model"].items():
            self.assertTrue(torch.equal(resumed_state["model"][name], tensor), name)
        for key in ("state", "param_groups"):
            self.assertIn(key, resumed_state["optimizer"])

        # Checkpoint at epoch 5 is resumable and matches uninterrupted 6 epochs.
        periodic = self.new_run("periodic", epochs=5)
        self.run_worker(periodic)
        self.assertEqual(self.read_checkpoint(periodic)["epoch"], 5)
        self.assertEqual(len(self.read_result(periodic)["history"]), 5)
        self.write_config(periodic, base_config(epochs=1))
        self.run_worker(periodic, "--resume")
        direct_six = self.new_run("direct_six", epochs=6)
        self.run_worker(direct_six)
        six = self.read_result(periodic)
        expected_six = self.read_result(direct_six)
        self.assertEqual([entry["epoch"] for entry in six["history"]], [1, 2, 3, 4, 5, 6])
        for left, right in zip(six["history"], expected_six["history"]):
            self.assertAlmostEqual(left["loss"], right["loss"], places=9)
        periodic_state = self.read_checkpoint(periodic)
        expected_state = self.read_checkpoint(direct_six)
        for name, tensor in expected_state["model"].items():
            self.assertTrue(torch.equal(periodic_state["model"][name], tensor), name)

    def test_resume_rejects_other_corpus_changed_config_and_integrity_errors(self):
        from backend import char_worker

        folder = self.new_run("guard", epochs=1)
        self.run_worker(folder)
        checkpoint_bytes = (folder / "checkpoint.pt").read_bytes()
        result_bytes = (folder / "result.json").read_bytes()
        state = self.read_checkpoint(folder)
        self.assertEqual(state["epoch"], 1)

        changed = base_config(epochs=1, text=OTHER_TEXT)
        self.write_config(folder, changed)
        failed = self.run_worker(folder, "--resume", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("корпус", failed.stderr)
        self.assertNotIn("Traceback", failed.stderr)
        self.assertEqual((folder / "checkpoint.pt").read_bytes(), checkpoint_bytes)
        self.assertEqual((folder / "result.json").read_bytes(), result_bytes)
        self.assertEqual(self.read_checkpoint(folder)["epoch"], 1)

        changed_hidden = base_config(epochs=1, hidden=64)
        self.write_config(folder, changed_hidden)
        failed = self.run_worker(folder, "--resume", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("hidden", failed.stderr)
        self.assertNotIn("Traceback", failed.stderr)
        self.assertEqual(self.read_checkpoint(folder)["epoch"], 1)

        # Changed corpus is also rejected by --generate without modifying files.
        self.write_config(folder, base_config(epochs=1, text=OTHER_TEXT))
        request = json.dumps(dict(prompt=OTHER_TEXT[0], temperature=1.0, length=5, seed=1),
                             ensure_ascii=False)
        failed = self.generate(folder, request, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("корпус", failed.stderr)
        self.assertNotIn("Traceback", failed.stderr)
        self.assertEqual(failed.stdout.strip(), "")
        self.assertEqual((folder / "checkpoint.pt").read_bytes(), checkpoint_bytes)
        self.assertEqual((folder / "result.json").read_bytes(), result_bytes)

        # A tampered weight is detected through the checkpoint integrity hash.
        tampered = self.new_run("tampered", epochs=1)
        self.run_worker(tampered)
        saved = self.read_checkpoint(tampered)
        name = next(iter(saved["model"]))
        saved["model"][name] = saved["model"][name].clone()
        saved["model"][name].view(-1)[0] += 1.0
        torch.save(saved, tampered / "checkpoint.pt")
        with self.assertRaises(char_worker.WorkerError) as caught:
            char_worker.load_checkpoint(tampered)
        self.assertIn("целостност", str(caught.exception))

        # Corrupted bytes and missing checkpoint produce friendly errors.
        broken = self.new_run("broken", epochs=1)
        (broken / "checkpoint.pt").write_bytes(b"not a checkpoint")
        with self.assertRaises(char_worker.WorkerError) as caught:
            char_worker.load_checkpoint(broken)
        self.assertIn("checkpoint.pt", str(caught.exception))
        missing = self.new_run("missing", epochs=1)
        with self.assertRaises(char_worker.WorkerError) as caught:
            char_worker.load_checkpoint(missing)
        self.assertIn("не найдена", str(caught.exception))
        failed = self.run_worker(missing, "--generate", stdin="{}", check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertNotIn("Traceback", failed.stderr)
        self.assertEqual(failed.stdout.strip(), "")

    def test_invalid_configs_are_rejected_in_russian_without_traceback(self):
        from backend import char_model, char_worker

        cases = [
            (dict(architecture="rnn"), "architecture"),
            (dict(context=12), "context"),
            (dict(hidden=24), "hidden"),
            (dict(epochs=0), "epochs"),
            (dict(epochs=151), "epochs"),
            (dict(rate=0.00001), "rate"),
            (dict(rate=0.06), "rate"),
            (dict(seed=-1), "seed"),
            (dict(seed=1000001), "seed"),
            (dict(text="абв"), "Длина текста"),
            (dict(text="а" * 6001), "Длина текста"),
            (dict(text="".join(chr(0x400 + i) for i in range(129))), "различных символов"),
            (dict(context=True), "context"),
        ]
        for overrides, needle in cases:
            with self.subTest(overrides=list(overrides)):
                raw = base_config(**overrides)
                with self.assertRaises(char_model.CharError) as caught:
                    char_model.validate_config(raw)
                self.assertIn(needle, str(caught.exception))
        missing = base_config()
        missing.pop("text")
        with self.assertRaises(char_model.CharError) as caught:
            char_model.validate_config(missing)
        self.assertIn("text", str(caught.exception))

        folder = self.new_run("bad", epochs=1)
        raw = json.loads((folder / "config.json").read_text(encoding="utf8"))
        raw["context"] = 12
        self.write_config(folder, raw)
        failed = self.run_worker(folder, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Ошибка:", failed.stderr)
        self.assertIn("context", failed.stderr)
        self.assertNotIn("Traceback", failed.stderr)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["config.json"])

    def test_training_uses_all_positions_including_tail(self):
        from backend import char_model

        windows = char_model.make_windows(TEXT, 8)
        covered = []
        for inputs, targets in windows:
            self.assertEqual(len(inputs), len(targets))
            self.assertGreaterEqual(len(inputs), 1)
            self.assertLessEqual(len(inputs), 8)
            covered.extend(targets)
        # Verify every next-character position 1..len(TEXT)-1 is covered exactly once.
        self.assertEqual(len(covered), len(TEXT) - 1)
        # The last target must be the last character of the corpus.
        self.assertEqual(windows[-1][1][-1], char_model.encode_mapping(
            char_model.alphabet_of(TEXT))[TEXT[-1]])
        # Consecutive full windows overlap by a boundary character.
        for (first_in, first_out), (second_in, second_out) in zip(windows, windows[1:]):
            if len(first_in) == 8:
                self.assertEqual(first_out[-1], second_in[0])


if __name__ == "__main__":
    unittest.main()
