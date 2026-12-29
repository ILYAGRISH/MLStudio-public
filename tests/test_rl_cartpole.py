"""L15 CartPole: DQN/CEM worker and neural-subprocess API tests.

Worker tests need torch + gymnasium (run in .venv-nn).  API tests need FastAPI
(run in .venv) and a ready .venv-nn with rl_worker dependencies; otherwise they
are skipped.  The isolated API test swaps only neural.NeuralRuns.directory so
the real storage is never modified.
"""
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
    import gymnasium  # noqa: F401
    from backend import rl_worker
except ImportError:  # pragma: no cover - depends on interpreter environment
    torch = None
    rl_worker = None

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import neural, rl_cartpole
except ImportError:  # pragma: no cover - depends on interpreter environment
    FastAPI = TestClient = neural = rl_cartpole = None

BASE = dict(architecture="rl_cartpole", algorithm="dqn", episodes=10, seed=42, device="cpu")


def make_folder(root, name, **overrides):
    folder = root / name
    folder.mkdir()
    cfg = dict(BASE)
    cfg.update(overrides)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    return folder


def digest(folder):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.iterdir()) if path.is_file()}


@unittest.skipIf(torch is None, "requires PyTorch and Gymnasium (.venv-nn)")
class CartPoleWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_main(self, folder, *flags, stdin=None, check=True):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(stdin or "")), \
                redirect_stdout(out), redirect_stderr(err):
            code = rl_worker.main([str(folder), *flags])
        if check and code != 0:
            self.fail(f"worker exited {code}\nstdout:\n{out.getvalue()}\nstderr:\n{err.getvalue()}")
        return code, out.getvalue(), err.getvalue()

    def test_validation_and_disabled_actions(self):
        for overrides, needle in [
            ({"architecture": "latent"}, "architecture"),
            ({"algorithm": "ppo"}, "algorithm"),
            ({"episodes": 9}, "episodes"),
            ({"episodes": 301}, "episodes"),
            ({"episodes": True}, "episodes"),
            ({"seed": -1}, "seed"),
            ({"seed": 1_000_001}, "seed"),
            ({"device": "tpu"}, "device"),
        ]:
            cfg = dict(BASE, **overrides)
            with self.subTest(overrides=overrides):
                with self.assertRaises(rl_worker.WorkerError) as caught:
                    rl_worker.validate_config(cfg)
                self.assertIn(needle, str(caught.exception))
        folder = make_folder(self.root, "guard")
        for flag in ("--resume", "--test"):
            code, _, err = self.run_main(folder, flag, check=False)
            self.assertNotEqual(code, 0)
            self.assertIn("продолжение", err)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["config.json"])

    def test_dqn_deterministic_best_checkpoint_and_replay(self):
        first = make_folder(self.root, "dqn1")
        second = make_folder(self.root, "dqn2")
        self.run_main(first)
        self.run_main(second)
        result = json.loads((first / "result.json").read_text(encoding="utf8"))
        twin = json.loads((second / "result.json").read_text(encoding="utf8"))
        self.assertEqual(result, twin)
        self.assertEqual(set(result), {"history", "best_score", "best_episode", "device"})
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(len(result["history"]), 10)
        self.assertEqual([row["episode"] for row in result["history"]], list(range(1, 11)))
        for row in result["history"]:
            self.assertEqual(set(row), {"episode", "reward", "mean", "evaluation", "loss"})
            self.assertTrue(all(isinstance(row[name], float) for name in
                                ("reward", "mean", "evaluation", "loss")))
        self.assertEqual(result["best_score"], max(row["evaluation"] for row in result["history"]))
        self.assertEqual(result["best_episode"],
                         result["history"][[row["evaluation"] for row in result["history"]]
                                           .index(result["best_score"])]["episode"])
        state = torch.load(first / "checkpoint.pt", map_location="cpu", weights_only=True)
        other = torch.load(second / "checkpoint.pt", map_location="cpu", weights_only=True)
        self.assertEqual(state["result"], result)
        self.assertTrue(all(torch.is_tensor(value) for value in state["model"].values()))
        for name, tensor in state["model"].items():
            self.assertTrue(torch.equal(tensor, other["model"][name]), name)
        before = digest(first)
        answers = []
        for _ in range(2):
            _, stdout, _ = self.run_main(first, "--replay",
                                         stdin=json.dumps({"seed": 7, "random": False}))
            answers.append(json.loads(stdout))
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(set(answers[0]), {"frames", "reward", "terminated", "truncated"})
        self.assertEqual(len(answers[0]["frames"]), int(answers[0]["reward"]) + 1)
        self.assertTrue(all(len(frame) == 4 for frame in answers[0]["frames"]))
        self.assertEqual(digest(first), before)

    def test_cem_iterations_use_honest_history_and_replay(self):
        folder = make_folder(self.root, "cem", algorithm="cem")
        self.run_main(folder)
        result = json.loads((folder / "result.json").read_text(encoding="utf8"))
        self.assertEqual(len(result["history"]), 10)
        self.assertTrue(all(set(row) == {"episode", "reward", "mean", "evaluation"}
                            for row in result["history"]))
        self.assertEqual(result["best_score"], max(row["evaluation"] for row in result["history"]))
        before = digest(folder)
        _, stdout, _ = self.run_main(folder, "--replay",
                                     stdin=json.dumps({"seed": 7, "random": True}))
        answer = json.loads(stdout)
        self.assertEqual(set(answer), {"frames", "reward", "terminated", "truncated"})
        self.assertEqual(digest(folder), before)


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class CartPoleApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        python = ROOT / ".venv-nn" / "Scripts" / "python.exe"
        packages = ROOT / ".venv-nn" / "Lib" / "site-packages"
        if not (python.is_file() and (packages / "torch").is_dir()
                and (packages / "gymnasium").is_dir() and (ROOT / "backend" / "rl_worker.py").is_file()):
            raise unittest.SkipTest("requires ready .venv-nn with rl_worker dependencies")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.previous = neural.runs
        self.store = neural.NeuralRuns(ROOT)
        self.store.directory = self.base / "storage" / "neural"
        self.store.directory.mkdir(parents=True)
        neural.runs = self.store
        self.addCleanup(self._restore)
        app = FastAPI()
        app.include_router(neural.router)
        app.include_router(rl_cartpole.router)
        self.client = TestClient(app)

    def _restore(self):
        self.store.close()
        neural.runs = self.previous

    def wait(self, key, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            runs = self.client.get("/api/reinforcement/cartpole").json()["runs"]
            run = next((item for item in runs if item["id"] == key), None)
            if run and run["status"] in ("done", "error", "cancelled"):
                return run
            time.sleep(0.1)
        self.fail(f"run {key} did not finish")

    def test_status_train_replay_cancel_and_disabled_actions(self):
        status = self.client.get("/api/reinforcement/cartpole").json()
        self.assertEqual(set(status), {"ready", "reason", "runs", "busy"})
        self.assertTrue(status["ready"])
        self.assertEqual(self.client.post("/api/reinforcement/cartpole/train",
                                          json={"algorithm": "dqn", "episodes": 9,
                                                "seed": 1}).status_code, 422)
        created = self.client.post("/api/reinforcement/cartpole/train",
                                   json={"algorithm": "cem", "episodes": 10, "seed": 42})
        self.assertEqual(created.status_code, 200)
        key = created.json()["id"]
        self.assertEqual(created.json()["config"]["device"], "cpu")
        self.assertEqual(self.client.post(
            "/api/reinforcement/cartpole/train",
            json={"algorithm": "cem", "episodes": 10, "seed": 1}).status_code, 409)
        run = self.wait(key)
        self.assertEqual(run["status"], "done")
        result = run["result"]
        self.assertEqual(len(result["history"]), 10)
        self.assertTrue(all("loss" not in row for row in result["history"]))
        before = digest(self.store.folder(key))
        first = self.client.post(f"/api/reinforcement/cartpole/{key}/replay",
                                 json={"seed": 7, "random": False})
        second = self.client.post(f"/api/reinforcement/cartpole/{key}/replay",
                                  json={"seed": 7, "random": False})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), second.json())
        self.assertEqual(digest(self.store.folder(key)), before)
        for action in ("resume", "test"):
            response = self.client.post(f"/api/neural/{key}/{action}")
            self.assertEqual(response.status_code, 409)
        # Cancel after the first published evaluation; replay still works.
        long = self.client.post("/api/reinforcement/cartpole/train",
                                json={"algorithm": "cem", "episodes": 300, "seed": 42})
        self.assertEqual(long.status_code, 200)
        long_key = long.json()["id"]
        folder = self.store.folder(long_key)
        deadline = time.time() + 30
        while time.time() < deadline and not (
                (folder / "checkpoint.pt").is_file() and (folder / "result.json").is_file()):
            time.sleep(0.05)
        self.assertTrue((folder / "checkpoint.pt").is_file())
        cancelled = self.client.post(f"/api/neural/{long_key}/cancel")
        self.assertEqual(cancelled.status_code, 200)
        self.assertEqual(cancelled.json()["status"], "cancelled")
        partial = json.loads((folder / "result.json").read_text(encoding="utf8"))
        self.assertTrue(1 <= len(partial["history"]) < 300)
        replay = self.client.post(f"/api/reinforcement/cartpole/{long_key}/replay",
                                  json={"seed": 3, "random": False})
        self.assertEqual(replay.status_code, 200)
        self.assertTrue(replay.json()["frames"])
        self.assertIsNone(self.client.get("/api/reinforcement/cartpole").json()["busy"])


if __name__ == "__main__":
    unittest.main()
