import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import exercises, generative_exercises

try:
    import torch
    from backend import generative_model as model, generative_worker as worker
except ImportError:
    torch = None


class Exercises(unittest.TestCase):
    def test_calculations_match_export_and_grader(self):
        for key, answer in [("gan-loss", 92), ("mode-coverage", 60), ("frechet", 41), ("forward-noise", 42)]:
            report = generative_exercises.report(key)
            with contextlib.redirect_stdout(io.StringIO()) as text:
                exec(report["code"], {})
            self.assertEqual(int(text.getvalue()), answer)
            self.assertTrue(exercises.grade(key, [report], str(answer))[0])
            self.assertFalse(exercises.grade(key, [report], answer+1)[0])
        report["values"][2] = 0
        self.assertTrue(exercises.grade("forward-noise", [report], 60)[0])


@unittest.skipIf(torch is None, "Нужен PyTorch из .venv-nn")
class Generation(unittest.TestCase):
    def config(self, variant):
        return dict(variant=variant, steps=50, limit=1000, epochs=1, rate=.0002,
                    spectral=True, seed=42, device="cpu", architecture="generative")

    def test_frechet_and_schedule(self):
        real = torch.rand(120, 1, 28, 28)*1.5 - 1
        self.assertAlmostEqual(model.frechet(real, real.flip(0)), 0, places=6)
        self.assertAlmostEqual(model.frechet(real, real+.2), .49, places=5)
        a = model.schedule(100, "cpu")
        self.assertEqual(a[0], 1.)
        self.assertTrue((a[1:] < a[:-1]).all())
        self.assertGreater(a[-1], 0.)
        self.assertLess(a[-1], 1e-5)

    def test_ddim_reuses_initial_noise_and_returns_final_image(self):
        exp = model.Experiment(self.config("ddpm"))
        outputs = []
        for solver in ("ddpm", "ddim", "ddim"):
            x, trace = exp.sample(13, solver=solver, n=2)
            self.assertEqual([frame["t"] for frame in trace], list(range(50, -1, -5)))
            self.assertEqual(trace[-1]["image"], model.pixels(x)[0])
            outputs.append(trace)
        self.assertEqual(outputs[0][0], outputs[1][0])
        self.assertNotEqual(outputs[0][-1], outputs[1][-1])
        self.assertEqual(outputs[1], outputs[2])

    def test_conditioning_and_dcgan(self):
        for variant in ("dcgan", "cgan"):
            net = model.Experiment(self.config(variant)).net.eval()
            z = torch.randn(1, 64).expand(2, 64)
            x = net(z, torch.tensor([0, 1]))
            self.assertEqual(tuple(x.shape), (2, 1, 28, 28))
            self.assertEqual(torch.allclose(x[0], x[1]), variant == "dcgan")

    def test_training_resume_test_and_prediction(self):
        # Небольшая выборка, чтобы тест не зависел от сети или установленных данных.
        train = (torch.randint(0, 256, (20,1,28,28), dtype=torch.uint8), torch.arange(20)%10)
        for kind in ("cgan", "ddpm"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(model, "data", return_value=(train, train)), \
                    patch.object(worker, "data", return_value=train) as final:
                folder = Path(tmp)
                (folder/"config.json").write_text(json.dumps(self.config(kind)))
                first = worker.run(folder, "train")
                next_report = worker.run(folder, "resume")
                self.assertEqual(next_report["history"][:1], first["history"])
                self.assertEqual(len(next_report["history"]), 2)
                final.assert_not_called()
                report = worker.run(folder, "test")
                self.assertTrue(final.call_args.kwargs["test"])
                for action in ("test", "resume"):
                    with self.assertRaisesRegex(ValueError, "уже выполнен"):
                        worker.run(folder, action)
                self.assertEqual(worker.run(folder, "predict", request={"seed":42})["images"], report["preview"])
