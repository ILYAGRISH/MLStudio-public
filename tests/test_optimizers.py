import json
import math
import unittest
from importlib.util import find_spec

from backend.mnist_study import early_stop
from backend.optimizers import simulate, surface_value


class OptimizationTests(unittest.TestCase):
    def test_gradients(self):
        h = 1e-6
        for name in ("bowl", "ravine", "beale"):
            f = lambda x, y: surface_value(name, x, y)[0]
            x, y = -1.8, .7
            _, gx, gy = surface_value(name, x, y)
            self.assertAlmostEqual(gx, (f(x+h, y) - f(x-h, y)) / (2*h), places=6)
            self.assertAlmostEqual(gy, (f(x, y+h) - f(x, y-h)) / (2*h), places=6)

    def test_divergent_run_does_not_stop_others(self):
        result = simulate("ravine", -3, 2, 100, {"sgd": 1, "adam": .1})
        json.dumps(result, allow_nan=False)
        first, second = result["runs"]
        self.assertTrue(first["diverged"])
        self.assertEqual(len(second["points"]), 101)
        self.assertLess(second["points"][-1]["loss"], .01)

    def test_patience_counts_consecutive_epochs(self):
        history = [{"val_loss": v} for v in (.7, .9, .6, .6, .7)]
        self.assertFalse(early_stop(history, 0))
        self.assertFalse(early_stop(history[:-1], 2))
        self.assertTrue(early_stop(history, 2))

    @unittest.skipUnless(find_spec("torch"), "PyTorch в .venv-nn")
    def test_trajectories_against_torch_autograd(self):
        rates = dict(sgd=.03, momentum=.04, nesterov=.01, adagrad=.2, rmsprop=.02, adam=.1)
        for name in ("bowl", "ravine", "beale"):
            report = simulate(name, -2., .75, 20, rates)
            rows = []
            exec(report["code"], {"print": lambda *args: rows.append(args)})
            for run in report["runs"]:
                actual = [r for r in rows if r[0] == run["method"]]
                if run["diverged"]:
                    self.assertEqual(actual.pop()[1], "расходимость")
                self.assertEqual(len(actual), len(run["points"]))
                for (_, _, (x, y), loss), point in zip(actual, run["points"]):
                    for value, key in zip((x, y, loss), ("x", "y", "loss")):
                        self.assertTrue(math.isclose(value, point[key], rel_tol=1e-8, abs_tol=1e-8))
