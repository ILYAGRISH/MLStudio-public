"""Run with .venv-ml\\Scripts\\python.exe -m unittest discover -s tests."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backend.worker import dataset, fit, train


class LabTests(unittest.TestCase):
    def test_course_metrics_and_gradient_convergence(self):
        params = dict(dataset="students", x="Hours", target="Scores", test=20)
        line = train({"config": dict(params, algorithm="linear")})
        for key, expected in (("r2", .968), ("mae", 3.921), ("rmse", 4.352)):
            self.assertAlmostEqual(line["scores"][key], expected, places=3)
        gd = train({"config": dict(params, algorithm="gd", rate=.1, steps=100)})
        self.assertEqual(len(gd["history"]), 101)
        self.assertLess(gd["history"][-1][-1], gd["history"][0][-1])
        self.assertAlmostEqual(line["slope"], gd["slope"])
        self.assertAlmostEqual(line["bias"], gd["bias"])

    def test_tree_paths_match_classifier(self):
        params = dict(algorithm="tree", dataset="wine", x="flavanoids", y="color_intensity",
                      target="target", test=20, depth=5, leaf=2, criterion="entropy")
        data = train({"config": params})
        model, *_ = fit(dataset("wine"), **{k: v for k, v in params.items() if k not in ("algorithm", "dataset")})
        predicted = model.predict(np.asarray(data["points"])[:, :2])
        for [x, y, _], label in zip(data["points"], predicted):
            node = data["nodes"][0]
            while node["left"] != -1:
                direction = "left" if np.float32([x, y][node["axis"]]).item() <= node["cut"] else "right"
                node = data["nodes"][node[direction]]
            self.assertGreaterEqual(node["count"], 2)
            self.assertEqual(data["labels"][node["winner"]], label)
        self.assertEqual(sum(map(sum, data["matrix"])), data["scores"]["total"])

    def test_restart_and_single_column_prediction(self):
        worker = Path(__file__).resolve().parents[1] / "backend" / "worker.py"
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "storage"
            store.mkdir()
            (store / "train.csv").write_text("вход;ответ\n" + "".join(
                f"{i};{2*i+3}\n" for i in range(20)), encoding="utf8")
            (store / "new.csv").write_text("вход\n24\n40\n", encoding="utf8")

            def process(**request):
                result = subprocess.run([sys.executable, "-X", "utf8", worker], cwd=directory,
                                        input=json.dumps(request) + "\n", capture_output=True,
                                        encoding="utf8", check=True)
                self.assertNotIn("error", json.loads(result.stdout), result.stdout)

            cfg = dict(dataset="train.csv", x="вход", target="ответ", test=20,
                       algorithm="gd", steps=80, rate=.2)
            process(op="train", save="test", config=cfg)
            process(op="predict", model="test", file="new.csv")
            output = pd.read_excel(store / "new.csv.xlsx")
            np.testing.assert_allclose(output["Прогноз: ответ"], [51, 83])
