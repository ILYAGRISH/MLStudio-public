"""Процесс L13: обучение, продолжение, однократная оценка и генерация."""
import argparse
import json
import sys
from pathlib import Path

import torch

from .generative_model import Experiment, data, pixels
from .neural_files import atomic_save

RAW = Path(__file__).resolve().parents[1] / "storage/datasets/fashion/raw"


def run(folder, action, root=RAW, request=None):
    cfg = json.loads((folder / "config.json").read_bytes())
    checkpoint = folder / "checkpoint.pt"
    result_file = folder / "result.json"
    exp = Experiment(cfg)

    def publish(report):
        content = json.dumps(report, allow_nan=False).encode()
        atomic_save(result_file, lambda f: f.write(content))

    def save(report, best):
        state = dict(config=cfg, result=report, best=best, ema=exp.sampler.state_dict() if exp.ddpm else None,
                     models={k: m.state_dict() for k, m in exp.models.items()},
                     optim={k: o.state_dict() for k, o in exp.optim.items()})
        atomic_save(checkpoint, lambda f: torch.save(state, f))
        publish(report)

    if action == "train":
        return exp.train(root, save)
    state = torch.load(checkpoint, weights_only=True, map_location=exp.device)
    if state["config"] != cfg:
        raise ValueError("Настройки не совпадают с контрольной точкой.")
    if action == "predict":
        exp.sampler.load_state_dict(state["best"])
        images, frames = exp.sample(**request)
        return dict(images=pixels(images), frames=frames)
    if result_file.exists() and json.loads(result_file.read_bytes()).get("test") is not None:
        raise ValueError("Финальный тест уже выполнен.")
    report = state["result"]
    if action == "test":
        exp.sampler.load_state_dict(state["best"])
        report["test"] = dict(score=exp.evaluate(data(root, 0, test=True), test=True))
        publish(report)
        return report
    for key, model in exp.models.items():
        model.load_state_dict(state["models"][key])
        exp.optim[key].load_state_dict(state["optim"][key])
    if exp.ddpm:
        exp.ema.load_state_dict(state["ema"])
    return exp.train(root, save, report, state["best"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    for option in ("resume", "test", "predict"):
        parser.add_argument("--" + option, dest="action", action="store_const", const=option)
    args = parser.parse_args()
    if args.action == "predict":
        print(json.dumps(run(args.folder, "predict", request=json.load(sys.stdin))))
    else:
        run(args.folder, args.action or "train")
