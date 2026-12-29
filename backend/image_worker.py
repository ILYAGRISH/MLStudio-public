"""L13.1: обучение на своих изображениях. PyTorch живёт только в этом процессе."""
import argparse
import base64
import io
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

from . import image_data
from .generative_model import Experiment, Generator, frechet
from .neural_files import atomic_save


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def gallery(x):
    arrays = ((x.clamp(-1, 1)+1)*127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [png(Image.fromarray(a.squeeze())) for a in arrays]


def images(cfg, rows, root):
    size = cfg["size"]
    for row in rows:
        path = root / cfg["dataset"] / row["name"]
        image = image_data.read_image(path)
        image = ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)
        if cfg["channels"] == 1:
            image = image.convert("L")
        yield torch.from_numpy(np.array(image)).reshape(size, size, -1).permute(2, 0, 1)


class Custom(Experiment):
    def prepare(self, rows, root):
        return torch.stack(list(images(self.cfg, rows, root))), torch.tensor([r["class_id"] for r in rows])

    @torch.inference_mode()
    def score(self, split, test):
        if self.ddpm:
            return self.evaluate(split, test)
        n = min(512, max(64, len(split[0])))
        generated, _ = self.sample(1702 if test else 1701, n=n)
        actual = split[0][:512].to(self.device).float()/127.5-1
        # Приводим к 16×16 перед вычислением статистики блоков 4×4.
        return frechet(F.adaptive_avg_pool2d(actual, 16), F.adaptive_avg_pool2d(generated, 16))

    def generate(self, request):
        batch, _ = self.sample(request["seed"], request.get("label"), request.get("solver", "ddpm"), request["count"])
        return gallery(batch)


class VAE(Custom):
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg["device"]
        self.ddpm = False
        self.classes = 1
        width = cfg["size"] // 8
        self.encoder = nn.Sequential(
            nn.Conv2d(cfg["channels"], 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(128*width*width, 128)).to(self.device)
        self.net = Generator(False, cfg["size"], cfg["channels"]).to(self.device)
        self.models = {"encoder": self.encoder, "generator": self.net}
        self.optim = {"vae": torch.optim.Adam([p for m in self.models.values() for p in m.parameters()], lr=cfg["rate"])}

    def loss(self, x, training):
        mu, logvar = self.encoder(x).chunk(2, 1)
        logvar = logvar.clamp(-12, 8)
        z = mu + torch.randn_like(mu)*(logvar*.5).exp() if training else mu
        mse = F.mse_loss(self.net(z, None), x)
        kl = .5*(mu.square()+logvar.exp()-1-logvar).sum(1).mean()
        return mse + self.cfg["beta"]*kl

    def epoch(self, train, epoch):
        torch.manual_seed(self.cfg["seed"]+epoch)
        self.net.train()
        total = 0.
        for ids in torch.randperm(len(train[0])).split(self.cfg["batch"]):
            x = train[0][ids].to(self.device).float()/127.5-1
            if self.cfg["flip"]:
                x = torch.where(torch.rand(len(x),1,1,1,device=self.device)<.5, x.flip(-1), x)
            self.optim["vae"].zero_grad(set_to_none=True)
            loss = self.loss(x, True)
            loss.backward()
            self.optim["vae"].step()
            total += loss.item()*len(x)
        return dict(epoch=epoch, loss=total/len(train[0]))

    @torch.inference_mode()
    def score(self, split, test):
        self.net.eval()
        return sum(self.loss(x.to(self.device).float()/127.5-1, False).item()*len(x)
                   for x in split[0].split(32))/len(split[0])


def memory(device):
    return dict(allocated=round(torch.cuda.max_memory_allocated()/1024**3, 2),
                reserved=round(torch.cuda.max_memory_reserved()/1024**3, 2)) if device == "cuda" else {}


def run(folder, action, request=None, root=image_data.ROOT):
    start = time.monotonic()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = json.loads((folder/"config.json").read_bytes()) if folder else None
    cfg = dict(config or {})
    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["device"] = device
    torch.manual_seed(cfg.get("seed", 42))
    lora = cfg.get("variant") == "lora"
    if action == "predict" and (not folder or lora):
        from .sd_model import generate
        result = [png(img) for img in generate(device, request, folder)]
        return dict(images=result, device=device, seconds=round(time.monotonic()-start, 2), **memory(device))
    info = image_data.manifest(cfg["dataset"], root)
    classes = info["classes"]
    checkpoint, output = folder/"checkpoint.pt", folder/"result.json"
    if action in ("resume", "test") and output.exists() and json.loads(output.read_bytes()).get("test"):
        raise ValueError("Финальный тест уже выполнен.")
    if lora:
        from .sd_model import LoRA
        exp = LoRA(cfg)
    elif cfg["variant"] == "vae":
        exp = VAE(cfg)
    else:
        exp = Custom(cfg, len(classes))

    def publish():
        data = json.dumps(report, allow_nan=False).encode()
        atomic_save(output, lambda f: f.write(data))

    def split(part):
        return exp.prepare([r for r in info["files"] if r["split"] == part], root)

    best = None
    report = dict(history=[], test=None, device=device, classes=classes, title=info["title"], preview=[],
                  best_epoch=0, params=sum(p.numel() for m in exp.models.values() for p in m.parameters()
                                          if p.requires_grad))
    if action != "train":
        state = torch.load(checkpoint, weights_only=True, map_location=device)
        if state["config"] != config:
            raise ValueError("Конфигурация и контрольная точка не совпадают.")
        report, best = state["result"], state["best"]
        if action in ("predict", "test"):
            if lora:
                exp.restore(best)
            else:
                for key, model in exp.models.items():
                    if key in best:
                        model.load_state_dict(best[key])
                exp.sampler.load_state_dict(best["generator"])
            if action == "predict":
                samples = exp.generate(request)
                return dict(images=samples, device=device, seconds=round(time.monotonic()-start, 2), **memory(device))
            report["test"] = dict(score=exp.score(split("test"), True))
            publish()
            return report
        if lora:
            exp.restore(state["latest"])
        else:
            for k, model in exp.models.items():
                model.load_state_dict(state["latest"][k])
            if exp.ddpm:
                exp.ema.load_state_dict(state["ema"])
        for k, opt in exp.optim.items():
            opt.load_state_dict(state["optim"][k])
        del state
    train = split("train")
    validation = split("validation")
    for _ in range(cfg["epochs"]):
        step = len(report["history"])+1
        point = exp.epoch(train, step)
        score = exp.score(validation, False)
        if not math.isfinite(score+point["loss"]):
            raise ValueError("Расходимость. Уменьшите шаг обучения.")
        point["validation"] = score
        report["history"].append(point)
        if best is None or score < report["validation"]:
            report.update(best_epoch=step, validation=score)
            if lora:
                best = exp.weights()
            else:
                best = {"generator": deepcopy(exp.sampler.state_dict())}
                if "encoder" in exp.models:
                    best["encoder"] = deepcopy(exp.encoder.state_dict())
                report["preview"] = exp.generate(dict(seed=cfg["seed"], count=6, solver="ddim"))
        report.update(memory(device))
        state = dict(config=config, result=report, best=best,
                     latest=exp.weights() if lora else {k:m.state_dict() for k,m in exp.models.items()},
                     ema=exp.ema.state_dict() if exp.ddpm else None,
                     optim={k:o.state_dict() for k,o in exp.optim.items()})
        atomic_save(checkpoint, lambda f: torch.save(state, f))
        if lora and step == report["best_epoch"]:
            exp.export(folder, best)
        publish()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    for option in ("resume", "test", "predict"):
        parser.add_argument("--"+option, dest="action", action="store_const", const=option)
    args = parser.parse_args()
    if args.action == "predict":
        print(json.dumps(run(args.folder, "predict", json.load(sys.stdin))))
    else:
        run(args.folder, args.action or "train")
