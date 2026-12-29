"""ML Studio · L13. DCGAN, условный GAN и диффузия на Fashion-MNIST.

Нужны PyTorch, NumPy и исходные IDX из install-l13.bat.
"""
import gzip
import math
import struct
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def data(root, limit, test=False):
    prefix, n = ("t10k", 10000) if test else ("train", 60000)
    with gzip.open(root / f"{prefix}-images-idx3-ubyte.gz") as images, \
            gzip.open(root / f"{prefix}-labels-idx1-ubyte.gz") as labels:
        if (struct.unpack(">4I", images.read(16)) != (2051, n, 28, 28)
                or struct.unpack(">2I", labels.read(8)) != (2049, n)):
            raise ValueError("Проверьте файлы Fashion-MNIST.")
        x = torch.frombuffer(bytearray(images.read()), dtype=torch.uint8).reshape(n, 1, 28, 28)
        y = torch.frombuffer(bytearray(labels.read()), dtype=torch.uint8).reshape(n).long()
    if test:
        return x, y
    order = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    train, val = order[:limit], order[50000:]
    return (x[train], y[train]), (x[val], y[val])


class Generator(nn.Module):
    def __init__(self, conditional, size=28, channels=1, classes=10):
        super().__init__()
        self.label = nn.Embedding(classes, 32) if conditional else None
        base = size // 4
        self.layers = nn.Sequential(
            nn.Linear(96 if conditional else 64, 128 * base * base, bias=False),
            nn.Unflatten(1, (128, base, base)), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, channels, 3, padding=1), nn.Tanh())

    def forward(self, z, y):
        if self.label is not None:
            z = torch.cat((z, self.label(y)), dim=1)
        return self.layers(z)


class Discriminator(nn.Module):
    def __init__(self, conditional, spectral, size=28, channels=1, classes=10):
        super().__init__()
        norm = nn.utils.spectral_norm if spectral else lambda m: m
        layers = []
        for i, j in [(channels, 32), (32, 64), (64, 128)]:
            layers.extend([norm(nn.Conv2d(i, j, 4, 2, 1)), nn.LeakyReLU(.2)])
        self.features = nn.Sequential(*layers, nn.Flatten())
        width = 128 * (size // 8)**2
        self.score = norm(nn.Linear(width, 1))
        self.label = nn.Embedding(classes, width) if conditional else None

    def forward(self, x, y):
        h = self.features(x)
        logits = self.score(h).flatten()
        if self.label is not None:
            logits = logits + (h * self.label(y)).sum(1) / math.sqrt(h.size(1))
        return logits


def schedule(steps, device):
    # Косинусное расписание: индекс 0 — чистое изображение.
    t = torch.linspace(0, 1, steps + 1, dtype=torch.float64, device=device)
    a = ((t + .008) / 1.008 * math.pi / 2).cos().square()
    return torch.cat([a.new_ones(1), (a[1:] / a[:-1]).clamp(min=.001).cumprod(0)]).float()


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.time = nn.Linear(96, outputs)
        self.out = nn.Sequential(nn.GroupNorm(8, outputs), nn.SiLU(),
                                 nn.Conv2d(outputs, outputs, 3, padding=1),
                                 nn.GroupNorm(8, outputs), nn.SiLU())
        self.skip = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x, t):
        return self.skip(x) + self.out(self.conv(x) + self.time(t)[:, :, None, None])


class UNet(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, -math.log(10000), 32)))
        self.time = nn.Sequential(nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.start = nn.Conv2d(channels, 32, 3, padding=1)
        self.down1, self.down2 = Block(32, 32), Block(32, 64)
        self.mid1, self.mid2 = Block(64, 96), Block(96, 96)
        self.up2, self.up1 = Block(160, 64), Block(96, 32)
        self.end = nn.Sequential(nn.GroupNorm(8, 32), nn.SiLU(), nn.Conv2d(32, channels, 3, padding=1))

    def forward(self, x, t):
        phase = t[:, None] * self.freq
        t = self.time(torch.cat([phase.sin(), phase.cos()], 1))
        a = self.down1(self.start(x), t)
        b = self.down2(F.avg_pool2d(a, 2), t)
        mid = self.mid2(self.mid1(F.avg_pool2d(b, 2), t), t)
        b = self.up2(torch.cat([F.interpolate(mid, scale_factor=2), b], 1), t)
        return self.end(self.up1(torch.cat([F.interpolate(b, scale_factor=2), a], 1), t))


def pixels(batch):
    return ((batch.clamp(-1, 1) + 1) * 127.5).round().byte().flatten(1).tolist()


def frechet(real, fake):
    """Расстояние Фреше по яркости 49 блоков, не Inception FID."""
    def stats(x):
        features = F.avg_pool2d((x + 1) / 2, 4).flatten(1).cpu().double()
        return features.mean(0), torch.cov(features.T, correction=int(len(features)>1))

    m1, c1 = stats(real)
    m2, c2 = stats(fake)
    values, vectors = torch.linalg.eigh(c1)
    root = (vectors * values.clamp_min(0).sqrt()) @ vectors.T
    cross = torch.linalg.eigvalsh(root @ c2 @ root).clamp_min(0).sqrt().sum()
    return max(0., float((m1 - m2).square().sum() + (c1 + c2).trace() - 2 * cross))


class Experiment:
    def __init__(self, cfg, classes=10):
        self.cfg = cfg
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        torch.manual_seed(cfg["seed"])
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else cfg["device"]
        if self.device == "cuda":
            torch.set_float32_matmul_precision("high")
        self.ddpm = cfg["variant"] == "ddpm"
        conditional = cfg["variant"] == "cgan"
        self.size, self.channels, self.classes = cfg.get("size", 28), cfg.get("channels", 1), classes
        self.net = (UNet(self.channels) if self.ddpm else
                    Generator(conditional, self.size, self.channels, classes)).to(self.device)
        self.models = {"generator": self.net}
        if self.ddpm:
            self.alpha = schedule(cfg["steps"], self.device)
            self.ema = deepcopy(self.net).eval().requires_grad_(False)
        else:
            self.disc = Discriminator(conditional, cfg["spectral"], self.size, self.channels, classes).to(self.device)
            self.models["discriminator"] = self.disc
        self.optim = {k: torch.optim.Adam(m.parameters(), lr=cfg["rate"],
                                         betas=(.9, .999) if self.ddpm else (.5, .999))
                      for k, m in self.models.items()}

    @property
    def sampler(self):
        return self.ema if self.ddpm else self.net

    def noise_loss(self, net, x, rng=None):
        t = torch.randint(1, len(self.alpha), (len(x),), device=self.device, generator=rng)
        a = self.alpha[t, None, None, None]
        noise = torch.randn(x.shape, device=self.device, generator=rng)
        noisy = a.sqrt() * x + (1 - a).sqrt() * noise
        return F.mse_loss(net(noisy, t), noise)

    def epoch(self, train, epoch):
        torch.manual_seed(self.cfg["seed"] + epoch)
        self.net.train()
        x, y = train
        sums = torch.zeros(2, device=self.device)
        for ids in torch.randperm(len(x)).split(self.cfg.get("batch", 128)):
            real = x[ids].to(self.device).float() / 127.5 - 1
            if self.cfg.get("flip"):
                mask = torch.rand(len(ids), 1, 1, 1, device=self.device) < .5
                real = torch.where(mask, real.flip(-1), real)
            self.optim["generator"].zero_grad(set_to_none=True)
            if self.ddpm:
                g = self.noise_loss(self.net, real)
            else:
                labels = y[ids].to(self.device)
                fake = self.net(torch.randn(len(ids), 64, device=self.device), labels)
                self.disc.train().requires_grad_(True)
                self.optim["discriminator"].zero_grad(set_to_none=True)
                pos, neg = self.disc(torch.cat([real, fake.detach()]), labels.repeat(2)).chunk(2)
                d = F.softplus(-pos).mean() + F.softplus(neg).mean()
                d.backward()
                self.optim["discriminator"].step()
                sums[1] += d.detach() * len(ids)
                self.disc.eval().requires_grad_(False)
                g = F.softplus(-self.disc(fake, labels)).mean()
            g.backward()
            if self.ddpm:
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
            self.optim["generator"].step()
            if self.ddpm:
                with torch.no_grad():
                    torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), .02)
            sums[0] += g.detach() * len(ids)
        g, d = (sums / len(x)).tolist()
        if not math.isfinite(g + d):
            raise ValueError("Потери не конечны. Уменьшите шаг обучения.")
        return dict(epoch=epoch, loss=g, discriminator=None if self.ddpm else d)

    @torch.inference_mode()
    def sample(self, seed, label=None, solver="ddpm", n=10):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        net = self.sampler.eval()
        if not self.ddpm:
            z = torch.randn(n, 64, device=self.device, generator=rng)
            y = torch.arange(n, device=self.device) % self.classes
            if label is not None:
                y.fill_(label)
            elif self.cfg["variant"] == "cgan" and n <= self.classes:
                z = z[:1].expand_as(z)
            return net(z, y), []
        x = torch.randn(n, self.channels, self.size, self.size, device=self.device, generator=rng)
        steps = self.cfg["steps"]
        count = steps if solver == "ddpm" else min(20, steps)
        times = np.linspace(steps, 0, count + 1).round().astype(int).tolist()
        frames = [dict(t=steps, image=pixels(x[:1])[0])]
        for i, (t, prev) in enumerate(zip(times, times[1:]), 1):
            a, b = self.alpha[t], self.alpha[prev]
            eps = net(x, torch.full((n,), t, device=self.device))
            clean = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            if solver == "ddpm":
                beta = 1 - a / b
                x = (b.sqrt() * beta * clean + (a / b).sqrt() * (1 - b) * x) / (1 - a)
                if prev:
                    x += (beta * (1 - b) / (1 - a)).sqrt() * torch.randn(
                        x.shape, device=self.device, generator=rng)
            else:
                x = b.sqrt() * clean + (1 - b).sqrt() * eps
            if i % (count // 10) == 0:
                frames.append(dict(t=prev, image=pixels(x[:1])[0]))
        return x, frames

    @torch.inference_mode()
    def evaluate(self, split, test=False):
        x, _ = split
        seed = 1702 if test else 1701
        if not self.ddpm:
            fake, _ = self.sample(seed, n=1000)
            return frechet(x[:1000].to(self.device).float() / 127.5 - 1, fake)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        total = torch.zeros((), device=self.device)
        for batch in x.split(128):
            real = batch.to(self.device).float() / 127.5 - 1
            total += self.noise_loss(self.ema, real, rng) * len(batch)
        return (total / len(x)).item()

    def train(self, root, save, result=None, best=None):
        train, val = data(root, self.cfg["limit"])
        if result is None:
            result = dict(history=[], best_epoch=0, test=None, device=self.device,
                          params=sum(p.numel() for p in self.net.parameters()),
                          originals=pixels(torch.stack([train[0][(train[1] == n).nonzero()[0, 0]]
                                                        for n in range(10)]).float() / 127.5 - 1))
        start = len(result["history"]) + 1
        for epoch in range(start, start + self.cfg["epochs"]):
            point = self.epoch(train, epoch)
            point["validation"] = self.evaluate(val)
            result["history"].append(point)
            if best is None or point["validation"] < result["validation"]:
                best = deepcopy(self.sampler.state_dict())
                images, frames = self.sample(self.cfg["seed"])
                result.update(best_epoch=epoch, validation=point["validation"],
                              preview=pixels(images), frames=frames)
            save(result, best)
        return result


def demo(cfg):
    experiment = Experiment(cfg)

    def save(report, best):
        print(report["history"][-1], flush=True)
        if report["best_epoch"] == len(report["history"]):
            torch.save(best, "generator.pt")
            grid = np.array(report["preview"], dtype=np.uint8).reshape(10, 28, 28)
            Path("sample.pgm").write_bytes(b"P5\n280 28\n255\n" + np.hstack(grid).tobytes())

    experiment.train(Path("storage/datasets/fashion/raw"), save)
