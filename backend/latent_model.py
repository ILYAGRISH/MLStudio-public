"""Self-contained L12 representation learning model: AE / VAE / CVAE on MNIST.

The module uses only the Python standard library, NumPy and PyTorch and can be
copied as a single .py file.  It reads the real idx files from the MNIST raw
directory.  Only the train files are needed for training and validation; the
test files are read separately by load_test() only when the worker is asked to
run --test.

Model contract:
  * encoder: three compact convolutions (1x28x28 -> 8x14x14 -> 16x7x7 ->
    32x7x7) -> dense 64 -> latent (AE) or mu/log_var (VAE/CVAE);
  * decoder: linear -> 32x7x7 -> two transposed convolutions -> 1x28x28
    logits; CVAE additionally concatenates a learned label embedding to z;
  * training noise N(0, noise^2) is added to the input only, target is clean;
  * BCE is averaged over all pixels, KL is summed over latent coordinates and
    averaged over the batch, loss = BCE + beta * KL (KL = 0 for AE);
  * validation is clean and deterministic with z = mu (CVAE uses true labels);
  * selection of the best epoch uses the strict minimum of validation loss.
"""
import copy
import gzip
import math
import os
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "storage" / "datasets" / "mnist" / "raw"

VARIANTS = ("ae", "vae", "cvae")
LATENT_SIZES = (2, 8, 16, 32)
LIMIT_MIN, LIMIT_MAX = 1000, 50_000
EPOCHS_MIN, EPOCHS_MAX = 1, 30
RATE_MIN, RATE_MAX = 0.0001, 0.01
SEED_MIN, SEED_MAX = 0, 1_000_000
BETA_MIN, BETA_MAX = 0.0, 0.05
NOISE_MIN, NOISE_MAX = 0.0, 0.8
BATCH_SIZE = 256
TEST_SIZE = 10_000
SPLIT_SEED = 42
THREADS = 2
CLASS_COUNT = 10
CLASS_DIM = 8
CONFIG_FIELDS = ("architecture", "variant", "latent", "limit", "epochs",
                 "rate", "seed", "beta", "noise", "device")
TRAIN_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
TEST_FILES = ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


class LatentError(ValueError):
    """Expected configuration, data or prediction error."""


def _integer(source, name, low, high, where="cfg"):
    if name not in source:
        raise LatentError(f"В {where} нет поля {name}.")
    value = source[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LatentError(f"Поле {name} должно быть целым числом.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise LatentError(f"Поле {name} должно быть целым числом.")
        value = int(value)
    if not low <= value <= high:
        raise LatentError(f"Поле {name} должно быть от {low} до {high}.")
    return int(value)


def _number(source, name, low, high, where="cfg"):
    if name not in source:
        raise LatentError(f"В {where} нет поля {name}.")
    value = source[name]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise LatentError(f"Поле {name} должно быть числом.")
    value = float(value)
    if not low <= value <= high:
        raise LatentError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def validate_config(raw):
    """Validate cfg and return a normalized dictionary with public fields."""
    if not isinstance(raw, dict):
        raise LatentError("Параметры должны быть словарём.")
    missing = [name for name in CONFIG_FIELDS if name not in raw]
    if missing:
        raise LatentError("В параметрах нет полей: " + ", ".join(missing) + ".")
    architecture = raw["architecture"]
    if not isinstance(architecture, str) or architecture.strip().lower() != "latent":
        raise LatentError('Поле architecture должно быть "latent".')
    variant = raw["variant"]
    if not isinstance(variant, str) or variant.strip().lower() not in VARIANTS:
        raise LatentError('Поле variant должно быть "ae", "vae" или "cvae".')
    variant = variant.strip().lower()
    latent = _integer(raw, "latent", min(LATENT_SIZES), max(LATENT_SIZES))
    if latent not in LATENT_SIZES:
        raise LatentError("Поле latent должно быть одним из: 2, 8, 16, 32.")
    limit = _integer(raw, "limit", LIMIT_MIN, LIMIT_MAX)
    epochs = _integer(raw, "epochs", EPOCHS_MIN, EPOCHS_MAX)
    rate = _number(raw, "rate", RATE_MIN, RATE_MAX)
    seed = _integer(raw, "seed", SEED_MIN, SEED_MAX)
    beta = _number(raw, "beta", BETA_MIN, BETA_MAX)
    noise = _number(raw, "noise", NOISE_MIN, NOISE_MAX)
    device = raw["device"]
    if not isinstance(device, str) or device.strip().lower() not in ("auto", "cuda", "cpu"):
        raise LatentError('Поле device должно быть "auto", "cuda" или "cpu".')
    return {
        "architecture": "latent",
        "variant": variant,
        "latent": latent,
        "limit": limit,
        "epochs": epochs,
        "rate": rate,
        "seed": seed,
        "beta": beta,
        "noise": noise,
        "device": device.strip().lower(),
    }


def configure_cpu(seed):
    """Force a small deterministic thread pool and seed PyTorch."""
    torch.set_num_threads(THREADS)
    value = int(seed) % (2 ** 63 - 1)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise LatentError('CUDA недоступна. Укажите device "cpu" или "auto".')
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def dataset_dir():
    return Path(os.environ.get("MLSTUDIO_MNIST_DIR") or DEFAULT_RAW)


def _epoch_seed(seed, epoch):
    return (int(seed) * 1_000_003 + int(epoch) * 97_409) % (2 ** 63 - 1)


def _predict_seed(seed, salt):
    value = int(seed) % (2 ** 63 - 1)
    return (value * 1_000_003 + int(salt) * 7919 + 17) % (2 ** 63 - 1)


def read_images(path):
    path = Path(path)
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.read(16)
            if len(header) != 16:
                raise LatentError(f"{path.name}: файл повреждён или обрезан.")
            magic, count, rows, cols = struct.unpack(">IIII", header)
            if magic != 2051 or (rows, cols) != (28, 28):
                raise LatentError(f"{path.name}: ожидался idx-файл изображений MNIST 28x28.")
            data = stream.read(count * rows * cols)
    except LatentError:
        raise
    except (OSError, EOFError) as exc:
        raise LatentError(f"Не удалось прочитать {path}: {exc}.") from exc
    if len(data) != count * rows * cols:
        raise LatentError(f"{path.name}: файл повреждён или обрезан.")
    return np.frombuffer(data, dtype=np.uint8).reshape(count, rows, cols).copy()


def read_labels(path):
    path = Path(path)
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.read(8)
            if len(header) != 8:
                raise LatentError(f"{path.name}: файл повреждён или обрезан.")
            magic, count = struct.unpack(">II", header)
            if magic != 2049:
                raise LatentError(f"{path.name}: ожидался idx-файл меток MNIST.")
            data = stream.read(count)
    except LatentError:
        raise
    except (OSError, EOFError) as exc:
        raise LatentError(f"Не удалось прочитать {path}: {exc}.") from exc
    if len(data) != count:
        raise LatentError(f"{path.name}: файл повреждён или обрезан.")
    return np.frombuffer(data, dtype=np.uint8).astype(np.int64)


def load_split(raw, names, title):
    raw = Path(raw)
    missing = [name for name in names if not (raw / name).is_file()]
    if missing:
        raise LatentError(f"Не найдены файлы MNIST ({title}) в {raw}: " + ", ".join(missing)
                          + ". Загрузка по сети не выполняется.")
    images = read_images(raw / names[0])
    labels = read_labels(raw / names[1])
    if len(images) != len(labels):
        raise LatentError(f"Число изображений и меток ({title}) не совпадает.")
    if len(images) < 2:
        raise LatentError(f"В наборе {title} слишком мало примеров.")
    if labels.min() < 0 or labels.max() > 9:
        raise LatentError(f"В наборе {title} ожидались метки классов 0..9.")
    return images, labels


def split_plan(total):
    # The real set uses 50k train and a fixed 10k validation part.
    # Smaller synthetic sets keep the same 1:5 validation proportion.
    if total >= 60_000:
        return 50_000, 10_000
    validation = max(1, total // 6)
    return total - validation, validation


def _normalize(images):
    array = np.ascontiguousarray(images).reshape(len(images), -1)
    return torch.from_numpy(array).float().div_(255.0)


def prepare(cfg, raw):
    """Read MNIST train files, split exactly like mnist_worker and return tensors."""
    cfg = validate_config(cfg)
    raw = Path(raw)
    images, labels = load_split(raw, TRAIN_FILES, "обучение")
    train_pool, validation = split_plan(len(images))
    if cfg["limit"] > train_pool:
        raise LatentError(f"Поле limit={cfg['limit']} больше доступных {train_pool} примеров обучения.")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(images))
    train_index = order[:train_pool][:cfg["limit"]]
    val_index = order[train_pool:train_pool + validation]
    val_labels = labels[val_index]
    missing = sorted(set(range(10)) - set(int(value) for value in val_labels))
    if missing:
        raise LatentError("В валидационной выборке нет классов: "
                          + ", ".join(map(str, missing)) + ".")
    info = dict(images=int(len(images)), train_pool=int(train_pool),
                validation=int(validation), split_seed=SPLIT_SEED,
                limit=int(cfg["limit"]))
    return {
        "train_x": _normalize(images[train_index]),
        "train_y": torch.from_numpy(np.ascontiguousarray(labels[train_index])).long(),
        "train_images": np.ascontiguousarray(images[train_index].reshape(len(train_index), -1)),
        "val_x": _normalize(images[val_index]),
        "val_y": torch.from_numpy(np.ascontiguousarray(val_labels)).long(),
        "val_images": np.ascontiguousarray(images[val_index].reshape(len(val_index), -1)),
        "sizes": dict(train=int(len(train_index)), validation=int(len(val_index)),
                      test=TEST_SIZE),
        "info": info,
    }


def load_test(cfg, raw):
    """Read the 10k test split; called only by the --test mode."""
    validate_config(cfg)
    images, labels = load_split(Path(raw), TEST_FILES, "тест")
    return {
        "test_x": _normalize(images),
        "test_y": torch.from_numpy(np.ascontiguousarray(labels)).long(),
        "test_images": np.ascontiguousarray(images.reshape(len(images), -1)),
    }


class _Encoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class _Decoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 32 * 7 * 7),
            nn.LeakyReLU(0.1),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, z):
        x = self.net(z).reshape(-1, 32, 7, 7)
        return self.deconv(x)


class LatentNet(nn.Module):
    """Compact convolutional AE / VAE / CVAE (label conditioning in decoder)."""

    def __init__(self, variant, latent):
        super().__init__()
        self.variant = str(variant)
        self.latent = int(latent)
        out_dim = self.latent if self.variant == "ae" else 2 * self.latent
        self.encoder = _Encoder(out_dim)
        self.class_embedding = (nn.Embedding(CLASS_COUNT, CLASS_DIM)
                                if self.variant == "cvae" else None)
        in_dim = self.latent + (CLASS_DIM if self.variant == "cvae" else 0)
        self.decoder = _Decoder(in_dim)

    @staticmethod
    def _images(x):
        if x.dim() == 2:
            return x.reshape(-1, 1, 28, 28)
        if x.dim() == 3:
            return x.reshape(-1, 1, 28, 28)
        if x.dim() == 4:
            return x
        raise LatentError("Вход модели должен иметь форму [batch, 784] или [batch, 1, 28, 28].")

    def encode(self, x):
        out = self.encoder(self._images(x))
        if self.variant == "ae":
            return out, None
        return out[:, :self.latent], out[:, self.latent:]

    def decode(self, z, labels=None):
        if z.dim() == 1:
            z = z.unsqueeze(0)
        if z.dim() != 2 or z.shape[1] != self.latent:
            raise LatentError(f"Латентный код должен иметь форму [batch, {self.latent}].")
        if self.variant == "cvae":
            if labels is None:
                raise LatentError("Для CVAE декодеру нужны метки классов.")
            labels = torch.as_tensor(labels, dtype=torch.long, device=z.device).reshape(-1)
            if labels.shape[0] != z.shape[0]:
                raise LatentError("Число меток не совпадает с числом латентных кодов.")
            if bool((labels < 0).any()) or bool((labels >= CLASS_COUNT).any()):
                raise LatentError("Метка класса должна быть от 0 до 9.")
            z = torch.cat([z, self.class_embedding(labels)], dim=1)
        return self.decoder(z)

    def forward(self, x, labels=None):
        mu, _logvar = self.encode(x)
        return self.decode(mu, labels)


def build_model(cfg):
    cfg = validate_config(cfg)
    return LatentNet(cfg["variant"], cfg["latent"])


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _kl_per_sample(mu, logvar):
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def _model_device(model, device=None):
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _train_part(data):
    if not isinstance(data, dict):
        raise LatentError("Данные должны быть словарём из prepare().")
    if "train_x" in data and "train_y" in data:
        return data["train_x"], data["train_y"]
    if "train" in data and isinstance(data["train"], dict):
        return data["train"]["x"], data["train"]["y"]
    raise LatentError("В данных нет обучающей выборки train_x/train_y.")


def train_epoch(model, optimizer, data, cfg, epoch, device=None):
    """Run one deterministic epoch and return the mean training loss."""
    cfg = validate_config(cfg)
    if (isinstance(epoch, bool) or not isinstance(epoch, (int, float))
            or not math.isfinite(epoch) or int(epoch) != epoch or int(epoch) < 1):
        raise LatentError("Номер эпохи должен быть целым числом, начиная с 1.")
    epoch = int(epoch)
    x, y = _train_part(data)
    total = int(x.shape[0])
    if total == 0:
        raise LatentError("Обучающая выборка пуста.")
    device = _model_device(model, device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_epoch_seed(cfg["seed"], epoch))
    order = torch.randperm(total, generator=generator)
    variant = cfg["variant"]
    beta = cfg["beta"]
    noise = cfg["noise"]

    model.train()
    total_loss = 0.0
    seen = 0
    for start in range(0, total, BATCH_SIZE):
        index = order[start:start + BATCH_SIZE]
        count = int(index.shape[0])
        clean_flat = x[index]
        clean = clean_flat.reshape(count, 1, 28, 28)
        if noise > 0.0:
            epsilon = torch.randn((count, 784), generator=generator)
            noisy = torch.clamp(clean_flat + noise * epsilon, 0.0, 1.0).reshape(count, 1, 28, 28)
        else:
            noisy = clean
        xb = noisy.to(device)
        target = clean.to(device)
        target_labels = y[index].to(device)

        optimizer.zero_grad(set_to_none=True)
        mu, logvar = model.encode(xb)
        if variant == "ae":
            z = mu
        else:
            epsilon = torch.randn(mu.shape, generator=generator).to(device)
            z = mu + torch.exp(0.5 * logvar) * epsilon
        logits = model.decode(z, target_labels if variant == "cvae" else None)
        flat_logits = logits.reshape(count, -1)
        flat_target = target.reshape(count, -1)
        bce = F.binary_cross_entropy_with_logits(flat_logits, flat_target)
        if variant == "ae":
            loss = bce
        else:
            kl = _kl_per_sample(mu, logvar).mean()
            loss = bce + beta * kl
        value = float(loss.item())
        if not math.isfinite(value):
            raise LatentError("Значение функции потерь стало нечисловым. Уменьшите rate.")
        loss.backward()
        optimizer.step()
        total_loss += value * count
        seen += count
    if seen == 0:
        raise LatentError("Обучающая выборка пуста.")
    return float(total_loss / seen)


def _split_xy(data, split):
    if not isinstance(data, dict):
        raise LatentError("Данные должны быть словарём.")
    names = {
        "validation": ("val_x", "val_y"),
        "val": ("val_x", "val_y"),
        "test": ("test_x", "test_y"),
        "train": ("train_x", "train_y"),
    }
    if split not in names:
        raise LatentError("split должен быть validation или test.")
    x_name, y_name = names[split]
    if x_name not in data or y_name not in data:
        raise LatentError(f"В данных нет выборки {split}.")
    return data[x_name], data[y_name]


def evaluate(model, data, cfg, split="validation", device=None):
    """Evaluate clean data via z = mu; return loss, BCE, KL and MSE."""
    cfg = validate_config(cfg)
    x, y = _split_xy(data, split)
    total = int(y.shape[0])
    if total == 0:
        raise LatentError("Выборка для оценки пуста.")
    device = _model_device(model, device)
    variant = cfg["variant"]
    was_training = model.training
    model.eval()
    bce_sum = 0.0
    kl_sum = 0.0
    mse_sum = 0.0
    try:
        with torch.inference_mode():
            for start in range(0, total, 1000):
                xb = x[start:start + 1000].to(device)
                yb = y[start:start + 1000].to(device)
                mu, logvar = model.encode(xb)
                logits = model.decode(mu, yb if variant == "cvae" else None)
                flat_logits = logits.reshape(len(xb), -1)
                target = xb.reshape(len(xb), -1)
                bce_sum += float(F.binary_cross_entropy_with_logits(
                    flat_logits, target, reduction="sum").item())
                probs = torch.sigmoid(flat_logits)
                mse_sum += float(((probs - target) ** 2).sum().item())
                if logvar is not None:
                    kl_sum += float(_kl_per_sample(mu, logvar).sum().item())
    finally:
        model.train(was_training)
    pixels = total * 784
    bce = bce_sum / pixels
    mse = mse_sum / pixels
    kl = kl_sum / total if variant != "ae" else 0.0
    loss = bce + (cfg["beta"] * kl if variant != "ae" else 0.0)
    if not all(math.isfinite(value) for value in (loss, bce, kl, mse)):
        raise LatentError("Метрики оценки стали нечисловыми.")
    return {"loss": float(loss), "bce": float(bce),
            "kl": float(kl), "mse": float(mse)}


def _probabilities_to_bytes(probs):
    values = torch.clamp(torch.round(probs.detach().cpu().reshape(-1).double() * 255.0),
                         0.0, 255.0).to(torch.uint8)
    return [int(value) for value in values.tolist()]


def _example_position(data, label):
    y = _split_xy(data, "validation")[1]
    found = (y == int(label)).nonzero(as_tuple=False)
    if len(found) == 0:
        raise LatentError(f"В валидационной выборке нет примера класса {label}.")
    return int(found[0, 0].item())


def preview(model, data, cfg, device=None):
    """Return one validation example per class with reconstruction, z and MSE."""
    cfg = validate_config(cfg)
    device = _model_device(model, device)
    chosen = [_example_position(data, label) for label in range(CLASS_COUNT)]
    was_training = model.training
    model.eval()
    rows = []
    try:
        with torch.inference_mode():
            for label in range(CLASS_COUNT):
                x = data["val_x"][chosen[label]].reshape(1, 784)
                condition = (torch.tensor([label], dtype=torch.long, device=device)
                             if cfg["variant"] == "cvae" else None)
                mu, _logvar = model.encode(x.to(device))
                logits = model.decode(mu, condition)
                probs = torch.sigmoid(logits.reshape(1, -1)).cpu()[0]
                reconstruction = _probabilities_to_bytes(probs)
                recon = torch.tensor(reconstruction, dtype=torch.float32).div_(255.0)
                mse = float(((recon - x[0]) ** 2).mean().item())
                rows.append({
                    "label": int(label),
                    "image": [int(value) for value in data["val_images"][chosen[label]]],
                    "reconstruction": reconstruction,
                    "z": [float(value) for value in mu[0].cpu().tolist()],
                    "mse": float(mse),
                })
    finally:
        model.train(was_training)
    return rows


def _request_integer(source, name, low, high):
    if name not in source:
        raise LatentError(f"В запросе нет поля {name}.")
    value = source[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LatentError(f"Поле {name} должно быть целым числом.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise LatentError(f"Поле {name} должно быть целым числом.")
        value = int(value)
    if not low <= value <= high:
        raise LatentError(f"Поле {name} должно быть от {low} до {high}.")
    return int(value)


def _request_number(source, name, low, high):
    if name not in source:
        raise LatentError(f"В запросе нет поля {name}.")
    value = source[name]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise LatentError(f"Поле {name} должно быть числом.")
    value = float(value)
    if not low <= value <= high:
        raise LatentError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def _request_image(value):
    if not isinstance(value, (list, tuple)) or len(value) != 784:
        raise LatentError("Поле image должно содержать 784 целых числа от 0 до 255.")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise LatentError("Поле image должно содержать целые числа от 0 до 255.")
        if not math.isfinite(item) or int(item) != item or not 0 <= int(item) <= 255:
            raise LatentError("Поле image должно содержать целые числа от 0 до 255.")
        result.append(int(item))
    return torch.tensor(result, dtype=torch.uint8)


def _request_z(value, latent):
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != latent:
        raise LatentError(f"Поле z должно содержать {latent} чисел.")
    result = []
    for item in value:
        if (isinstance(item, bool) or not isinstance(item, (int, float))
                or not math.isfinite(item)):
            raise LatentError("Поле z должно содержать конечные числа.")
        result.append(float(item))
    return torch.tensor(result, dtype=torch.float32).reshape(1, latent)


def _decode_batch(model, z, labels, device):
    with torch.inference_mode():
        logits = model.decode(z.to(device), labels)
        return torch.sigmoid(logits.reshape(z.shape[0], -1)).cpu()


def slant(images):
    """Коэффициент наклона x по высоте над нижним краем, веса — яркости пикселей."""
    w = np.asarray(images, dtype=np.float64).reshape(-1, 28, 28)
    axis = np.arange(28)
    center = (w.sum(2) * axis).sum(1) / np.maximum(w.sum((1, 2)), 1e-9)
    height = center[:, None, None] - axis[:, None]
    return (w * height * axis).sum((1, 2)) / np.maximum((w * height**2).sum((1, 2)), 1e-9)


@torch.inference_mode()
def arithmetic(model, data):
    """L12, ячейки 302–310: переносим наклон единицы на другие цифры."""
    def example(label, slope):
        indices = np.flatnonzero(data["val_y"].numpy() == label)[:100]
        slopes = slant(data["val_images"][indices])
        return indices[np.argmin(abs(slopes - slope))]

    indices = [example(label, 0) for label in range(10)] + [example(1, .45)]
    device = _model_device(model)
    codes, _ = model.encode(data["val_x"][indices].to(device))
    delta = codes[10] - codes[1]
    scales = torch.arange(-4, 7, device=device) / 4
    z = codes[:10, None, :] + scales[:, None] * delta
    labels = torch.arange(10, device=device).repeat_interleave(len(scales))
    pixels = torch.sigmoid(model.decode(z.flatten(0, 1), labels)).reshape(10, len(scales), 784)
    decoded = (pixels * 255).round().byte().cpu().numpy()
    slopes = slant(decoded).reshape(10, len(scales))
    return dict(originals=data["val_images"][indices].tolist(), codes=codes.tolist(),
                scales=scales.tolist(), decoded=decoded.tolist(), slopes=slopes.tolist())


def predict(model, data, cfg, request):
    """Run prediction request using the best model and prepared train/validation data."""
    cfg = validate_config(cfg)
    if not isinstance(request, dict):
        raise LatentError("Запрос должен быть JSON-объектом.")
    a = _request_integer(request, "a", 0, 9)
    b = _request_integer(request, "b", 0, 9)
    label = _request_integer(request, "label", 0, 9)
    noise = _request_number(request, "noise", NOISE_MIN, NOISE_MAX)
    seed = _request_integer(request, "seed", -(2 ** 63), 2 ** 63 - 1)
    z_manual = _request_z(request.get("z"), cfg["latent"])
    image_value = request.get("image")
    if image_value is not None:
        clean_u8 = _request_image(image_value)
        clean = clean_u8.float().div_(255.0)
        clean_list = [int(value) for value in clean_u8.tolist()]
    else:
        position = _example_position(data, a)
        raw_image = data["val_images"][position]
        clean_list = [int(value) for value in raw_image]
        clean = torch.tensor(clean_list, dtype=torch.uint8).float().div_(255.0)

    noise_generator = torch.Generator(device="cpu")
    noise_generator.manual_seed(_predict_seed(seed, 1))
    if noise > 0.0:
        epsilon = torch.randn((784,), generator=noise_generator)
        noisy = torch.clamp(clean + noise * epsilon, 0.0, 1.0)
    else:
        noisy = clean.clone()
    input_u8 = torch.clamp(torch.round(noisy * 255.0), 0.0, 255.0).to(torch.uint8)
    input_list = [int(value) for value in input_u8.tolist()]
    input_flat = input_u8.float().div_(255.0).reshape(1, 784)

    device = _model_device(model)
    variant = cfg["variant"]
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            mu_in, logvar_in = model.encode(input_flat.to(device))
            if logvar_in is not None:
                sigma_list = [float(value) for value in
                              torch.exp(0.5 * logvar_in)[0].cpu().tolist()]
            else:
                sigma_list = []
            mu_list = [float(value) for value in mu_in[0].cpu().tolist()]
            mu_cpu = mu_in[0].cpu()
            # CVAE reconstructs the source example with label a.
            cond_recon = torch.tensor([a], dtype=torch.long, device=device) if variant == "cvae" else None
            logits_recon = model.decode(mu_in, cond_recon)
            probs_recon = torch.sigmoid(logits_recon.reshape(1, -1)).cpu()[0]
            reconstruction = _probabilities_to_bytes(probs_recon)
            recon = torch.tensor(reconstruction, dtype=torch.float32).div_(255.0)
            mse = float(((recon - clean) ** 2).mean().item())
    finally:
        model.train(was_training)

    # decoded: manual z if supplied, otherwise mu of the input; CVAE condition is label.
    z_decode = z_manual.to(device) if z_manual is not None else mu_in
    cond_decode = torch.full((z_decode.shape[0],), label, dtype=torch.long,
                             device=device) if variant == "cvae" else None
    decoded = _probabilities_to_bytes(_decode_batch(model, z_decode, cond_decode, device)[0])

    # interpolation: 9 frames from mu(input) to code of validation example b.
    target_position = _example_position(data, b)
    target_clean = data["val_x"][target_position].reshape(1, 784)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            mu_b, _ = model.encode(target_clean.to(device))
            t = torch.linspace(0.0, 1.0, 9, device=device).unsqueeze(1)
            z_grid = (1.0 - t) * mu_in + t * mu_b
            cond_grid = (torch.full((9,), label, dtype=torch.long, device=device)
                         if variant == "cvae" else None)
            interp_probs = torch.sigmoid(model.decode(z_grid, cond_grid).reshape(9, -1)).cpu()
    finally:
        model.train(was_training)
    interpolation = [_probabilities_to_bytes(row) for row in interp_probs]

    # generated: independent seeded z ~ N(0, 1).
    sample_generator = torch.Generator(device="cpu")
    sample_generator.manual_seed(_predict_seed(seed, 2))
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            if variant == "cvae":
                z_shared = torch.randn((1, cfg["latent"]), generator=sample_generator)
                z_shared = z_shared.repeat(CLASS_COUNT, 1).to(device)
                labels_all = torch.arange(CLASS_COUNT, dtype=torch.long, device=device)
                gen_probs = torch.sigmoid(model.decode(z_shared, labels_all).reshape(
                    CLASS_COUNT, -1)).cpu()
            else:
                z_random = torch.randn((CLASS_COUNT, cfg["latent"]),
                                       generator=sample_generator).to(device)
                gen_probs = torch.sigmoid(model.decode(z_random).reshape(
                    CLASS_COUNT, -1)).cpu()
    finally:
        model.train(was_training)
    generated = [_probabilities_to_bytes(row) for row in gen_probs]

    # transfer: CVAE only, mu(input) decoded for every class 0..9.
    if variant == "cvae":
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                z_transfer = mu_in.repeat(CLASS_COUNT, 1)
                labels_all = torch.arange(CLASS_COUNT, dtype=torch.long, device=device)
                transfer_probs = torch.sigmoid(model.decode(
                    z_transfer, labels_all).reshape(CLASS_COUNT, -1)).cpu()
        finally:
            model.train(was_training)
        transfer = [_probabilities_to_bytes(row) for row in transfer_probs]
    else:
        transfer = []

    # neighbors: 5 nearest TRAIN codes by Euclidean (L2) distance to mu(input).
    train_x = data["train_x"]
    train_total = int(train_x.shape[0])
    codes = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, train_total, 1000):
                xb = train_x[start:start + 1000].to(device)
                mu_batch, _ = model.encode(xb)
                codes.append(mu_batch.cpu())
    finally:
        model.train(was_training)
    if not codes:
        raise LatentError("Обучающая выборка пуста.")
    bank = torch.cat(codes, dim=0)
    diff = bank - mu_cpu.unsqueeze(0)
    distances = torch.sqrt(torch.sum(diff * diff, dim=1))
    k = min(5, train_total)
    values, indices = torch.topk(distances, k, largest=False, sorted=True)
    neighbors = []
    for distance, index in zip(values.tolist(), indices.tolist()):
        neighbors.append({
            "label": int(data["train_y"][index].item()),
            "image": [int(value) for value in data["train_images"][index]],
            "distance": float(distance),
        })

    return {
        "input": input_list,
        "reconstruction": reconstruction,
        "mu": mu_list,
        "sigma": sigma_list,
        "decoded": decoded,
        "interpolation": interpolation,
        "generated": generated,
        "transfer": transfer,
        "neighbors": neighbors,
        "mse": float(mse),
    }


def demo(cfg, raw):
    """Train on train, select by clean validation loss, never touch test files."""
    cfg = validate_config(cfg)
    configure_cpu(cfg["seed"])
    device = resolve_device(cfg["device"])
    data = prepare(cfg, raw)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["rate"])
    history = []
    best_epoch = 0
    best_validation = None
    best_state = None
    for epoch in range(1, cfg["epochs"] + 1):
        loss = train_epoch(model, optimizer, data, cfg, epoch, device=device)
        validation = evaluate(model, data, cfg, "validation", device=device)
        entry = dict(epoch=int(epoch), loss=float(loss),
                     validation=float(validation["loss"]),
                     bce=float(validation["bce"]), kl=float(validation["kl"]),
                     mse=float(validation["mse"]))
        history.append(entry)
        print(
            f"эпоха {epoch:02d}/{cfg['epochs']:02d}: loss={loss:.4f} | "
            f"validation={validation['loss']:.4f} bce={validation['bce']:.4f} "
            f"kl={validation['kl']:.4f} mse={validation['mse']:.4f}",
            flush=True,
        )
        if best_validation is None or validation["loss"] < best_validation["loss"]:
            best_epoch = epoch
            best_validation = validation
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    rows = preview(model, data, cfg, device=device)
    print(
        f"лучшая эпоха {best_epoch:02d}: validation={best_validation['loss']:.4f} "
        f"bce={best_validation['bce']:.4f} kl={best_validation['kl']:.4f} "
        f"mse={best_validation['mse']:.4f}",
        flush=True,
    )
    return {
        "params": count_parameters(model),
        "device": str(device),
        "sizes": dict(data["sizes"]),
        "history": history,
        "best_epoch": int(best_epoch),
        "validation": dict(best_validation),
        "test": None,
        "preview": rows,
    }
