"""L05/L06 MNIST worker: resumable PyTorch MLP or CNN trained from local idx files.

Run from the repository root:
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.mnist_worker storage/neural/<uuid> [--resume] [--test]

Only NumPy and PyTorch are used. PNG previews are encoded with the standard
library, so Pillow and torchvision are not required. Files are never downloaded.
"""
import argparse
import base64
import gzip
import hashlib
import json
import math
import os
import struct
import sys
import traceback
import zlib
from pathlib import Path
from time import perf_counter

from . import mnist_study as study, vision
from .neural_files import atomic_save

try:
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from .vision_models import VisionNet
except ModuleNotFoundError as exc:
    if exc.name in ("torch", "numpy"):
        print("Ошибка: для mnist_worker нужны PyTorch и NumPy. "
              "Запустите через .venv-nn или .venv-course.", file=sys.stderr)
        raise SystemExit(1) from exc
    raise

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "storage" / "datasets" / "mnist" / "raw"
SPLIT_SEED = 42
MEAN = 0.1307
STD = 0.3081
CHECKPOINT = "checkpoint.pt"
RESULT = "result.json"
FIELDS = ("epochs", "hidden", "rate", "batch", "seed", "device", "limit")
TRAIN_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
TEST_FILES = ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


class WorkerError(Exception):
    """Expected error: printed without a traceback and with exit code 1."""


def integer(raw, name, low, high):
    value = raw[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerError(f"Поле {name} должно быть целым числом.")
    if isinstance(value, float):
        if not value.is_integer():
            raise WorkerError(f"Поле {name} должно быть целым числом.")
        value = int(value)
    if not low <= value <= high:
        raise WorkerError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def number(raw, name):
    value = raw[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise WorkerError(f"Поле {name} должно быть числом.")
    return float(value)


def load_config(folder):
    path = folder / "config.json"
    if not path.is_file():
        raise WorkerError(f"Не найден config.json в папке {folder}.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    if not isinstance(raw, dict):
        raise WorkerError("config.json должен содержать объект с настройками.")
    missing = [name for name in FIELDS if name not in raw]
    if missing:
        raise WorkerError("В config.json нет полей: " + ", ".join(missing) + ".")
    cfg = dict(
        epochs=integer(raw, "epochs", 1, 10_000),
        hidden=integer(raw, "hidden", 1, 100_000),
        rate=number(raw, "rate"),
        batch=integer(raw, "batch", 1, 100_000),
        seed=integer(raw, "seed", -(2 ** 63), 2 ** 63 - 1),
        device=str(raw["device"]).strip().lower() if isinstance(raw["device"], str) else "",
        limit=integer(raw, "limit", 1000, 50_000),
    )
    architecture = raw.get("architecture", "mlp")
    if not isinstance(architecture, str) or architecture.strip().lower() not in ("mlp", "cnn", "study", "vision"):
        raise WorkerError('Неизвестная архитектура сети.')
    architecture = architecture.strip().lower()
    if architecture == "cnn":
        # MLP remains the implicit default; its normalized config and hash stay L05-compatible.
        cfg["architecture"] = "cnn"
    elif architecture == "vision":
        family = raw.get("family")
        if not isinstance(family, str) or family.strip().lower() not in vision.BLOCKS:
            raise WorkerError('Для vision поле family должно быть "vgg", "resnet", "resnext" или "inception".')
        if cfg["hidden"] not in vision.WIDTHS:
            raise WorkerError("Для vision поле hidden должно быть 16, 32 или 64.")
        cfg.update(architecture="vision", family=family.strip().lower())
    elif architecture == "study":
        cfg.update(architecture="study", optimizer=raw.get("optimizer"), schedule=raw.get("schedule"),
                   batchnorm=raw.get("batchnorm"), patience=integer(raw, "patience", 0, 10),
                   step_size=integer(raw, "step_size", 1, 10))
        if (cfg["optimizer"] not in ("sgd", "momentum", "nesterov", "adam", "adagrad", "rmsprop")
                or cfg["schedule"] not in ("constant", "step") or type(cfg["batchnorm"]) is not bool):
            raise WorkerError("Проверьте настройки оптимизатора и нормализации.")
        for name, low, high in (("momentum", .01, .99), ("gamma", .1, .9),
                                ("weight_decay", 0, .1), ("dropout", 0, .8)):
            cfg[name] = number(raw, name)
            if not low <= cfg[name] <= high:
                raise WorkerError(f"Недопустимое значение {name}.")
    if cfg["rate"] <= 0:
        raise WorkerError("Поле rate должно быть больше нуля.")
    if cfg["device"] not in ("auto", "cpu", "cuda"):
        raise WorkerError('Поле device должно быть "auto", "cpu" или "cuda".')
    return cfg


def architecture(cfg):
    return cfg.get("architecture", "mlp")


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise WorkerError('CUDA недоступна. Укажите device "cpu" или "auto".')
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed):
    value = int(seed) % (2 ** 63 - 1)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dataset_dir():
    return Path(os.environ.get("MLSTUDIO_MNIST_DIR") or DEFAULT_RAW)


def read_images(path):
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.read(16)
            if len(header) != 16:
                raise WorkerError(f"{path.name}: файл повреждён или обрезан.")
            magic, count, rows, cols = struct.unpack(">IIII", header)
            if magic != 2051 or (rows, cols) != (28, 28):
                raise WorkerError(f"{path.name}: ожидался idx-файл изображений MNIST 28×28.")
            data = stream.read(count * rows * cols)
    except WorkerError:
        raise
    except (OSError, EOFError) as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    if len(data) != count * rows * cols:
        raise WorkerError(f"{path.name}: файл повреждён или обрезан.")
    return np.frombuffer(data, dtype=np.uint8).reshape(count, rows, cols).copy()


def read_labels(path):
    try:
        with gzip.open(path, "rb") as stream:
            header = stream.read(8)
            if len(header) != 8:
                raise WorkerError(f"{path.name}: файл повреждён или обрезан.")
            magic, count = struct.unpack(">II", header)
            if magic != 2049:
                raise WorkerError(f"{path.name}: ожидался idx-файл меток MNIST.")
            data = stream.read(count)
    except WorkerError:
        raise
    except (OSError, EOFError) as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    if len(data) != count:
        raise WorkerError(f"{path.name}: файл повреждён или обрезан.")
    return np.frombuffer(data, dtype=np.uint8).astype(np.int64)


def load_split(raw, names, title):
    missing = [name for name in names if not (raw / name).is_file()]
    if missing:
        raise WorkerError(f"Не найдены файлы MNIST ({title}) в {raw}: " + ", ".join(missing)
                          + ". Загрузка по сети не выполняется.")
    images = read_images(raw / names[0])
    labels = read_labels(raw / names[1])
    if len(images) != len(labels):
        raise WorkerError(f"Число изображений и меток ({title}) не совпадает.")
    if len(images) < 2:
        raise WorkerError(f"В наборе {title} слишком мало примеров.")
    if labels.min() < 0 or labels.max() > 9:
        raise WorkerError(f"В наборе {title} ожидались метки классов 0..9.")
    return images, labels


def normalize(images):
    array = np.ascontiguousarray(images).reshape(len(images), -1)
    values = torch.from_numpy(array).float()
    return values.div_(255.0).sub_(MEAN).div_(STD)


def split_plan(total):
    # The real set always uses 50k train and a fixed 10k validation part.
    # Smaller synthetic sets (used by tests) keep the same 5:1 proportion.
    if total >= 60_000:
        return 50_000, 10_000
    validation = max(1, total // 6)
    return total - validation, validation


def prepare_data(images, labels, limit):
    train_pool, validation = split_plan(len(images))
    if limit > train_pool:
        raise WorkerError(f"Поле limit={limit} больше доступных {train_pool} примеров обучения.")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(images))
    train_index = order[:train_pool][:limit]
    val_index = order[train_pool:train_pool + validation]
    val_labels = labels[val_index]
    missing = sorted(set(range(10)) - set(int(v) for v in val_labels))
    if missing:
        raise WorkerError("В валидационной выборке нет классов: "
                          + ", ".join(map(str, missing)) + ".")
    info = dict(images=int(len(images)), train_pool=int(train_pool),
                validation=int(validation), split_seed=SPLIT_SEED)
    return dict(train_x=normalize(images[train_index]),
                train_y=torch.from_numpy(np.ascontiguousarray(labels[train_index])).long(),
                val_x=normalize(images[val_index]),
                val_y=torch.from_numpy(np.ascontiguousarray(val_labels)).long(),
                val_images=images[val_index],
                info=info)


class MLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        # First Conv+ReLU block is kept separate so feature maps 8×26×26 can be read.
        self.features = nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def epoch_generator(seed, epoch):
    generator = torch.Generator()
    generator.manual_seed((int(seed) * 1_000_003 + int(epoch)) % (2 ** 63 - 1))
    return generator


def train_epoch(model, optimizer, x, y, batch, device, seed, epoch, batchnorm=False):
    model.train()
    order = torch.randperm(len(y), generator=epoch_generator(seed, epoch))
    total_loss = 0.0
    correct = 0
    for index in study.batch_indices(order, batch, batchnorm):
        xb = x[index].to(device)
        yb = y[index].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        # Average the gradient over the batch; the learning rate is per example.
        loss = F.cross_entropy(logits, yb)
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise WorkerError("Ошибка обучения стала нечисловой. Уменьшите скорость обучения.")
        correct += int((logits.argmax(1) == yb).sum().item())
        loss.backward()
        optimizer.step()
        total_loss += batch_loss * len(yb)
    return total_loss / len(y), correct / len(y)


def evaluate(model, x, y, device, batch=2000):
    model.eval()
    total_loss = 0.0
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(y), batch):
            xb = x[start:start + batch].to(device)
            yb = y[start:start + batch].to(device)
            logits = model(xb)
            total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
            correct += int((logits.argmax(1) == yb).sum().item())
    return total_loss / len(y), correct / len(y)


def png_base64(image):
    image = np.ascontiguousarray(image)
    if image.ndim != 2:
        raise WorkerError("Для PNG ожидалось двумерное изображение в оттенках серого.")
    height, width = image.shape
    rows = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def maps_base64(maps):
    # maps: 8 feature maps (26×26 for CNN, 28×28 for vision) after ReLU, scaled by their shared maximum.
    values = maps.detach().cpu().float()
    maximum = float(values.max()) if values.numel() else 0.0
    if maximum > 0:
        scaled = torch.clamp(torch.round(values * (255.0 / maximum)), 0, 255).to(torch.uint8)
    else:
        scaled = torch.zeros(values.shape, dtype=torch.uint8)
    return [png_base64(image.numpy()) for image in scaled]


def samples_payload(model, data, device):
    positions = {}
    for position, label in enumerate(data["val_y"].tolist()):
        positions.setdefault(int(label), position)
    chosen = [positions[class_id] for class_id in range(10)]
    model.eval()
    with torch.inference_mode():
        inputs = data["val_x"][chosen].to(device)
        logits = model(inputs)
        maps = model.features(inputs) if isinstance(model, (CNN, VisionNet)) else None
        probabilities = torch.softmax(logits, dim=1).cpu().tolist()
    actual = data["val_y"][chosen].tolist()
    samples = []
    for index, (position, label, row) in enumerate(zip(chosen, actual, probabilities)):
        sample = dict(pixels=png_base64(data["val_images"][position]),
                      actual=int(label), predicted=int(max(range(10), key=row.__getitem__)),
                      probabilities=[float(value) for value in row])
        if maps is not None:
            sample["maps"] = maps_base64(maps[index])
        samples.append(sample)
    return samples


def model_config(cfg):
    # epochs controls only the current run, so it is not part of the checkpoint contract.
    # MLP keeps the L05 normalized config: architecture is omitted for mlp.
    result = {name: value for name, value in cfg.items() if name != "epochs"}
    if result.get("architecture", "mlp") == "mlp":
        result.pop("architecture", None)
    return result


def config_hash(cfg):
    text = json.dumps(model_config(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def verify_config(state, cfg):
    saved = state.get("config")
    if not isinstance(saved, dict):
        raise WorkerError("checkpoint.pt не содержит конфигурацию обучения.")
    saved_model = model_config(saved)
    current = model_config(cfg)
    changed = sorted(name for name in set(saved_model) | set(current)
                     if saved_model.get(name) != current.get(name))
    if changed:
        raise WorkerError("Конфигурация изменилась после создания checkpoint.pt: "
                          + ", ".join(changed)
                          + ". Верните прежние значения или начните обучение заново.")
    if state.get("config_hash") != config_hash(cfg):
        raise WorkerError("checkpoint.pt повреждён: контрольная сумма конфигурации не совпадает.")


def verify_dataset(state, info):
    if state.get("dataset") != info:
        raise WorkerError("Набор данных MNIST изменился с момента создания checkpoint.pt. "
                          "Начните обучение заново.")


def load_checkpoint(folder):
    path = folder / CHECKPOINT
    if not path.is_file():
        raise WorkerError(f"Контрольная точка не найдена: {path}. Сначала обучите модель.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    if not isinstance(state, dict) or "model" not in state:
        raise WorkerError(f"{path}: неизвестный формат контрольной точки.")
    epoch = state.get("epoch")
    history = state.get("history")
    if not isinstance(epoch, int) or epoch < 0 or not isinstance(history, list) or len(history) != epoch:
        raise WorkerError(f"{path}: повреждены эпоха или история обучения.")
    return state


def vision_fields(cfg):
    if architecture(cfg) != "vision":
        return {}
    values = vision.summary(cfg["family"], cfg["hidden"])
    return dict(params=values["params"], macs=values["macs"])


def build_model(cfg, state, device):
    kind = architecture(cfg)
    if kind == "study":
        model = study.study_model(cfg)
    elif kind == "vision":
        model = VisionNet(cfg["family"], cfg["hidden"])
    elif kind == "cnn":
        model = CNN(cfg["hidden"])
    else:
        model = MLP(cfg["hidden"])
    if state is not None:
        try:
            model.load_state_dict(state["model"])
        except Exception as exc:
            raise WorkerError(f"Не удалось загрузить веса из checkpoint.pt: {exc}.") from exc
    return model.to(device)


def build_optimizer(model, cfg, state):
    kind = architecture(cfg)
    if kind == "study":
        optimizer = study.study_optimizer(model, cfg)
    elif kind == "vision":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["rate"])
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["rate"])
    if state is not None:
        try:
            optimizer.load_state_dict(state["optimizer"])
        except Exception as exc:
            raise WorkerError(f"Не удалось загрузить состояние оптимизатора: {exc}.") from exc
        # load_state_dict maps buffers to their parameters and keeps Adam's step on CPU.
    return optimizer


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {name: cpu_copy(item) for name, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def save_checkpoint(folder, cfg, info, epoch, history, model, optimizer, device):
    payload = dict(version=1, config=cfg, config_hash=config_hash(cfg), dataset=info,
                   epoch=epoch, history=history, device=str(device),
                   model={name: value.detach().cpu() for name, value in model.state_dict().items()},
                   optimizer=cpu_copy(optimizer.state_dict()))
    atomic_save(folder / CHECKPOINT, lambda stream: torch.save(payload, stream))


def write_result(folder, device, history, samples, test, stopped=False, extra=None):
    payload = dict(device=str(device), history=history, samples=samples, test=test)
    if extra:
        payload.update(extra)
    if stopped:
        payload["early_stopped"] = True
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_save(folder / RESULT, lambda stream: stream.write(text.encode("utf8")))


def prepare_run(folder, cfg, data_dir, resume):
    if resume:
        state = load_checkpoint(folder)
        verify_config(state, cfg)
        images, labels = load_split(data_dir, TRAIN_FILES, "обучение")
        data = prepare_data(images, labels, cfg["limit"])
        verify_dataset(state, data["info"])
        return state, data
    images, labels = load_split(data_dir, TRAIN_FILES, "обучение")
    data = prepare_data(images, labels, cfg["limit"])
    for name in (CHECKPOINT, RESULT):
        path = folder / name
        if path.exists():
            path.unlink()
    return None, data


def train(folder, cfg, device, data_dir, resume):
    state, data = prepare_run(folder, cfg, data_dir, resume)
    if state is None:
        model = build_model(cfg, None, device)
        optimizer = build_optimizer(model, cfg, None)
        epoch = 0
        history = []
    else:
        model = build_model(cfg, state, device)
        optimizer = build_optimizer(model, cfg, state)
        epoch = state["epoch"]
        history = list(state["history"])
    patience = cfg.get("patience", 0)
    extra = vision_fields(cfg)
    if study.early_stop(history, patience):
        raise WorkerError("Сработала ранняя остановка. Начните новый эксперимент.")
    for _ in range(cfg["epochs"]):
        epoch += 1
        if architecture(cfg) == "study":
            study.start_epoch(cfg, optimizer, epoch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = perf_counter()
        train_loss, train_accuracy = train_epoch(model, optimizer, data["train_x"], data["train_y"],
                                                 cfg["batch"], device, cfg["seed"], epoch, cfg.get("batchnorm", False))
        val_loss, val_accuracy = evaluate(model, data["val_x"], data["val_y"], device)
        if not math.isfinite(val_loss):
            raise WorkerError("Обучение расходится. Уменьшите скорость обучения.")
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = perf_counter() - started
        history.append(dict(epoch=epoch, train_loss=float(train_loss), val_loss=float(val_loss),
                            train_accuracy=float(train_accuracy), val_accuracy=float(val_accuracy),
                            seconds=float(seconds)))
        if architecture(cfg) == "study":
            history[-1]["lr"] = optimizer.param_groups[0]["lr"]
        stopped = study.early_stop(history, patience)
        save_checkpoint(folder, cfg, data["info"], epoch, history, model, optimizer, device)
        samples = samples_payload(model, data, device)
        write_result(folder, device, history, samples, None, stopped, extra)
        if stopped:
            break


def test(folder, cfg, device, data_dir):
    state = load_checkpoint(folder)
    verify_config(state, cfg)
    images, labels = load_split(data_dir, TRAIN_FILES, "обучение")
    data = prepare_data(images, labels, cfg["limit"])
    verify_dataset(state, data["info"])
    model = build_model(cfg, state, device)
    test_images, test_labels = load_split(data_dir, TEST_FILES, "тест")
    test_x = normalize(test_images)
    test_y = torch.from_numpy(np.ascontiguousarray(test_labels)).long()
    loss, accuracy = evaluate(model, test_x, test_y, device)
    samples = samples_payload(model, data, device)
    report = dict(accuracy=float(accuracy), loss=float(loss), total=int(len(test_y)))
    write_result(folder, device, state["history"], samples, report,
                 study.early_stop(state["history"], cfg.get("patience", 0)), vision_fields(cfg))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Обучение MLP или CNN на MNIST с продолжением из checkpoint.pt.")
    parser.add_argument("folder", type=Path, help="папка запуска с config.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="продолжить с последнего checkpoint.pt")
    group.add_argument("--test", action="store_true", help="оценить модель на t10k без обучения")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    folder = args.folder
    try:
        if not folder.is_dir():
            raise WorkerError(f"Папка запуска не найдена: {folder}.")
        cfg = load_config(folder)
        device = resolve_device(cfg["device"])
        seed_everything(cfg["seed"])
        if args.test:
            test(folder, cfg, device, dataset_dir())
        else:
            train(folder, cfg, device, dataset_dir(), args.resume)
    except WorkerError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Ошибка: обучение прервано пользователем.", file=sys.stderr)
        return 130
    except Exception as exc:
        traceback.print_exc()
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
