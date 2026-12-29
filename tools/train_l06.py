"""Reproducible CPU training and verification for the L06 FCNet weights.

Usage (from the application root, with the .venv-live Python):

    python -B -X utf8 -m tools.train_l06 --archive <absolute cifar-10-binary.tar.gz> --output <new .pt> [--seed 42]
    python -B -X utf8 -m tools.train_l06 --evaluate <weights.pt> [--archive <absolute cifar-10-binary.tar.gz>]

The archive is read directly with tarfile: only the five training batches and
test_batch.bin are read as raw uint8 records (label byte + 3x32x32 CHW bytes).
No extraction, pickle or network access is used. The model is the FCNet class
from L06_CNN.ipynb cell 8, so the saved plain state_dict has exactly four keys
and loads with ``torch.load(..., weights_only=True)``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import tarfile
import tempfile
from contextlib import suppress
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from torch import nn

ARCHIVE_NAME = "cifar-10-binary.tar.gz"
ARCHIVE_SIZE = 170_052_171
ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
DATASET_NAME = "CIFAR-10"
DATASET_SOURCE = (
    "CIFAR-10 binary archive (cifar-10-binary.tar.gz), University of Toronto; "
    "TFDS-verified archive SHA256"
)
TRAIN_BATCHES = tuple(f"data_batch_{index}.bin" for index in range(1, 6))
TEST_BATCH = "test_batch.bin"
BATCH_FILES = TRAIN_BATCHES + (TEST_BATCH,)

TRAIN_SIZE = 50_000
TEST_SIZE = 10_000
BATCH_SIZE_RECORDS = 10_000
RECORD_BYTES = 3 * 32 * 32 + 1  # 3073: label + uint8 CHW
NUM_CLASSES = 10
IMAGE_SHAPE = (3, 32, 32)
FCNET_KEYS = (
    "layers_stack.0.weight",
    "layers_stack.0.bias",
    "layers_stack.2.weight",
    "layers_stack.2.bias",
)
FCNET_SHAPES = {
    "layers_stack.0.weight": (64, 3 * 32 * 32),
    "layers_stack.0.bias": (64,),
    "layers_stack.2.weight": (10, 64),
    "layers_stack.2.bias": (10,),
}

EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.05
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
COSINE_ETA_MIN = 1e-4
HORIZONTAL_FLIP = 0.5
THREADS = 4
DEFAULT_SEED = 42
TEST_BATCH_SIZE = 512


class FCNet(nn.Module):
    """Exact class from ../MSU/L06_CNN.ipynb, cell 8."""

    def __init__(self):
        super().__init__()
        self.layers_stack = nn.Sequential(
            nn.Linear(3 * 32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.layers_stack(x)


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path | str, *, expected_size: int | None = None,
                   expected_sha256: str | None = None) -> str:
    """Check size and SHA-256 of the official binary archive."""
    archive = Path(path)
    if not archive.is_file():
        raise FileNotFoundError(f"Архив не найден: {archive.name}")
    size = ARCHIVE_SIZE if expected_size is None else expected_size
    expected = ARCHIVE_SHA256 if expected_sha256 is None else expected_sha256
    actual_size = archive.stat().st_size
    if actual_size != size:
        raise ValueError(f"{archive.name}: размер {actual_size}, ожидается {size}.")
    actual = sha256_file(archive)
    if actual.lower() != expected.lower():
        raise ValueError(f"{archive.name}: SHA-256 не совпадает с ожидаемым.")
    return actual


def _member_basename(name: str) -> str | None:
    """Return an exact allowed basename for a safe tar member path."""
    if "\\" in name:
        return None
    posix = PurePosixPath(name)
    if posix.is_absolute():
        return None
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    if len(parts) == 1:
        base = parts[0]
    elif len(parts) == 2:
        base = parts[1]
    else:
        return None
    return base if base in BATCH_FILES else None


def parse_batch(raw: bytes, *, expected_count: int = BATCH_SIZE_RECORDS) -> tuple[np.ndarray, np.ndarray]:
    """Parse raw uint8 records: first byte is label, next 3072 bytes are CHW."""
    expected_bytes = expected_count * RECORD_BYTES
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Пакет CIFAR-10 имеет размер {len(raw)} байт, ожидается {expected_bytes}."
        )
    records = np.frombuffer(raw, dtype=np.uint8)
    if records.size != expected_count * RECORD_BYTES:
        raise ValueError("Неверное число байт в пакете CIFAR-10.")
    records = records.reshape(expected_count, RECORD_BYTES)
    labels = records[:, 0].astype(np.int64)
    if int(labels.min()) < 0 or int(labels.max()) >= NUM_CLASSES:
        raise ValueError("Метки классов CIFAR-10 должны быть в диапазоне 0..9.")
    images = records[:, 1:].reshape((expected_count, *IMAGE_SHAPE)).copy()
    labels = labels.copy()
    if images.dtype != np.uint8 or images.shape != (expected_count, *IMAGE_SHAPE):
        raise ValueError("Неверная форма или тип изображений CIFAR-10.")
    return images, labels


def read_tar_batches(archive_path: Path | str, names: tuple[str, ...], *,
                     expected_count: int = BATCH_SIZE_RECORDS, verify: bool = True,
                     expected_size: int | None = None,
                     expected_sha256: str | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read only the requested batch members from the tar.gz without extraction."""
    archive = Path(archive_path)
    if verify:
        verify_archive(archive, expected_size=expected_size, expected_sha256=expected_sha256)
    wanted = set(names)
    if not wanted or not wanted.issubset(set(BATCH_FILES)):
        raise ValueError("Запрошены неизвестные члены архива CIFAR-10.")
    parsed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            base = _member_basename(member.name)
            if base is None or base not in wanted:
                continue
            if base in parsed:
                raise ValueError(f"Дублируется файл архива: {base}.")
            if member.issym() or member.islnk() or not member.isfile():
                raise ValueError(f"Член архива {base} не является обычным файлом.")
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f"Не удалось прочитать {base} из архива.")
            with stream:
                raw = stream.read()
            parsed[base] = parse_batch(raw, expected_count=expected_count)
    missing = [name for name in names if name not in parsed]
    if missing:
        raise ValueError("В архиве нет обязательных файлов: " + ", ".join(missing) + ".")
    return {name: parsed[name] for name in names}


def load_cifar10(archive_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the five 10000-record training batches and test_batch.bin."""
    batches = read_tar_batches(archive_path, BATCH_FILES, expected_count=BATCH_SIZE_RECORDS)
    train_images = np.concatenate([batches[name][0] for name in TRAIN_BATCHES], axis=0)
    train_labels = np.concatenate([batches[name][1] for name in TRAIN_BATCHES], axis=0)
    test_images, test_labels = batches[TEST_BATCH]
    if train_images.shape != (TRAIN_SIZE, *IMAGE_SHAPE) or train_labels.shape != (TRAIN_SIZE,):
        raise ValueError("Неверная форма обучающей выборки CIFAR-10.")
    if test_images.shape != (TEST_SIZE, *IMAGE_SHAPE) or test_labels.shape != (TEST_SIZE,):
        raise ValueError("Неверная форма тестовой выборки CIFAR-10.")
    return train_images, train_labels, test_images, test_labels


def load_test_batch(archive_path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load only test_batch.bin for independent weight verification."""
    batch = read_tar_batches(archive_path, (TEST_BATCH,), expected_count=BATCH_SIZE_RECORDS)
    return batch[TEST_BATCH]


def compute_mean_std(images: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-channel mean/std of uint8 CHW images, computed from training data."""
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError("Ожидаются изображения формы (N, 3, 32, 32).")
    sums = np.zeros(3, dtype=np.float64)
    sums_sq = np.zeros(3, dtype=np.float64)
    total_pixels = images.shape[0] * 32 * 32
    for start in range(0, images.shape[0], 2000):
        chunk = images[start:start + 2000]
        sums += chunk.sum(axis=(0, 2, 3), dtype=np.uint64)
        squared = chunk.astype(np.uint32)
        squared *= squared
        sums_sq += squared.sum(axis=(0, 2, 3), dtype=np.uint64)
    mean = sums / float(total_pixels) / 255.0
    variance = sums_sq / float(total_pixels) / (255.0 * 255.0) - mean * mean
    std = np.sqrt(np.maximum(variance, 1e-12))
    return [float(value) for value in mean], [float(value) for value in std]


def _seeded(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _prepare_test(images: np.ndarray, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(images)).to(torch.float32)
    tensor = tensor.div_(255.0).sub_(mean).div_(std)
    return tensor.reshape(len(tensor), -1)


def evaluate_model(model: nn.Module, images: np.ndarray, labels: np.ndarray, *,
                   mean: list[float], std: list[float],
                   batch_size: int = TEST_BATCH_SIZE) -> dict[str, float | int]:
    """Evaluate once over the given test split and return measured metrics."""
    model.eval()
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            xb = _prepare_test(images[start:start + batch_size], mean_t, std_t)
            yb = torch.from_numpy(np.asarray(labels[start:start + batch_size], dtype=np.int64))
            predicted = model(xb).argmax(dim=1)
            correct += int((predicted == yb).sum().item())
            total += int(len(yb))
    accuracy = float(correct / total) if total else 0.0
    return {"test_accuracy": accuracy, "correct": correct, "total": total}


def train_model(train_images: np.ndarray, train_labels: np.ndarray,
                test_images: np.ndarray, test_labels: np.ndarray, *,
                epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
                seed: int = DEFAULT_SEED,
                on_progress=None) -> tuple[FCNet, list[dict], dict, list[float], list[float]]:
    """Train FCNet on CPU; evaluate the test split exactly once at the end."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs и batch_size должны быть положительными.")
    torch.set_num_threads(THREADS)
    _seeded(seed)
    mean, std = compute_mean_std(train_images)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    model = FCNet().to(device="cpu", dtype=torch.float32)
    x_train = torch.from_numpy(np.ascontiguousarray(train_images))
    y_train = torch.from_numpy(np.asarray(train_labels, dtype=np.int64))
    if len(x_train) != len(y_train) or not len(x_train):
        raise ValueError("Обучающая выборка пуста или не согласована по длине.")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM,
        nesterov=True, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=COSINE_ETA_MIN,
    )
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator(device="cpu").manual_seed(seed % (2**32))
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_train), generator=generator)
        total_loss = 0.0
        correct = 0
        seen = 0
        for start in range(0, len(x_train), batch_size):
            indices = permutation[start:start + batch_size]
            xb = x_train[indices].to(torch.float32).div_(255.0).sub_(mean_t).div_(std_t)
            flip = torch.rand(len(xb), generator=generator) < HORIZONTAL_FLIP
            if bool(flip.any()):
                xb[flip] = torch.flip(xb[flip], dims=[3])
            xb = xb.reshape(len(xb), -1)
            yb = y_train[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            count = int(len(yb))
            total_loss += float(loss.item()) * count
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            seen += count
        scheduler.step()
        record = {
            "epoch": epoch,
            "epochs": epochs,
            "loss": total_loss / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
        }
        history.append({
            "epoch": epoch,
            "loss": record["loss"],
            "train_accuracy": record["train_accuracy"],
        })
        if on_progress is not None:
            on_progress(record)
    metrics = evaluate_model(model, test_images, test_labels, mean=mean, std=std)
    model.eval()
    return model, history, metrics, mean, std


def validate_state_dict(state: object) -> None:
    """Reject anything except the exact four-key CPU float32 FCNet state_dict."""
    if not isinstance(state, dict):
        raise ValueError("Файл веса должен содержать state_dict (словарь тензоров).")
    if tuple(state.keys()) != FCNET_KEYS:
        raise ValueError(
            "Ожидаются ровно ключи layers_stack.0.weight/bias и layers_stack.2.weight/bias."
        )
    for key in FCNET_KEYS:
        value = state[key]
        if not torch.is_tensor(value):
            raise ValueError(f"{key}: значение не является тензором.")
        if value.device.type != "cpu" or value.dtype != torch.float32:
            raise ValueError(f"{key}: ожидается CPU float32.")
        if tuple(value.shape) != FCNET_SHAPES[key]:
            raise ValueError(f"{key}: форма {tuple(value.shape)}, ожидается {FCNET_SHAPES[key]}.")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{key}: тензор содержит NaN или бесконечность.")


def load_weights(path: Path | str) -> tuple[FCNet, dict, str]:
    """Load and validate weights with weights_only=True and strict state_dict load."""
    weights_path = Path(path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Файл веса не найден: {weights_path.name}")
    digest = sha256_file(weights_path)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    validate_state_dict(state)
    model = FCNet().to(device="cpu", dtype=torch.float32)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, state, digest


def _check_adjacent_metadata(weights_path: Path, digest: str) -> None:
    metadata_path = weights_path.with_suffix(".json")
    if not metadata_path.is_file():
        return
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Рядом лежит некорректный JSON метаданных.") from exc
    if not isinstance(metadata, dict) or metadata.get("sha256") != digest:
        raise ValueError("SHA-256 файла веса не совпадает с метаданными рядом.")


def _save_outputs(model: FCNet, output_path: Path, metadata_factory) -> tuple[Path, Path]:
    """Write new .pt and adjacent .json atomically without overwriting."""
    output = Path(output_path)
    metadata_path = output.with_suffix(".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError("Файл .pt или .json уже существует; перезапись запрещена.")
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().to(torch.float32) for key, value in model.state_dict().items()}
    validate_state_dict(state)
    weight_tmp = metadata_tmp = None
    try:
        fd, weight_name = tempfile.mkstemp(prefix=".train_l06-", suffix=".pt.tmp", dir=output.parent)
        os.close(fd)
        weight_tmp = Path(weight_name)
        torch.save(state, weight_tmp)
        weight_sha = sha256_file(weight_tmp)
        if output.exists() or metadata_path.exists():
            raise FileExistsError("Файл .pt или .json уже существует; перезапись запрещена.")
        metadata = metadata_factory(weight_sha)
        fd, meta_name = tempfile.mkstemp(prefix=".train_l06-", suffix=".json.tmp", dir=output.parent)
        os.close(fd)
        metadata_tmp = Path(meta_name)
        metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.rename(weight_tmp, output)
        weight_tmp = None
        try:
            os.rename(metadata_tmp, metadata_path)
            metadata_tmp = None
        except OSError:
            with suppress(OSError):
                output.unlink()
            raise
    finally:
        for leftover in (weight_tmp, metadata_tmp):
            if leftover is not None:
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
    return output, metadata_path


def build_metadata(*, test_accuracy: float, correct: int, total: int,
                   weight_sha256: str, epochs: int, seed: int, history: list[dict],
                   mean: list[float], std: list[float], train_count: int = TRAIN_SIZE,
                   test_count: int = TEST_SIZE) -> dict:
    hyperparameters = {
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "optimizer": "SGD",
        "learning_rate": LEARNING_RATE,
        "momentum": MOMENTUM,
        "nesterov": True,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "eta_min": COSINE_ETA_MIN,
        "horizontal_flip": HORIZONTAL_FLIP,
        "threads": THREADS,
        "seed": seed,
    }
    return {
        "dataset": {
            "name": DATASET_NAME,
            "sha256": ARCHIVE_SHA256,
            "size": ARCHIVE_SIZE,
            "source": DATASET_SOURCE,
            "train": train_count,
            "test": test_count,
        },
        "dataset_name": DATASET_NAME,
        "dataset_sha256": ARCHIVE_SHA256,
        "source": DATASET_SOURCE,
        "test_accuracy": float(test_accuracy),
        "correct": int(correct),
        "total": int(total),
        "sha256": weight_sha256,
        "epochs": int(epochs),
        "seed": int(seed),
        "train": int(train_count),
        "preprocessing": {
            "type": "per-channel normalization; random horizontal flip for train only",
            "normalization": "per-channel mean/std computed from the training split",
            "mean": [float(value) for value in mean],
            "std": [float(value) for value in std],
            "horizontal_flip": HORIZONTAL_FLIP,
        },
        "training": {
            "device": "cpu",
            "dtype": "float32",
            "threads": THREADS,
            "optimizer": "SGD",
            "learning_rate": LEARNING_RATE,
            "momentum": MOMENTUM,
            "nesterov": True,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR",
            "eta_min": COSINE_ETA_MIN,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "seed": seed,
        },
        "versions": {
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "pytorch": {"version": torch.__version__, "device": "cpu"},
        "hyperparameters": hyperparameters,
        "history": history,
    }


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -B -X utf8 -m tools.train_l06",
        description="CPU-обучение и проверка весов FCNet для L06 на CIFAR-10.",
        allow_abbrev=False,
    )
    parser.add_argument("--archive", help="абсолютный путь к cifar-10-binary.tar.gz")
    parser.add_argument("--output", help="путь к новому файлу .pt")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--evaluate", help="проверить существующий .pt")
    args = parser.parse_args(argv)
    if args.evaluate:
        if args.output is not None:
            parser.error("--evaluate нельзя сочетать с --output.")
    else:
        if args.archive is None or args.output is None:
            parser.error("Нужны --archive и --output (или режим --evaluate <pt>).")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.evaluate:
            weights_path = Path(args.evaluate)
            model, _, digest = load_weights(weights_path)
            _check_adjacent_metadata(weights_path, digest)
            if args.archive is not None:
                archive = Path(args.archive)
                if not archive.is_absolute():
                    raise ValueError("--archive должен быть абсолютным путём.")
                test_images, test_labels = load_test_batch(archive)
                metadata = weights_path.with_suffix(".json")
                if not metadata.is_file():
                    raise ValueError("Для проверки по архиву нужен .json метаданных рядом с весами.")
                try:
                    saved = json.loads(metadata.read_text(encoding="utf-8"))
                    prep = saved.get("preprocessing", {}) if isinstance(saved, dict) else {}
                    mean, std = prep.get("mean"), prep.get("std")
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError("Не удалось прочитать метаданные для проверки.") from exc
                if not (isinstance(mean, list) and len(mean) == 3 and isinstance(std, list) and len(std) == 3):
                    raise ValueError("В метаданных нет корректной нормализации для проверки.")
                mean = [float(value) for value in mean]
                std = [float(value) for value in std]
                metrics = evaluate_model(model, test_images, test_labels, mean=mean, std=std)
                _print_json(metrics)
            else:
                _print_json({
                    "weights_ok": True,
                    "sha256": digest,
                    "keys": list(FCNET_KEYS),
                })
            return 0
        archive = Path(args.archive)
        if not archive.is_absolute():
            raise ValueError("--archive должен быть абсолютным путём.")
        output = Path(args.output)
        if output.exists() or output.with_suffix(".json").exists():
            raise FileExistsError("Файл .pt или .json уже существует; перезапись запрещена.")
        train_images, train_labels, test_images, test_labels = load_cifar10(archive)
        model, history, metrics, mean, std = train_model(
            train_images, train_labels, test_images, test_labels,
            epochs=EPOCHS, seed=args.seed, on_progress=_print_json,
        )
        total = int(metrics["total"])
        correct = int(metrics["correct"])
        test_accuracy = float(metrics["test_accuracy"])

        def metadata_factory(weight_sha: str) -> dict:
            return build_metadata(
                test_accuracy=test_accuracy, correct=correct, total=total,
                weight_sha256=weight_sha, epochs=EPOCHS, seed=args.seed,
                history=history, mean=mean, std=std,
                train_count=len(train_labels), test_count=total,
            )

        _save_outputs(model, output, metadata_factory)
        _print_json({"test_accuracy": test_accuracy, "correct": correct, "total": total})
        return 0
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
