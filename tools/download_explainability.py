"""L14: официальные веса ResNet-18 (ImageNet-1K) и проверенные фото COCO из L11.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_explainability
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_explainability --offline

Скачивает официальные веса torchvision ResNet18_Weights.IMAGENET1K_V1
(https://download.pytorch.org/models/resnet18-f37072fd.pth) в
storage/weights/resnet18-f37072fd.pth и сверяет размер и SHA-256.
Три фотографии COCO val2017 из L11 проверяются по эталонам из
tools.download_coco11; если их нет, проверенную загрузку выполняет L11
(tools.download_coco11 --photos-only). Источник, контрольные суммы и параметры
предобработки записываются в storage/explainability/source.json.

Уже скачанные файлы переиспользуются и не перезаписываются. Повреждённая
локальная копия остаётся на месте, команда завершается с ошибкой.
Только стандартная библиотека Python.
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.request
from contextlib import suppress
from datetime import date
from pathlib import Path

from tools import download_coco11 as coco

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "storage" / "explainability"
SOURCE_RECORD = SOURCE_DIR / "source.json"

# torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).url
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS = ROOT / "storage" / "weights" / "resnet18-f37072fd.pth"
WEIGHTS_SIZE = 46_830_571
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
WEIGHTS_ENUM = "ResNet18_Weights.IMAGENET1K_V1"
WEIGHTS_HOMEPAGE = (
    "https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html"
)
WEIGHTS_LICENSE = "https://github.com/pytorch/vision/blob/main/LICENSE"
WEIGHTS_RECIPE = (
    "https://github.com/pytorch/vision/tree/main/references/classification#resnet"
)
WEIGHTS_METRICS = {"ImageNet-1K": {"acc@1": 69.758, "acc@5": 89.078}}

TITLE = "ResNet-18 · ImageNet-1K (torchvision IMAGENET1K_V1)"
SOURCE = "torchvision · PyTorch"
MODEL = "resnet18"
CLASSES = 1000
INPUT = {
    "resize": 256,
    "crop": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "interpolation": "bilinear",
}

# Три проверенных фото COCO val2017 из L11: id -> подпись для интерфейса.
EXAMPLES = {448263: "Бейсбол", 60855: "Фрукты", 435206: "Берег"}
CHUNK = 1024 * 1024


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_bytes(payload, size, sha256, label):
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError(f"{label}: размер или SHA-256 не совпадает с эталоном.")


def _validate_file(path, label, size, sha256):
    if path.stat().st_size != size or _sha256_file(path) != sha256:
        raise ValueError(f"{label}: размер или SHA-256 не совпадает с эталоном.")


def _atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for delay in (.005, .01, .02, .04, .08, .16, .32):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                time.sleep(delay)
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temporary)
        raise


def _fetch_bytes(url, limit):
    request = urllib.request.Request(url, headers={"User-Agent": "MLStudio-L14/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"{url}: ответ длиннее {limit} байт.")
    return payload


def _download_weights():
    label = "storage/weights/" + WEIGHTS.name
    payload = _fetch_bytes(WEIGHTS_URL, WEIGHTS_SIZE)
    _validate_bytes(payload, WEIGHTS_SIZE, WEIGHTS_SHA256, label)
    return payload


def _ensure_weights(weights_path, offline):
    label = "storage/weights/" + WEIGHTS.name
    path = Path(weights_path)
    if path.exists():
        if not path.is_file():
            raise ValueError(f"L14: {label} не является обычным файлом.")
        try:
            _validate_file(path, label, WEIGHTS_SIZE, WEIGHTS_SHA256)
        except ValueError as exc:
            raise ValueError(
                f"L14: повреждён локальный файл {label}: {exc} "
                "Файл не перезаписываю."
            ) from exc
        return
    if offline:
        raise ValueError(
            f"L14: нет {label}. Запустите загрузчик без --offline."
        )
    payload = _download_weights()
    _validate_bytes(payload, WEIGHTS_SIZE, WEIGHTS_SHA256, label)
    _atomic_write(path, payload)


def _photo_url(sample):
    return f"{coco.PHOTO_BASE_URL}{sample:012d}.jpg"


def _ensure_photos(dataset_dir, offline):
    """Три фото COCO из L11: существующие сверяем, отсутствующие докачивает L11."""
    dataset_dir = Path(dataset_dir)
    if set(EXAMPLES) != set(coco.SAMPLES):
        raise ValueError("L14: список примеров не совпадает с фото COCO из L11.")
    missing = []
    for sample in coco.SAMPLES:
        meta = coco.PHOTO_FILES[sample]
        path = dataset_dir / meta["name"]
        label = f"фото COCO {sample} ({meta['name']})"
        if not path.exists():
            missing.append(sample)
            continue
        if not path.is_file():
            raise ValueError(f"L14: {label} не является обычным файлом.")
        try:
            _validate_file(path, label, meta["bytes"], meta["sha256"])
        except ValueError as exc:
            raise ValueError(
                f"L14: повреждён локальный файл {label}: {exc} "
                "Файл не перезаписываю."
            ) from exc
    if not missing:
        return
    if offline:
        raise ValueError(
            "L14: нет фотографий COCO " + ", ".join(str(n) for n in missing)
            + ". Запустите загрузчик без --offline."
        )
    # Повторяем проверенную загрузку L11 (размер и SHA-256 каждого файла).
    coco.ensure_dataset(root=dataset_dir, photos_only=True)
    for sample in missing:
        meta = coco.PHOTO_FILES[sample]
        path = dataset_dir / meta["name"]
        if not path.is_file():
            raise ValueError(f"L14: загрузчик L11 не создал {meta['name']}.")
        _validate_file(path, f"фото COCO {sample}", meta["bytes"], meta["sha256"])


def _weights_entry():
    return {
        "name": WEIGHTS.name,
        "path": "storage/weights/" + WEIGHTS.name,
        "bytes": WEIGHTS_SIZE,
        "sha256": WEIGHTS_SHA256,
        "url": WEIGHTS_URL,
        "model": MODEL,
        "weights": WEIGHTS_ENUM,
        "source": SOURCE,
        "homepage": WEIGHTS_HOMEPAGE,
        "license": WEIGHTS_LICENSE,
        "classes": CLASSES,
        "input": dict(INPUT),
        "metrics": WEIGHTS_METRICS,
        "recipe": WEIGHTS_RECIPE,
    }


def _examples_manifest():
    entries = []
    for sample in coco.SAMPLES:
        meta = coco.PHOTO_FILES[sample]
        entries.append({
            "id": sample,
            "title": EXAMPLES[sample],
            "name": meta["name"],
            "bytes": meta["bytes"],
            "sha256": meta["sha256"],
            "url": _photo_url(sample),
            "source": f"https://cocodataset.org/#explore?id={sample}",
            "license": "https://cocodataset.org/#termsofuse",
        })
    return entries


def _manifest(stamp):
    return {
        "title": TITLE,
        "source": SOURCE,
        "homepage": WEIGHTS_HOMEPAGE,
        "license": WEIGHTS_LICENSE,
        "downloaded": stamp,
        "model": {
            "architecture": MODEL,
            "weights": WEIGHTS_ENUM,
            "pretrained": "ImageNet-1K",
            "classes": CLASSES,
            "input": dict(INPUT),
        },
        "weights": _weights_entry(),
        "examples": _examples_manifest(),
    }


def _read_source(record_path):
    path = Path(record_path)
    if not path.exists():
        return None
    try:
        old = json.loads(path.read_text(encoding="utf8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"L14: не удалось прочитать source.json: {exc}") from exc
    if not isinstance(old, dict) or not isinstance(old.get("downloaded"), str):
        raise ValueError("L14: неверный формат source.json.")
    try:
        stamp = date.fromisoformat(old["downloaded"]).isoformat()
    except ValueError as exc:
        raise ValueError("L14: неверная дата в source.json.") from exc
    if stamp != old["downloaded"]:
        raise ValueError("L14: неверная дата в source.json.")
    return old, stamp


def _write_source(record_path, manifest):
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    _atomic_write(Path(record_path), content.encode("utf8"))


def ensure_assets(
    record_path=SOURCE_RECORD,
    weights_path=WEIGHTS,
    offline=False,
    dataset_dir=None,
):
    """Проверяет (и при необходимости скачивает) веса и 3 фото COCO; пишет source.json."""
    dataset_dir = Path(coco.DATASET_DIR if dataset_dir is None else dataset_dir)
    record_path = Path(record_path)
    weights_path = Path(weights_path)
    info = _read_source(record_path)
    if info is None:
        old, stamp = None, date.today().isoformat()
    else:
        old, stamp = info

    _ensure_photos(dataset_dir, offline)
    _ensure_weights(weights_path, offline)
    manifest = _manifest(stamp)

    if old is None:
        if offline:
            raise ValueError("L14: отсутствует source.json.")
        _write_source(record_path, manifest)
        return manifest
    if offline:
        if old != manifest:
            raise ValueError("L14: source.json не соответствует локальным файлам.")
    elif old != manifest:
        _write_source(record_path, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="только проверка локальных файлов без скачивания и записи",
    )
    args = parser.parse_args(argv)
    try:
        ensure_assets(offline=args.offline)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
    print(
        "OK L14: веса ResNet-18 (ImageNet-1K, ResNet18_Weights.IMAGENET1K_V1) и "
        "3 фото COCO из L11 проверены, SHA-256 совпадают."
    )


if __name__ == "__main__":
    main()
