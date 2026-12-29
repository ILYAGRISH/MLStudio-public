"""Локальная копия COCO 11: 3 изображения val2017, разметка и веса Mask R-CNN.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_coco11
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_coco11 --offline
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_coco11 --photos-only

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
import zlib
from contextlib import suppress
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "storage" / "datasets" / "coco11"
SAMPLES = (448263, 60855, 435206)
WEIGHTS = ROOT / "storage" / "weights" / "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
WEIGHTS_SHA256 = "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"
WEIGHTS_SIZE = 178_090_079
WEIGHTS_URL = (
    "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
)

JSON_NAME = "raw/instances_val2017.json"
JSON_SIZE = 19_987_840
JSON_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
ANNOTATION_ZIP_URL = (
    "https://s3.amazonaws.com/images.cocodataset.org/annotations/"
    "annotations_trainval2017.zip"
)
ANNOTATION_FALLBACK_URL = (
    "https://huggingface.co/datasets/merve/coco/resolve/main/annotations/"
    "instances_val2017.json"
)
RANGE_START = 152_758_015
RANGE_END = 159_287_045

PHOTO_BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
PHOTO_FILES = {
    448263: {
        "name": "raw/000000448263.jpg",
        "bytes": 37_753,
        "sha256": "72fcff7fd4da5ede2d3c1a31449769b0595685f7250597f05cd176c4c80ced03",
    },
    60855: {
        "name": "raw/000000060855.jpg",
        "bytes": 125_520,
        "sha256": "73f63c29212c32b83404124a2d6d24d43e25abf003b608c007073d857bbb3034",
    },
    435206: {
        "name": "raw/000000435206.jpg",
        "bytes": 112_036,
        "sha256": "1e8f37827f316e5b51e1db3fdf2efc2c4751557c7ccb6f0b7c1d0a836b307ca1",
    },
}
TITLE = "COCO 11 · 3 изображения val2017 и разметка"
SOURCE = "COCO 2017 val2017 · COCO Consortium"
HOMEPAGE = "https://cocodataset.org/#home"
TERMS_URL = "https://cocodataset.org/#termsofuse"
CHUNK = 1024 * 1024


def _photo_url(sample):
    return f"{PHOTO_BASE_URL}{sample:012d}.jpg"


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


def _fetch_bytes(url, limit, headers=None):
    request_headers = {"User-Agent": "MLStudio-COCO11/1.0"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, headers=request_headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"{url}: ответ длиннее {limit} байт.")
    return payload


def _download_photo(sample):
    meta = PHOTO_FILES[sample]
    url = _photo_url(sample)
    payload = _fetch_bytes(url, meta["bytes"])
    _validate_bytes(payload, meta["bytes"], meta["sha256"], meta["name"])
    return payload


def _download_annotation():
    label = JSON_NAME
    range_length = RANGE_END - RANGE_START + 1
    try:
        compressed = _fetch_bytes(
            ANNOTATION_ZIP_URL,
            range_length,
            {"Range": f"bytes={RANGE_START}-{RANGE_END}"},
        )
        if len(compressed) != range_length:
            raise ValueError(
                f"{label}: диапазон вернул {len(compressed)} байт, "
                f"ожидалось {range_length}."
            )
        payload = zlib.decompress(compressed, -15)
        _validate_bytes(payload, JSON_SIZE, JSON_SHA256, label)
        return payload
    except (OSError, ValueError, zlib.error) as primary:
        try:
            payload = _fetch_bytes(ANNOTATION_FALLBACK_URL, JSON_SIZE)
            _validate_bytes(payload, JSON_SIZE, JSON_SHA256, label)
            return payload
        except (OSError, ValueError) as fallback:
            raise ValueError(
                f"COCO11: не удалось загрузить {label} "
                f"(Range: {primary}; fallback: {fallback})."
            ) from fallback


def _download_weights():
    label = "storage/weights/" + WEIGHTS.name
    payload = _fetch_bytes(WEIGHTS_URL, WEIGHTS_SIZE)
    _validate_bytes(payload, WEIGHTS_SIZE, WEIGHTS_SHA256, label)
    return payload


def _ensure_asset(path, label, size, sha256, offline, fetch):
    if path.exists():
        if not path.is_file():
            raise ValueError(f"COCO11: {label} не является обычным файлом.")
        try:
            _validate_file(path, label, size, sha256)
        except ValueError as exc:
            raise ValueError(
                f"COCO11: повреждён локальный файл {label}: {exc} "
                "Файл не перезаписываю."
            ) from exc
        return
    if offline:
        raise ValueError(
            f"COCO11: нет {label}. Запустите загрузчик без --offline."
        )
    payload = fetch()
    _validate_bytes(payload, size, sha256, label)
    _atomic_write(path, payload)


def _load_annotation(path):
    payload = path.read_bytes()
    _validate_bytes(payload, JSON_SIZE, JSON_SHA256, JSON_NAME)
    try:
        data = json.loads(payload.decode("utf8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{JSON_NAME}: некорректный JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{JSON_NAME}: ожидался JSON-объект COCO.")
    for key in ("licenses", "images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"{JSON_NAME}: нет списка {key!r}.")
    images = {
        item.get("id"): item
        for item in data["images"]
        if isinstance(item, dict)
    }
    annotated = {
        item.get("image_id")
        for item in data["annotations"]
        if isinstance(item, dict)
    }
    for sample in SAMPLES:
        image = images.get(sample)
        if not isinstance(image, dict):
            raise ValueError(f"{JSON_NAME}: нет изображения id={sample}.")
        if image.get("file_name") != f"{sample:012d}.jpg":
            raise ValueError(f"{JSON_NAME}: неверное file_name для id={sample}.")
        if sample not in annotated:
            raise ValueError(f"{JSON_NAME}: нет аннотаций для id={sample}.")
    return data


def _base_manifest(stamp):
    return {
        "title": TITLE,
        "source": SOURCE,
        "homepage": HOMEPAGE,
        "url": ANNOTATION_ZIP_URL,
        "license": TERMS_URL,
        "downloaded": stamp,
        "samples": list(SAMPLES),
    }


def _license_entry(annotation, license_id):
    for item in annotation["licenses"]:
        if isinstance(item, dict) and item.get("id") == license_id:
            return {
                "id": item.get("id"),
                "name": item.get("name"),
                "url": item.get("url"),
            }
    raise ValueError(f"{JSON_NAME}: нет лицензии id={license_id}.")


def _photo_entry(sample, annotation=None):
    meta = PHOTO_FILES[sample]
    entry = {
        "name": meta["name"],
        "bytes": meta["bytes"],
        "sha256": meta["sha256"],
        "url": _photo_url(sample),
    }
    if annotation is not None:
        image = next(
            (
                item
                for item in annotation["images"]
                if isinstance(item, dict) and item.get("id") == sample
            ),
            None,
        )
        if image is None:
            raise ValueError(f"{JSON_NAME}: нет изображения id={sample}.")
        entry["width"] = image.get("width")
        entry["height"] = image.get("height")
        entry["license"] = _license_entry(annotation, image.get("license"))
    return entry


def _annotation_entry():
    return {
        "name": JSON_NAME,
        "bytes": JSON_SIZE,
        "sha256": JSON_SHA256,
        "url": ANNOTATION_ZIP_URL,
        "fallback_url": ANNOTATION_FALLBACK_URL,
        "archive_range": f"bytes={RANGE_START}-{RANGE_END}",
        "compression": "raw deflate (zlib wbits=-15)",
        "format": "COCO instances val2017 JSON",
    }


def _weights_metadata():
    return {
        "name": WEIGHTS.name,
        "path": "storage/weights/" + WEIGHTS.name,
        "bytes": WEIGHTS_SIZE,
        "sha256": WEIGHTS_SHA256,
        "url": WEIGHTS_URL,
        "model": "maskrcnn_resnet50_fpn",
        "source": "torchvision · PyTorch",
    }


def _photos_only_manifest(stamp):
    manifest = _base_manifest(stamp)
    manifest["files"] = [_photo_entry(sample) for sample in SAMPLES]
    return manifest


def _full_manifest(stamp, annotation):
    manifest = _base_manifest(stamp)
    manifest["licenses"] = [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "url": item.get("url"),
        }
        for item in annotation["licenses"]
        if isinstance(item, dict)
    ]
    manifest["files"] = [
        _photo_entry(sample, annotation) for sample in SAMPLES
    ] + [_annotation_entry()]
    manifest["weights"] = _weights_metadata()
    return manifest


def _manifest_covers_photos(manifest):
    if not isinstance(manifest, dict):
        return False
    files = manifest.get("files")
    if not isinstance(files, list):
        return False
    by_name = {
        item.get("name"): item
        for item in files
        if isinstance(item, dict)
    }
    for sample in SAMPLES:
        meta = PHOTO_FILES[sample]
        entry = by_name.get(meta["name"])
        if not isinstance(entry, dict):
            return False
        if (
            entry.get("bytes") != meta["bytes"]
            or entry.get("sha256") != meta["sha256"]
            or entry.get("url") != _photo_url(sample)
        ):
            return False
    return True


def _read_source(root):
    source = root / "source.json"
    if not source.exists():
        return None
    try:
        old = json.loads(source.read_text(encoding="utf8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"COCO11: не удалось прочитать source.json: {exc}") from exc
    if not isinstance(old, dict) or not isinstance(old.get("downloaded"), str):
        raise ValueError("COCO11: неверный формат source.json.")
    try:
        stamp = date.fromisoformat(old["downloaded"]).isoformat()
    except ValueError as exc:
        raise ValueError("COCO11: неверная дата в source.json.") from exc
    if stamp != old["downloaded"]:
        raise ValueError("COCO11: неверная дата в source.json.")
    return old, stamp


def _write_source(root, manifest):
    content = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    _atomic_write(root / "source.json", content.encode("utf8"))


def ensure_dataset(
    root=DATASET_DIR,
    offline=False,
    photos_only=False,
    weights_path=WEIGHTS,
):
    root = Path(root)
    weights_path = Path(weights_path)
    info = _read_source(root)
    if info is None:
        old, stamp = None, date.today().isoformat()
    else:
        old, stamp = info

    for sample in SAMPLES:
        meta = PHOTO_FILES[sample]
        _ensure_asset(
            root / meta["name"],
            meta["name"],
            meta["bytes"],
            meta["sha256"],
            offline,
            lambda sample=sample: _download_photo(sample),
        )

    if photos_only:
        manifest = _photos_only_manifest(stamp)
    else:
        annotation_path = root / JSON_NAME
        _ensure_asset(
            annotation_path,
            JSON_NAME,
            JSON_SIZE,
            JSON_SHA256,
            offline,
            _download_annotation,
        )
        annotation = _load_annotation(annotation_path)
        _ensure_asset(
            weights_path,
            "storage/weights/" + WEIGHTS.name,
            WEIGHTS_SIZE,
            WEIGHTS_SHA256,
            offline,
            _download_weights,
        )
        manifest = _full_manifest(stamp, annotation)

    if old is None:
        if offline:
            raise ValueError("COCO11: отсутствует source.json.")
        _write_source(root, manifest)
        return manifest

    if photos_only:
        if _manifest_covers_photos(old):
            return old
        if offline:
            raise ValueError("COCO11: source.json не соответствует фотографиям.")
        _write_source(root, manifest)
        return manifest

    if offline:
        if old != manifest:
            raise ValueError(
                "COCO11: source.json не соответствует локальным файлам."
            )
    elif old != manifest:
        _write_source(root, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="только проверка локальных файлов без скачивания и записи",
    )
    parser.add_argument(
        "--photos-only",
        action="store_true",
        help="только 3 фотографии, без аннотаций и весов",
    )
    args = parser.parse_args(argv)
    try:
        ensure_dataset(offline=args.offline, photos_only=args.photos_only)
    except (OSError, ValueError, zlib.error) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
    if args.photos_only:
        print("OK COCO11: 3 изображения val2017, SHA-256 проверены.")
    else:
        print(
            "OK COCO11: 3 изображения, instances_val2017.json и веса "
            "Mask R-CNN, SHA-256 проверены."
        )


if __name__ == "__main__":
    main()
