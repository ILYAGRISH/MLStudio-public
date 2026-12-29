"""Download and verify the original MNIST IDX files (stdlib only).

Run from the project root:
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_mnist
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_mnist --offline

Files are stored only in storage/datasets/mnist/raw/ as the original .gz
archives.  Gzip members are streamed for header/size checks and never
extracted to disk.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import urllib.request
import zlib
from datetime import date
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "storage" / "datasets" / "mnist"
MIRROR_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
DESCRIPTION_URL = "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html"
ROWS = 70000
COLUMNS = 785
CHUNK = 1024 * 1024

# Expected compressed sizes and MD5 values from torchvision.datasets.MNIST.
FILES = (
    {
        "name": "train-images-idx3-ubyte.gz",
        "url": MIRROR_URL + "train-images-idx3-ubyte.gz",
        "md5": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "bytes": 9912422,
        "kind": "images",
        "count": 60000,
        "rows": 28,
        "columns": 28,
    },
    {
        "name": "train-labels-idx1-ubyte.gz",
        "url": MIRROR_URL + "train-labels-idx1-ubyte.gz",
        "md5": "d53e105ee54ea40749a09fcbcd1e9432",
        "bytes": 28881,
        "kind": "labels",
        "count": 60000,
    },
    {
        "name": "t10k-images-idx3-ubyte.gz",
        "url": MIRROR_URL + "t10k-images-idx3-ubyte.gz",
        "md5": "9fb629c4189551a2d022fa330f9573f3",
        "bytes": 1648877,
        "kind": "images",
        "count": 10000,
        "rows": 28,
        "columns": 28,
    },
    {
        "name": "t10k-labels-idx1-ubyte.gz",
        "url": MIRROR_URL + "t10k-labels-idx1-ubyte.gz",
        "md5": "ec29112dd5afa0611ce80d1b7f02629c",
        "bytes": 4542,
        "kind": "labels",
        "count": 10000,
    },
)
REQUIRED_MANIFEST_KEYS = {"title", "lecture", "url", "downloaded", "rows", "columns", "files"}
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _hexdigest(path: Path, algorithm: str) -> str:
    if algorithm == "md5":
        digest = hashlib.md5(usedforsecurity=False)
    else:
        digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    return _hexdigest(path, "sha256")


def _safe_name(name: str) -> bool:
    return isinstance(name, str) and bool(SAFE_NAME.fullmatch(name))


def validate_file(path: Path, spec: dict) -> None:
    """Check compressed size, torchvision MD5 and the decompressed IDX structure."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.name}: файл отсутствует")
    actual_bytes = path.stat().st_size
    if actual_bytes != spec["bytes"]:
        raise ValueError(f"{path.name}: размер {actual_bytes}, ожидалось {spec['bytes']} байт")
    actual_md5 = _hexdigest(path, "md5")
    if actual_md5 != spec["md5"]:
        raise ValueError(f"{path.name}: MD5 {actual_md5}, ожидалось {spec['md5']}")
    try:
        _validate_idx(path, spec)
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f"{path.name}: повреждённый gzip/IDX: {exc}") from exc


def _validate_idx(path: Path, spec: dict) -> None:
    kind = spec["kind"]
    with gzip.open(path, "rb") as stream:
        if kind == "images":
            header = stream.read(16)
            if len(header) != 16:
                raise ValueError(f"{path.name}: усечённый IDX-заголовок")
            magic, count, rows, columns = struct.unpack(">IIII", header)
            if magic != 2051:
                raise ValueError(f"{path.name}: неверная IDX-сигнатура {magic:#x}, ожидалось 0x803")
            if (count, rows, columns) != (spec["count"], spec["rows"], spec["columns"]):
                raise ValueError(
                    f"{path.name}: IDX-размеры {count}×{rows}×{columns}, "
                    f"ожидалось {spec['count']}×{spec['rows']}×{spec['columns']}"
                )
            expected = 16 + count * rows * columns
        elif kind == "labels":
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError(f"{path.name}: усечённый IDX-заголовок")
            magic, count = struct.unpack(">II", header)
            if magic != 2049:
                raise ValueError(f"{path.name}: неверная IDX-сигнатура {magic:#x}, ожидалось 0x801")
            if count != spec["count"]:
                raise ValueError(f"{path.name}: IDX-число меток {count}, ожидалось {spec['count']}")
            expected = 8 + count
        else:
            raise ValueError(f"{path.name}: неизвестный тип IDX {kind!r}")

        total = len(header)
        while chunk := stream.read(CHUNK):
            if kind == "labels" and max(chunk) > 9:
                raise ValueError(f"{path.name}: метка IDX вне диапазона 0..9")
            total += len(chunk)
            if total > expected:
                raise ValueError(f"{path.name}: распакованный IDX длиннее {expected} байт")
        if total != expected:
            raise ValueError(f"{path.name}: распакованный IDX {total}, ожидалось {expected} байт")


def _entry(spec: dict, path: Path) -> dict:
    return {
        "name": "raw/" + spec["name"],
        "url": spec["url"],
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _manifest(entries: list[dict], downloaded: str) -> dict:
    return {
        "title": "MNIST",
        "lecture": "L05",
        "url": DESCRIPTION_URL,
        "downloaded": downloaded,
        "rows": ROWS,
        "columns": COLUMNS,
        "files": entries,
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _existing_date(root: Path) -> str | None:
    try:
        data = json.loads((root / "source.json").read_text(encoding="utf-8"))
        value = data.get("downloaded")
        if isinstance(value, str) and ISO_DATE.fullmatch(value):
            date.fromisoformat(value)
            return value
    except (OSError, UnicodeError, ValueError, AttributeError, TypeError):
        pass
    return None


def _download_temp(url: str, raw_dir: Path, spec: dict, opener) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=spec["name"] + ".", suffix=".part", dir=raw_dir)
    os.close(fd)
    tmp = Path(name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "MLStudio-MNIST/1.0"})
        with opener(request, timeout=60) as response, tmp.open("wb") as out:
            status = getattr(response, "status", None)
            if status is not None and status != 200:
                raise ValueError(f"{url}: HTTP {status}")
            headers = getattr(response, "headers", None)
            declared = headers.get("Content-Length") if headers is not None else None
            if declared is not None and str(declared).isdigit() and int(declared) != spec["bytes"]:
                raise ValueError(f"{url}: Content-Length {declared}, ожидалось {spec['bytes']}")
            total = 0
            while chunk := response.read(CHUNK):
                total += len(chunk)
                if total > spec["bytes"]:
                    raise ValueError(f"{url}: ответ длиннее {spec['bytes']} байт")
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if total != spec["bytes"]:
            raise ValueError(f"{url}: получено {total} байт, ожидалось {spec['bytes']}")
        validate_file(tmp, spec)
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def download_dataset(root: Path = DATASET_DIR, specs=FILES, opener=None, downloaded: str | None = None,
                     *, metadata=None) -> dict:
    """Reuse verified local files or atomically download missing/corrupt ones."""
    root = Path(root)
    raw_dir = root / "raw"
    opener = opener or urllib.request.urlopen
    entries = []
    fetched = False
    for spec in specs:
        if not _safe_name(spec["name"]):
            raise ValueError(f"недопустимое имя файла: {spec['name']!r}")
        target = raw_dir / spec["name"]
        valid = False
        if target.is_file():
            try:
                validate_file(target, spec)
                valid = True
            except ValueError as exc:
                print(f"Повреждён локальный файл: {exc}; скачиваю заново", flush=True)
        if not valid:
            print(f"Загрузка {spec['url']}", flush=True)
            tmp = _download_temp(spec["url"], raw_dir, spec, opener)
            try:
                tmp.replace(target)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            validate_file(target, spec)
            fetched = True
        entries.append(_entry(spec, target))
        print(f"OK raw/{spec['name']} — {spec['bytes']} байт", flush=True)

    if downloaded is not None:
        if not ISO_DATE.fullmatch(downloaded):
            raise ValueError(f"неверная дата: {downloaded!r}")
        date.fromisoformat(downloaded)
        stamp = downloaded
    elif not fetched and (old := _existing_date(root)):
        stamp = old
    else:
        stamp = date.today().isoformat()
    payload = _manifest(entries, stamp)
    if metadata:
        payload.update(metadata)
    root.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(root / "source.json", payload)
    print(f"OK source.json — {stamp}", flush=True)
    return payload


def _verify_manifest(payload: object, entries: list[dict], metadata=None) -> None:
    if not isinstance(payload, dict) or set(payload) != REQUIRED_MANIFEST_KEYS:
        raise ValueError("source.json: неверный набор полей")
    expected = metadata or _manifest([], "")
    if payload["title"] != expected["title"] or payload["lecture"] != expected["lecture"]:
        raise ValueError(f"source.json: ожидались title={expected['title']!r} и lecture={expected['lecture']!r}")
    if payload["url"] != expected["url"]:
        raise ValueError("source.json: неверный URL описания набора")
    if payload["rows"] != ROWS or payload["columns"] != COLUMNS:
        raise ValueError(f"source.json: ожидалось {ROWS} строк и {COLUMNS} столбцов")
    stamp = payload["downloaded"]
    if not isinstance(stamp, str) or not ISO_DATE.fullmatch(stamp):
        raise ValueError("source.json: неверная дата загрузки")
    date.fromisoformat(stamp)
    if payload["files"] != entries:
        raise ValueError("source.json: список files не совпадает с локальными файлами")


def verify_dataset(root: Path = DATASET_DIR, specs=FILES, *, metadata=None) -> dict:
    """Verify files and source.json locally without any network access."""
    root = Path(root)
    entries = []
    for spec in specs:
        if not _safe_name(spec["name"]):
            raise ValueError(f"недопустимое имя файла: {spec['name']!r}")
        path = root / "raw" / spec["name"]
        if not path.is_file():
            raise ValueError(f"нет локального файла raw/{spec['name']}; запустите загрузку без --offline")
        validate_file(path, spec)
        entries.append(_entry(spec, path))
    manifest_path = root / "source.json"
    if not manifest_path.is_file():
        raise ValueError("нет source.json; запустите загрузку без --offline")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"source.json: не удалось прочитать: {exc}") from exc
    _verify_manifest(payload, entries, metadata)
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Загрузка и проверка оригинальных файлов MNIST")
    parser.add_argument("--offline", action="store_true", help="только проверить локальные файлы, без сети")
    args = parser.parse_args(argv)
    try:
        if args.offline:
            verify_dataset()
            print(f"OK MNIST офлайн: 4 файла, {ROWS} × {COLUMNS}", flush=True)
        else:
            download_dataset()
            print(f"OK MNIST: 4 файла, {ROWS} × {COLUMNS} в {DATASET_DIR}", flush=True)
    except (ValueError, OSError, EOFError, zlib.error) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
