"""Загрузчик проверенного архива CIFAR-10 BINARY для будущего обучения L06.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_cifar10
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_cifar10 --offline

Архив не распаковывается и не разбирается: проверяются только точный размер и
SHA-256.  Существующий файл никогда не перезаписывается.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

RAW_RELATIVE = "raw/cifar-10-binary.tar.gz"
FILENAME = "cifar-10-binary.tar.gz"
DATASET_PARTS = ("storage", "datasets", "cifar10")
RAW_PARTS = DATASET_PARTS + ("raw",)

PRIMARY_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
FALLBACK_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
CANDIDATE_URLS = (PRIMARY_URL, FALLBACK_URL)
ALLOWED_URLS = frozenset(CANDIDATE_URLS)
SOURCE_PAGE = "https://www.cs.toronto.edu/~kriz/cifar.html"
CHECKSUM_SOURCE = (
    "https://raw.githubusercontent.com/tensorflow/datasets/master/"
    "tensorflow_datasets/url_checksums/cifar10.txt"
)
AUTHORS = "Alex Krizhevsky"
SIZE = 170_052_171
SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
CHUNK = 1024 * 1024
TIMEOUT = 60

_ORIGINAL_URLOPEN = urllib.request.urlopen
urlopen = _ORIGINAL_URLOPEN


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def is_link(path: Path) -> bool:
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def _check_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"CIFAR-10: разрешён только HTTPS, получен {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"CIFAR-10: недопустимые учётные данные в URL {url!r}")
    if parsed.port not in (None, 443):
        raise ValueError(f"CIFAR-10: недопустимый порт в URL {url!r}")
    if url not in ALLOWED_URLS:
        raise ValueError(f"CIFAR-10: недопустимый URL {url!r}")
    return url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Следует только HTTPS-redirect между подтверждёнными URL CIFAR-10."""

    max_redirections = 5
    max_repeats = 2

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        try:
            _check_url(target)
        except ValueError as exc:
            raise ValueError(f"CIFAR-10: запрещён redirect {req.full_url} -> {target}: {exc}") from exc
        return super().redirect_request(req, fp, code, msg, headers, target)


def _open_url(url: str, *, timeout: int):
    _check_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "MLStudio-CIFAR10/1.0"})
    current = urllib.request.urlopen
    if current is not _ORIGINAL_URLOPEN:
        return current(request, timeout=timeout)
    if urlopen is not _ORIGINAL_URLOPEN:
        return urlopen(request, timeout=timeout)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    return opener.open(request, timeout=timeout)


def validate_archive(path: Path) -> None:
    path = Path(path)
    if is_link(path):
        raise ValueError(f"{path.name}: ссылка/точка монтирования недопустима")
    if not path.is_file():
        raise ValueError(f"{path.name}: файл отсутствует")
    actual_size = path.stat().st_size
    if actual_size != SIZE:
        raise ValueError(f"{path.name}: размер {actual_size}, ожидалось {SIZE} байт")
    actual_sha = sha256_file(path)
    if actual_sha != SHA256:
        raise ValueError(f"{path.name}: SHA-256 {actual_sha}, ожидалось {SHA256}")


def _check_chain(root: Path, parts: tuple[str, ...]) -> None:
    if is_link(root):
        raise ValueError(f"CIFAR-10: корневой путь не должен быть ссылкой: {root}")
    if root.exists() and not root.is_dir():
        raise ValueError(f"CIFAR-10: корень проекта не является каталогом: {root}")
    current = root
    for part in parts:
        current = current / part
        if is_link(current):
            raise ValueError(f"CIFAR-10: ссылка/точка монтирования недопустима: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"CIFAR-10: путь не является каталогом: {current}")


def _mkdir_chain(root: Path, parts: tuple[str, ...]) -> Path:
    if is_link(root):
        raise ValueError(f"CIFAR-10: корневой путь не должен быть ссылкой: {root}")
    if root.exists():
        if not root.is_dir():
            raise ValueError(f"CIFAR-10: корень проекта не является каталогом: {root}")
    else:
        root.mkdir(parents=True, exist_ok=True)
        if is_link(root):
            raise ValueError(f"CIFAR-10: корневой путь не должен быть ссылкой: {root}")
    current = root
    for part in parts:
        current = current / part
        if is_link(current):
            raise ValueError(f"CIFAR-10: ссылка/точка монтирования недопустима: {current}")
        if current.exists():
            if not current.is_dir():
                raise ValueError(f"CIFAR-10: путь не является каталогом: {current}")
        else:
            current.mkdir()
            if is_link(current):
                raise ValueError(f"CIFAR-10: ссылка/точка монтирования недопустима: {current}")
    return current


def _manifest(url: str, downloaded: str) -> dict:
    return {
        "title": "CIFAR-10 (binary)",
        "lecture": "L06",
        "url": url,
        "source": SOURCE_PAGE,
        "homepage": SOURCE_PAGE,
        "authors": AUTHORS,
        "downloaded": downloaded,
        "bytes": SIZE,
        "size": SIZE,
        "sha256": SHA256,
        "checksum_source": CHECKSUM_SOURCE,
        "raw": RAW_RELATIVE,
        "files": [{
            "name": RAW_RELATIVE,
            "url": url,
            "bytes": SIZE,
            "sha256": SHA256,
        }],
    }


def _write_manifest_if_missing(root: Path, source: Path, url: str) -> None:
    if is_link(source):
        raise ValueError(f"CIFAR-10: source.json не должен быть ссылкой: {source}")
    if source.exists():
        if not source.is_file():
            raise ValueError(f"CIFAR-10: source.json не является файлом: {source}")
        return
    _mkdir_chain(root, DATASET_PARTS)
    if is_link(source):
        raise ValueError(f"CIFAR-10: source.json не должен быть ссылкой: {source}")
    if source.exists():
        return
    payload = json.dumps(_manifest(url, date.today().isoformat()), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix="source.json.", suffix=".tmp", dir=source.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if is_link(source):
            raise ValueError(f"CIFAR-10: source.json не должен быть ссылкой: {source}")
        if source.exists():
            tmp.unlink(missing_ok=True)
            return
        tmp.replace(source)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _download_to_temp(url: str, raw_dir: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=FILENAME + ".", suffix=".part", dir=raw_dir)
    os.close(fd)
    tmp = Path(name)
    try:
        with _open_url(url, timeout=TIMEOUT) as response, tmp.open("wb") as out:
            status = getattr(response, "status", None)
            if status is None:
                getcode = getattr(response, "getcode", None)
                status = getcode() if callable(getcode) else None
            if status is not None and status != 200:
                raise ValueError(f"{url}: HTTP {status}")
            headers = getattr(response, "headers", None)
            declared = headers.get("Content-Length") if headers is not None else None
            if declared is not None:
                text = str(declared).strip()
                if not text.isdigit() or int(text) != SIZE:
                    raise ValueError(f"{url}: Content-Length {declared}, ожидалось {SIZE}")
            geturl = getattr(response, "geturl", None)
            final_url = geturl() if callable(geturl) else None
            if final_url:
                _check_url(final_url)
            total = 0
            while chunk := response.read(CHUNK):
                total += len(chunk)
                if total > SIZE:
                    raise ValueError(f"{url}: ответ длиннее {SIZE} байт")
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if total != SIZE:
            raise ValueError(f"{url}: получено {total} байт, ожидалось {SIZE}")
        validate_archive(tmp)
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_archive(root: Path, *, offline: bool = False) -> Path:
    """Вернуть проверенный архив CIFAR-10, скачав его только при необходимости."""
    root = Path(root)
    _check_chain(root, RAW_PARTS)
    dataset_dir = root.joinpath(*DATASET_PARTS)
    raw_dir = root.joinpath(*RAW_PARTS)
    target = raw_dir / FILENAME
    source = dataset_dir / "source.json"

    if is_link(target):
        raise ValueError(f"CIFAR-10: ссылка/точка монтирования недопустима: {target}")
    if target.exists():
        if not target.is_file():
            raise ValueError(f"CIFAR-10: {RAW_RELATIVE} не является файлом")
        try:
            validate_archive(target)
        except ValueError as exc:
            raise ValueError(
                f"Повреждён локальный архив {RAW_RELATIVE}: {exc}. "
                "Файл не перезаписываю; удалите или переместите его вручную."
            ) from exc
        _write_manifest_if_missing(root, source, PRIMARY_URL)
        return target

    if offline:
        raise ValueError(f"Нет локального архива {RAW_RELATIVE}; запустите загрузчик без --offline")

    if is_link(source):
        raise ValueError(f"CIFAR-10: source.json не должен быть ссылкой: {source}")
    if source.exists() and not source.is_file():
        raise ValueError(f"CIFAR-10: source.json не является файлом: {source}")
    _mkdir_chain(root, RAW_PARTS)
    if is_link(target) or target.exists():
        raise ValueError(f"CIFAR-10: файл уже появился, не перезаписываю: {target}")

    errors = []
    last_error = None
    for url in CANDIDATE_URLS:
        try:
            tmp = _download_to_temp(url, raw_dir)
        except Exception as exc:
            last_error = exc
            errors.append(f"{url}: {exc}")
            continue
        try:
            if is_link(target) or target.exists():
                raise ValueError(f"CIFAR-10: файл уже появился, не перезаписываю: {target}")
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        validate_archive(target)
        _write_manifest_if_missing(root, source, url)
        return target

    detail = "; ".join(errors) if errors else "нет доступных HTTPS-источников"
    raise ValueError(f"Не удалось загрузить CIFAR-10: {detail}") from last_error


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Загрузка и проверка CIFAR-10 BINARY для L06")
    parser.add_argument("--offline", action="store_true", help="только проверить локальную копию, без сети")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        path = ensure_archive(root, offline=args.offline)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"OK CIFAR-10 BINARY: {path} ({SIZE} байт, SHA-256 проверен)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
