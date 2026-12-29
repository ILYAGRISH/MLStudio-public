"""Pinned GitHub source for the MSU.AI course notebooks.

Only the 15 public notebooks from ``msu-ai-course/msu-ai-lectures`` ``out/``
at two pinned commits are supported:

* L01-L08: ``dev-2.3`` (``0cbec3f64bf0fbeb9729a09273f472142fdab8b8``)
* L09-L15: ``dev-2.4`` (``b6ae9f653ac49600d18a2a86de96f897103ddc6f``)

The downloaded original is checked against a pinned SHA-256, stored untouched
(without overwriting anything) in ``originals_dir``, and a clean compatible copy
is written to the caller-provided temporary ``.part`` path.  The compatible copy
contains no saved outputs, no cell media/attachments, no notebook metadata other
than ``metadata.mlstudio_source = "github"`` and ``execution_count = null`` for
code cells.  Notebook code is never executed.  URL: https://github.com/msu-ai-course/msu-ai-lectures
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path(__file__).with_name("course_github.json")

REPOSITORY = "msu-ai-course/msu-ai-lectures"
RAW_HOST = "raw.githubusercontent.com"
MAX_NOTEBOOK_BYTES = 64 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
SOCKET_TIMEOUT = 30.0
USER_AGENT = "msu-course-installer/1.0 (+https://msu.ai/)"
SOURCE_MARKER = {"mlstudio_source": "github"}
PINNED_COMMITS = {
    "dev-2.3": "0cbec3f64bf0fbeb9729a09273f472142fdab8b8",
    "dev-2.4": "b6ae9f653ac49600d18a2a86de96f897103ddc6f",
}
FILE_RE = re.compile(r"^L(\d{2})_[A-Za-z0-9_]+\.ipynb$")


class CourseGitHubError(ValueError, OSError):
    """Expected GitHub adapter failure (both ValueError and OSError)."""


def _error(message: str) -> CourseGitHubError:
    return CourseGitHubError(message)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hex_sha(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _validate_spec(entry: object, index: int) -> dict[str, Any]:
    where = f"course_github.json files[{index}]"
    if not isinstance(entry, dict):
        raise _error(f"{where}: ожидается объект")
    for key in ("file", "branch", "commit", "url", "original_sha256", "final_sha256"):
        if not isinstance(entry.get(key), str) or not entry[key]:
            raise _error(f"{where}: поле {key} должно быть непустой строкой")
    filename = entry["file"]
    match = FILE_RE.fullmatch(filename)
    if not match or Path(filename).name != filename:
        raise _error(f"{where}: недопустимое имя файла {filename!r}")
    lecture = int(match.group(1))
    if not 1 <= lecture <= 15:
        raise _error(f"{where}: номер лекции вне диапазона L01-L15")
    expected_branch = "dev-2.3" if lecture <= 8 else "dev-2.4"
    expected_commit = PINNED_COMMITS[expected_branch]
    if entry["branch"] != expected_branch:
        raise _error(
            f"{where}: для {filename!r} разрешена только ветка {expected_branch!r}, "
            f"получено {entry['branch']!r}"
        )
    if entry["commit"] != expected_commit:
        raise _error(
            f"{where}: для {filename!r} разрешён только закреплённый коммит "
            f"{expected_commit}, получено {entry['commit']!r}"
        )
    expected_prefix = f"https://{RAW_HOST}/{REPOSITORY}/{expected_commit}/out/"
    if entry["url"] != expected_prefix + filename:
        raise _error(f"{where}: ссылка не соответствует закреплённому коммиту")
    for key in ("original_sha256", "final_sha256"):
        if not _is_hex_sha(entry[key]):
            raise _error(f"{where}: поле {key} должно быть SHA-256 из 64 hex-символов")
    for key in ("original_bytes", "final_bytes", "cells"):
        value = entry.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise _error(f"{where}: поле {key} должно быть положительным целым")
    layout = entry.get("layout")
    if layout is not None and not isinstance(layout, list):
        raise _error(f"{where}: layout должен быть массивом")
    return entry


def _load_manifest(path: Path | None = None) -> dict[str, Any]:
    manifest_path = Path(path) if path is not None else MANIFEST_PATH
    try:
        raw = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise _error(f"Не удалось прочитать {manifest_path}: {exc}") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _error(f"{manifest_path}: некорректный JSON ({exc})") from None
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise _error(f"{manifest_path}: ожидается объект с массивом files")
    if data.get("repository") != REPOSITORY or data.get("source_dir") != "out":
        raise _error(f"{manifest_path}: неожиданный репозиторий или каталог источника")
    files = data["files"]
    if len(files) != 15:
        raise _error(f"{manifest_path}: ожидается 15 записей, найдено {len(files)}")
    seen: set[str] = set()
    for index, entry in enumerate(files):
        spec = _validate_spec(entry, index)
        if spec["file"] in seen:
            raise _error(f"{manifest_path}: повторяется файл {spec['file']!r}")
        seen.add(spec["file"])
    branches = data.get("branches")
    if branches is not None:
        if not isinstance(branches, dict) or set(branches) != set(PINNED_COMMITS):
            raise _error(f"{manifest_path}: branches должен содержать только dev-2.3 и dev-2.4")
        for branch, expected_commit in PINNED_COMMITS.items():
            info = branches.get(branch)
            if not isinstance(info, dict) or info.get("commit") != expected_commit:
                raise _error(
                    f"{manifest_path}: ветка {branch} должна указывать коммит {expected_commit}"
                )
            branch_files = info.get("files")
            expected_files = [
                entry["file"] for entry in files if entry["branch"] == branch
            ]
            if branch_files != expected_files:
                raise _error(
                    f"{manifest_path}: список файлов ветки {branch} не совпадает с files"
                )
    return data


def _find_spec(filename: object) -> dict[str, Any] | None:
    if not isinstance(filename, str):
        return None
    manifest = _load_manifest()
    for entry in manifest["files"]:
        if entry["file"] == filename:
            return entry
    return None


def github_sha256(filename: str) -> str | None:
    """Return the pinned SHA-256 of the compatible GitHub notebook copy.

    Unknown filenames (including paths and other notebooks) return ``None``.
    """
    spec = _find_spec(filename)
    return spec["final_sha256"] if spec is not None else None


def _source_text(source: object, where: str) -> str:
    if isinstance(source, str):
        return source
    if isinstance(source, list) and all(isinstance(line, str) for line in source):
        return "".join(source)
    raise _error(f"{where}: source должен быть строкой или списком строк")


def _clean_cell(cell_type: str, source_text: str, where: str) -> dict[str, Any]:
    if cell_type not in {"code", "markdown", "raw"}:
        raise _error(f"{where}: недопустимый cell_type {cell_type!r}")
    lines = source_text.splitlines(keepends=True)
    if cell_type == "code":
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines,
        }
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines,
    }


def _build_compatible(original: bytes, spec: dict[str, Any]) -> bytes:
    filename = spec["file"]
    try:
        text = original.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _error(f"{filename}: исходный файл не в UTF-8 ({exc})") from None
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _error(f"{filename}: исходный файл не является JSON ({exc})") from None
    if not isinstance(notebook, dict):
        raise _error(f"{filename}: корень JSON должен быть объектом")
    if notebook.get("nbformat") != 4:
        raise _error(f"{filename}: ожидается nbformat = 4")
    minor = notebook.get("nbformat_minor")
    if isinstance(minor, bool) or not isinstance(minor, int) or minor < 0:
        raise _error(f"{filename}: некорректный nbformat_minor")
    base_cells = notebook.get("cells")
    if not isinstance(base_cells, list):
        raise _error(f"{filename}: отсутствует массив cells")

    def clean_base(index: int) -> dict[str, Any]:
        cell = base_cells[index]
        if not isinstance(cell, dict):
            raise _error(f"{filename}: ячейка {index} не является объектом")
        kind = cell.get("cell_type")
        if not isinstance(kind, str):
            raise _error(f"{filename}: ячейка {index}: отсутствует cell_type")
        source = _source_text(cell.get("source"), f"{filename}: ячейка {index}")
        return _clean_cell(kind, source, f"{filename}: ячейка {index}")

    cells: list[dict[str, Any]] = []
    layout = spec.get("layout")
    if layout is None:
        for index in range(len(base_cells)):
            cells.append(clean_base(index))
    else:
        for part_index, part in enumerate(layout):
            where = f"{filename}: layout[{part_index}]"
            if not isinstance(part, dict):
                raise _error(f"{where}: ожидается объект")
            if "keep" in part:
                span = part["keep"]
                if (
                    not isinstance(span, list)
                    or len(span) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in span)
                ):
                    raise _error(f"{where}: keep должен быть парой [start, end]")
                start, end = span
                if not 0 <= start <= end <= len(base_cells):
                    raise _error(f"{where}: диапазон keep вне исходных ячеек")
                for index in range(start, end):
                    cells.append(clean_base(index))
            else:
                kind = part.get("cell_type")
                source = part.get("source")
                if not isinstance(kind, str) or not isinstance(source, str):
                    raise _error(f"{where}: нужны cell_type и source (строка)")
                cells.append(_clean_cell(kind, source, where))

    compatible = {
        "cells": cells,
        "metadata": dict(SOURCE_MARKER),
        "nbformat": 4,
        "nbformat_minor": minor,
    }
    output = (
        json.dumps(compatible, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    ).encode("utf-8")
    digest = _sha256(output)
    if digest != spec["final_sha256"]:
        raise _error(
            f"{filename}: итоговый SHA-256 {digest[:12]}… не совпадает с закреплённым "
            f"{spec['final_sha256'][:12]}…"
        )
    if len(output) != spec["final_bytes"]:
        raise _error(f"{filename}: итоговый размер не совпадает с закреплённым")
    if len(cells) != spec["cells"]:
        raise _error(f"{filename}: итоговое число ячеек не совпадает с закреплённым")
    return output


def _validate_raw_url(url: str) -> None:
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise _error(f"некорректная ссылка источника: {exc}") from None
    if (
        parts.scheme != "https"
        or parts.hostname != RAW_HOST
        or port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
    ):
        raise _error("разрешена только HTTPS-ссылка на raw.githubusercontent.com")


def _download_original(spec: dict[str, Any]) -> bytes:
    url = spec["url"]
    _validate_raw_url(url)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/x-ipynb+json, application/json;q=0.9, */*;q=0.1",
            "Accept-Encoding": "identity",
        },
        method="GET",
    )
    filename = spec["file"]
    try:
        with urllib.request.urlopen(request, timeout=SOCKET_TIMEOUT) as response:
            status = getattr(response, "status", None)
            if status is None:
                getcode = getattr(response, "getcode", None)
                status = getcode() if callable(getcode) else 200
            if status != 200:
                raise _error(f"не удалось скачать {filename}: HTTP {status}")
            headers = getattr(response, "headers", None)
            if headers is not None:
                declared = headers.get("Content-Length")
                if declared is not None and str(declared).strip().isdigit():
                    if int(str(declared).strip()) > MAX_NOTEBOOK_BYTES:
                        raise _error(f"{filename}: слишком большой файл по Content-Length")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_NOTEBOOK_BYTES:
                    raise _error(f"{filename}: размер загрузки превысил предел")
                chunks.append(chunk)
            data = b"".join(chunks)
    except CourseGitHubError:
        raise
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        raise _error(f"не удалось скачать {filename} с GitHub: {exc}") from None
    if len(data) != spec["original_bytes"]:
        raise _error(
            f"{filename}: получено {len(data)} байт вместо закреплённых {spec['original_bytes']}"
        )
    digest = _sha256(data)
    if digest != spec["original_sha256"]:
        raise _error(
            f"{filename}: SHA-256 оригинала {digest[:12]}… не совпадает с закреплённым "
            f"{spec['original_sha256'][:12]}…"
        )
    return data


def _is_link_path(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return True
    checker = getattr(path, "is_junction", None)
    if checker is not None:
        try:
            if checker():
                return True
        except OSError:
            pass
    return False


def _regular_stat(path: Path) -> os.stat_result | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if _is_link_path(path) or not stat.S_ISREG(st.st_mode):
        return None
    return st


def _ensure_directory(path: Path) -> None:
    if os.path.lexists(path):
        if _is_link_path(path):
            raise _error(f"папка «{path}» является ссылкой или junction; запись запрещена")
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise _error(f"путь «{path}» существует, но это не папка")
        return
    try:
        path.mkdir(mode=0o755, exist_ok=False)
    except FileExistsError:
        if _is_link_path(path):
            raise _error(f"папка «{path}» является ссылкой или junction; запись запрещена") from None
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            raise _error(f"путь «{path}» существует, но это не папка") from None
    except OSError as exc:
        raise _error(f"не удалось создать папку «{path}»: {exc}") from None


def _verify_existing_original(path: Path, expected_sha: str, expected_bytes: int) -> bytes:
    if _is_link_path(path):
        raise _error(f"конфликт: оригинал «{path.name}» является ссылкой или junction; не заменяется")
    st = _regular_stat(path)
    if st is None:
        raise _error(f"конфликт: «{path.name}» существует, но это не обычный файл; не заменяется")
    if st.st_size != expected_bytes:
        raise _error(
            f"конфликт: существующий оригинал «{path.name}» имеет размер {st.st_size} "
            f"вместо проверенных {expected_bytes}; не заменяется"
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise _error(f"не удалось прочитать существующий оригинал «{path}»: {exc}") from None
    if _sha256(data) != expected_sha:
        raise _error(
            f"конфликт: существующий оригинал «{path.name}» не совпадает с проверенным SHA-256; "
            "не заменяется"
        )
    return data


def _publish_exclusive(src: Path, dest: Path) -> None:
    if os.name == "nt":
        # On Windows rename fails if dest exists (including a symlink/junction).
        os.rename(src, dest)
    else:
        # A hard link is atomic and fails with FileExistsError if dest exists.
        os.link(src, dest)
        try:
            src.unlink()
        except OSError:
            pass


def _existing_original(originals_dir: Path, spec: dict[str, Any]) -> bytes | None:
    """Return a verified untouched original without downloading or writing."""
    if not os.path.lexists(originals_dir):
        return None
    if _is_link_path(originals_dir):
        raise _error(f"папка «{originals_dir}» является ссылкой или junction; запись запрещена")
    st = os.lstat(originals_dir)
    if not stat.S_ISDIR(st.st_mode):
        raise _error(f"путь «{originals_dir}» существует, но это не папка")
    target = originals_dir / spec["file"]
    if not os.path.lexists(target):
        return None
    return _verify_existing_original(target, spec["original_sha256"], spec["original_bytes"])


def _store_original(originals_dir: Path, spec: dict[str, Any], data: bytes) -> Path:
    filename = spec["file"]
    expected_sha = spec["original_sha256"]
    expected_bytes = spec["original_bytes"]
    _ensure_directory(originals_dir)
    target = originals_dir / filename
    if os.path.lexists(target):
        _verify_existing_original(target, expected_sha, expected_bytes)
        return target

    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=".msu-github-original-", suffix=".part", dir=originals_dir
        )
    except OSError as exc:
        raise _error(f"не удалось создать временный файл в «{originals_dir}»: {exc}") from None
    temp_path = Path(temp_name)
    placed = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if os.path.lexists(target):
            _verify_existing_original(target, expected_sha, expected_bytes)
            return target
        try:
            _publish_exclusive(temp_path, target)
            placed = True
        except FileExistsError:
            _verify_existing_original(target, expected_sha, expected_bytes)
            return target
        except OSError as exc:
            raise _error(f"не удалось сохранить оригинал «{filename}»: {exc}") from None
    finally:
        if not placed and os.path.lexists(temp_path):
            try:
                temp_path.unlink()
            except OSError:
                pass
    return target


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            written = os.write(fd, view)
        except InterruptedError:
            continue
        if written <= 0:
            raise OSError("запись не выполнена")
        view = view[written:]
    os.fsync(fd)


def _write_destination(destination: Path, data: bytes) -> None:
    """Write only into an empty temporary file or create a new one exclusively."""
    binary = getattr(os, "O_BINARY", 0)
    if os.path.lexists(destination):
        if _is_link_path(destination):
            raise _error(
                f"временный файл «{destination}» является ссылкой или junction; запись запрещена"
            )
        st = os.lstat(destination)
        if not stat.S_ISREG(st.st_mode):
            raise _error(f"путь «{destination}» существует, но это не обычный файл")
        if st.st_nlink > 1:
            raise _error(
                f"временный файл «{destination}» является жёсткой ссылкой; запись запрещена"
            )
        if st.st_size != 0:
            raise _error(
                f"временный файл «{destination}» не пуст; перезапись существующих данных запрещена"
            )
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(destination, os.O_WRONLY | binary | nofollow)
        except OSError as exc:
            raise _error(f"не удалось открыть «{destination}»: {exc}") from None
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                raise _error(f"путь «{destination}» не является обычным файлом")
            if opened.st_nlink > 1:
                raise _error(
                    f"временный файл «{destination}» является жёсткой ссылкой; запись запрещена"
                )
            if opened.st_size != 0:
                raise _error(
                    f"временный файл «{destination}» не пуст; перезапись существующих данных запрещена"
                )
            try:
                _write_all(fd, data)
            except OSError as exc:
                raise _error(f"не удалось записать «{destination}»: {exc}") from None
        finally:
            os.close(fd)
        return

    try:
        fd = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | binary,
            0o644,
        )
    except FileExistsError:
        raise _error(
            f"временный файл «{destination}» появился во время установки; не заменяется"
        ) from None
    except OSError as exc:
        raise _error(f"не удалось создать «{destination}»: {exc}") from None
    try:
        try:
            _write_all(fd, data)
        except OSError as exc:
            os.close(fd)
            fd = -1
            try:
                destination.unlink()
            except OSError:
                pass
            raise _error(f"не удалось записать «{destination}»: {exc}") from None
    finally:
        if fd >= 0:
            os.close(fd)


def install_github(filename: str, destination: Path, originals_dir: Path) -> None:
    """Download, verify, store and write one compatible GitHub notebook.

    ``destination`` is a caller-owned temporary ``.part`` file (it may already
    exist and be empty).  The untouched original is stored in ``originals_dir``
    without replacing any existing file, link or junction.  Notebook code is
    never executed.
    """
    spec = _find_spec(filename)
    if spec is None:
        raise _error(f"неизвестный ноутбук для GitHub-источника: {filename!r}")
    destination = Path(destination)
    originals_dir = Path(originals_dir)
    original_target = originals_dir / filename
    try:
        if os.path.abspath(destination) == os.path.abspath(original_target):
            raise _error("временный файл назначения не должен совпадать с файлом оригинала")
    except OSError:
        raise _error("не удалось проверить пути назначения и оригиналов") from None

    original = _existing_original(originals_dir, spec)
    if original is None:
        original = _download_original(spec)
    compatible = _build_compatible(original, spec)
    _store_original(originals_dir, spec, original)
    _write_destination(destination, compatible)
