"""Local UI transport for the trusted reading-illustration packages.

All ZIP validation, trusted index checks, preview planning and atomic
installation remain in ``tools.install_reading``.  This module only receives
selected files as a bounded local HTTP stream into a temporary directory,
reports read-only status and delegates to the CLI helpers.  Uploaded archives
are never saved in storage; temporary directories are removed in all paths.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from tools import install_reading as reading
from .live import _check_host, _check_write

TEMP_PREFIX = "mlstudio-reading-ui-"
SIZES_HEADER = "x-reading-sizes"
MAX_HEADER_BYTES = 2048
READING_TIMEOUT = 180.0
LOCK = threading.Lock()
router = APIRouter(prefix="/api/course/reading", tags=["reading"])


class _UploadError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


class ReadingCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    lecture: str = Field(min_length=2, max_length=8)


def _clean_text(value: object, temp_dir: Path | None = None) -> str:
    text = str(value)
    replacements: list[tuple[str, str]] = []
    if temp_dir is not None:
        raw = str(temp_dir)
        replacements.append((raw, "TEMP"))
        replacements.append((raw.replace("\\", "/"), "TEMP"))
    root = str(reading.ROOT)
    replacements.extend([
        (root + os.sep, ""),
        (root.replace("\\", "/") + "/", ""),
        (root.replace("\\", "/"), "ML Studio"),
        (root, "ML Studio"),
    ])
    system_temp = str(Path(tempfile.gettempdir()))
    replacements.extend([
        (system_temp + os.sep, "TEMP\\"),
        (system_temp.replace("\\", "/") + "/", "TEMP/"),
        (system_temp.replace("\\", "/"), "TEMP"),
        (system_temp, "TEMP"),
    ])
    for old, new in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        if old:
            text = text.replace(old, new)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:600] or "Не удалось выполнить операцию с иллюстрациями."


def _clean_payload(value, temp_dir: Path | None = None):
    if isinstance(value, str):
        return re.sub(r"(?<![A-Za-z])[A-Za-z]:[\\/][^\s\"'<>|]+", "TEMP", _clean_text(value, temp_dir))
    if isinstance(value, list):
        return [_clean_payload(item, temp_dir) for item in value]
    if isinstance(value, dict):
        return {key: _clean_payload(item, temp_dir) for key, item in value.items()}
    return value


def _valid_size(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_sizes(request: Request, specs: dict) -> list[int]:
    raw = request.headers.get(SIZES_HEADER)
    if raw is None:
        raise _UploadError(400, "Не указаны размеры выбранных ZIP-архивов.")
    if len(raw) > MAX_HEADER_BYTES:
        raise _UploadError(400, "Список выбранных ZIP-архивов слишком большой.")
    try:
        sizes = json.loads(raw)
    except json.JSONDecodeError:
        raise _UploadError(400, "Некорректный список размеров выбранных ZIP-архивов.") from None
    if not isinstance(sizes, list) or not 1 <= len(sizes) <= len(reading.LECTURES):
        raise _UploadError(400, "Выберите от 1 до 15 ZIP-архивов лекций.")
    max_file = max(spec["bytes"] for spec in specs.values())
    total_limit = sum(spec["bytes"] for spec in specs.values())
    if any(not _valid_size(size) or size > max_file for size in sizes):
        raise _UploadError(413, "Размер выбранного ZIP-архива превышает допустимый.")
    total = sum(sizes)
    if total > total_limit:
        raise _UploadError(413, "Суммарный размер выбранных ZIP-архивов превышает допустимый.")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length.strip())
        except (TypeError, ValueError):
            raise _UploadError(400, "Некорректный размер передаваемых данных.") from None
        if declared < 0:
            raise _UploadError(400, "Некорректный размер передаваемых данных.")
        if declared > total:
            raise _UploadError(413, "Объём переданных данных превышает заявленный список ZIP.")
        if declared != total:
            raise _UploadError(400, "Объём переданных данных не совпадает с выбранными ZIP.")
    return sizes


async def _receive_archives(request: Request, temp_dir: Path) -> dict[str, Path]:
    index = reading._load_index()
    specs = {lecture: index[lecture] for lecture in reading.LECTURES}
    sizes = _parse_sizes(request, specs)
    declared_total = sum(sizes)
    by_fingerprint = {
        (spec["bytes"], spec["sha256"]): lecture for lecture, spec in specs.items()
    }
    if len(by_fingerprint) != len(specs):
        raise reading.ReadingError("Доверенный индекс содержит неоднозначные размеры/SHA-256.")
    streams = []
    try:
        for position, size in enumerate(sizes):
            path = temp_dir / f"upload-{position + 1:02d}.part"
            handle = path.open("xb")
            streams.append({
                "path": path,
                "size": size,
                "written": 0,
                "handle": handle,
                "digest": hashlib.sha256(),
            })
        current = 0
        total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            if not isinstance(chunk, (bytes, bytearray)):
                raise _UploadError(400, "Переданы не двоичные данные ZIP.")
            chunk = bytes(chunk)
            total += len(chunk)
            if total > declared_total:
                raise _UploadError(413, "Объём переданных данных превышает заявленный список ZIP.")
            offset = 0
            while offset < len(chunk):
                if current >= len(streams):
                    raise _UploadError(413, "Объём переданных данных превышает заявленный список ZIP.")
                stream = streams[current]
                remaining = stream["size"] - stream["written"]
                take = min(remaining, len(chunk) - offset)
                piece = chunk[offset:offset + take]
                stream["handle"].write(piece)
                stream["digest"].update(piece)
                stream["written"] += take
                offset += take
                if stream["written"] == stream["size"]:
                    stream["handle"].close()
                    current += 1
        if total != declared_total or current != len(streams):
            raise _UploadError(400, "Передача ZIP-архивов прервана или неполна.")
    except _UploadError:
        raise
    except (OSError, ValueError):
        raise _UploadError(500, "Не удалось сохранить ZIP-архивы во временную папку.") from None
    finally:
        for stream in streams:
            try:
                if not stream["handle"].closed:
                    stream["handle"].close()
            except OSError:
                pass
    matched: dict[str, Path] = {}
    for position, stream in enumerate(streams, 1):
        lecture = by_fingerprint.get((stream["size"], stream["digest"].hexdigest()))
        if lecture is None:
            raise reading.ReadingError(
                f"Файл {position} не совпадает с доверенным индексом (размер/SHA-256)."
            )
        if lecture in matched:
            raise reading.ReadingError(f"Лекция {lecture} выбрана дважды; выберите один ZIP на лекцию.")
        target = temp_dir / f"{lecture}.zip"
        try:
            os.replace(stream["path"], target)
        except OSError:
            raise _UploadError(500, "Не удалось подготовить временный ZIP к проверке.") from None
        matched[lecture] = target
    return matched


def _preview_payload(plan: reading.Plan) -> dict:
    index = reading._load_index()
    lectures = [package.lecture for package in plan.packages]
    archive_bytes = sum(index[lecture]["bytes"] for lecture in lectures)
    new_bytes = sum(size for _blob, _sha, size in plan.new_images.values())
    bindings = sum(len(package.sources) for package in plan.packages)
    return {
        "schema": "mlstudio.reading.preview.v1",
        "lectures": lectures,
        "bindings": bindings,
        "new_images": len(plan.new_images),
        "reused_images": plan.reused_images,
        "new_bytes": new_bytes,
        "archive_bytes": archive_bytes,
        "manifest_changed": plan.manifest_changed,
        "sources_state": "updated" if plan.manifest_changed else "unchanged",
    }


def _install_payload(paths: dict[str, Path]) -> dict:
    plan = reading.preview_package_paths(paths)
    created_images, manifest_changed = reading.commit_plan(plan)
    index = reading._load_index()
    lectures = [package.lecture for package in plan.packages]
    return {
        "schema": "mlstudio.reading.install.v1",
        "lectures": lectures,
        "bindings": sum(len(package.sources) for package in plan.packages),
        "created_images": created_images,
        "reused_images": plan.reused_images,
        "written_bytes": sum(size for _blob, _sha, size in plan.new_images.values()),
        "archive_bytes": sum(index[lecture]["bytes"] for lecture in lectures),
        "manifest_changed": bool(manifest_changed),
        "sources_state": "updated" if manifest_changed else "unchanged",
    }


def info() -> dict:
    """Small trusted-index summary only; no notebook/cache scan or writes."""
    index = reading._load_index()
    packages = [
        {"lecture": lecture, "bytes": index[lecture]["bytes"], "images": index[lecture]["images"]}
        for lecture in reading.LECTURES if lecture in index
    ]
    return {
        "schema": "mlstudio.reading.info.v1",
        "packages_count": len(packages),
        "index_bindings": sum(item["images"] for item in packages),
        "index_bytes": sum(item["bytes"] for item in packages),
        "max_package_bytes": max(item["bytes"] for item in packages),
        "packages": packages,
        "archives_included": False,
        "network_downloads": False,
    }


def _check_payload(lecture: str) -> dict:
    if lecture == "all":
        selected = None
    elif lecture in reading.LECTURES:
        selected = [lecture]
    elif lecture == "current":
        raise reading.ReadingError("Укажите конкретную лекцию L01–L15 или «all».")
    else:
        raise reading.ReadingError("Неизвестная лекция для проверки иллюстраций.")
    status = reading.inspect_local_illustrations(selected)
    status["schema"] = "mlstudio.reading.check.v1"
    status["scope"] = "all" if selected is None else selected[0]
    return status


@router.get("/info")
def reading_info(request: Request):
    _check_host(request)
    try:
        return _clean_payload(info())
    except reading.ReadingError as exc:
        raise HTTPException(400, _clean_text(exc)) from None
    except OSError:
        raise HTTPException(503, "Не удалось прочитать доверенный индекс иллюстраций.") from None


@router.post("/check")
async def reading_check(request: Request, body: ReadingCheckRequest):
    _check_write(request)
    lecture = body.lecture
    if not (lecture == "all" or lecture in reading.LECTURES):
        raise HTTPException(400, "Действие проверки недоступно.")
    if not LOCK.acquire(False):
        raise HTTPException(409, "Другая операция с иллюстрациями уже выполняется.")
    deferred = False
    try:
        try:
            payload = await _run_thread_with_timeout(_check_payload, lecture)
        except _DeferredTimeout:
            deferred = True
            raise HTTPException(504, "Превышено время ожидания проверки иллюстраций.") from None
        except reading.ReadingError as exc:
            raise HTTPException(400, _clean_text(exc)) from None
        except OSError:
            raise HTTPException(503, "Не удалось проверить иллюстрации на диске.") from None
        return _clean_payload(payload)
    finally:
        if not deferred:
            _release_lock()


class _DeferredTimeout(Exception):
    """The worker thread is still running; cleanup releases LOCK when it ends."""


def _release_lock() -> None:
    try:
        LOCK.release()
    except RuntimeError:
        pass


async def _run_thread_with_timeout(func, *args, temp_dir: Path | None = None):
    """Run disk work in a bounded worker without abandoning cleanup/locking.

    A Python thread cannot be cancelled.  If the timeout fires, the response
    is still returned promptly, but the temporary directory and the global
    lock stay owned until that worker actually finishes, so a retry or a
    parallel install can never race with an unfinished write.
    """
    future = asyncio.get_running_loop().run_in_executor(None, func, *args)
    try:
        return await asyncio.wait_for(asyncio.shield(future), READING_TIMEOUT)
    except TimeoutError:
        async def finish_later():
            try:
                await future
            except BaseException:
                pass
            finally:
                if temp_dir is not None:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                _release_lock()

        asyncio.create_task(finish_later())
        raise _DeferredTimeout() from None


async def _run_upload_request(request: Request, install: bool):
    _check_write(request)
    if not LOCK.acquire(False):
        raise HTTPException(409, "Другая операция с иллюстрациями уже выполняется.")
    temp_dir: Path | None = None
    deferred = False
    try:
        try:
            temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
            async with asyncio.timeout(READING_TIMEOUT):
                paths = await _receive_archives(request, temp_dir)
            if install:
                payload = await _run_thread_with_timeout(
                    _install_payload, paths, temp_dir=temp_dir
                )
            else:
                plan = await _run_thread_with_timeout(
                    reading.preview_package_paths, paths, temp_dir=temp_dir
                )
                payload = _preview_payload(plan)
        except _UploadError as exc:
            raise HTTPException(exc.status, _clean_text(exc.message, temp_dir)) from None
        except _DeferredTimeout:
            deferred = True
            temp_dir = None
            raise HTTPException(504, "Превышено время ожидания операции с иллюстрациями.") from None
        except reading.ReadingError as exc:
            raise HTTPException(400, _clean_text(exc, temp_dir)) from None
        except TimeoutError:
            raise HTTPException(504, "Превышено время ожидания операции с иллюстрациями.") from None
        except OSError:
            raise HTTPException(500, "Не удалось выполнить операцию с иллюстрациями.") from None
        return _clean_payload(payload, temp_dir)
    finally:
        if not deferred:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            _release_lock()


@router.post("/preview")
async def reading_preview(request: Request):
    return await _run_upload_request(request, install=False)


@router.post("/install")
async def reading_install(request: Request):
    return await _run_upload_request(request, install=True)
