"""CIFAR-10 Python (torchvision) preparation for L06/L07/L08/L10/L13.

The real extractor, archive/member hashes and no-overwrite safeguards stay in
``tools/prepare_live_cifar10.py``.  This module only manages the fixed official
HTTPS download, a verified local archive cache, streaming local-file uploads
and small read-only status payloads.  It never unpickles archive members and
never writes to the user's course notebooks or MSU directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import stat
import tempfile
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from tools import prepare_live_cifar10 as prep

ROOT = Path(__file__).resolve().parents[1]

LECTURE_INDEX = {5: "L06", 6: "L07", 7: "L08", 9: "L10", 12: "L13"}
LECTURE_BY_NAME = {value: key for key, value in LECTURE_INDEX.items()}
ALL_LECTURES = ("L06", "L07", "L08", "L10", "L13")

OFFICIAL_PAGE = "https://www.cs.toronto.edu/~kriz/cifar.html"
OFFICIAL_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
OFFICIAL_REDIRECT_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
ALLOWED_DOWNLOAD_URLS = (OFFICIAL_URL, OFFICIAL_REDIRECT_URL)
REPORT_URL = "https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf"
CITATION = "Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images."

CACHE_BASE_REL = ("storage", "datasets", "cifar10_python")
CACHE_RAW_REL = CACHE_BASE_REL + ("raw",)
MANIFEST_SCHEMA = "mlstudio.cifar10_python.source.v1"
MAX_MANIFEST_BYTES = 64 * 1024
CHUNK = 1024 * 1024
DEFAULT_TIMEOUT = 60.0

DOWNLOAD_ACTIONS = tuple(
    f"cifar10:download:{scope}" for scope in ("current", "all")
)
REUSE_ACTIONS = tuple(
    f"cifar10:reuse:{scope}" for scope in ("current", "all")
)
SETUP_ACTIONS = frozenset(DOWNLOAD_ACTIONS + REUSE_ACTIONS)
UPLOAD_SCOPES = ("current", "all")


class Cifar10Error(ValueError):
    """Expected short Russian preparation error."""


def _valid_index(index: object) -> bool:
    return isinstance(index, int) and not isinstance(index, bool) and index in LECTURE_INDEX


def _scoped_lectures(index: int, scope: str) -> tuple[str, ...]:
    if not _valid_index(index) or scope not in UPLOAD_SCOPES:
        raise Cifar10Error("Действие недоступно для этой лекции.")
    if scope == "all":
        return ALL_LECTURES
    return (LECTURE_INDEX[index],)


def allowed(index: object, action: object) -> bool:
    """Fixed setup actions only; no URL, path or client scope is accepted."""
    if not _valid_index(index) or not isinstance(action, str):
        return False
    return action in SETUP_ACTIONS


def upload_allowed(index: object, scope: object) -> bool:
    return _valid_index(index) and isinstance(scope, str) and scope in UPLOAD_SCOPES


def expected_size() -> int:
    return prep.ARCHIVE_SIZE


def allowed_download_url(url: object) -> bool:
    """Allow only the exact official HTTPS archive URL and its official HTTPS redirect."""
    if (not isinstance(url, str) or not url or not url.isascii()
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url)):
        return False
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and parts.username is None
        and parts.password is None
        and port in (None, 443)
        and not parts.query
        and not parts.fragment
        and url in ALLOWED_DOWNLOAD_URLS
    )


def validate_url(url: object) -> str:
    if not allowed_download_url(url):
        raise Cifar10Error("URL вне официального HTTPS-источника University of Toronto.")
    return str(url)


class _OfficialRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed_download_url(newurl):
            raise Cifar10Error(
                "Официальный сервер вернул недопустимый редирект; загрузка остановлена."
            )
        return super().redirect_request(req, fp, code, msg, headers, str(newurl))


def urlopen(request, timeout=DEFAULT_TIMEOUT):
    """Open only allowlisted HTTPS URLs; redirects are checked before following."""
    return urllib.request.build_opener(_OfficialRedirectHandler()).open(
        request, timeout=timeout
    )


def _emit(progress, text: str) -> None:
    if callable(progress):
        try:
            progress(text)
        except Exception:
            pass


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise Cifar10Error("Не удалось проверить папку CIFAR-10.") from exc


def _is_link(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _lstat_soft(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except OSError:
        return None


def _unlink_quiet(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _safe_dirs(root: Path, parts: tuple[str, ...], *, create: bool) -> Path | None:
    root = Path(root)
    st = _lstat(root)
    if st is None or _is_link(st) or not stat.S_ISDIR(st.st_mode):
        raise Cifar10Error("Недоступна папка ML Studio или небезопасный путь.")
    current = root
    for part in parts:
        current = current / part
        st = _lstat(current)
        if st is None:
            if not create:
                return None
            try:
                current.mkdir()
            except FileExistsError:
                pass
            except OSError as exc:
                raise Cifar10Error("Не удалось создать папку для CIFAR-10.") from exc
            st = _lstat(current)
        if st is None or _is_link(st) or not stat.S_ISDIR(st.st_mode):
            raise Cifar10Error(
                "Конфликт или небезопасный путь в папке CIFAR-10; операция остановлена."
            )
    return current


def _cache_archive_rel() -> tuple[str, ...]:
    return CACHE_RAW_REL + (prep.ARCHIVE_NAME,)


def _cache_archive_path(root: Path) -> Path:
    return Path(root).joinpath(*_cache_archive_rel())


def _cache_manifest_path(root: Path) -> Path:
    return Path(root).joinpath(*CACHE_BASE_REL, "source.json")


def _valid_manifest(data: object) -> bool:
    if not isinstance(data, dict):
        return False
    return (
        data.get("schema") == MANIFEST_SCHEMA
        and data.get("archive") == prep.ARCHIVE_NAME
        and data.get("bytes") == prep.ARCHIVE_SIZE
        and data.get("sha256") == prep.ARCHIVE_SHA256
        and data.get("official_url") == OFFICIAL_URL
        and data.get("source_page") == OFFICIAL_PAGE
        and data.get("report_url") == REPORT_URL
        and data.get("method") in {"official", "local_upload", "verified_local"}
    )


def _inspect_cache(root: Path) -> tuple[str, str | None]:
    """Read-only cache state; stats files and reads only the tiny JSON sidecar."""
    root = Path(root)
    try:
        st_root = _lstat_soft(root)
        if st_root is None or _is_link(st_root) or not stat.S_ISDIR(st_root.st_mode):
            return "conflict", "Недоступна папка ML Studio или небезопасный путь."
        current = root
        for part in CACHE_BASE_REL:
            current = current / part
            st = _lstat_soft(current)
            if st is None:
                return "missing", None
            if _is_link(st) or not stat.S_ISDIR(st.st_mode):
                return "conflict", "Небезопасный путь в папке локального архива CIFAR-10."
        raw = current / "raw"
        st_raw = _lstat_soft(raw)
        archive = raw / prep.ARCHIVE_NAME
        manifest = current / "source.json"
        st_a = _lstat_soft(archive)
        st_m = _lstat_soft(manifest)
        if st_a is None and st_m is None:
            if st_raw is not None and (_is_link(st_raw) or not stat.S_ISDIR(st_raw.st_mode)):
                return "conflict", "Небезопасный путь в папке локального архива CIFAR-10."
            return "missing", None
        if st_m is None:
            if st_a is None:
                return "missing", None
            if _is_link(st_a) or not stat.S_ISREG(st_a.st_mode):
                return "conflict", "Локальный архив CIFAR-10 не является обычным файлом."
            if st_a.st_size != prep.ARCHIVE_SIZE:
                return "conflict", "Размер локального архива CIFAR-10 не совпадает с ожидаемым."
            return "unverified", None
        if st_a is None:
            return "conflict", "Есть сведения об архиве CIFAR-10 без самого архива."
        if (st_raw is None or _is_link(st_raw) or not stat.S_ISDIR(st_raw.st_mode)
                or _is_link(st_a) or not stat.S_ISREG(st_a.st_mode)):
            return "conflict", "Небезопасный путь или тип локального архива CIFAR-10."
        if st_a.st_size != prep.ARCHIVE_SIZE:
            return "conflict", "Размер локального архива CIFAR-10 не совпадает с ожидаемым."
        if (_is_link(st_m) or not stat.S_ISREG(st_m.st_mode)
                or st_m.st_size > MAX_MANIFEST_BYTES):
            return "conflict", "Небезопасный файл сведений об архиве CIFAR-10."
        try:
            raw_bytes = manifest.read_bytes()
            if len(raw_bytes) != st_m.st_size:
                raise ValueError
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError, ValueError):
            return "conflict", "Файл сведений об архиве CIFAR-10 повреждён и не перезаписан."
        if not _valid_manifest(payload):
            return "conflict", "Файл сведений об архиве CIFAR-10 не совпадает с ожидаемым."
        return "ready", None
    except OSError:
        return "conflict", "Не удалось проверить локальный архив CIFAR-10."


def _inspect_lecture(root: Path, lecture: str) -> dict:
    rel_parts = ("storage", "live", lecture, *prep.DESTINATIONS[lecture])
    result = {
        "lecture": lecture,
        "index": LECTURE_BY_NAME[lecture],
        "state": "missing",
        "files_present": 0,
        "files_total": len(prep.ORDER),
        "bytes_present": 0,
        "bytes_needed": sum(size for size, _ in prep.MEMBERS.values()),
        "dir": prep._rel_dest(lecture),
        "reason": None,
    }
    root = Path(root)
    try:
        st_root = _lstat_soft(root)
        if st_root is None or _is_link(st_root) or not stat.S_ISDIR(st_root.st_mode):
            result.update(state="conflict", reason="Недоступна папка ML Studio или небезопасный путь.")
            return result
        current = root
        for part in rel_parts:
            current = current / part
            st = _lstat_soft(current)
            if st is None:
                return result
            if _is_link(st) or not stat.S_ISDIR(st.st_mode):
                result.update(
                    state="conflict",
                    reason="Небезопасный путь или конфликт папок CIFAR-10.",
                )
                return result
        present = 0
        present_bytes = 0
        needed_bytes = 0
        for name in prep.ORDER:
            target = current / name
            expected = prep.MEMBERS[name][0]
            st = _lstat_soft(target)
            if st is None:
                needed_bytes += expected
                continue
            if (_is_link(st) or not stat.S_ISREG(st.st_mode)
                    or st.st_size != expected):
                result.update(
                    state="conflict",
                    reason=f"Файл {name} отсутствует, повреждён или является ссылкой.",
                )
                return result
            present += 1
            present_bytes += st.st_size
        result.update(
            state="installed" if present == len(prep.ORDER) else ("partial" if present else "missing"),
            files_present=present,
            bytes_present=present_bytes,
            bytes_needed=needed_bytes,
        )
        return result
    except OSError:
        result.update(state="conflict", reason="Не удалось проверить файлы CIFAR-10.")
        return result


def _public_lecture(status: dict) -> dict:
    return {key: status[key] for key in (
        "lecture", "index", "state", "files_present", "files_total",
        "bytes_present", "bytes_needed", "dir", "reason", "current",
    )}


def status(index: int, root: Path | str | None = None) -> dict:
    """Read-only status for the setup dialog; never hashes large files or writes."""
    if not _valid_index(index):
        raise Cifar10Error("Действие недоступно для этой лекции.")
    base = Path(ROOT if root is None else root)
    cache_state, cache_reason = _inspect_cache(base)
    lectures = []
    for lecture in ALL_LECTURES:
        if lecture == LECTURE_INDEX[index]:
            item = _inspect_lecture(base, lecture)
            item["current"] = True
        else:
            item = _inspect_lecture(base, lecture)
            item["current"] = False
        lectures.append(_public_lecture(item))
    per_lecture = sum(size for size, _ in prep.MEMBERS.values())
    return {
        "schema": "mlstudio.cifar10_python.status.v1",
        "index": index,
        "lecture": LECTURE_INDEX[index],
        "supported_lectures": list(ALL_LECTURES),
        "archive": {
            "name": prep.ARCHIVE_NAME,
            "bytes": prep.ARCHIVE_SIZE,
            "sha256": prep.ARCHIVE_SHA256,
            "member_count": len(prep.ORDER),
            "per_lecture_bytes": per_lecture,
            "all_lectures_bytes": per_lecture * len(ALL_LECTURES),
            "official_url": OFFICIAL_URL,
            "official_page": OFFICIAL_PAGE,
            "report_url": REPORT_URL,
            "citation": CITATION,
        },
        "cache": {
            "state": cache_state,
            "rel_archive": "/".join(_cache_archive_rel()),
            "bytes": prep.ARCHIVE_SIZE,
            "reason": cache_reason,
        },
        "lectures": lectures,
    }


def _safe_prep_error(exc: BaseException, root: Path) -> str:
    text = str(exc) or "Не удалось проверить архив CIFAR-10."
    candidates = {str(root), str(Path(root).resolve())}
    for item in list(candidates):
        candidates.add(item.replace("\\", "/"))
        candidates.add(item.replace("/", "\\"))
    for item in sorted(candidates, key=len, reverse=True):
        if item:
            text = text.replace(item, "ML Studio")
    text = text.replace("\\", "/")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:450] or "Не удалось проверить архив CIFAR-10."


def _install_archive(root: Path, archive: Path, lectures: tuple[str, ...], progress=None) -> dict:
    try:
        return prep.prepare(archive, lectures, True, root=Path(root), progress=progress)
    except prep.PrepareError as exc:
        raise Cifar10Error(_safe_prep_error(exc, Path(root))) from None
    except (OSError, ValueError, EOFError) as exc:
        raise Cifar10Error(_safe_prep_error(exc, Path(root))) from None


def _manifest_payload(method: str) -> dict:
    return {
        "schema": MANIFEST_SCHEMA,
        "archive": prep.ARCHIVE_NAME,
        "bytes": prep.ARCHIVE_SIZE,
        "sha256": prep.ARCHIVE_SHA256,
        "official_url": OFFICIAL_URL,
        "source_page": OFFICIAL_PAGE,
        "report_url": REPORT_URL,
        "citation": CITATION,
        "method": method,
        "date": date.today().isoformat(),
    }


def _write_manifest_no_overwrite(root: Path, method: str) -> bool:
    base = _safe_dirs(Path(root), CACHE_BASE_REL, create=True)
    assert base is not None
    target = base / "source.json"
    existing = _lstat_soft(target)
    if existing is not None:
        if _is_link(existing) or not stat.S_ISREG(existing.st_mode):
            raise Cifar10Error("Небезопасный файл сведений об архиве CIFAR-10.")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
            raise Cifar10Error("Файл сведений об архиве CIFAR-10 повреждён и не перезаписан.") from None
        if not _valid_manifest(payload):
            raise Cifar10Error("Файл сведений об архиве CIFAR-10 не совпадает и не перезаписан.")
        return False
    data = (json.dumps(_manifest_payload(method), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=".source.json.", suffix=".tmp", dir=base)
    temp = Path(temp_name)
    try:
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            raise Cifar10Error("Не удалось сохранить сведения об архиве CIFAR-10.") from None
        if not prep._publish(temp, target):
            raise Cifar10Error("Файл сведений об архиве CIFAR-10 уже существует и не перезаписан.")
        return True
    finally:
        _unlink_quiet(temp)


def _ensure_cache_raw(root: Path) -> Path:
    raw = _safe_dirs(Path(root), CACHE_RAW_REL, create=True)
    assert raw is not None
    return raw


def create_upload_temp(root: Path | str) -> Path:
    """Create a private .part file in the managed cache directory for streaming upload."""
    raw = _ensure_cache_raw(Path(root))
    try:
        fd, name = tempfile.mkstemp(
            prefix=f".{prep.ARCHIVE_NAME}.", suffix=".part", dir=raw
        )
    except OSError as exc:
        raise Cifar10Error("Не удалось создать временный файл для архива CIFAR-10.") from exc
    os.close(fd)
    return Path(name)


def cleanup_temp(path: object) -> None:
    if isinstance(path, (str, Path)):
        _unlink_quiet(Path(path))


def _publish_temp_to_cache(root: Path, temp_path: Path, method: str) -> bool:
    root = Path(root)
    state, reason = _inspect_cache(root)
    if state != "missing":
        return False
    _ensure_cache_raw(root)
    target = _cache_archive_path(root)
    try:
        if not prep._publish(Path(temp_path), target):
            return False
    except OSError:
        raise Cifar10Error("Не удалось сохранить проверенную копию архива CIFAR-10.") from None
    try:
        _write_manifest_no_overwrite(root, method)
    except BaseException:
        _unlink_quiet(target)
        raise
    return True


def _download_official(root: Path, progress=None, opener=None, timeout: float = DEFAULT_TIMEOUT) -> Path:
    validate_url(OFFICIAL_URL)
    raw = _ensure_cache_raw(Path(root))
    try:
        fd, name = tempfile.mkstemp(
            prefix=f".{prep.ARCHIVE_NAME}.", suffix=".part", dir=raw
        )
    except OSError as exc:
        raise Cifar10Error("Не удалось создать временный файл для загрузки CIFAR-10.") from exc
    temp = Path(name)
    request = urllib.request.Request(
        OFFICIAL_URL,
        headers={"User-Agent": "MLStudio-cifar10-python/1.0", "Accept-Encoding": "identity"},
        method="GET",
    )
    open_func = opener or urlopen
    _emit(progress, "Скачивание архива CIFAR-10 с официального сайта University of Toronto…")
    last_percent = -1
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            try:
                with open_func(request, timeout=timeout) as response:
                    status_code = getattr(response, "status", None)
                    if status_code is None:
                        getter = getattr(response, "getcode", None)
                        if callable(getter):
                            status_code = getter()
                    if status_code is not None and status_code != 200:
                        if isinstance(status_code, int) and 300 <= status_code < 400:
                            raise Cifar10Error(
                                "Официальный сервер вернул недопустимый редирект; загрузка остановлена."
                            )
                        raise Cifar10Error(f"Не удалось скачать архив CIFAR-10: HTTP {status_code}.")
                    getter = getattr(response, "geturl", None)
                    final_url = getter() if callable(getter) else OFFICIAL_URL
                    if not allowed_download_url(final_url):
                        raise Cifar10Error(
                            "Ответ получен не с официального HTTPS-адреса University of Toronto."
                        )
                    headers = getattr(response, "headers", None)
                    declared = None
                    if headers is not None:
                        raw_length = headers.get("Content-Length")
                        if raw_length is not None:
                            try:
                                declared = int(str(raw_length).strip())
                            except (TypeError, ValueError):
                                raise Cifar10Error("Официальный сервер вернул некорректный Content-Length.") from None
                            if declared != prep.ARCHIVE_SIZE:
                                raise Cifar10Error(
                                    f"Размер архива на официальном сервере ({declared} байт) "
                                    f"не совпадает с ожидаемым ({prep.ARCHIVE_SIZE} байт)."
                                )
                    total = 0
                    first = True
                    while True:
                        chunk = response.read(min(CHUNK, prep.ARCHIVE_SIZE - total + 1))
                        if not chunk:
                            break
                        if not isinstance(chunk, (bytes, bytearray)):
                            raise Cifar10Error("Официальный сервер вернул не двоичные данные.")
                        chunk = bytes(chunk)
                        if first:
                            if not chunk.startswith(b"\x1f\x8b"):
                                raise Cifar10Error("Неверный источник: ответ не является .tar.gz архивом.")
                            first = False
                        total += len(chunk)
                        if total > prep.ARCHIVE_SIZE:
                            raise Cifar10Error("Размер загружаемого архива CIFAR-10 превышает допустимый.")
                        stream.write(chunk)
                        percent = (total * 100) // prep.ARCHIVE_SIZE
                        if percent != last_percent and (percent % 2 == 0 or percent == 100):
                            last_percent = percent
                            _emit(
                                progress,
                                f"Скачивание архива CIFAR-10: {percent}% "
                                f"({total // (1024 * 1024)} из {prep.ARCHIVE_SIZE // (1024 * 1024)} МиБ)",
                            )
                    stream.flush()
                    os.fsync(stream.fileno())
            except Cifar10Error:
                raise
            except urllib.error.HTTPError as exc:
                code = getattr(exc, "code", None)
                if isinstance(code, int) and 300 <= code < 400:
                    raise Cifar10Error(
                        "Официальный сервер вернул недопустимый редирект; загрузка остановлена."
                    ) from None
                raise Cifar10Error(f"Не удалось скачать архив CIFAR-10: HTTP {code or 'ошибка'}.") from None
            except (TimeoutError, socket.timeout):
                raise Cifar10Error(
                    "Не удалось скачать архив CIFAR-10: превышено время ожидания."
                ) from None
            except urllib.error.URLError as exc:
                reason = getattr(exc, "reason", None)
                if isinstance(reason, Cifar10Error):
                    raise reason from None
                if isinstance(reason, (TimeoutError, socket.timeout)):
                    raise Cifar10Error(
                        "Не удалось скачать архив CIFAR-10: превышено время ожидания."
                    ) from None
                raise Cifar10Error(
                    "Не удалось скачать архив CIFAR-10: сетевая ошибка."
                ) from None
            except OSError:
                raise Cifar10Error("Ошибка ввода-вывода при загрузке архива CIFAR-10.") from None
        if total != prep.ARCHIVE_SIZE:
            raise Cifar10Error(
                f"Неполный ответ: получено {total} байт, ожидается {prep.ARCHIVE_SIZE} байт."
            )
        if declared is not None and total != declared:
            raise Cifar10Error("Неполный ответ: размер не совпадает с Content-Length.")
        return temp
    except BaseException:
        _unlink_quiet(temp)
        raise


def _format_mib(n: int) -> str:
    return f"{n / (1024 * 1024):.1f}".replace(".", ",")


def _summary(report: dict, source_note: str, cache_note: str) -> str:
    created = report.get("created_files", 0)
    skipped = report.get("skipped_files", 0)
    written = report.get("written_bytes", 0)
    lectures = ", ".join(report.get("lectures", []))
    return (
        f"CIFAR-10 Python для {lectures}: создано {created} файлов "
        f"({_format_mib(written)} МиБ), уже готово {skipped}; "
        f"источник: {source_note}. {cache_note}"
    )[:500]


def _parse_action(index: int, action: object) -> tuple[str, str, tuple[str, ...]]:
    if not allowed(index, action):
        raise Cifar10Error("Действие недоступно для этой лекции.")
    _, mode, scope = str(action).split(":")
    return mode, scope, _scoped_lectures(index, scope)


def perform(root: Path | str, index: int, action: str, progress=None,
            opener=None, timeout: float = DEFAULT_TIMEOUT) -> str:
    """Fixed download/reuse action; validates via tools.prepare_live_cifar10."""
    mode, _scope, lectures = _parse_action(index, action)
    root = Path(root)
    cache_state, cache_reason = _inspect_cache(root)
    cache_archive = _cache_archive_path(root)
    if mode == "reuse":
        if cache_state == "missing":
            raise Cifar10Error(
                "Локальная копия архива CIFAR-10 не найдена. Скачайте архив с официального сайта или выберите локальный файл."
            )
        if cache_state == "conflict":
            raise Cifar10Error(cache_reason or "Локальная копия архива CIFAR-10 конфликтует и не перезаписывается.")
        _emit(progress, "Проверка локальной копии архива CIFAR-10 без сети…")
        report = _install_archive(root, cache_archive, lectures, progress)
        cache_note = "Проверенная локальная копия использована без сети."
        if cache_state == "unverified":
            _write_manifest_no_overwrite(root, "verified_local")
        return _summary(report, "проверенная локальная копия ML Studio (без сети)", cache_note)
    if cache_state == "ready":
        _emit(progress, "Проверенная локальная копия уже есть; сеть не используется.")
        report = _install_archive(root, cache_archive, lectures, progress)
        return _summary(
            report,
            "проверенная локальная копия ML Studio (без сети)",
            "Повторная загрузка из сети не выполнялась.",
        )
    if cache_state == "unverified":
        raise Cifar10Error(
            "В ML Studio уже есть локальный архив без подтверждения. Используйте явное действие проверки локальной копии; перезапись не выполняется."
        )
    if cache_state == "conflict":
        raise Cifar10Error(cache_reason or "Локальная копия архива CIFAR-10 конфликтует и не перезаписывается.")
    temp = None
    try:
        temp = _download_official(root, progress, opener, timeout)
        _emit(progress, "Архив получен; проверка SHA-256, состава и установка…")
        report = _install_archive(root, temp, lectures, progress)
        cached = _publish_temp_to_cache(root, temp, "official")
        cache_note = (
            "Проверенная копия архива сохранена в ML Studio."
            if cached else
            "Проверенная копия уже существует; перезапись не выполнялась."
        )
        return _summary(
            report,
            "официальный HTTPS-сайт University of Toronto",
            cache_note,
        )
    finally:
        _unlink_quiet(temp)


def _upload_temp_internal(root: Path, temp_path: object) -> Path:
    if not isinstance(temp_path, (str, Path)):
        raise Cifar10Error("Временный файл архива CIFAR-10 недоступен.")
    temp = Path(temp_path)
    raw = _safe_dirs(Path(root), CACHE_RAW_REL, create=False)
    if raw is None:
        raise Cifar10Error("Временный файл архива CIFAR-10 недоступен.")
    try:
        if temp.resolve().parent != raw.resolve():
            raise Cifar10Error("Временный файл архива CIFAR-10 вне папки ML Studio.")
        st = _lstat(temp)
    except OSError:
        raise Cifar10Error("Временный файл архива CIFAR-10 недоступен.") from None
    if (st is None or _is_link(st) or not stat.S_ISREG(st.st_mode)
            or not temp.name.startswith(f".{prep.ARCHIVE_NAME}.")
            or not temp.name.endswith(".part")):
        raise Cifar10Error("Временный файл архива CIFAR-10 недоступен.")
    return temp


def _validate_upload_temp(root: Path, temp_path: object) -> Path:
    temp = _upload_temp_internal(root, temp_path)
    st = _lstat(temp)
    if st is None or st.st_size != prep.ARCHIVE_SIZE:
        size = st.st_size if st is not None else 0
        raise Cifar10Error(
            f"Размер архива CIFAR-10 ({size} байт) не совпадает с ожидаемым "
            f"({prep.ARCHIVE_SIZE} байт)."
        )
    return temp


def perform_upload(root: Path | str, index: int, action: str, temp_path: object,
                   progress=None) -> str:
    """Validate and install a streamed local archive; cache it if no copy exists."""
    if not isinstance(action, str) or not action.startswith("cifar10:upload:"):
        raise Cifar10Error("Действие недоступно для этой лекции.")
    scope = action.split(":", 2)[2]
    if not upload_allowed(index, scope):
        raise Cifar10Error("Действие недоступно для этой лекции.")
    lectures = _scoped_lectures(index, scope)
    root = Path(root)
    temp: Path | None = None
    try:
        temp = _upload_temp_internal(root, temp_path)
        st = _lstat(temp)
        if st is None or st.st_size != prep.ARCHIVE_SIZE:
            size = st.st_size if st is not None else 0
            raise Cifar10Error(
                f"Размер архива CIFAR-10 ({size} байт) не совпадает с ожидаемым "
                f"({prep.ARCHIVE_SIZE} байт)."
            )
        _emit(progress, "Проверка переданного архива CIFAR-10 и установка…")
        report = _install_archive(root, temp, lectures, progress)
        cache_state, _reason = _inspect_cache(root)
        cached = False
        if cache_state == "missing":
            cached = _publish_temp_to_cache(root, temp, "local_upload")
        cache_note = (
            "Проверенная копия архива сохранена в ML Studio для повторного использования."
            if cached else
            "Существующая локальная копия ML Studio не перезаписывалась."
        )
        return _summary(
            report,
            "выбранный локальный архив (передан в ML Studio)",
            cache_note,
        )
    finally:
        _unlink_quiet(temp)
