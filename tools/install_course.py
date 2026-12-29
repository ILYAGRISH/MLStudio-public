"""Install missing MSU.AI course notebooks into ROOT.parent / "MSU".

Only the 15 public .ipynb files listed in backend/course_manifest.json are
downloaded. Existing files, symlinks and junctions are never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import stat
import sys
import tempfile
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "backend" / "course_manifest.json"
TARGET_DIR = ROOT.parent / "MSU"
BUNDLED_ARCHIVE = ROOT / "course-reserve" / "notebooks" / "msu-ai-course-bundled.zip"

REQUIRED_FIELDS = (
    "file",
    "lecture_page",
    "colab_url_on_page",
    "direct_download_url",
    "published_sha256",
    "published_bytes",
    "local_sha256",
    "cells_published",
)
EXPECTED_COUNT = 15
SOCKET_TIMEOUT = 30.0
TOTAL_TIMEOUT = 180.0
MAX_NOTEBOOK_BYTES = 64 * 1024 * 1024
MAX_BUNDLE_BYTES = 128 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
MAX_REDIRECTS = 3
INITIAL_HOSTS = frozenset({"drive.google.com"})
REDIRECT_HOSTS = frozenset({"drive.google.com", "drive.usercontent.google.com"})
USER_AGENT = "msu-course-installer/1.0 (+https://msu.ai/)"
FILE_RE = re.compile(r"^L(\d{2})_[A-Za-z0-9_]+\.ipynb$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COLAB_RE = re.compile(r"^/drive/([A-Za-z0-9_-]+)/?$")


class CourseInstallError(Exception):
    """Expected, user-facing installer failure."""


class ConflictError(CourseInstallError):
    """Existing files/links conflict with the manifest; nothing was changed."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Entry:
    file: str
    lecture_page: str
    colab_url_on_page: str
    direct_download_url: str
    published_sha256: str
    published_bytes: int
    local_sha256: str
    cells_published: int


@dataclass
class Inspection:
    target_dir: Path
    dir_exists: bool = False
    dir_problem: str | None = None
    present: dict[str, str] = field(default_factory=dict)  # file -> "local"|"published"|"github"
    missing: list[Entry] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


@dataclass
class InstallResult:
    total: int
    already: int
    downloaded: list[str]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_https_url(url: str, *, label: str) -> None:
    if not isinstance(url, str) or not url:
        raise CourseInstallError(f"{label}: ожидается непустая HTTPS-ссылка")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise CourseInstallError(f"{label}: некорректная ссылка ({exc})") from None
    if parts.scheme.lower() != "https":
        raise CourseInstallError(f"{label}: разрешён только HTTPS")
    if not parts.hostname or parts.username is not None or parts.password is not None:
        raise CourseInstallError(f"{label}: ссылка должна содержать хост и не содержать логин/пароль")
    if port not in (None, 443):
        raise CourseInstallError(f"{label}: разрешён только стандартный порт 443")


def validate_download_url(url: str) -> None:
    """Allow only an initial HTTPS Google Drive download URL."""
    _validate_https_url(url, label="direct_download_url")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in INITIAL_HOSTS:
        raise CourseInstallError(f"direct_download_url: хост {host!r} не разрешён")
    if parts.path != "/uc":
        raise CourseInstallError("direct_download_url: ожидается путь /uc")
    query = parse_qs(parts.query)
    ids = query.get("id", [])
    if query.get("export") != ["download"] or len(ids) != 1 or not ids[0]:
        raise CourseInstallError("direct_download_url: нужны параметры export=download и id")


def _direct_id(url: str) -> str:
    validate_download_url(url)
    return parse_qs(urlsplit(url).query)["id"][0]


def _colab_id(url: str) -> str:
    _validate_https_url(url, label="colab_url_on_page")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host != "colab.research.google.com":
        raise CourseInstallError("colab_url_on_page: ожидается хост colab.research.google.com")
    match = COLAB_RE.fullmatch(parts.path)
    if not match:
        raise CourseInstallError("colab_url_on_page: ожидается путь /drive/<id>")
    return match.group(1)


def validate_redirect_url(url: str) -> None:
    """Allow redirects only over HTTPS to the whitelisted Google hosts."""
    _validate_https_url(url, label="redirect")
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host not in REDIRECT_HOSTS:
        raise CourseInstallError(f"перенаправление на неразрешённый хост {host!r} запрещено")


class _SafeRedirectHandler(HTTPRedirectHandler):
    """urllib redirect handler with a host allowlist and redirect limit."""

    def __init__(self, max_redirects: int = MAX_REDIRECTS):
        self._max_redirects = max_redirects
        self._redirects = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._redirects += 1
        if self._redirects > self._max_redirects:
            raise CourseInstallError("слишком много перенаправлений при загрузке")
        absolute = urljoin(req.full_url, newurl)
        validate_redirect_url(absolute)
        return super().redirect_request(req, fp, code, msg, headers, absolute)


def _validate_manifest_row(row: object, index: int) -> Entry:
    where = f"backend/course_manifest.json[{index}]"
    if not isinstance(row, dict):
        raise CourseInstallError(f"{where}: ожидается JSON-объект")
    missing = [key for key in REQUIRED_FIELDS if key not in row]
    extra = [key for key in row if key not in REQUIRED_FIELDS]
    if missing or extra:
        details = []
        if missing:
            details.append("нет полей: " + ", ".join(missing))
        if extra:
            details.append("лишние поля: " + ", ".join(extra))
        raise CourseInstallError(f"{where}: " + "; ".join(details))
    for key in ("file", "lecture_page", "colab_url_on_page", "direct_download_url",
                "published_sha256", "local_sha256"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise CourseInstallError(f"{where}: поле {key} должно быть непустой строкой")
    match = FILE_RE.fullmatch(row["file"])
    if not match or Path(row["file"]).name != row["file"]:
        raise CourseInstallError(f"{where}: недопустимое имя файла {row['file']!r}")
    if int(match.group(1)) != index + 1:
        raise CourseInstallError(f"{where}: ожидается файл L{index + 1:02d}_*.ipynb")
    _validate_https_url(row["lecture_page"], label=f"{where}.lecture_page")
    colab_id = _colab_id(row["colab_url_on_page"])
    direct_id = _direct_id(row["direct_download_url"])
    if colab_id != direct_id:
        raise CourseInstallError(
            f"{where}: id в colab_url_on_page ({colab_id}) не совпадает с id в direct_download_url ({direct_id})"
        )
    for key in ("published_sha256", "local_sha256"):
        if not SHA_RE.fullmatch(row[key]):
            raise CourseInstallError(f"{where}: {key} должен быть SHA-256 из 64 hex-символов")
    published_bytes = row["published_bytes"]
    if (isinstance(published_bytes, bool) or not isinstance(published_bytes, int)
            or not 0 < published_bytes <= MAX_NOTEBOOK_BYTES):
        raise CourseInstallError(
            f"{where}: published_bytes должно быть целым числом от 1 до {MAX_NOTEBOOK_BYTES}"
        )
    cells = row["cells_published"]
    if isinstance(cells, bool) or not isinstance(cells, int) or cells <= 0:
        raise CourseInstallError(f"{where}: cells_published должно быть положительным целым")
    return Entry(**{key: row[key] for key in REQUIRED_FIELDS})


def load_manifest(path: Path = MANIFEST_PATH) -> list[Entry]:
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CourseInstallError(f"Не удалось прочитать манифест {path}: {exc}") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CourseInstallError(f"Манифест {path} содержит некорректный JSON: {exc}") from None
    if not isinstance(data, list):
        raise CourseInstallError("Манифест должен быть JSON-массивом из 15 записей")
    if len(data) != EXPECTED_COUNT:
        raise CourseInstallError(f"В манифесте должно быть {EXPECTED_COUNT} записей, найдено {len(data)}")
    entries = [_validate_manifest_row(row, i) for i, row in enumerate(data)]
    names = [e.file for e in entries]
    if len(set(names)) != len(names):
        raise CourseInstallError("В манифесте повторяются имена файлов")
    ids = [_direct_id(e.direct_download_url) for e in entries]
    if len(set(ids)) != len(ids):
        raise CourseInstallError("В манифесте повторяются id публичных файлов")
    return entries


KIND_LABELS = {
    "published": "Colab (публичные)",
    "local": "локальные исходники",
    "github": "GitHub (без выводов)",
}
SOURCE_PRIMARY_KIND = {"colab": "published", "github": "github"}


def _load_github_module():
    """Lazy import; Colab/local modes must work without tools/course_github.py."""
    import importlib
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return importlib.import_module("tools.course_github")
    except ModuleNotFoundError as exc:
        if exc.name in {"tools.course_github", "tools"}:
            return None
        raise
    finally:
        sys.dont_write_bytecode = previous


def github_hashes_for(entries: Iterable[Entry], *, required: bool = False) -> dict[str, str]:
    entries = list(entries)
    try:
        module = _load_github_module()
    except Exception as exc:
        if required:
            raise CourseInstallError(f"не удалось загрузить tools.course_github: {exc}") from None
        return {}
    if module is None or not callable(getattr(module, "github_sha256", None)):
        if required:
            raise CourseInstallError(
                "модуль tools/course_github.py с github_sha256(filename) недоступен; "
                "GitHub-вариант сейчас невозможен"
            )
        return {}
    result: dict[str, str] = {}
    for entry in entries:
        try:
            value = module.github_sha256(entry.file)
        except Exception as exc:
            if required:
                raise CourseInstallError(
                    f"course_github.github_sha256({entry.file!r}) завершился ошибкой: {exc}"
                ) from None
            continue
        if value is None:
            if required:
                raise CourseInstallError(f"для «{entry.file}» нет GitHub-эталона SHA-256")
            continue
        if not isinstance(value, str) or not SHA_RE.fullmatch(value.lower()):
            raise CourseInstallError(
                f"course_github.github_sha256({entry.file!r}) вернул некорректный SHA-256"
            )
        result[entry.file] = value.lower()
    return result


def _github_install_function():
    try:
        module = _load_github_module()
    except Exception as exc:
        raise CourseInstallError(f"не удалось загрузить tools.course_github: {exc}") from None
    function = getattr(module, "install_github", None) if module is not None else None
    if not callable(function):
        raise CourseInstallError(
            "модуль tools/course_github.py с install_github(...) недоступен; "
            "GitHub-вариант сейчас невозможен"
        )
    return function


def _accepted_hashes(entry: Entry, github_hashes: dict[str, str] | None) -> dict[str, str]:
    accepted = {entry.local_sha256: "local", entry.published_sha256: "published"}
    github = (github_hashes or {}).get(entry.file)
    if github and github not in accepted:
        accepted[github] = "github"
    return accepted


def _owner_by_hash(entries: Iterable[Entry], github_hashes: dict[str, str] | None) -> dict[str, str]:
    owners: dict[str, str] = {}
    for entry in entries:
        for digest in _accepted_hashes(entry, github_hashes):
            owners[digest] = entry.file
    return owners


def _origin_counts(present: dict[str, str]) -> dict[str, int]:
    counts = {"published": 0, "local": 0, "github": 0}
    for kind in present.values():
        if kind in counts:
            counts[kind] += 1
    return counts


def _origin_summary(present: dict[str, str]) -> str:
    counts = _origin_counts(present)
    return (
        f"Происхождение: Colab (публичные) — {counts['published']}, "
        f"локальные исходники — {counts['local']}, "
        f"GitHub (без авторских выводов) — {counts['github']}."
    )


def _report_source_mismatches(present: dict[str, str], expected_kinds: dict[str, str],
                              requested: str) -> None:
    different = [
        f"{name} ({present[name]} вместо {expected_kinds[name]})"
        for name in sorted(present)
        if name in expected_kinds and present[name] != expected_kinds[name]
    ]
    if different:
        print(
            f"Источник отличается от запрошенного ({requested}) у {len(different)} файлов; "
            f"они не заменяются: {', '.join(different[:6])}"
            + (" …" if len(different) > 6 else "")
        )


def _is_link_path(path: Path) -> bool:
    """True for symlinks, junctions and other reparse points, even if broken."""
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


def _validate_notebook_structure(data: bytes, expected_cells: int, *,
                                   forbid_outputs: bool = False) -> None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CourseInstallError(f"файл не является UTF-8 JSON ({exc})") from None
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CourseInstallError(f"файл не является корректным JSON ({exc})") from None
    if not isinstance(notebook, dict):
        raise CourseInstallError("корень JSON-ноутбука должен быть объектом")
    if notebook.get("nbformat") != 4:
        raise CourseInstallError("ожидается nbformat = 4")
    minor = notebook.get("nbformat_minor")
    if isinstance(minor, bool) or not isinstance(minor, int) or minor < 0:
        raise CourseInstallError("отсутствует или некорректен nbformat_minor")
    metadata = notebook.get("metadata")
    if not isinstance(metadata, dict):
        raise CourseInstallError("отсутствует объект metadata")
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        raise CourseInstallError("отсутствует массив cells")
    if len(cells) != expected_cells:
        raise CourseInstallError(
            f"число ячеек {len(cells)} не совпадает с ожидаемым {expected_cells}"
        )
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise CourseInstallError(f"ячейка {index}: ожидается объект")
        kind = cell.get("cell_type")
        if kind not in {"code", "markdown", "raw"}:
            raise CourseInstallError(f"ячейка {index}: недопустимый cell_type {kind!r}")
        source = cell.get("source")
        if isinstance(source, str):
            pass
        elif isinstance(source, list) and all(isinstance(line, str) for line in source):
            pass
        else:
            raise CourseInstallError(f"ячейка {index}: source должен быть строкой или списком строк")
        if "metadata" in cell and not isinstance(cell["metadata"], dict):
            raise CourseInstallError(f"ячейка {index}: metadata должен быть объектом")
        if kind == "code":
            if "outputs" in cell and not isinstance(cell["outputs"], list):
                raise CourseInstallError(f"ячейка {index}: outputs должен быть списком")
            if forbid_outputs and cell.get("outputs"):
                raise CourseInstallError(
                    f"ячейка {index}: GitHub-копия не должна содержать сохранённые outputs"
                )
            count = cell.get("execution_count")
            if count is not None and (isinstance(count, bool) or not isinstance(count, int)):
                raise CourseInstallError(f"ячейка {index}: некорректный execution_count")


def _describe_other_owner(digest: str, entry: Entry, owner_by_hash: dict[str, str]) -> str | None:
    other = owner_by_hash.get(digest)
    if other and other != entry.file:
        return other
    return None


def _check_existing(entry: Entry, path: Path, result: Inspection,
                    owner_by_hash: dict[str, str], accepted: dict[str, str]) -> None:
    if _is_link_path(path):
        result.problems.append(
            f"конфликт: «{entry.file}» является символической ссылкой или junction; файл не изменён."
        )
        return
    st = _regular_stat(path)
    if st is None:
        result.problems.append(
            f"конфликт: «{entry.file}» существует, но это не обычный файл; файл не изменён."
        )
        return
    if st.st_size <= 0 or st.st_size > MAX_NOTEBOOK_BYTES:
        result.problems.append(
            f"файл «{entry.file}» имеет недопустимый размер {st.st_size} байт; файл не изменён."
        )
        return
    try:
        data = path.read_bytes()
    except OSError as exc:
        result.problems.append(f"не удалось прочитать «{entry.file}»: {exc}; файл не изменён.")
        return
    digest = sha256_bytes(data)
    kind = accepted.get(digest)
    if kind is None:
        other = _describe_other_owner(digest, entry, owner_by_hash)
        if other:
            result.problems.append(
                f"несоответствие имени и SHA-256: «{entry.file}» содержит данные для «{other}»; файл сохранён."
            )
        else:
            result.problems.append(
                f"SHA-256 файла «{entry.file}» не совпадает с проверенной публичной, локальной "
                f"или GitHub-совместимой версией (получено {digest[:12]}…); файл сохранён."
            )
        return
    expected_size = entry.published_bytes if kind == "published" else None
    if expected_size is not None and len(data) != expected_size:
        result.problems.append(
            f"размер файла «{entry.file}» ({len(data)} байт) не совпадает с проверенным ({expected_size}); файл сохранён."
        )
        return
    try:
        _validate_notebook_structure(data, entry.cells_published, forbid_outputs=(kind == "github"))
    except CourseInstallError as exc:
        result.problems.append(
            f"SHA-256 файла «{entry.file}» совпадает, но структура неверна: {exc}; файл сохранён."
        )
        return
    result.present[entry.file] = kind


def inspect_target(manifest: Iterable[Entry], target_dir: Path, *,
                   github_hashes: dict[str, str] | None = None) -> Inspection:
    """Read-only inspection of target_dir. Never creates or modifies anything."""
    target_dir = Path(target_dir)
    result = Inspection(target_dir=target_dir)
    entries = list(manifest)
    if not os.path.lexists(target_dir):
        result.missing = list(entries)
        return result
    if _is_link_path(target_dir):
        result.dir_problem = (
            f"папка назначения «{target_dir}» является ссылкой или junction; установщик её не изменяет."
        )
        return result
    try:
        st = os.lstat(target_dir)
    except OSError as exc:
        result.dir_problem = f"не удалось проверить папку назначения «{target_dir}»: {exc}"
        return result
    if not stat.S_ISDIR(st.st_mode):
        result.dir_problem = f"путь назначения «{target_dir}» существует, но это не папка; ничего не изменено."
        return result
    result.dir_exists = True
    try:
        with os.scandir(target_dir) as scan:
            dir_entries = list(scan)
    except OSError as exc:
        result.dir_problem = f"не удалось прочитать папку назначения «{target_dir}»: {exc}"
        return result

    owner_by_hash = _owner_by_hash(entries, github_hashes)
    canonical = {entry.file for entry in entries}
    canonical_cf = {name.casefold() for name in canonical}
    by_name = {de.name: de for de in dir_entries}
    handled: set[str] = set()

    for entry in entries:
        de = by_name.get(entry.file)
        if de is not None:
            handled.add(de.name)
            _check_existing(entry, Path(de.path), result, owner_by_hash,
                            _accepted_hashes(entry, github_hashes))
            continue
        case_matches = [de for de in dir_entries if de.name.casefold() == entry.file.casefold()]
        if case_matches:
            for de in case_matches:
                handled.add(de.name)
            result.problems.append(
                f"несоответствие имени: найден «{case_matches[0].name}», ожидается «{entry.file}»; файл сохранён."
            )
        else:
            result.missing.append(entry)

    for de in dir_entries:
        if de.name in handled or de.name.casefold() in canonical_cf:
            continue
        if not de.name.casefold().endswith(".ipynb"):
            continue
        if re.match(r"^l\d{2}", de.name, re.IGNORECASE):
            result.problems.append(
                f"лишний или дублирующий ноутбук «{de.name}» в папке MSU; файл сохранён."
            )
            continue
        path = Path(de.path)
        st = _regular_stat(path)
        if st is None or not (0 < st.st_size <= MAX_NOTEBOOK_BYTES):
            continue
        try:
            digest = sha256_file(path)
        except OSError:
            continue
        owner = owner_by_hash.get(digest)
        if owner:
            result.problems.append(
                f"дубликат: «{de.name}» совпадает по SHA-256 с «{owner}»; файл сохранён."
            )
    return result


def _fetch_download(entry: Entry, dest: Path) -> None:
    """Download one entry over HTTPS into dest; called only for missing files."""
    validate_download_url(entry.direct_download_url)
    opener = build_opener(_SafeRedirectHandler())
    request = Request(
        entry.direct_download_url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/x-ipynb+json, application/json;q=0.9, */*;q=0.1",
            "Accept-Encoding": "identity",
        },
        method="GET",
    )
    deadline = time.monotonic() + TOTAL_TIMEOUT
    try:
        with opener.open(request, timeout=SOCKET_TIMEOUT) as response:
            status = getattr(response, "status", None) or response.getcode()
            if status != 200:
                raise CourseInstallError(f"сервер вернул HTTP {status}")
            content_length = response.headers.get("Content-Length") if response.headers else None
            declared = None
            if content_length is not None and content_length.strip().isdigit():
                declared = int(content_length)
                if declared > MAX_NOTEBOOK_BYTES:
                    raise CourseInstallError(
                        f"слишком большой файл по Content-Length: {declared} байт"
                    )
            total = 0
            with open(dest, "wb") as out:
                while True:
                    if time.monotonic() > deadline:
                        raise CourseInstallError("превышен общий таймаут загрузки")
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_NOTEBOOK_BYTES:
                        raise CourseInstallError(
                            f"размер загрузки превысил предел {MAX_NOTEBOOK_BYTES} байт"
                        )
                    out.write(chunk)
            if declared is not None and total != declared:
                raise CourseInstallError(
                    f"получено {total} байт вместо Content-Length {declared}"
                )
    except CourseInstallError:
        raise
    except (HTTPError, URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
        raise CourseInstallError(f"не удалось скачать «{entry.file}»: {exc}") from None


def _publish_exclusive(src: Path, dest: Path) -> None:
    """Atomically make src appear at dest without replacing anything."""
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


def _validate_installed(entry: Entry, path: Path, kind: str = "published",
                        expected_sha: str | None = None) -> None:
    st = _regular_stat(path)
    if st is None:
        raise CourseInstallError("временный файл установки не является обычным файлом")
    size = st.st_size
    if size <= 0 or size > MAX_NOTEBOOK_BYTES:
        raise CourseInstallError(f"недопустимый размер полученного файла: {size} байт")
    if kind == "published":
        if size != entry.published_bytes:
            raise CourseInstallError(
                f"размер загруженного файла «{entry.file}» ({size} байт) не совпадает с проверенным ({entry.published_bytes}); файл не установлен."
            )
        expected = entry.published_sha256
        label = "опубликованным"
        noun = "загруженного"
    else:
        if not isinstance(expected_sha, str) or not SHA_RE.fullmatch(expected_sha):
            raise CourseInstallError(f"нет проверенного SHA-256 для «{entry.file}»")
        expected = expected_sha
        label = "GitHub-совместимым" if kind == "github" else "локальным"
        noun = "полученного"
    digest = sha256_file(path)
    if digest != expected:
        raise CourseInstallError(
            f"SHA-256 {noun} файла «{entry.file}» не совпадает с проверенным {label} "
            f"(получено {digest[:12]}…, ожидается {expected[:12]}…); файл не установлен."
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CourseInstallError(f"не удалось прочитать {noun} файл: {exc}") from None
    try:
        _validate_notebook_structure(data, entry.cells_published, forbid_outputs=(kind == "github"))
    except CourseInstallError as exc:
        raise CourseInstallError(f"{noun} файл «{entry.file}» не прошёл проверку структуры: {exc}") from None


def _validate_downloaded(entry: Entry, path: Path) -> None:
    _validate_installed(entry, path, "published")


def install_entry(entry: Entry, target_dir: Path,
                  fetcher: Callable[[Entry, Path], None] | None = None, *,
                  validator: Callable[[Entry, Path], None] | None = None) -> None:
    """Download/copy (if needed), validate and atomically place one missing entry."""
    target_dir = Path(target_dir)
    fetcher = fetcher or _fetch_download
    validator = validator or _validate_downloaded
    dest = target_dir / entry.file
    if os.path.lexists(dest):
        raise CourseInstallError(f"файл «{entry.file}» уже существует; существующие файлы не заменяются.")
    fd, temp_name = tempfile.mkstemp(prefix=".msu-install-", suffix=".part", dir=target_dir)
    os.close(fd)
    temp_path = Path(temp_name)
    placed = False
    try:
        fetcher(entry, temp_path)
        validator(entry, temp_path)
        try:
            _publish_exclusive(temp_path, dest)
            placed = True
        except FileExistsError:
            raise CourseInstallError(
                f"файл «{entry.file}» появился во время установки и не был заменён; проверьте папку MSU."
            ) from None
    finally:
        if not placed and os.path.lexists(temp_path):
            try:
                temp_path.unlink()
            except OSError:
                pass


def install_entries(manifest: Iterable[Entry], target_dir: Path, *,
                    fetcher: Callable[[Entry, Path], None] | None = None,
                    progress: Callable[[str, Entry, int, int], None] | None = None,
                    github_hashes: dict[str, str] | None = None,
                    validator: Callable[[Entry, Path], None] | None = None,
                    expected_kind: str | None = None,
                    source_label: str | None = None) -> InstallResult:
    """Validate the target and fetch/copy only valid missing notebooks."""
    target_dir = Path(target_dir)
    entries = list(manifest)
    inspection = inspect_target(entries, target_dir, github_hashes=github_hashes)
    if inspection.dir_problem:
        raise CourseInstallError(inspection.dir_problem)
    if inspection.problems:
        raise ConflictError(inspection.problems)
    if expected_kind and source_label:
        _report_source_mismatches(
            inspection.present,
            {entry.file: expected_kind for entry in entries},
            source_label,
        )
    initial_present = len(inspection.present)
    missing = list(inspection.missing)

    if not inspection.dir_exists and missing:
        try:
            target_dir.mkdir(mode=0o755, exist_ok=False)
        except FileExistsError:
            inspection = inspect_target(entries, target_dir, github_hashes=github_hashes)
            if inspection.dir_problem:
                raise CourseInstallError(inspection.dir_problem)
            if inspection.problems:
                raise ConflictError(inspection.problems)
            missing = list(inspection.missing)
            initial_present = len(inspection.present)
        except OSError as exc:
            raise CourseInstallError(f"не удалось создать папку «{target_dir}»: {exc}") from None

    downloaded: list[str] = []
    total_missing = len(missing)
    for index, entry in enumerate(missing, 1):
        if progress:
            progress("before", entry, index, total_missing)
        install_entry(entry, target_dir, fetcher=fetcher, validator=validator)
        downloaded.append(entry.file)
        if progress:
            progress("after", entry, index, total_missing)

    final = inspect_target(entries, target_dir, github_hashes=github_hashes)
    if final.dir_problem or final.problems or final.missing:
        details = ([final.dir_problem] if final.dir_problem else []) + final.problems
        details += [f"отсутствует «{entry.file}»" for entry in final.missing]
        raise CourseInstallError("итоговая проверка не прошла: " + "; ".join(details))
    return InstallResult(total=len(entries), already=initial_present, downloaded=downloaded)


def _sha_for_kind(entry: Entry, kind: str, github_hashes: dict[str, str] | None) -> str | None:
    if kind == "published":
        return entry.published_sha256
    if kind == "local":
        return entry.local_sha256
    if kind == "github":
        return (github_hashes or {}).get(entry.file)
    return None


def _validator_for_kinds(kinds: dict[str, str],
                         github_hashes: dict[str, str] | None) -> Callable[[Entry, Path], None]:
    def validate(entry: Entry, path: Path) -> None:
        kind = kinds.get(entry.file)
        expected = _sha_for_kind(entry, kind or "", github_hashes)
        if kind not in {"published", "local", "github"} or not expected:
            raise CourseInstallError(f"нет проверенного SHA-256 для «{entry.file}»")
        _validate_installed(entry, path, kind, expected)
    return validate


def _file_fetcher(source_dir: Path) -> Callable[[Entry, Path], None]:
    def fetch(entry: Entry, dest: Path) -> None:
        source = Path(source_dir) / entry.file
        if _is_link_path(source) or _regular_stat(source) is None:
            raise CourseInstallError(
                f"файл-источник «{entry.file}» больше не является обычным файлом; копирование остановлено."
            )
        try:
            dest.write_bytes(source.read_bytes())
        except OSError as exc:
            raise CourseInstallError(f"не удалось скопировать «{entry.file}»: {exc}") from None
    return fetch


def _load_bundled_archive(entries: list[Entry],
                          github_hashes: dict[str, str] | None) -> tuple[dict[str, bytes], dict[str, str]]:
    """Read and validate the offline reserve archive without writing anything.

    The reserve must contain exactly the GitHub-compatible copies from the pinned
    manifest: local and published versions (including notebooks with outputs)
    are not accepted.
    """
    archive = BUNDLED_ARCHIVE
    if _is_link_path(archive):
        raise CourseInstallError(
            f"локальный резерв «{archive.name}» является ссылкой или junction; ничего не изменено."
        )
    st = _regular_stat(archive)
    if st is None:
        raise CourseInstallError(
            f"локальный резерв «{archive.name}» не найден; нужен полный проверенный комплект из 15 ноутбуков."
        )
    if st.st_size <= 0 or st.st_size > MAX_BUNDLE_BYTES:
        raise CourseInstallError(
            f"локальный резерв «{archive.name}» имеет недопустимый размер {st.st_size} байт; ничего не изменено."
        )
    expected = {entry.file for entry in entries}
    contents: dict[str, bytes] = {}
    kinds: dict[str, str] = {}
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            infos = zf.infolist()
            seen: set[str] = set()
            by_name: dict[str, zipfile.ZipInfo] = {}
            total = 0
            for info in infos:
                name = info.filename
                if name in seen:
                    raise CourseInstallError(
                        f"в локальном резерве повторяется файл «{name}»; ничего не изменено."
                    )
                seen.add(name)
                if name not in expected:
                    raise CourseInstallError(
                        f"в локальном резерве лишний файл «{name}»; допустимы только 15 канонических .ipynb; "
                        "ничего не изменено."
                    )
                if info.is_dir():
                    raise CourseInstallError(
                        f"в локальном резерве недопустимая папка «{name}»; ничего не изменено."
                    )
                if info.flag_bits & 0x1:
                    raise CourseInstallError(
                        f"файл «{name}» в локальном резерве зашифрован; ничего не изменено."
                    )
                size = info.file_size
                if size <= 0 or size > MAX_NOTEBOOK_BYTES:
                    raise CourseInstallError(
                        f"файл «{name}» в локальном резерве имеет недопустимый размер {size} байт; ничего не изменено."
                    )
                total += size
                if total > MAX_BUNDLE_BYTES:
                    raise CourseInstallError(
                        f"локальный резерв превышает допустимый суммарный размер {MAX_BUNDLE_BYTES} байт; ничего не изменено."
                    )
                by_name[name] = info
            missing_names = [entry.file for entry in entries if entry.file not in seen]
            if missing_names:
                raise CourseInstallError(
                    f"в локальном резерве не хватает {len(missing_names)} из {len(entries)} ноутбуков: "
                    + ", ".join(missing_names) + "; ничего не изменено."
                )
            for entry in entries:
                info = by_name[entry.file]
                try:
                    with zf.open(info, "r") as member:
                        data = member.read(MAX_NOTEBOOK_BYTES + 1)
                except (zipfile.BadZipFile, zlib.error, RuntimeError, OSError, ValueError, EOFError) as exc:
                    raise CourseInstallError(
                        f"не удалось прочитать «{entry.file}» из локального резерва: {exc}; ничего не изменено."
                    ) from None
                if len(data) > MAX_NOTEBOOK_BYTES or len(data) != info.file_size:
                    raise CourseInstallError(
                        f"размер файла «{entry.file}» в локальном резерве не совпадает с заявленным; ничего не изменено."
                    )
                expected_sha = (github_hashes or {}).get(entry.file)
                if not isinstance(expected_sha, str) or not SHA_RE.fullmatch(expected_sha.lower()):
                    raise CourseInstallError(
                        f"для «{entry.file}» нет закреплённого GitHub-совместимого SHA-256; "
                        "локальный резерв не установлен, ничего не изменено."
                    )
                digest = sha256_bytes(data)
                if digest != expected_sha.lower():
                    raise CourseInstallError(
                        f"SHA-256 файла «{entry.file}» в локальном резерве не совпадает с проверенной "
                        f"GitHub-совместимой версией (получено {digest[:12]}…); ничего не изменено."
                    )
                try:
                    _validate_notebook_structure(
                        data, entry.cells_published, forbid_outputs=True
                    )
                except CourseInstallError as exc:
                    raise CourseInstallError(
                        f"файл «{entry.file}» в локальном резерве не прошёл проверку структуры: {exc}; "
                        "ничего не изменено."
                    ) from None
                contents[entry.file] = data
                kinds[entry.file] = "github"
    except CourseInstallError:
        raise
    except (zipfile.BadZipFile, zlib.error, OSError, ValueError) as exc:
        raise CourseInstallError(
            f"не удалось открыть локальный резерв «{archive.name}»: {exc}; ничего не изменено."
        ) from None
    return contents, kinds


def _check_originals_dir(target_dir: Path) -> Path:
    originals = Path(target_dir) / "github-originals"
    if os.path.lexists(originals):
        if _is_link_path(originals):
            raise CourseInstallError(
                f"папка «{originals}» является ссылкой или junction; GitHub-оригиналы не записываются."
            )
        try:
            st = os.lstat(originals)
        except OSError as exc:
            raise CourseInstallError(f"не удалось проверить папку «{originals}»: {exc}") from None
        if not stat.S_ISDIR(st.st_mode):
            raise CourseInstallError(
                f"путь «{originals}» существует, но это не папка; GitHub-оригиналы не записываются."
            )
    return originals


def _github_fetcher(install_fn: Callable[[str, Path, Path], None],
                    target_dir: Path, originals_dir: Path) -> Callable[[Entry, Path], None]:
    def fetch(entry: Entry, dest: Path) -> None:
        _check_originals_dir(target_dir)
        try:
            install_fn(entry.file, dest, originals_dir)
        except CourseInstallError:
            raise
        except (ValueError, OSError) as exc:
            raise CourseInstallError(f"не удалось получить GitHub-копию «{entry.file}»: {exc}") from None
        except Exception as exc:
            raise CourseInstallError(
                f"ошибка tools.course_github.install_github для «{entry.file}»: {exc}"
            ) from None
    return fetch


def run_check(entries: list[Entry], target_dir: Path,
              github_hashes: dict[str, str] | None = None) -> int:
    if github_hashes is None:
        github_hashes = github_hashes_for(entries, required=False)
    print(f"Проверка комплекта MSU (без сети и без записи): {target_dir}")
    inspection = inspect_target(entries, target_dir, github_hashes=github_hashes)
    if inspection.dir_problem:
        print(f"ОШИБКА: {inspection.dir_problem}")
        print("Файлы не изменялись. --check не использует сеть и не создаёт папки.")
        return 1
    if not inspection.dir_exists:
        print(f"Папка MSU ещё не создана: {target_dir}")
        print(f"Отсутствуют все {len(entries)} ноутбуков — это нормально до первого запуска установщика.")
        print("Запустите install-course.bat: будут скачаны только недостающие .ipynb.")
        return 1
    for entry in entries:
        kind = inspection.present.get(entry.file)
        if kind == "published":
            print(f"  [OK] {entry.file} — опубликованная версия, SHA-256 и структура верны")
        elif kind == "local":
            print(f"  [OK] {entry.file} — локальный исходник, SHA-256 и структура верны")
        elif kind == "github":
            print(f"  [OK] {entry.file} — GitHub-совместимая копия без авторских выводов, SHA-256 и структура верны")
        elif any(entry.file in problem for problem in inspection.problems):
            print(f"  [КОНФЛИКТ] {entry.file} — файл сохранён, требуется ручная проверка")
        else:
            print(f"  [НЕТ] {entry.file}")
    for problem in inspection.problems:
        print(f"  ! {problem}")
    print(f"  {_origin_summary(inspection.present)}")
    print(f"Итог: готово {len(inspection.present)} из {len(entries)}; не хватает {len(inspection.missing)}; "
          f"конфликтов {len(inspection.problems)}.")
    if inspection.missing:
        print("Запустите install-course.bat: он скачает только недостающие .ipynb, не заменяя существующие файлы.")
    if inspection.problems:
        print("Исправьте конфликт вручную (переименуйте/переместите лишний или неверный файл) и повторите --check.")
        print("Установщик ничего не удаляет и не перезаписывает; файлы сохранены.")
    if not inspection.missing and not inspection.problems:
        print("Проверка пройдена: все 15 ноутбуков на месте.")
        print("Для запуска или обновления перезапустите ML Studio: stop.bat, затем start.bat; обновите страницу браузера.")
        return 0
    return 1


def run_install(entries: list[Entry], target_dir: Path,
                fetcher: Callable[[Entry, Path], None] | None = None, *,
                source: str = "colab") -> int:
    if source == "bundled":
        return run_from_bundled(entries, target_dir)
    if source not in SOURCE_PRIMARY_KIND:
        print(f"Ошибка: неизвестный источник {source!r}.", file=sys.stderr)
        return 2
    expected_kind = SOURCE_PRIMARY_KIND[source]

    def progress(event: str, entry: Entry, index: int, total: int) -> None:
        if event == "before":
            print(f"[{index}/{total}] Скачиваю {entry.file} ...")
        elif event == "after":
            print(f"          проверено и установлено: {entry.file}")

    command = "install-course.bat --source github" if source == "github" else "install-course.bat"
    print(f"Установка курса MSU.AI: {target_dir}")
    if source == "github":
        print("Источник: GitHub (закреплённые ветки dev-2.3/dev-2.4; оригиналы — в MSU\\github-originals).")
    else:
        print("Источник: Colab (публичные файлы с сохранёнными выводами).")
    try:
        if source == "github":
            github_hashes = github_hashes_for(entries, required=True)
            validator = _validator_for_kinds(
                {entry.file: "github" for entry in entries},
                github_hashes,
            )
            github_fetcher = fetcher
            if github_fetcher is None:
                originals_dir = _check_originals_dir(target_dir)
                install_fn = _github_install_function()
                github_fetcher = _github_fetcher(install_fn, target_dir, originals_dir)
        else:
            github_hashes = github_hashes_for(entries, required=False)
            github_fetcher = fetcher
            validator = None
        result = install_entries(
            entries, target_dir, fetcher=github_fetcher, progress=progress,
            github_hashes=github_hashes, validator=validator,
            expected_kind=expected_kind, source_label=source,
        )
    except ConflictError as exc:
        print("Ошибка: найдены конфликты в папке MSU. Установка остановлена до загрузки; файлы не изменены:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        print(f"Переименуйте или переместите конфликтующие/лишние файлы вручную и запустите {command} снова. "
              "Для проверки без сети и записи используйте install-course.bat --check.", file=sys.stderr)
        return 1
    except CourseInstallError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        print("Уже проверенные файлы сохранены; установщик не заменяет существующие файлы. "
              "Для смены источника целиком сначала вручную сохраните текущую папку MSU вне ..\\MSU. "
              f"Устраните причину и запустите {command} повторно — он установит только недостающие .ipynb. "
              "Проверка без сети и записи: install-course.bat --check.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Ошибка доступа к файлам: {exc}", file=sys.stderr)
        print(f"Файлы не заменялись. Устраните причину и повторите {command}; уже проверенные файлы будут пропущены.",
              file=sys.stderr)
        return 1
    print(f"Готово: {result.total} из {len(entries)} ноутбуков проверены "
          f"(SHA-256, структура и число ячеек).")
    print(f"Уже было на месте: {result.already}; скачано сейчас: {len(result.downloaded)}.")
    if source == "github":
        print("Оригиналы GitHub (если скачивались) сохранены в MSU\\github-originals; "
              "совместимые копии — без готовых авторских выводов.")
    print("Скачивались только .ipynb (внутри есть код и встроенные изображения/выводы); "
          "код не выполнялся, внешние PDF, GIF, изображения, данные и видео не скачивались.")
    print("Перезапустите ML Studio: если сервер уже запущен, выполните stop.bat, затем start.bat и обновите страницу браузера.")
    print(f"Повторный запуск {command} безопасен: существующие файлы не заменяются, скачиваются только недостающие.")
    return 0


def run_from_folder(entries: list[Entry], target_dir: Path, source_dir: Path) -> int:
    source_dir = Path(source_dir)

    def progress(event: str, entry: Entry, index: int, total: int) -> None:
        if event == "before":
            print(f"[{index}/{total}] Копирую из папки: {entry.file} ...")
        elif event == "after":
            print(f"          проверено и установлено: {entry.file}")

    print(f"Установка курса MSU.AI из папки (офлайн): {source_dir}")
    try:
        github_hashes = github_hashes_for(entries, required=False)
        source = inspect_target(entries, source_dir, github_hashes=github_hashes)
        if source.dir_problem:
            raise CourseInstallError(f"папка-источник: {source.dir_problem}")
        if not source.dir_exists:
            raise CourseInstallError(
                f"папка-источник «{source_dir}» не найдена; нужен полный проверенный комплект из 15 ноутбуков."
            )
        if source.problems:
            raise CourseInstallError(
                "папка-источник не прошла проверку: " + "; ".join(source.problems)
            )
        if source.missing:
            names = ", ".join(entry.file for entry in source.missing)
            raise CourseInstallError(
                f"в папке-источнике не хватает {len(source.missing)} из {len(entries)} ноутбуков: {names}. "
                "Нужен полный проверенный комплект из 15 ноутбуков; ничего не скопировано."
            )
        validator = _validator_for_kinds(dict(source.present), github_hashes)
        result = install_entries(
            entries, target_dir, fetcher=_file_fetcher(source_dir), progress=progress,
            github_hashes=github_hashes, validator=validator,
        )
        final = inspect_target(entries, target_dir, github_hashes=github_hashes)
        if final.dir_problem or final.problems or final.missing:
            details = ([final.dir_problem] if final.dir_problem else []) + final.problems
            details += [f"отсутствует «{entry.file}»" for entry in final.missing]
            raise CourseInstallError("итоговая проверка не прошла: " + "; ".join(details))
    except ConflictError as exc:
        print("Ошибка: найдены конфликты в папке MSU. Установка остановлена до копирования; файлы не изменены:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        print("Переименуйте или переместите конфликтующие/лишние файлы вручную и повторите команду. "
              "Для проверки без сети и записи используйте install-course.bat --check.", file=sys.stderr)
        return 1
    except CourseInstallError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        print("Файлы в MSU не заменялись; уже проверенные файлы сохранены. "
              "Для смены источника целиком сначала вручную сохраните текущую папку MSU вне ..\\MSU. "
              "Проверка без сети и записи: install-course.bat --check.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Ошибка доступа к файлам: {exc}", file=sys.stderr)
        print("Файлы не заменялись. Устраните причину и повторите команду; уже проверенные файлы будут пропущены.",
              file=sys.stderr)
        return 1
    source_kinds = dict(source.present)
    discrepancies = [
        f"{name} ({final.present[name]} вместо {source_kinds[name]})"
        for name in sorted(final.present)
        if name in source_kinds and final.present[name] != source_kinds[name]
    ]
    if discrepancies:
        print(
            f"В MSU уже были файлы из других проверенных источников ({len(discrepancies)}); "
            "они сохранены и не заменены копией из папки: " + ", ".join(discrepancies)
        )
    print(f"  {_origin_summary(final.present)}")
    print(f"Готово: {result.total} из {len(entries)} ноутбуков проверены "
          f"(SHA-256, структура и число ячеек).")
    print(f"Уже было на месте: {result.already}; скопировано из папки: {len(result.downloaded)}.")
    print("Скопированы только проверенные .ipynb (внутри есть код и встроенные изображения/выводы); "
          "код не выполнялся; PDF, внешние изображения, наборы, модели и github-originals не копировались.")
    print("Папка-источник не изменялась. Перезапустите ML Studio: stop.bat, затем start.bat; обновите страницу браузера.")
    print("Повторный запуск безопасен: существующие файлы не заменяются, копируются только недостающие.")
    return 0


def run_from_bundled(entries: list[Entry], target_dir: Path) -> int:
    """Install missing notebooks offline from the repository reserve archive."""
    def progress(event: str, entry: Entry, index: int, total: int) -> None:
        if event == "before":
            print(f"[{index}/{total}] Копирую из локального резерва: {entry.file} ...")
        elif event == "after":
            print(f"          проверено и установлено: {entry.file}")

    relative_archive = BUNDLED_ARCHIVE.relative_to(ROOT).as_posix()
    print(f"Установка курса MSU.AI из локального резерва (офлайн): {relative_archive}")
    try:
        github_hashes = github_hashes_for(entries, required=True)
        contents, source_kinds = _load_bundled_archive(entries, github_hashes)
        validator = _validator_for_kinds(source_kinds, github_hashes)

        def fetch(entry: Entry, dest: Path) -> None:
            try:
                dest.write_bytes(contents[entry.file])
            except OSError as exc:
                raise CourseInstallError(
                    f"не удалось скопировать «{entry.file}» из локального резерва: {exc}"
                ) from None

        result = install_entries(
            entries, target_dir, fetcher=fetch, progress=progress,
            github_hashes=github_hashes, validator=validator,
        )
        final = inspect_target(entries, target_dir, github_hashes=github_hashes)
        if final.dir_problem or final.problems or final.missing:
            details = ([final.dir_problem] if final.dir_problem else []) + final.problems
            details += [f"отсутствует «{entry.file}»" for entry in final.missing]
            raise CourseInstallError("итоговая проверка не прошла: " + "; ".join(details))
    except ConflictError as exc:
        print("Ошибка: найдены конфликты в папке MSU. Установка остановлена до копирования; файлы не изменены:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        print("Переименуйте или переместите конфликтующие/лишние файлы вручную и повторите "
              "install-course.bat --source bundled. Для проверки без сети и записи используйте "
              "install-course.bat --check.", file=sys.stderr)
        return 1
    except CourseInstallError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        print("Файлы в MSU не заменялись; уже проверенные файлы сохранены. "
              "Для смены источника целиком сначала вручную сохраните текущую папку MSU вне ..\\MSU. "
              "Проверка без сети и записи: install-course.bat --check.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Ошибка доступа к файлам: {exc}", file=sys.stderr)
        print("Файлы не заменялись. Устраните причину и повторите install-course.bat --source bundled; "
              "уже проверенные файлы будут пропущены.", file=sys.stderr)
        return 1
    discrepancies = [
        f"{name} ({final.present[name]} вместо {source_kinds[name]})"
        for name in sorted(final.present)
        if name in source_kinds and final.present[name] != source_kinds[name]
    ]
    if discrepancies:
        print(
            f"В MSU уже были файлы из других проверенных источников ({len(discrepancies)}); "
            "они сохранены и не заменены копией из локального резерва: " + ", ".join(discrepancies)
        )
    print(f"  {_origin_summary(final.present)}")
    print(f"Готово: {result.total} из {len(entries)} ноутбуков проверены "
          f"(SHA-256, структура и число ячеек).")
    print(f"Уже было на месте: {result.already}; скопировано из локального резерва: {len(result.downloaded)}.")
    print("Сеть не использовалась; скопированы только проверенные .ipynb из архива. "
          "Код не выполнялся; PDF, внешние изображения, наборы, модели и github-originals не копировались.")
    print("Архив резерва не изменялся. Перезапустите ML Studio: stop.bat, затем start.bat; обновите страницу браузера.")
    print("Повторный запуск безопасен: существующие файлы не заменяются, копируются только недостающие.")
    return 0


def _normalized_abs(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve(strict=False)))


def _is_within(child: str, parent: str) -> bool:
    prefix = parent.rstrip("\\/") + os.sep
    return child.startswith(prefix)


def _prepare_backup_dir(target_dir: Path, backup_dir: Path) -> None:
    try:
        target_norm = _normalized_abs(target_dir)
        backup_norm = _normalized_abs(backup_dir)
    except (OSError, RuntimeError) as exc:
        raise CourseInstallError(
            f"не удалось проверить пути MSU и резервной копии: {exc}; ничего не изменено."
        ) from None
    if (backup_norm == target_norm or _is_within(backup_norm, target_norm)
            or _is_within(target_norm, backup_norm)):
        raise CourseInstallError(
            "папка резервной копии должна быть отдельной и не совпадать с папкой MSU или быть вложенной в неё; "
            "ничего не изменено."
        )
    if os.path.lexists(backup_dir):
        if _is_link_path(backup_dir):
            raise CourseInstallError(
                "папка резервной копии является ссылкой или junction; ничего не изменено."
            )
        try:
            st = os.lstat(backup_dir)
        except OSError as exc:
            raise CourseInstallError(f"не удалось проверить папку резервной копии: {exc}") from None
        if not stat.S_ISDIR(st.st_mode):
            raise CourseInstallError(
                "путь резервной копии существует, но это не папка; ничего не изменено."
            )
        try:
            with os.scandir(backup_dir) as scan:
                non_empty = next(scan, None) is not None
        except OSError as exc:
            raise CourseInstallError(f"не удалось прочитать папку резервной копии: {exc}") from None
        if non_empty:
            raise CourseInstallError(
                "папка резервной копии должна быть пустой или новой; существующие файлы не изменены."
            )
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise CourseInstallError(
            "папка резервной копии появилась во время запуска; повторите команду, файлы не перезаписывались."
        ) from None
    except OSError as exc:
        raise CourseInstallError(f"не удалось создать папку резервной копии «{backup_dir}»: {exc}") from None


def run_backup(entries: list[Entry], target_dir: Path, backup_dir: Path) -> int:
    backup_dir = Path(backup_dir)
    print(f"Резервная копия ноутбуков курса: {backup_dir}")
    try:
        github_hashes = github_hashes_for(entries, required=False)
        inspection = inspect_target(entries, target_dir, github_hashes=github_hashes)
        if inspection.dir_problem:
            raise CourseInstallError(inspection.dir_problem)
        if not inspection.dir_exists:
            raise CourseInstallError(
                f"папка установленного курса «{target_dir}» не найдена; сначала установите курс."
            )
        if inspection.problems:
            raise ConflictError(inspection.problems)
        if inspection.missing:
            names = ", ".join(entry.file for entry in inspection.missing)
            raise CourseInstallError(
                f"установленный курс неполный: отсутствуют {len(inspection.missing)} из {len(entries)} ноутбуков: "
                f"{names}. Нужен полный проверенный комплект из 15 ноутбуков."
            )
        _prepare_backup_dir(target_dir, backup_dir)
        validator = _validator_for_kinds(dict(inspection.present), github_hashes)
        fetcher = _file_fetcher(target_dir)
        for entry in entries:
            install_entry(entry, backup_dir, fetcher=fetcher, validator=validator)
        final = inspect_target(entries, backup_dir, github_hashes=github_hashes)
        if final.dir_problem or final.problems or final.missing:
            details = ([final.dir_problem] if final.dir_problem else []) + final.problems
            details += [f"отсутствует «{entry.file}»" for entry in final.missing]
            raise CourseInstallError("итоговая проверка резервной копии не прошла: " + "; ".join(details))
    except ConflictError as exc:
        print("Ошибка: найдены конфликты в папке MSU. Резервное копирование остановлено; файлы не изменены:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        print("Исправьте конфликт вручную и повторите команду; исходные файлы не изменяются.", file=sys.stderr)
        return 1
    except CourseInstallError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        print("Резервная копия создаётся только в отдельной пустой или новой папке; существующие файлы не перезаписываются.",
              file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Ошибка доступа к файлам: {exc}", file=sys.stderr)
        print("Существующие файлы не перезаписывались. Устраните причину и повторите команду.", file=sys.stderr)
        return 1
    print(f"Готово: сохранено {len(entries)} из {len(entries)} ноутбуков установленного курса "
          "(байты исходных файлов, включая встроенные выводы при наличии).")
    print("PDF, внешние изображения, наборы данных, модели и github-originals не копировались.")
    print("Файлы установленного курса не изменялись; перезапуск ML Studio не требуется.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="install-course.bat",
        description=(
            "Установка 15 ноутбуков курса MSU.AI в папку MSU рядом с MLStudio. "
            "Выберите один источник: Colab (по умолчанию), GitHub, локальный резерв bundled или проверенную папку. "
            "Существующие файлы не заменяются."
        ),
        epilog=(
            "Примеры:\n"
            "  install-course.bat                               Colab: проверить комплект и скачать недостающие .ipynb\n"
            "  install-course.bat --source colab                то же явно\n"
            "  install-course.bat --source github               GitHub dev-2.3/dev-2.4; оригиналы в MSU\\github-originals\n"
            "  install-course.bat --source bundled              офлайн из локального резерва без сети\n"
            "  install-course.bat --from-folder \"D:\\Backup\\MSU\"  офлайн из полного проверенного комплекта\n"
            "  install-course.bat --check                       проверить без сети и записи (все источники и смеси)\n"
            "  install-course.bat --backup \"D:\\Backup\\MSU\"     экспортировать только 15 ноутбуков в пустую/новую папку\n\n"
            "Команды --check, --from-folder и --backup взаимоисключающие; --source не сочетается с ними.\n"
            "Сокращения имён параметров и повторное указание одного параметра запрещены; пути не должны быть пустыми.\n"
            "Папка назначения установки фиксирована: <папка MLStudio>\\..\\MSU; для --backup укажите отдельную папку вне MSU.\n"
            "Существующие файлы, символические ссылки и junction не заменяются. "
            "При ошибке уже проверенные файлы сохраняются: устраните причину и запустите команду повторно.\n"
            "При смене источника целиком автопереключения нет: сначала вручную сохраните текущую папку MSU вне ..\\MSU.\n"
            "Скачиваются только .ipynb (код внутри не выполняется); внешние PDF, изображения и данные не скачиваются.\n"
            "После установки или обновления перезапустите ML Studio: stop.bat, затем start.bat; обновите страницу браузера."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--source",
        choices=("colab", "github", "bundled"),
        type=str.lower,
        metavar="{colab,github,bundled}",
        help="источник установки: colab (по умолчанию, публичные файлы с выводами), github (закреплённые ветки, без готовых выводов) или bundled (офлайн-резерв из course-reserve/notebooks)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check",
        action="store_true",
        help="только проверить состав/SHA-256/структуру без сети и без записи (принимает все источники и смеси)",
    )
    group.add_argument(
        "--from-folder",
        metavar="ПАПКА",
        help="офлайн установить недостающие ноутбуки из полного проверенного комплекта в указанной папке",
    )
    group.add_argument(
        "--backup",
        metavar="ПАПКА",
        help="офлайн экспортировать только 15 ноутбуков установленного курса в отдельную пустую или новую папку",
    )
    return parser


def _validate_raw_args(raw_argv: list[str], parser: argparse.ArgumentParser) -> None:
    for option in ("--source", "--check", "--from-folder", "--backup"):
        count = sum(
            1 for token in raw_argv
            if token == option or token.startswith(option + "=")
        )
        if count > 1:
            parser.error(f"{option} можно указать только один раз")
    for option in ("--from-folder", "--backup"):
        for token in raw_argv:
            if token.startswith(option + "=") and not token[len(option) + 1:].strip():
                parser.error(f"{option}: путь не должен быть пустым")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    _validate_raw_args(raw_argv, parser)
    args = parser.parse_args(raw_argv)
    if args.from_folder is not None and not args.from_folder.strip():
        parser.error("--from-folder: путь не должен быть пустым")
    if args.backup is not None and not args.backup.strip():
        parser.error("--backup: путь не должен быть пустым")
    if args.source is not None and (args.check or args.from_folder is not None or args.backup is not None):
        parser.error("--source нельзя использовать вместе с --check, --from-folder или --backup")
    if sys.version_info < (3, 12):
        print("Ошибка: требуется Python 3.12 или новее.", file=sys.stderr)
        return 2
    try:
        entries = load_manifest(MANIFEST_PATH)
    except CourseInstallError as exc:
        print(f"Ошибка манифеста: {exc}", file=sys.stderr)
        return 2
    if args.check:
        return run_check(entries, TARGET_DIR)
    if args.from_folder is not None:
        return run_from_folder(entries, TARGET_DIR, Path(args.from_folder))
    if args.backup is not None:
        return run_backup(entries, TARGET_DIR, Path(args.backup))
    return run_install(entries, TARGET_DIR, source=args.source or "colab")


if __name__ == "__main__":
    raise SystemExit(main())
