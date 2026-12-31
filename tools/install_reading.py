"""Установка готовых локальных ZIP с иллюстрациями лекций для чтения.

Без --install выполняется только предварительная проверка (без записи).
Доверенный индекс reading_packages.json лежит рядом с этим файлом; индекс из
выбранной папки и ссылки/код из архивов никогда не используются.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from backend import course_images
from tools import course_github

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "storage" / "course" / "images"
MANIFEST = ROOT / "storage" / "course" / "sources.json"
INDEX = Path(__file__).resolve().with_name("reading_packages.json")
BUNDLE = ROOT / "course-reserve" / "notebooks" / "msu-ai-course-bundled.zip"
GITHUB_INDEX = ROOT / "tools" / "course_github.json"

LECTURES = tuple(f"L{i:02d}" for i in range(1, 16))
LECTURE_FIELDS = frozenset({"cells", "occurrences", "local_file"})
ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
MOMENTUM_NAME = "problem_of_big_momentum_value.gif"
BEALE_URL = (
    "https://storage.ghost.io/c/bd/89/bd89d480-b8e0-47e6-8bae-dcb0d061b8d7/"
    "content/images/2016/09/contours_evaluation_optimizers.gif"
)
URL_RE = re.compile(
    r"(?:https://edunet\.kea\.su/repo/[\w./-]+)|(?:" + re.escape(BEALE_URL) + r")"
)
HEX64 = re.compile(r"[0-9a-f]{64}")
LOCAL_FILE_RE = re.compile(r"L(?:0[1-9]|1[0-5])/[0-9a-f]{64}\.(?:png|jpg|jpeg|webp|gif)")
MAX_INDEX_BYTES = 1024 * 1024
MAX_SOURCES_BYTES = 8 * 1024 * 1024
MAX_BUNDLE_BYTES = 128 * 1024 * 1024
MAX_NOTEBOOK_BYTES = 64 * 1024 * 1024
TEMP_PREFIX = ".reading-"


class ReadingError(RuntimeError):
    """Ожидаемая ошибка проверки или установки."""


@dataclass(frozen=True)
class Package:
    lecture: str
    sources: dict
    images: dict[str, bytes]


@dataclass(frozen=True)
class Plan:
    packages: list[Package]
    new_images: dict[str, tuple[bytes, str, int]]
    reused_images: int
    merged_manifest: dict
    manifest_changed: bool
    original_manifest: bytes | None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_link_path(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return True
    checker = getattr(path, "is_junction", None)
    if checker is not None:
        try:
            if checker():
                return True
        except OSError:
            pass
    return False


def _regular_stat(path: Path):
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if _is_link_path(path) or not stat.S_ISREG(st.st_mode):
        return None
    return st


def _target_base(path: Path) -> tuple[Path, Path]:
    try:
        return ROOT, path.relative_to(ROOT)
    except ValueError:
        anchor = Path(path.anchor or os.sep)
        return anchor, path.relative_to(anchor)


def _check_chain(path: Path, label: str) -> None:
    base, relative = _target_base(path)
    current = base
    if os.path.lexists(current) and _is_link_path(current):
        raise ReadingError(f"{label}: «{current}» является ссылкой или junction; запись запрещена.")
    for part in relative.parts:
        current = current / part
        if not os.path.lexists(current):
            break
        if _is_link_path(current):
            raise ReadingError(f"{label}: «{current}» является ссылкой или junction; запись запрещена.")
        if current != path and not current.is_dir():
            raise ReadingError(f"{label}: компонент пути «{current}» не является папкой.")


def _check_dir_or_absent(path: Path, label: str) -> None:
    _check_chain(path, label)
    if os.path.lexists(path) and (_is_link_path(path) or not path.is_dir()):
        raise ReadingError(f"{label}: «{path}» существует, но это не обычная папка.")


def _ensure_dir(path: Path, label: str) -> list[Path]:
    _check_dir_or_absent(path, label)
    base, relative = _target_base(path)
    current = base
    created: list[Path] = []
    for part in relative.parts:
        current = current / part
        if os.path.lexists(current):
            if _is_link_path(current) or not current.is_dir():
                raise ReadingError(f"{label}: «{current}» не является обычной папкой.")
            continue
        current.mkdir()
        if _is_link_path(current) or not current.is_dir():
            raise ReadingError(f"{label}: не удалось безопасно создать папку «{current}».")
        created.append(current)
    return created


def _allowed_url(url: object) -> bool:
    if not isinstance(url, str) or not URL_RE.fullmatch(url):
        return False
    if url == BEALE_URL:
        return True
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.netloc != "edunet.kea.su"
            or parts.query or parts.fragment):
        return False
    segments = parts.path.split("/")[1:]
    return bool(segments) and all(part not in (".", "..") for part in segments)


def _expected_filename(url: str) -> str:
    path = urlsplit(url).path
    extension = ".png" if Path(path).name == MOMENTUM_NAME else Path(path).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ReadingError(f"недопустимое расширение файла для URL {url!r}.")
    return hashlib.sha256(url.encode("utf-8")).hexdigest() + extension


def _valid_sha(value: object) -> bool:
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def _valid_pos_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _load_index() -> dict:
    if _regular_stat(INDEX) is None:
        if os.path.lexists(INDEX):
            raise ReadingError(f"Доверенный индекс «{INDEX}» не является обычным файлом.")
        raise ReadingError(
            f"Не найден доверенный индекс «{INDEX}». Он должен быть подготовлен отдельно рядом с tools."
        )
    try:
        raw = INDEX.read_bytes()
    except OSError as exc:
        raise ReadingError(f"Не удалось прочитать доверенный индекс «{INDEX}»: {exc}") from None
    if len(raw) > MAX_INDEX_BYTES:
        raise ReadingError(f"Доверенный индекс «{INDEX}» слишком большой.")
    try:
        index = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReadingError(f"Доверенный индекс «{INDEX}» повреждён: {exc}") from None
    if not isinstance(index, dict) or index.get("schema") != 1 or isinstance(index.get("schema"), bool):
        raise ReadingError("Доверенный индекс: ожидается объект со schema = 1.")
    lectures = index.get("lectures")
    if not isinstance(lectures, dict) or not lectures:
        raise ReadingError("Доверенный индекс: отсутствует непустой объект lectures.")
    for lecture, spec in lectures.items():
        if lecture not in LECTURES or not isinstance(spec, dict):
            raise ReadingError(f"Доверенный индекс: недопустимая лекция или запись {lecture!r}.")
        if not _valid_pos_int(spec.get("bytes")):
            raise ReadingError(f"Доверенный индекс: некорректный bytes для {lecture}.")
        if not _valid_sha(spec.get("sha256")):
            raise ReadingError(f"Доверенный индекс: некорректный sha256 для {lecture}.")
        if not _valid_pos_int(spec.get("images")):
            raise ReadingError(f"Доверенный индекс: некорректный images для {lecture}.")
    return lectures


def _select_lectures(index: dict, requested: list[str] | None, all_flag: bool) -> list[str]:
    if all_flag and requested:
        raise ReadingError("Нельзя одновременно указывать --all и --lectures.")
    if all_flag:
        selected = list(LECTURES)
    elif requested:
        selected = []
        for lecture in requested:
            if lecture not in LECTURES:
                raise ReadingError(f"Неизвестная лекция «{lecture}»; допустимы L01–L15.")
            if lecture not in selected:
                selected.append(lecture)
    else:
        raise ReadingError("Укажите --lectures L01 L07 … или --all.")
    missing = [lecture for lecture in selected if lecture not in index]
    if missing:
        raise ReadingError(f"В доверенном индексе отсутствуют лекции: {', '.join(missing)}.")
    return selected


def _validate_source_entry(lecture: str, url: str, entry: object) -> dict:
    if not _allowed_url(url):
        raise ReadingError(f"{lecture}: URL вне формата course_images: {url!r}.")
    if not isinstance(entry, dict):
        raise ReadingError(f"{lecture}: запись sources.json для {url} должна быть объектом.")
    expected_file = _expected_filename(url)
    if entry.get("file") != expected_file:
        raise ReadingError(
            f"{lecture}: поле file для {url} не совпадает с sha256(url)+расширение "
            f"({entry.get('file')!r} вместо {expected_file!r})."
        )
    expected_local = f"{lecture}/{expected_file}"
    if entry.get("local_file") != expected_local:
        raise ReadingError(
            f"{lecture}: поле local_file для {url} должно быть {expected_local!r}."
        )
    if not _valid_sha(entry.get("sha256")):
        raise ReadingError(f"{lecture}: некорректный sha256 для {url}.")
    if not _valid_pos_int(entry.get("bytes")):
        raise ReadingError(f"{lecture}: некорректный bytes для {url}.")
    if not isinstance(entry.get("adapted"), bool):
        raise ReadingError(f"{lecture}: поле adapted для {url} должно быть логическим.")
    cells = entry.get("cells")
    if (not isinstance(cells, list)
            or any(not isinstance(cell, int) or isinstance(cell, bool) or cell < 0 for cell in cells)):
        raise ReadingError(f"{lecture}: некорректный список cells для {url}.")
    if not _valid_pos_int(entry.get("occurrences")):
        raise ReadingError(f"{lecture}: некорректный occurrences для {url}.")
    if "page" in entry and not _valid_pos_int(entry["page"]):
        raise ReadingError(f"{lecture}: некорректный page для {url}.")
    if "reference" in entry and entry["reference"] is not None and not isinstance(entry["reference"], str):
        raise ReadingError(f"{lecture}: некорректный reference для {url}.")
    return entry


def _trusted_lecture_urls() -> dict[str, list[str]]:
    """URL иллюстраций по доверенным ноутбукам встроенного ZIP (без сети)."""
    if _is_link_path(BUNDLE) or _regular_stat(BUNDLE) is None:
        raise ReadingError(f"Доверенный комплект ноутбуков «{BUNDLE}» не найден или является ссылкой.")
    st = _regular_stat(BUNDLE)
    if st.st_size <= 0 or st.st_size > MAX_BUNDLE_BYTES:
        raise ReadingError(f"Доверенный комплект ноутбуков «{BUNDLE}» имеет недопустимый размер.")
    try:
        manifest = course_github._load_manifest(GITHUB_INDEX)
    except (course_github.CourseGitHubError, OSError, ValueError) as exc:
        raise ReadingError(f"Доверенный индекс ноутбуков «{GITHUB_INDEX}» некорректен: {exc}") from None
    try:
        archive = BUNDLE.read_bytes()
    except OSError as exc:
        raise ReadingError(f"Не удалось прочитать доверенный комплект «{BUNDLE}»: {exc}") from None
    if len(archive) != st.st_size:
        raise ReadingError("Доверенный комплект ноутбуков изменился во время чтения.")
    specs = {entry["file"]: entry for entry in manifest["files"]}
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or set(names) != set(specs):
                raise ReadingError("Состав доверенного ZIP ноутбуков не совпадает с course_github.json.")
            urls_by_lecture: dict[str, list[str]] = {}
            for info in infos:
                spec = specs[info.filename]
                if info.is_dir() or info.flag_bits & 0x1:
                    raise ReadingError(f"Недопустимый член доверенного ZIP: {info.filename!r}.")
                size = info.file_size
                if size <= 0 or size > MAX_NOTEBOOK_BYTES:
                    raise ReadingError(f"Недопустимый размер ноутбука {info.filename!r}.")
                with zf.open(info, "r") as stream:
                    raw = stream.read(size + 1)
                if (len(raw) != size or len(raw) != spec["final_bytes"]
                        or _sha256(raw) != spec["final_sha256"]):
                    raise ReadingError(f"SHA-256 или размер доверенного ноутбука {info.filename!r} не совпали.")
                try:
                    notebook = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ReadingError(f"Доверенный ноутбук {info.filename!r} повреждён: {exc}") from None
                cells = notebook.get("cells") if isinstance(notebook, dict) else None
                if not isinstance(cells, list) or len(cells) != spec["cells"]:
                    raise ReadingError(f"Число ячеек доверенного ноутбука {info.filename!r} не совпало.")
                lecture = info.filename[:3]
                if lecture not in LECTURES or lecture in urls_by_lecture:
                    raise ReadingError(f"Доверенный комплект содержит неверную лекцию {info.filename!r}.")
                found: set[str] = set()
                for cell in cells:
                    if not isinstance(cell, dict) or cell.get("cell_type") != "markdown":
                        continue
                    source = cell.get("source", "")
                    text = "".join(source) if isinstance(source, list) else source
                    if isinstance(text, str):
                        found.update(course_images.IMAGE.findall(text))
                urls_by_lecture[lecture] = sorted(found)
            if set(urls_by_lecture) != set(LECTURES):
                raise ReadingError("Доверенный комплект ноутбуков неполон.")
            return urls_by_lecture
    except (zipfile.BadZipFile, RuntimeError, OSError, ValueError) as exc:
        if isinstance(exc, ReadingError):
            raise
        raise ReadingError(f"Не удалось прочитать доверенный ZIP ноутбуков: {exc}") from None


def _validate_sources(lecture: str, raw: bytes, expected_images: int) -> dict:
    try:
        sources = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReadingError(f"{lecture}: illustrations.sources.json повреждён: {exc}") from None
    if not isinstance(sources, dict):
        raise ReadingError(f"{lecture}: illustrations.sources.json должен быть объектом.")
    if len(sources) != expected_images:
        raise ReadingError(
            f"{lecture}: в illustrations.sources.json {len(sources)} записей вместо {expected_images}."
        )
    for url, entry in sources.items():
        _validate_source_entry(lecture, url, entry)
    return sources


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, label: str) -> bytes:
    if info.file_size < 0 or info.file_size > limit:
        raise ReadingError(f"{label}: недопустимый размер члена ZIP {info.filename!r}.")
    if info.compress_type != zipfile.ZIP_STORED or info.compress_size != info.file_size:
        raise ReadingError(f"{label}: член {info.filename!r} должен быть ZIP_STORED без сжатия.")
    if info.flag_bits & 0x1:
        raise ReadingError(f"{label}: зашифрованный член ZIP {info.filename!r} запрещён.")
    mode = (info.external_attr >> 16) & 0o170000
    if mode == stat.S_IFLNK:
        raise ReadingError(f"{label}: символическая ссылка внутри ZIP {info.filename!r} запрещена.")
    try:
        data = zf.read(info)
    except (zipfile.BadZipFile, RuntimeError, OSError, ValueError) as exc:
        raise ReadingError(f"{label}: не удалось прочитать член {info.filename!r}: {exc}") from None
    if len(data) != info.file_size:
        raise ReadingError(f"{label}: размер члена {info.filename!r} не совпал с ZIP-заголовком.")
    return data


def _load_package(lecture: str, spec: dict, zip_path: Path) -> Package:
    st = _regular_stat(zip_path)
    if st is None:
        if os.path.lexists(zip_path):
            raise ReadingError(f"{lecture}: «{zip_path}» является ссылкой, junction или не обычным файлом.")
        raise ReadingError(f"{lecture}: не найден ZIP «{zip_path}».")
    if st.st_size != spec["bytes"]:
        raise ReadingError(
            f"{lecture}: размер ZIP {st.st_size} байт не совпадает с индексом ({spec['bytes']})."
        )
    try:
        with zip_path.open("rb") as stream:
            archive = stream.read(spec["bytes"] + 1)
    except OSError as exc:
        raise ReadingError(f"{lecture}: не удалось прочитать ZIP «{zip_path}»: {exc}") from None
    if len(archive) != spec["bytes"]:
        raise ReadingError(
            f"{lecture}: размер ZIP {len(archive)} байт не совпадает с индексом ({spec['bytes']})."
        )
    if _sha256(archive) != spec["sha256"]:
        raise ReadingError(f"{lecture}: SHA-256 ZIP не совпадает с доверенным индексом.")
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ReadingError(f"{lecture}: ZIP содержит повторяющиеся имена членов.")
            for info in infos:
                name = info.filename
                if (info.is_dir() or name.endswith("/") or "\\" in name or name.startswith("/")
                        or not name.startswith(lecture + "/")
                        or any(part in ("", ".", "..") for part in name.split("/"))):
                    raise ReadingError(f"{lecture}: недопустимое имя члена ZIP {name!r}.")
                if info.compress_type != zipfile.ZIP_STORED:
                    raise ReadingError(f"{lecture}: ZIP должен быть ZIP_STORED ({name!r}).")
                if info.compress_size != info.file_size or info.flag_bits & 0x1:
                    raise ReadingError(f"{lecture}: недопустимый член ZIP {name!r}.")
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise ReadingError(f"{lecture}: ссылка внутри ZIP {name!r} запрещена.")
            manifest_name = f"{lecture}/illustrations.sources.json"
            by_name = {info.filename: info for info in infos}
            if manifest_name not in by_name:
                raise ReadingError(f"{lecture}: в ZIP нет {manifest_name}.")
            raw_sources = _read_member(zf, by_name[manifest_name], MAX_SOURCES_BYTES, lecture)
            sources = _validate_sources(lecture, raw_sources, spec["images"])
            expected_names = {manifest_name} | {f"{lecture}/{entry['file']}" for entry in sources.values()}
            if set(names) != expected_names:
                extra = sorted(set(names) - expected_names)
                missing = sorted(expected_names - set(names))
                raise ReadingError(
                    f"{lecture}: состав ZIP не совпадает с sources.json"
                    + (f"; лишние: {extra[:3]}" if extra else "")
                    + (f"; нет: {missing[:3]}" if missing else "") + "."
                )
            images: dict[str, bytes] = {}
            for url, entry in sources.items():
                filename = entry["file"]
                data = _read_member(zf, by_name[f"{lecture}/{filename}"], entry["bytes"], lecture)
                if len(data) != entry["bytes"] or _sha256(data) != entry["sha256"]:
                    raise ReadingError(f"{lecture}: SHA-256 или размер файла {filename} не совпал с sources.json.")
                images[filename] = data
            return Package(lecture, sources, images)
    except zipfile.BadZipFile as exc:
        raise ReadingError(f"{lecture}: ZIP повреждён: {exc}") from None


def _read_manifest(required: bool) -> tuple[dict, bytes | None]:
    if _regular_stat(MANIFEST) is None:
        if os.path.lexists(MANIFEST):
            raise ReadingError(f"sources.json «{MANIFEST}» является ссылкой, junction или не обычным файлом.")
        if required:
            raise ReadingError(f"Не найден установленный {MANIFEST}.")
        return {}, None
    try:
        raw = MANIFEST.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReadingError(f"Файл {MANIFEST} повреждён и не будет изменён: {exc}") from None
    if not isinstance(data, dict):
        raise ReadingError(f"Файл {MANIFEST} должен содержать объект; он не будет изменён.")
    for url, entry in data.items():
        if not _allowed_url(url) or not isinstance(entry, dict):
            raise ReadingError(f"Файл {MANIFEST} содержит некорректную запись; он не будет изменён.")
        if "file" in entry:
            filename = entry["file"]
            if (not isinstance(filename, str) or "/" in filename or "\\" in filename
                    or filename in (".", "..") or Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS):
                raise ReadingError(f"Файл {MANIFEST} содержит некорректное file; он не будет изменён.")
        if "sha256" in entry and not _valid_sha(entry["sha256"]):
            raise ReadingError(f"Файл {MANIFEST} содержит некорректный sha256; он не будет изменён.")
        if "bytes" in entry and not _valid_pos_int(entry["bytes"]):
            raise ReadingError(f"Файл {MANIFEST} содержит некорректный bytes; он не будет изменён.")
        if "local_file" in entry:
            local = entry["local_file"]
            if not isinstance(local, str) or not LOCAL_FILE_RE.fullmatch(local):
                raise ReadingError(f"Файл {MANIFEST} содержит некорректный local_file; он не будет изменён.")
        if "adapted" in entry and not isinstance(entry["adapted"], bool):
            raise ReadingError(f"Файл {MANIFEST} содержит некорректный adapted; он не будет изменён.")
        if "page" in entry and not _valid_pos_int(entry["page"]):
            raise ReadingError(f"Файл {MANIFEST} содержит некорректный page; он не будет изменён.")
        if "reference" in entry and entry["reference"] is not None and not isinstance(entry["reference"], str):
            raise ReadingError(f"Файл {MANIFEST} содержит некорректный reference; он не будет изменён.")
    return data, raw


def _lecture_from_local(entry: dict) -> str | None:
    local = entry.get("local_file")
    return local.split("/", 1)[0] if isinstance(local, str) and LOCAL_FILE_RE.fullmatch(local) else None


def _merge_entry(url: str, existing: dict, incoming: dict) -> dict:
    if existing == incoming:
        return existing
    for key in ("file", "sha256", "bytes"):
        if key in existing and key in incoming and existing[key] != incoming[key]:
            raise ReadingError(
                f"Конфликт sources.json для {url}: поле {key} уже сохранено как "
                f"{existing[key]!r}, а пакет содержит {incoming[key]!r}."
            )
    shared_logo = (
        _lecture_from_local(existing) is not None
        and _lecture_from_local(incoming) is not None
        and _lecture_from_local(existing) != _lecture_from_local(incoming)
        and existing.get("file") == incoming.get("file")
        and existing.get("sha256") == incoming.get("sha256")
    )
    merged = dict(existing)
    if shared_logo:
        # Общий логотип из двух разных лекций: убираем только лекционные поля,
        # все пользовательские сведения сохраняем как есть.
        for key in LECTURE_FIELDS:
            merged.pop(key, None)
    for key, value in incoming.items():
        if key not in LECTURE_FIELDS and key not in merged:
            merged[key] = value
    return merged


def _build_plan(packages: list[Package]) -> Plan:
    _check_dir_or_absent(CACHE, "Папка изображений")
    _check_chain(MANIFEST, "Файл sources.json")
    existing, original = _read_manifest(required=False)
    merged = dict(existing)
    new_images: dict[str, tuple[bytes, str, int]] = {}
    decided: dict[str, tuple[str, str, int]] = {}
    for package in packages:
        for url, entry in package.sources.items():
            filename = entry["file"]
            blob = package.images[filename]
            sha, size = entry["sha256"], entry["bytes"]
            if filename in decided:
                kind, old_sha, old_size = decided[filename]
                if old_sha != sha or old_size != size:
                    raise ReadingError(f"Конфликт пакетов для файла {filename}.")
            else:
                dest = CACHE / filename
                if _is_link_path(dest):
                    raise ReadingError(f"Конфликт: «{dest}» является ссылкой или junction.")
                st = _regular_stat(dest)
                if st is not None:
                    if st.st_size != size or _sha256(dest.read_bytes()) != sha:
                        raise ReadingError(f"Конфликт: существующий файл «{filename}» отличается по SHA-256 или размеру.")
                    decided[filename] = ("reused", sha, size)
                elif os.path.lexists(dest):
                    raise ReadingError(f"Конфликт: «{dest}» существует, но не является обычным файлом.")
                else:
                    new_images[filename] = (blob, sha, size)
                    decided[filename] = ("new", sha, size)
            if url in merged:
                updated = _merge_entry(url, merged[url], entry)
                if updated != merged[url]:
                    merged[url] = updated
            else:
                merged[url] = dict(entry)
    reused = sum(1 for kind, _, _ in decided.values() if kind == "reused")
    return Plan(packages, new_images, reused, merged, merged != existing, original)


def _publish_exclusive(src: Path, dest: Path) -> None:
    """Атомарно опубликовать новый файл, не заменяя существующий."""
    if os.name == "nt":
        os.rename(src, dest)
    else:
        os.link(src, dest)
        try:
            src.unlink()
        except OSError:
            pass


def _place_image(
    dest: Path, blob: bytes, sha: str, size: int, created: list[tuple[Path, str, int]]
) -> None:
    if _is_link_path(dest):
        raise ReadingError(f"Конфликт: «{dest}» является ссылкой или junction.")
    st = _regular_stat(dest)
    if st is not None:
        if st.st_size == size and _sha256(dest.read_bytes()) == sha:
            return
        raise ReadingError(f"Конфликт: существующий файл «{dest.name}» отличается по SHA-256 или размеру.")
    if os.path.lexists(dest):
        raise ReadingError(f"Конфликт: «{dest}» существует, но не является обычным файлом.")
    fd, temp_name = tempfile.mkstemp(prefix=TEMP_PREFIX, suffix=".part", dir=dest.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        temp_stat = _regular_stat(temp)
        if temp_stat is None or temp_stat.st_size != size or _sha256(temp.read_bytes()) != sha:
            raise ReadingError(f"Временный файл для «{dest.name}» не прошёл проверку.")
        try:
            _publish_exclusive(temp, dest)
        except FileExistsError:
            st = _regular_stat(dest)
            if st is None or st.st_size != size or _sha256(dest.read_bytes()) != sha:
                raise ReadingError(f"Конфликт: «{dest.name}» появился во время установки и не совпал.") from None
            return
        created.append((dest, sha, size))
    finally:
        if os.path.lexists(temp):
            try:
                temp.unlink()
            except OSError:
                pass


def _atomic_write_manifest(merged: dict, original: bytes | None) -> None:
    if _is_link_path(MANIFEST):
        raise ReadingError(f"{MANIFEST} является ссылкой или junction.")
    current = MANIFEST.read_bytes() if _regular_stat(MANIFEST) is not None else None
    if current != original:
        raise ReadingError(f"{MANIFEST} изменён другим процессом; повторите проверку.")
    data = (json.dumps(merged, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=TEMP_PREFIX, suffix=".json.part", dir=MANIFEST.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if _regular_stat(temp) is None or temp.read_bytes() != data or json.loads(temp.read_text(encoding="utf-8")) != merged:
            raise ReadingError("Временный sources.json не прошёл проверку.")
        if _is_link_path(MANIFEST):
            raise ReadingError(f"{MANIFEST} является ссылкой или junction.")
        current = MANIFEST.read_bytes() if _regular_stat(MANIFEST) is not None else None
        if current != original:
            raise ReadingError(f"{MANIFEST} изменён другим процессом; повторите проверку.")
        if original is None:
            try:
                _publish_exclusive(temp, MANIFEST)
            except FileExistsError:
                raise ReadingError(f"{MANIFEST} появился во время установки; файл не заменён.") from None
        else:
            if _regular_stat(MANIFEST) is None:
                raise ReadingError(f"{MANIFEST} перестал быть обычным файлом; замена отменена.")
            os.replace(temp, MANIFEST)
    finally:
        if os.path.lexists(temp):
            try:
                temp.unlink()
            except OSError:
                pass


def _install(plan: Plan) -> tuple[int, bool]:
    if not plan.new_images and not plan.manifest_changed:
        return len(plan.new_images), False
    created_images: list[tuple[Path, str, int]] = []
    created_dirs: list[Path] = []
    try:
        for directory, label in ((CACHE, "Папка изображений"), (MANIFEST.parent, "Папка sources.json")):
            for item in _ensure_dir(directory, label):
                if item not in created_dirs:
                    created_dirs.append(item)
        for filename, (blob, sha, size) in plan.new_images.items():
            _place_image(CACHE / filename, blob, sha, size, created_images)
        if plan.manifest_changed:
            _atomic_write_manifest(plan.merged_manifest, plan.original_manifest)
    except Exception as exc:
        for path, sha, size in reversed(created_images):
            st = _regular_stat(path)
            if st is None or st.st_size != size:
                continue
            try:
                if _sha256(path.read_bytes()) != sha:
                    continue
            except OSError:
                continue
            try:
                path.unlink()
            except OSError:
                pass
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        if isinstance(exc, ReadingError):
            raise
        raise ReadingError(f"Не удалось установить пакеты; новые файлы откатаны: {exc}") from None
    return len(plan.new_images), plan.manifest_changed


def _check_installed_file(url: str, info: dict, *, require_bytes: bool) -> None:
    if not _allowed_url(url):
        raise ReadingError(f"sources.json: URL вне формата course_images: {url!r}.")
    filename = _expected_filename(url)
    if info.get("file") != filename:
        raise ReadingError(f"sources.json: неверное имя файла для {url}.")
    if not _valid_sha(info.get("sha256")):
        raise ReadingError(f"sources.json: некорректный sha256 для {url}.")
    if require_bytes and not _valid_pos_int(info.get("bytes")):
        raise ReadingError(f"sources.json: нет корректного bytes для {url}.")
    if "bytes" in info and not _valid_pos_int(info["bytes"]):
        raise ReadingError(f"sources.json: некорректный bytes для {url}.")
    dest = CACHE / filename
    st = _regular_stat(dest)
    if st is None:
        raise ReadingError(f"отсутствует или не является обычным файлом иллюстрация «{filename}».")
    if "bytes" in info and st.st_size != info["bytes"]:
        raise ReadingError(f"размер «{filename}» не совпадает с sources.json.")
    try:
        actual = _sha256(dest.read_bytes())
    except OSError as exc:
        raise ReadingError(f"не удалось прочитать «{filename}»: {exc}") from None
    if actual != info["sha256"]:
        raise ReadingError(f"SHA-256 «{filename}» не совпадает с sources.json.")


def _check_installed(selected: list[str] | None, index: dict | None) -> int:
    _check_dir_or_absent(CACHE, "Папка изображений")
    _check_chain(MANIFEST, "Файл sources.json")
    data, _ = _read_manifest(required=True)
    if selected is None:
        for url, info in data.items():
            _check_installed_file(url, info, require_bytes=False)
        return len(data)
    trusted = _trusted_lecture_urls()
    checked = 0
    for lecture in selected:
        urls = trusted[lecture]
        if len(urls) != index[lecture]["images"]:
            raise ReadingError(
                f"{lecture}: в доверенном индексе images={index[lecture]['images']}, "
                f"а в ноутбуке найдено {len(urls)} иллюстраций."
            )
        for url in urls:
            info = data.get(url)
            if not isinstance(info, dict):
                raise ReadingError(f"{lecture}: в sources.json отсутствует запись для {url}.")
            try:
                _check_installed_file(url, info, require_bytes=True)
            except ReadingError as exc:
                raise ReadingError(f"{lecture}: {exc}") from None
            checked += 1
    return checked


def preview_package_paths(paths_by_lecture: dict[str, Path]) -> Plan:
    """Build a CLI-equivalent plan for explicitly supplied trusted ZIP paths.

    Keys are fixed lecture codes L01..L15; paths are internal temporary paths
    chosen by the caller.  All archive validation and conflict checks reuse
    _load_package/_build_plan without changing the CLI contract.
    """
    if not isinstance(paths_by_lecture, dict) or not paths_by_lecture:
        raise ReadingError("Не выбраны ZIP-архивы.")
    index = _load_index()
    selected = []
    for lecture in LECTURES:
        if lecture in paths_by_lecture:
            selected.append(lecture)
    extra = sorted(set(paths_by_lecture) - set(selected))
    if extra:
        raise ReadingError(f"Неизвестная лекция «{extra[0]}»; допустимы L01–L15.")
    packages = [
        _load_package(lecture, index[lecture], Path(paths_by_lecture[lecture]))
        for lecture in selected
    ]
    return _build_plan(packages)


def commit_plan(plan: Plan) -> tuple[int, bool]:
    """Apply a validated preview plan using the same atomic installer as the CLI."""
    return _install(plan)


def _manifest_entry_shape_ok(url: str, entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    try:
        expected = _expected_filename(url)
    except ReadingError:
        return False
    return (
        entry.get("file") == expected
        and _valid_sha(entry.get("sha256"))
        and _valid_pos_int(entry.get("bytes"))
    )


def _looks_like_image(path: Path) -> bool:
    """Cheap header check for unverified local files (never marks a package verified)."""
    try:
        with Path(path).open("rb") as handle:
            head = handle.read(512)
    except OSError:
        return False
    if not head:
        return False
    if head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")):
        return True
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return True
    if Path(path).suffix.lower() == ".svg":
        return head.lstrip().lower().startswith((b"<svg", b"<?xml", b"<!doctype svg"))
    return False


def _local_without_manifest(url: str, lecture: str) -> bool:
    if url == course_images.MOMENTUM_URL:
        return True
    try:
        gif = course_images.supplied_gif(lecture, Path(url).stem + ".gif")
        if gif is not None and _looks_like_image(gif):
            return True
        if course_images.reserve_image(url) is not None:
            return True
        if course_images.reserve_animation(url) is not None:
            return True
    except OSError:
        return False
    return False


def inspect_local_illustrations(lectures: list[str] | None = None) -> dict:
    """Read-only structured check of available/missing/conflicting illustrations.

    It distinguishes verified package entries (sources.json + cache file) from
    other local on-disk sources (local cache files without a manifest, MSU GIF
    overrides, reserve images/animations, built-in Momentum).  Missing or
    damaged package metadata is never reported as "all images absent".
    """
    index = _load_index()
    trusted = _trusted_lecture_urls()
    if lectures is None:
        selected = list(LECTURES)
    else:
        if not isinstance(lectures, list) or not lectures:
            raise ReadingError("Не выбрана лекция для проверки.")
        selected = []
        for lecture in lectures:
            if lecture not in LECTURES:
                raise ReadingError(f"Неизвестная лекция «{lecture}»; допустимы L01–L15.")
            if lecture not in selected:
                selected.append(lecture)
    for lecture in LECTURES:
        if len(trusted[lecture]) != index[lecture]["images"]:
            raise ReadingError(
                f"{lecture}: в доверенном индексе images={index[lecture]['images']}, "
                f"а в ноутбуке найдено {len(trusted[lecture])} иллюстраций."
            )

    cache_ok = True
    cache_reason = None
    cache_present = False
    try:
        _check_chain(CACHE, "Папка изображений")
        if os.path.lexists(CACHE):
            cache_present = True
            _check_dir_or_absent(CACHE, "Папка изображений")
    except ReadingError as exc:
        cache_ok = False
        cache_reason = str(exc)
    cache_state = "conflict" if not cache_ok else ("ok" if cache_present else "missing")

    manifest_state = "missing"
    manifest_reason = None
    manifest: dict = {}
    try:
        _check_chain(MANIFEST, "Файл sources.json")
        try:
            data, raw = _read_manifest(required=False)
        except ReadingError as exc:
            manifest_state = "conflict"
            manifest_reason = str(exc)
        else:
            if raw is None:
                manifest_state = "missing"
            else:
                manifest_state = "ok"
                manifest = data
    except ReadingError as exc:
        manifest_state = "conflict"
        manifest_reason = str(exc)

    lectures_out = []
    for lecture in selected:
        counts = {"lecture": lecture, "bindings": len(trusted[lecture]),
                  "available": 0, "verified": 0, "local": 0,
                  "missing": 0, "conflict": 0}
        for url in trusted[lecture]:
            filename = _expected_filename(url)
            dest = CACHE / filename
            has_manifest_entry = manifest_state == "ok" and url in manifest
            if has_manifest_entry:
                entry = manifest[url]
                if not _manifest_entry_shape_ok(url, entry):
                    counts["conflict"] += 1
                    continue
                if not cache_ok:
                    counts["conflict"] += 1
                    continue
                exists = os.path.lexists(dest)
                st = _regular_stat(dest) if exists else None
                if exists and st is None:
                    counts["conflict"] += 1
                    continue
                if st is None:
                    counts["missing"] += 1
                    continue
                try:
                    _check_installed_file(url, entry, require_bytes=True)
                except ReadingError:
                    counts["conflict"] += 1
                    continue
                counts["verified"] += 1
                counts["available"] += 1
                continue
            # No usable package entry: check actual local on-disk sources.
            if cache_ok and os.path.lexists(dest):
                st = _regular_stat(dest)
                if st is None or not _looks_like_image(dest):
                    counts["conflict"] += 1
                else:
                    counts["local"] += 1
                    counts["available"] += 1
                continue
            if cache_ok:
                try:
                    resolved = course_images.resolve(url, lecture, {})
                except OSError:
                    resolved = None
                if resolved is not None:
                    local_file = resolved.get("file")
                    if local_file is not None and not _looks_like_image(Path(local_file)):
                        counts["conflict"] += 1
                        continue
                    counts["local"] += 1
                    counts["available"] += 1
                    continue
            elif _local_without_manifest(url, lecture):
                counts["local"] += 1
                counts["available"] += 1
                continue
            counts["missing"] += 1
        lectures_out.append(counts)

    bindings_total = sum(index[lecture]["images"] for lecture in LECTURES)
    unique_urls_total = len({url for lecture in LECTURES for url in trusted[lecture]})
    selected_urls = {url for lecture in selected for url in trusted[lecture]}
    totals = {
        key: sum(item[key] for item in lectures_out)
        for key in ("bindings", "available", "verified", "local", "missing", "conflict")
    }
    return {
        "selected": selected,
        "bindings_total": bindings_total,
        "unique_urls_total": unique_urls_total,
        "selected_unique_urls": len(selected_urls),
        "manifest_state": manifest_state,
        "manifest_reason": manifest_reason,
        "cache_state": cache_state,
        "cache_reason": cache_reason,
        "totals": totals,
        "lectures": lectures_out,
    }


def _run(args: argparse.Namespace) -> None:
    if args.check:
        if args.from_dir is not None or args.install:
            raise ReadingError("--check нельзя объединять с --from-dir или --install.")
        if args.all and args.lectures:
            raise ReadingError("Нельзя одновременно указывать --all и --lectures.")
        index = None
        selected = None
        if args.all or args.lectures:
            index = _load_index()
            selected = _select_lectures(index, args.lectures, args.all)
        count = _check_installed(selected, index)
        if selected is None:
            print(
                f"Проверено записей локального реестра sources.json: {count}. "
                "Это проверка записей реестра, полнота лекций не проверялась; "
                "для проверки лекций укажите --lectures ... или --all."
            )
        else:
            print(f"Проверено иллюстраций лекций ({', '.join(selected)}): {count}. Ошибок нет.")
        return
    if args.from_dir is None:
        raise ReadingError("Укажите --from-dir ПАПКА для проверки/установки пакетов или --check для проверки установленного.")
    if args.all and args.lectures:
        raise ReadingError("Нельзя одновременно указывать --all и --lectures.")
    if _is_link_path(args.from_dir):
        raise ReadingError(f"Папка --from-dir «{args.from_dir}» является ссылкой или junction.")
    if not args.from_dir.is_dir():
        raise ReadingError(f"Папка с ZIP не найдена: {args.from_dir}")
    index = _load_index()
    selected = _select_lectures(index, args.lectures, args.all)
    packages = [
        _load_package(lecture, index[lecture], args.from_dir / f"{lecture}.zip")
        for lecture in selected
    ]
    plan = _build_plan(packages)
    print(f"Проверено ZIP: {len(packages)} ({', '.join(selected)}).")
    if not args.install:
        state = "будет обновлён" if plan.manifest_changed else "без изменений"
        print(
            f"Предварительная проверка: файлы не изменены. Новых изображений: {len(plan.new_images)}; "
            f"уже на месте: {plan.reused_images}; sources.json: {state}."
        )
        print("Для установки добавьте --install.")
        return
    created, manifest_changed = _install(plan)
    print(
        f"Установлено новых изображений: {created}; уже на месте: {plan.reused_images}; "
        f"sources.json: {'обновлён' if manifest_changed else 'без изменений'}."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.install_reading",
        allow_abbrev=False,
        description="Проверка и установка готовых локальных ZIP с иллюстрациями лекций (L01–L15).",
    )
    parser.add_argument("--from-dir", type=Path, metavar="ПАПКА", help="папка с доверенными по индексу ZIP Lxx.zip")
    parser.add_argument("--lectures", nargs="+", metavar="Lxx", help="явный список лекций, например: --lectures L01 L07")
    parser.add_argument("--all", action="store_true", help="выбрать все лекции L01–L15")
    parser.add_argument("--install", action="store_true", help="записать проверенные файлы; без флага только проверка")
    parser.add_argument("--check", action="store_true", help="проверить уже установленные файлы без --from-dir")
    args = parser.parse_args(argv)
    try:
        _run(args)
    except (ReadingError, OSError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
