"""Explicit GitHub originals for live lectures (first working backend version).

``materials()`` is strictly read-only and offline.  ``perform()`` downloads only
one of the three fixed allowlisted files from the pinned authors' repository
``EPC-MSU/EduNet-content`` commit, without redirects, with bounded streaming and
mandatory size/SHA-256 verification before atomic publication.  Existing files
are never overwritten; source metadata is merged into ``live_assets.json`` in
the same record format as ``tools.live_assets``.

The ``release`` response field is reserved for a future verified release
channel.  There is no release installer or invented URL in this version.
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
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
GITHUB_SOURCE = "EPC-MSU/EduNet-content"
GITHUB_REPO = "EPC-MSU/EduNet-content"
GITHUB_COMMIT = "61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db"
GITHUB_RAW_PREFIX = (
    f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_COMMIT}/"
)
ALLOWED_HOST = "raw.githubusercontent.com"
MANIFEST_NAME = "live_assets.json"
CHUNK = 1024 * 1024
DEFAULT_TIMEOUT = 60.0
MAX_MANIFEST_BYTES = 1024 * 1024
RELEASE = None  # Reserved: no release channel is implemented yet.

_UNAVAILABLE = "Действие недоступно для этой лекции."
_UNSAFE_PATH = "Ошибка: небезопасный путь или ссылка (symlink/reparse); операция отменена."
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class MaterialsError(ValueError):
    """Expected, short and safe preparation error."""


@dataclass(frozen=True)
class Material:
    index: int
    lecture: str
    name: str
    remote_path: str
    bytes: int
    sha256: str
    cells: tuple[int, ...]

    @property
    def action(self) -> str:
        return f"github:{self.name}"

    @property
    def url(self) -> str:
        return GITHUB_RAW_PREFIX + self.remote_path

    @property
    def limit(self) -> int:
        return self.bytes

    @property
    def destination(self) -> str:
        return f"storage/live/{self.lecture}/{self.name}"


# L09 encoder/decoder weights from the GitHub mirror are intentionally excluded:
# their dimensions (10387x128 / 4315x128, decoder out.weight) do not match the
# lecture's 10510/4349 and self.fc with strict load.  Edunet asset:* stays as is.
MATERIALS = (
    Material(
        4, "L05", "universal_approximation.mp4",
        "L05/out/universal_approximation.mp4",
        1414844,
        "03039a11f83e601c8590e16337bf929a3f25c32426625b1c6959d36df7672006",
        (59,),
    ),
    Material(
        10, "L11", "cat.png",
        "L11/out/semantic_segmentation_1.png",
        348184,
        "33bd84ea54c0384cb1a8247edf47052d37e3653251b36ec0ac819658f3297f8e",
        (100,),
    ),
    Material(
        14, "L15", "checkpoint.pth",
        "L15/weights/checkpoint.pth",
        1905,
        "08e518df3daed8b10a2936a60c0849c3c97a604f1758f3b3067d99790d5fc282",
        (111,),
    ),
)
MATERIALS_BY_ACTION = {(item.index, item.action): item for item in MATERIALS}


def _valid_index(index: object) -> bool:
    return isinstance(index, int) and not isinstance(index, bool) and 0 <= index < 15


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def validate_url(url: str, material: Material | None = None) -> str:
    """Allow only a fixed pinned raw.githubusercontent.com URL, no query/fragment."""
    if (not isinstance(url, str) or not url or not url.isascii()
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url)):
        raise MaterialsError("Недопустимый URL материала.")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        raise MaterialsError("Некорректный порт в URL материала.") from None
    prefix_path = f"/{GITHUB_REPO}/{GITHUB_COMMIT}/"
    if (parts.scheme != "https" or parts.username is not None
            or parts.password is not None
            or (parts.hostname or "").lower() != ALLOWED_HOST
            or port not in (None, 443) or parts.query or parts.fragment
            or not parts.path.startswith(prefix_path)
            or "\\" in parts.path or "%" in parts.path
            or any(part in ("", ".", "..") for part in parts.path.split("/")[1:])):
        raise MaterialsError("URL материала вне разрешённого GitHub-источника.")
    if material is not None:
        if url != material.url or parts.path != "/" + GITHUB_REPO + "/" + GITHUB_COMMIT + "/" + material.remote_path:
            raise MaterialsError("URL материала не совпадает с фиксированным путём.")
    return url


def _validate_registry() -> None:
    for material in MATERIALS:
        if (not _valid_index(material.index)
                or material.lecture != f"L{material.index + 1:02d}"
                or not _SAFE_NAME.fullmatch(material.name)
                or material.name.endswith((".py", ".sh", ".html"))
                or not _positive_int(material.bytes)
                or not re.fullmatch(r"[0-9a-f]{64}", material.sha256)
                or not material.cells
                or any(not _positive_int(cell) for cell in material.cells)):
            raise MaterialsError("Некорректное описание GitHub-материала.")
        parts = PurePosixPath(material.remote_path)
        if (parts.is_absolute() or not parts.parts
                or any(part in ("", ".", "..") for part in parts.parts)
                or "\\" in material.remote_path):
            raise MaterialsError("Некорректный путь GitHub-материала.")
        validate_url(material.url, material)
    keys = [(item.index, item.action) for item in MATERIALS]
    if len(keys) != len(set(keys)):
        raise MaterialsError("Дублирующееся описание GitHub-материала.")


_validate_registry()


def _is_link(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect(root: Path, material: Material) -> tuple[str, str | None]:
    """Return (missing|verified|conflict, reason) without any writes or network."""
    try:
        st = _lstat(root)
    except OSError:
        return "conflict", "unsafe"
    if st is None:
        return "missing", None
    if _is_link(st) or not stat.S_ISDIR(st.st_mode):
        return "conflict", "unsafe"
    current = root
    for part in ("storage", "live", material.lecture):
        current = current / part
        try:
            st = _lstat(current)
        except OSError:
            return "conflict", "unsafe"
        if st is None:
            return "missing", None
        if _is_link(st) or not stat.S_ISDIR(st.st_mode):
            return "conflict", "unsafe"
    dest = current / material.name
    try:
        st = _lstat(dest)
    except OSError:
        return "conflict", "unsafe"
    if st is None:
        return "missing", None
    if _is_link(st) or not stat.S_ISREG(st.st_mode):
        return "conflict", "unsafe"
    if st.st_size != material.bytes:
        return "conflict", "mismatch"
    try:
        digest = _sha256_file(dest)
    except OSError:
        return "conflict", "unsafe"
    if digest != material.sha256:
        return "conflict", "mismatch"
    return "verified", None


def allowed(index: object, action: object) -> bool:
    """Return whether the exact fixed index+github-action pair is allowed."""
    if not _valid_index(index) or not isinstance(action, str):
        return False
    return (index, action) in MATERIALS_BY_ACTION


def materials(index: int, root: Path | str | None = None) -> dict:
    """Read-only status payload; exact public shape, no network or filesystem writes."""
    payload = {"github": [], "release": RELEASE}
    if not _valid_index(index):
        return payload
    base = Path(ROOT if root is None else root)
    for material in MATERIALS_BY_ACTION.values():
        if material.index != index:
            continue
        state, _ = _inspect(base, material)
        payload["github"].append({
            "name": material.name,
            "bytes": material.bytes,
            "sha256": material.sha256,
            "source": GITHUB_SOURCE,
            "status": state,
            "action": material.action,
        })
    return payload


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise MaterialsError("Ошибка: редирект запрещён.")


def urlopen(request, timeout=DEFAULT_TIMEOUT):
    """Open the fixed GitHub URL with redirects disabled (thread-safe, no global opener)."""
    return urllib.request.build_opener(_NoRedirectHandler()).open(
        request, timeout=timeout
    )


def _emit(progress, text: str) -> None:
    if callable(progress):
        try:
            progress(text)
        except Exception:
            pass


def _header(headers, name: str):
    if headers is None:
        return None
    try:
        items = headers.items()
    except Exception:
        try:
            return headers.get(name)
        except Exception:
            return None
    for key, value in items:
        if str(key).lower() == name.lower():
            return value
    return None


def _looks_html(prefix: bytes, headers) -> bool:
    content_type = _header(headers, "Content-Type")
    if isinstance(content_type, str) and content_type.split(";", 1)[0].strip().lower() in {
            "text/html", "text/xhtml", "application/xhtml+xml"}:
        return True
    text = prefix.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return text.startswith((b"<!doctype html", b"<html", b"<head", b"<body", b"<title", b"<script"))


def _parse_declared(material: Material, headers) -> int | None:
    raw = _header(headers, "Content-Length")
    if raw is None:
        return None
    try:
        declared = int(str(raw).strip())
    except (TypeError, ValueError):
        raise MaterialsError("Ошибка: некорректный Content-Length.") from None
    if declared < 0:
        raise MaterialsError("Ошибка: некорректный Content-Length.")
    if declared > material.limit:
        raise MaterialsError("Ошибка: превышен лимит размера файла.")
    if declared != material.bytes:
        raise MaterialsError("Ошибка: размер файла не совпадает с ожидаемым.")
    return declared


def _download_to_temp(material: Material, work: Path, opener, timeout: float):
    validate_url(material.url, material)
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{material.name}.", suffix=".part", dir=work
        )
    except OSError:
        raise MaterialsError("Не удалось создать временный файл материала.") from None
    tmp = Path(temp_name)
    request = urllib.request.Request(
        material.url, headers={"User-Agent": "MLStudio-live-materials/1.0"}
    )
    open_func = opener or urlopen
    try:
        try:
            with os.fdopen(fd, "wb") as out:
                try:
                    with open_func(request, timeout=timeout) as response:
                        status = getattr(response, "status", None)
                        if status is None:
                            getcode = getattr(response, "getcode", None)
                            if callable(getcode):
                                status = getcode()
                        if status is not None and status != 200:
                            if isinstance(status, int) and 300 <= status < 400:
                                raise MaterialsError("Ошибка: редирект запрещён.")
                            raise MaterialsError(f"Ошибка: HTTP {status}.")
                        geturl = getattr(response, "geturl", None)
                        final_url = geturl() if callable(geturl) else material.url
                        if not isinstance(final_url, str) or final_url != material.url:
                            raise MaterialsError(
                                "Ошибка: редирект или подмена URL запрещены; URL ответа не совпадает с разрешённым."
                            )
                        headers = getattr(response, "headers", None)
                        declared = _parse_declared(material, headers)
                        digest = hashlib.sha256()
                        total = 0
                        first = True
                        while True:
                            chunk = response.read(
                                min(CHUNK, material.limit - total + 1)
                            )
                            if not chunk:
                                break
                            if not isinstance(chunk, (bytes, bytearray)):
                                raise MaterialsError("Ошибка: ответ не является двоичными данными.")
                            chunk = bytes(chunk)
                            if first:
                                if _looks_html(chunk, headers):
                                    raise MaterialsError(
                                        "Ошибка: получена HTML-страница вместо файла."
                                    )
                                first = False
                            total += len(chunk)
                            if total > material.limit:
                                raise MaterialsError("Ошибка: превышен лимит размера файла.")
                            digest.update(chunk)
                            out.write(chunk)
                        out.flush()
                        os.fsync(out.fileno())
                except MaterialsError:
                    raise
                except urllib.error.HTTPError as exc:
                    code = getattr(exc, "code", None)
                    if isinstance(code, int) and 300 <= code < 400:
                        raise MaterialsError("Ошибка: редирект запрещён.") from None
                    raise MaterialsError(f"Ошибка: HTTP {code or 'ошибка'}.") from None
                except (TimeoutError, socket.timeout):
                    raise MaterialsError("Ошибка: тайм-аут загрузки файла.") from None
                except urllib.error.URLError as exc:
                    reason = getattr(exc, "reason", None)
                    if isinstance(reason, (TimeoutError, socket.timeout)):
                        raise MaterialsError("Ошибка: тайм-аут загрузки файла.") from None
                    raise MaterialsError("Ошибка: сетевая ошибка при загрузке файла.") from None
                except OSError:
                    raise MaterialsError(
                        "Ошибка: ошибка ввода-вывода при загрузке файла."
                    ) from None
        except MaterialsError:
            raise
        except OSError:
            raise MaterialsError("Ошибка: не удалось подготовить временный файл материала.") from None
        if total == 0:
            raise MaterialsError("Ошибка: пустой ответ.")
        if declared is not None and total != declared:
            raise MaterialsError("Ошибка: неполный ответ; размер не совпадает с Content-Length.")
        if total != material.bytes:
            raise MaterialsError("Ошибка: размер файла не совпадает с ожидаемым.")
        sha = digest.hexdigest()
        if sha != material.sha256:
            raise MaterialsError("Ошибка: SHA-256 файла не совпадает с ожидаемым.")
        return tmp, total, sha
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _ensure_work_dir(root: Path, lecture: str) -> Path:
    try:
        st = _lstat(root)
    except OSError:
        st = None
    if st is None or _is_link(st) or not stat.S_ISDIR(st.st_mode):
        raise MaterialsError("Недоступна папка проекта ML Studio.")
    current = root
    for part in ("storage", "live", lecture):
        current = current / part
        try:
            st = _lstat(current)
        except OSError:
            raise MaterialsError(_UNSAFE_PATH) from None
        if st is None:
            try:
                current.mkdir()
            except OSError:
                raise MaterialsError("Не удалось создать папку для материала.") from None
            try:
                st = _lstat(current)
            except OSError:
                st = None
        if st is None or _is_link(st) or not stat.S_ISDIR(st.st_mode):
            raise MaterialsError(_UNSAFE_PATH)
    return current


def _load_manifest(path: Path, lecture: str) -> dict:
    try:
        st = _lstat(path)
    except OSError:
        raise MaterialsError("Ошибка: небезопасный файл сведений об источнике (ссылка/reparse запрещены).") from None
    if st is None:
        return {"lecture": lecture, "resources": {}}
    if (_is_link(st) or not stat.S_ISREG(st.st_mode)
            or st.st_size > MAX_MANIFEST_BYTES):
        raise MaterialsError("Ошибка: небезопасный файл сведений об источнике (ссылка/reparse запрещены).")
    try:
        raw = path.read_bytes()
    except OSError:
        raise MaterialsError("Не удалось прочитать сведения об источнике.") from None
    if len(raw) != st.st_size:
        raise MaterialsError("Ошибка: повреждён файл сведений об источнике; он не перезаписан.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise MaterialsError("Ошибка: повреждён файл сведений об источнике; он не перезаписан.") from None
    if (not isinstance(data, dict) or data.get("lecture") != lecture
            or not isinstance(data.get("resources"), dict)):
        raise MaterialsError(
            "Ошибка: несовместимый формат файла сведений об источнике; он не перезаписан."
        )
    return data


def _save_manifest(path: Path, data: dict) -> None:
    try:
        st = _lstat(path)
    except OSError:
        raise MaterialsError("Ошибка: небезопасный файл сведений об источнике (ссылка/reparse запрещены).") from None
    if st is not None and (_is_link(st) or not stat.S_ISREG(st.st_mode)):
        raise MaterialsError("Ошибка: небезопасный файл сведений об источнике (ссылка/reparse запрещены).")
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
    except OSError:
        raise MaterialsError("Не удалось сохранить сведения об источнике.") from None
    tmp = Path(temp_name)
    try:
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, path)
        except OSError:
            raise MaterialsError("Не удалось сохранить сведения об источнике.") from None
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _publish_no_overwrite(tmp: Path, dest: Path) -> bool:
    if os.path.lexists(dest):
        return False
    if os.name == "nt":
        try:
            os.rename(tmp, dest)
            return True
        except FileExistsError:
            return False
        except OSError:
            if os.path.lexists(dest):
                return False
            raise
    try:
        os.link(tmp, dest)
    except FileExistsError:
        return False
    except OSError:
        if os.path.lexists(dest):
            return False
        raise
    try:
        tmp.unlink()
    except OSError:
        pass
    return True


def perform(root: Path | str, index: int, action: str, progress=None,
            opener=None, timeout: float = DEFAULT_TIMEOUT) -> str:
    """Download one fixed GitHub material after verification; never overwrite."""
    if not allowed(index, action):
        raise MaterialsError(_UNAVAILABLE)
    material = MATERIALS_BY_ACTION[(index, action)]
    root = Path(root)
    state, reason = _inspect(root, material)
    if state == "verified":
        _emit(progress, "Файл уже подготовлен.")
        return "Файл уже подготовлен и проверен; перезапись не требуется."
    if state == "conflict":
        if reason == "unsafe":
            raise MaterialsError(_UNSAFE_PATH)
        raise MaterialsError(
            "Файл уже существует и не совпадает с ожидаемым; он не перезаписан."
        )
    work = _ensure_work_dir(root, material.lecture)
    manifest_path = work / MANIFEST_NAME
    manifest = _load_manifest(manifest_path, material.lecture)
    _emit(progress, f"Загрузка файла {material.name} с GitHub…")
    tmp, total, sha = _download_to_temp(material, work, opener, timeout)
    dest = work / material.name
    published = False
    try:
        state2, reason2 = _inspect(root, material)
        if state2 == "verified":
            return "Файл уже подготовлен и проверен; перезапись не требуется."
        if state2 != "missing":
            if reason2 == "unsafe":
                raise MaterialsError(_UNSAFE_PATH)
            raise MaterialsError(
                "Файл уже существует и не совпадает с ожидаемым; он не перезаписан."
            )
        # Re-read the current manifest after the download so entries added by
        # other actions while we were downloading are never lost.
        manifest = _load_manifest(manifest_path, material.lecture)
        try:
            if not _publish_no_overwrite(tmp, dest):
                raise MaterialsError("Файл уже существует и не перезаписан.")
        except MaterialsError:
            raise
        except OSError:
            raise MaterialsError("Не удалось сохранить материал.") from None
        published = True
        record = {
            "name": material.name,
            "lecture": material.lecture,
            "cells": list(material.cells),
            "url": material.url,
            "destination": material.destination,
            "bytes": total,
            "sha256": sha,
            "source": {"type": "https", "url": material.url},
            "downloaded": date.today().isoformat(),
        }
        manifest["resources"][material.name] = record
        try:
            _save_manifest(manifest_path, manifest)
        except MaterialsError:
            raise
        except OSError:
            raise MaterialsError("Не удалось сохранить сведения об источнике.") from None
        _emit(progress, "Файл проверен и сохранён.")
        return "Файл подготовлен."
    except BaseException:
        if published:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
