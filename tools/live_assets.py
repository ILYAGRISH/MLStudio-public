"""Ресурсы live-лекций L04-L15 без запуска команд ноутбука (stdlib).

Инвентаризация ничего не меняет и не использует сеть:
    .venv\\Scripts\\python.exe -m tools.live_assets L05

Явная подготовка одного ресурса в storage/live/Lxx/имя (как в !wget):
    .venv\\Scripts\\python.exe -m tools.live_assets L05 --fetch lc_mnist_weights.txt

Данные берутся только по HTTPS с edunet.kea.su из whitelist каталога или из
подходящих storage/datasets/<id>/raw. Программные .py/.sh, git и динамические
$URL не скачиваются и не исполняются. Архивы не распаковываются; источники,
ячейки, размеры и SHA-256 сохраняются в storage/live/Lxx/live_assets.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_HOST = "edunet.kea.su"
MANIFEST_NAME = "live_assets.json"
CHUNK = 1024 * 1024
DEFAULT_TIMEOUT = 60
MB = 1024 * 1024
TEXT_LIMIT = 600 * MB
IMAGE_LIMIT = 32 * MB
VIDEO_LIMIT = 600 * MB
ARCHIVE_LIMIT = 2048 * MB
MODEL_LIMIT = 1024 * MB
SAM_LIMIT = 3 * 1024 * MB
DATA_LIMIT = 1024 * MB
DEP = "https://edunet.kea.su/repo/EduNet-web_dependencies/"
CONTENT = "https://edunet.kea.su/repo/EduNet-content/"


class AssetError(ValueError):
    """Понятная ошибка подготовки; частичные файлы не остаются."""


@dataclass(frozen=True)
class Reuse:
    dataset: str
    raw: str
    url_suffix: str | None = None


@dataclass(frozen=True)
class Resource:
    lecture: str
    name: str
    cells: tuple[int, ...]
    url: str | None = None
    limit: int = 0
    manual: str | None = None  # None: данные; html/program/script/dynamic/git
    dest: str | None = None  # None: name; "": не сохраняется
    reuse: str | None = None
    note: str | None = None

    @property
    def dest_name(self) -> str:
        return self.name if self.dest is None else self.dest

    @property
    def destination(self) -> str | None:
        return f"storage/live/{self.lecture}/{self.dest_name}" if self.dest_name else None


REUSE = {
    "bbc": Reuse("bbc", "raw/bbc-fulltext.zip"),
    "coco11": Reuse("coco11", "raw/000000448263.jpg", "/val2017/000000448263.jpg"),
}


def _catalog() -> dict[str, dict[str, Resource]]:
    rows = [
        Resource("L04", "tSNE.html", (507,), DEP + "dev-2.3/L04/tSNE.html", manual="html"),
        Resource("L05", "lc_mnist_weights.txt", (15,), DEP + "dev-2.3/L05/lc_mnist_weights.txt", TEXT_LIMIT),
        Resource("L05", "lc_cifar10_weights.txt", (15,), DEP + "dev-2.3/L05/lc_cifar10_weights.txt", TEXT_LIMIT),
        Resource("L05", "universal_approximation.mp4", (59,), CONTENT + "dev-2.3/L05/out/universal_approximation.mp4", VIDEO_LIMIT),
        Resource("L05", "focal_loss.py", (214,), DEP + "dev-2.3/L05/focal_loss.py", manual="program"),
        Resource("L06", "2layer.pt", (10,), DEP + "weights/2layer.pt", MODEL_LIMIT),
        Resource("L06", "digit.png", (19,), DEP + "dev-2.3/L06/digit.png", IMAGE_LIMIT),
        Resource("L06", "cat.jpg", (73,), DEP + "dev-2.3/L06/cat.jpg", IMAGE_LIMIT),
        Resource("L06", "someones_epi.nii.gz", (221,), DEP + "datasets/someones_epi.nii.gz", DATA_LIMIT),
        Resource("L06", "fox.jpg", (268,), DEP + "dev-2.3/L06/fox.jpg", IMAGE_LIMIT),
        Resource("L06", "test.jpg", (313,), None, manual="dynamic"),
        Resource("L06", "data.zip", (346,), DEP + "datasets/for_transforms.Compose.zip", ARCHIVE_LIMIT, dest="data.zip"),
        Resource("L07", "model_soup_log.zip", (430,), CONTENT + "dev-2.3/L07/weights/model_soup_log.zip", ARCHIVE_LIMIT),
        Resource("L08", "imagenet_class_index.json", (10,), DEP + "datasets/imagenet_class_index.json", TEXT_LIMIT),
        Resource("L08", "imagen.zip", (10,), DEP + "datasets/imagen.zip", ARCHIVE_LIMIT),
        Resource("L09", "glove.6B.100d.txt", (267,), DEP + "weights/glove.6B.100d.txt", TEXT_LIMIT),
        Resource("L09", "eng_sentences.txt", (320,), DEP + "datasets/eng_sentences.txt", TEXT_LIMIT),
        Resource("L09", "s2s.py", (369,), DEP + "dev-2.4/L09/s2s.py", manual="program"),
        Resource("L09", "eng_rus_vocab.txt", (371,), DEP + "datasets/eng_rus_vocab.txt", TEXT_LIMIT),
        Resource("L09", "encoder_weights.pth", (385,), CONTENT + "dev-2.4/L09/weights/encoder_weights.pth", MODEL_LIMIT),
        Resource("L09", "decoder_weights.pth", (385,), CONTENT + "dev-2.4/L09/weights/decoder_weights.pth", MODEL_LIMIT),
        Resource("L10", "s2s.py", (19,), DEP + "dev-2.4/L10/s2s.py", manual="program"),
        Resource("L10", "eng_rus_vocab.txt", (21,), DEP + "datasets/eng_rus_vocab.txt", TEXT_LIMIT),
        Resource("L10", "logs.zip", (44,), CONTENT + "dev-2.4/L10/weights/logs.zip", ARCHIVE_LIMIT),
        Resource("L10", "bbc.zip", (219,), DEP + "datasets/bbc.zip", ARCHIVE_LIMIT, reuse="bbc"),
        Resource("L10", "imagenet_class_index.json", (385,), DEP + "datasets/imagenet_class_index.json", TEXT_LIMIT),
        Resource("L10", "capybara.jpg", (388, 403), DEP + "dev-2.4/L10/capybara.jpg", IMAGE_LIMIT),
        Resource("L11", "annotations_trainval2017.zip", (11, 59, 416), DEP + "datasets/annotations_trainval2017.zip", ARCHIVE_LIMIT),
        Resource("L11", "cat.png", (100,), CONTENT + "dev-2.4/L11/out/semantic_segmentation_1.png", IMAGE_LIMIT, dest="cat.png"),
        Resource("L11", "barcode.jpg", (287,), DEP + "dev-2.4/L11/barcode.jpg", IMAGE_LIMIT),
        Resource("L11", "barcode_mask.png", (287,), DEP + "dev-2.4/L11/barcode_mask.png", IMAGE_LIMIT),
        Resource("L11", "000000448263.jpg", (369, 453, 489, 517), DEP + "dev-2.4/L11/000000448263.jpg", IMAGE_LIMIT, reuse="coco11"),
        Resource("L11", "sam_vit_h_4b8939.pth", (513,), DEP + "weights/sam_vit_h_4b8939.pth", SAM_LIMIT),
        Resource("L12", "small_face_dataset.zip", (71,), DEP + "datasets/small_face_dataset.zip", ARCHIVE_LIMIT),
        Resource("L12", "test.jpg", (110,), None, manual="dynamic"),
        Resource("L13", "gan-vae-pretrained-pytorch", (183,), None, manual="git",
                 note="git clone https://github.com/csinva/gan-vae-pretrained-pytorch.git"),
        Resource("L13", "ddpm_fmnist_28.zip", (332,), CONTENT + "dev-2.4/L13/weights/ddpm_fmnist_28.zip", ARCHIVE_LIMIT),
        Resource("L14", "cat_and_dog1.jpg", (108, 203), DEP + "dev-2.4/L14/cat_and_dog1.jpg", IMAGE_LIMIT),
        Resource("L14", "imagenet_class_index.json", (108, 203), DEP + "datasets/imagenet_class_index.json", TEXT_LIMIT),
        Resource("L15", "rl_control_system.mp4", (20,), DEP + "dev-2.4/L15/rl_control_system.mp4", VIDEO_LIMIT),
        Resource("L15", "checkpoint.pth", (111,), CONTENT + "dev-2.4/L15/weights/checkpoint.pth", MODEL_LIMIT),
        Resource("L15", "setup_colab.sh", (149,), DEP + "dev-2.4/L15/setup_colab.sh",
                 manual="script", dest="", note="в оригинале wget -q URL -O- | bash"),
        Resource("L15", "mdp.py", (149,), DEP + "dev-2.4/L15/mdp.py", manual="program"),
    ]
    catalog: dict[str, dict[str, Resource]] = {}
    for item in rows:
        catalog.setdefault(item.lecture, {})[item.name] = item
    return catalog


CATALOG = _catalog()
LECTURES = tuple(sorted(CATALOG))
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
LECTURE_RE = re.compile(r"L0?([4-9]|1[0-5])")
MANUAL_HINTS = {
    "html": "HTML-страница не загружается как данные: откройте оригинал вручную в браузере "
            "или сохраните отдельно в {dest} и проверьте содержимое.",
    "program": "Программный файл .py не скачивается автоматически: перенесите {name} вручную в "
               "{dest}, проверьте содержимое и SHA-256 (Get-FileHash -Algorithm SHA256).",
    "script": "Shell-скрипт .sh не скачивается и не исполняется автоматически{note}: при "
              "необходимости перенесите {name} вручную в {dest} и проверьте SHA-256.",
    "dynamic": "Ссылка задана динамически через $URL; автоматическая загрузка не выполняется: "
               "укажите явный источник и перенесите {name} вручную в {dest}, проверив содержимое.",
    "git": "git clone не выполняется автоматически: при необходимости вручную выполните "
           "{note} в {dest} и проверьте содержимое и коммит.",
}


def normalize_lecture(value: str) -> str:
    match = isinstance(value, str) and LECTURE_RE.fullmatch(value.strip().upper())
    if not match:
        raise AssetError(f"неизвестная лекция {value!r}; ожидается L04..L15")
    return f"L{int(match.group(1)):02d}"


def validate_url(url: str) -> str:
    if (not isinstance(url, str) or not url or not url.isascii()
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url)):
        raise AssetError("недопустимый URL")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError as exc:
        raise AssetError(f"некорректный порт в URL: {url}") from exc
    if (parts.scheme != "https" or parts.username is not None or parts.password is not None
            or (parts.hostname or "").lower() != ALLOWED_HOST or port not in (None, 443)
            or not parts.path.startswith("/repo/EduNet-")):
        raise AssetError(f"URL вне whitelist HTTPS {ALLOWED_HOST}/repo/EduNet-: {url}")
    return url


def _validate_catalog() -> None:
    for lecture, items in CATALOG.items():
        if not re.fullmatch(r"L(0[4-9]|1[0-5])", lecture) or not items:
            raise AssetError(f"некорректный каталог лекции: {lecture}")
        for name, item in items.items():
            bad = (item.lecture != lecture or item.name != name or not SAFE_NAME.fullmatch(name)
                   or not item.cells or any(not isinstance(c, int) or c < 0 for c in item.cells)
                   or (item.dest and not SAFE_NAME.fullmatch(item.dest)))
            if bad:
                raise AssetError(f"некорректное описание ресурса: {lecture}/{name}")
            if item.url is not None:
                validate_url(item.url)
            if item.manual is None:
                if not item.url or not item.limit or item.dest == "" or (
                        item.reuse is not None and item.reuse not in REUSE):
                    raise AssetError(f"неполное описание данных: {lecture}/{name}")
            elif item.manual not in MANUAL_HINTS:
                raise AssetError(f"неизвестный тип ручного ресурса: {lecture}/{name}")


_validate_catalog()


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5
    max_repeats = 2

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urljoin(req.full_url, newurl)
        if (urlsplit(target).hostname or "").lower() != (urlsplit(req.full_url).hostname or "").lower():
            raise AssetError(f"редирект на другой хост заблокирован: {target}")
        validate_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def urlopen(request, timeout=DEFAULT_TIMEOUT):
    opener = urllib.request.build_opener(SafeRedirectHandler())
    previous = getattr(urllib.request, "_opener", None)
    urllib.request.install_opener(opener)
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    finally:
        urllib.request.install_opener(previous)


def get_resource(lecture: str, name: str) -> Resource:
    lecture = normalize_lecture(lecture)
    item = CATALOG[lecture].get(name)
    if item is None:
        raise AssetError(f"ресурс {name!r} не найден в каталоге {lecture}")
    return item


def manual_hint(res: Resource) -> str:
    dest = res.destination or f"storage/live/{res.lecture}/{res.dest_name or res.name}"
    note = f" ({res.note})" if res.note else ""
    return MANUAL_HINTS.get(res.manual or "", "Ресурс {name} переносится вручную в {dest}.").format(
        name=res.name, dest=dest, note=note)


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _work_dir(root: Path, lecture: str, create: bool) -> Path:
    for relative in (("storage",), ("storage", "live"), ("storage", "live", lecture)):
        current = root.joinpath(*relative)
        if _is_link(current):
            raise AssetError(f"ссылка вместо каталога запрещена: {current}")
        if current.exists() and not current.is_dir():
            raise AssetError(f"ожидался каталог: {current}")
    work = root / "storage" / "live" / lecture
    if create:
        work.mkdir(parents=True, exist_ok=True)
        if work.resolve().parent != (root / "storage" / "live").resolve() or work.resolve().name != lecture:
            raise AssetError(f"небезопасный рабочий каталог: {work}")
    return work


def _safe_dest(work: Path, res: Resource) -> Path:
    name = res.dest_name
    if not name or not SAFE_NAME.fullmatch(name) or name in {".", ".."}:
        raise AssetError(f"недопустимое имя файла: {name!r}")
    return work / name


def _dest_state(dest: Path) -> tuple[str, str | None]:
    if _is_link(dest):
        return "unsafe", "назначение является ссылкой"
    if dest.exists():
        return ("present", None) if dest.is_file() else ("unsafe", "назначение не является файлом")
    return "missing", None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _new_temp(work: Path, name: str) -> Path:
    fd, temporary = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=work)
    os.close(fd)
    return Path(temporary)


def _publish(tmp: Path, dest: Path) -> bool:
    """Атомарно опубликовать без перезаписи: hardlink или Windows rename."""
    if _is_link(dest) or dest.exists():
        return False
    try:
        os.link(tmp, dest)
    except FileExistsError:
        return False
    except OSError as link_error:
        if os.name != "nt":
            raise AssetError(
                f"не удалось опубликовать без перезаписи (нужна поддержка hardlink): {dest}") from link_error
        try:
            os.rename(tmp, dest)  # В Windows os.rename не перезаписывает dest.
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            if _is_link(dest) or dest.exists():
                return False
            raise AssetError(f"не удалось опубликовать без перезаписи: {dest}: {exc}") from exc
    else:
        tmp.unlink(missing_ok=True)
        return True


def _header(headers, name: str):
    if headers is None:
        return None
    for key, value in (headers.items() if hasattr(headers, "items") else ()):
        if str(key).lower() == name.lower():
            return value
    try:
        return headers.get(name)
    except Exception:
        return None


def _looks_html(prefix: bytes, headers) -> bool:
    content_type = _header(headers, "Content-Type")
    if isinstance(content_type, str) and content_type.split(";", 1)[0].strip().lower() in {
            "text/html", "application/xhtml+xml"}:
        return True
    text = prefix.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return text.startswith((b"<!doctype html", b"<html", b"<head", b"<body", b"<title", b"<script"))


def _parse_declared(res: Resource, headers) -> int | None:
    raw = _header(headers, "Content-Length")
    if raw is None:
        return None
    try:
        declared = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise AssetError(f"{res.url}: некорректный Content-Length") from exc
    if declared < 0:
        raise AssetError(f"{res.url}: некорректный Content-Length")
    if declared > res.limit:
        raise AssetError(f"{res.url}: размер {declared} больше лимита {res.limit} байт")
    return declared


def _stream(res: Resource, response, headers, declared, tmp: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    total = 0
    first = True
    with tmp.open("wb") as out:
        while True:
            chunk = response.read(min(CHUNK, res.limit - total + 1))
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray)):
                raise AssetError(f"{res.url}: ответ не является двоичными данными")
            chunk = bytes(chunk)
            total += len(chunk)
            if total > res.limit:
                raise AssetError(f"{res.url}: превышен лимит {res.limit} байт")
            if first:
                if _looks_html(chunk, headers):
                    raise AssetError(f"{res.url}: получена HTML-страница вместо данных")
                first = False
            digest.update(chunk)
            out.write(chunk)
        out.flush()
        os.fsync(out.fileno())
    if total == 0:
        raise AssetError(f"{res.url}: получен пустой ответ")
    if declared is not None and total != declared:
        raise AssetError(f"{res.url}: неполный ответ ({total} из {declared} байт)")
    return total, digest.hexdigest()


def _download_to_temp(res: Resource, work: Path, opener, timeout: float) -> tuple[Path, int, str]:
    validate_url(res.url or "")
    tmp = _new_temp(work, res.name)
    try:
        request = urllib.request.Request(res.url, headers={"User-Agent": "MLStudio-live-assets/1.0"})
        open_func = opener or urlopen
        try:
            with open_func(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                if status is not None and status != 200:
                    raise AssetError(f"{res.url}: HTTP {status}")
                geturl = getattr(response, "geturl", None)
                final_url = geturl() if callable(geturl) else res.url
                validate_url(final_url if isinstance(final_url, str) else res.url)
                headers = getattr(response, "headers", None)
                declared = _parse_declared(res, headers)
                total, sha = _stream(res, response, headers, declared, tmp)
                return tmp, total, sha
        except urllib.error.HTTPError as exc:
            raise AssetError(f"{res.url}: HTTP {exc.code} {exc.reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise AssetError(f"{res.url}: тайм-аут загрузки") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise AssetError(f"{res.url}: тайм-аут загрузки") from exc
            raise AssetError(f"{res.url}: сетевая ошибка: {exc.reason}") from exc
        except OSError as exc:
            raise AssetError(f"{res.url}: ошибка ввода-вывода/сети: {exc}") from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_manifest(path: Path, lecture: str) -> dict:
    if not path.exists() and not _is_link(path):
        return {"lecture": lecture, "resources": {}}
    if _is_link(path) or not path.is_file():
        raise AssetError(f"небезопасный файл манифеста: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AssetError(f"повреждён манифест {path}: {exc}") from exc
    if (not isinstance(data, dict) or not isinstance(data.get("resources"), dict)
            or data.get("lecture") != lecture):
        raise AssetError(f"манифест {path}: чужой формат или другая лекция; не перезаписывается")
    return data


def _save_manifest(path: Path, data: dict) -> None:
    if _is_link(path) or (path.exists() and not path.is_file()):
        raise AssetError(f"небезопасный файл манифеста: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _dataset_path(root: Path, dataset: str, relative: str) -> Path:
    current = root
    for part in ("storage", "datasets", dataset) + tuple(relative.split("/")):
        current = current / part
        if _is_link(current):
            raise AssetError(f"ссылка в datasets запрещена: {current}")
    if not current.is_relative_to(root / "storage" / "datasets" / dataset):
        raise AssetError("небезопасный путь datasets")
    return current


def _reuse_candidate(res: Resource, root: Path) -> dict | None:
    if not res.reuse:
        return None
    spec = REUSE[res.reuse]
    try:
        raw = _dataset_path(root, spec.dataset, spec.raw)
        manifest_path = _dataset_path(root, spec.dataset, "source.json")
        if not raw.is_file() or not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        size = raw.stat().st_size
        with raw.open("rb") as stream:
            prefix = stream.read(8)
        if not isinstance(manifest, dict) or not 0 < size <= res.limit:
            return None
        if spec.raw.endswith(".zip") and not prefix.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
            return None
        if spec.raw.endswith((".jpg", ".jpeg")) and not prefix.startswith(b"\xff\xd8\xff"):
            return None
        actual_sha = sha256_file(raw)
    except (OSError, UnicodeError, ValueError, AssetError):
        return None
    origin_url = None
    if spec.url_suffix is not None:
        files = manifest.get("files")
        for entry in files if isinstance(files, list) else []:
            if (isinstance(entry, dict) and entry.get("name") == spec.raw
                    and isinstance(entry.get("url"), str) and entry["url"].endswith(spec.url_suffix)
                    and entry.get("sha256") == actual_sha and entry.get("bytes", size) == size):
                origin_url = entry["url"]
                break
        if origin_url is None:
            return None
    elif manifest.get("lecture_url") == res.url and manifest.get("sha256") == actual_sha:
        origin_url = manifest.get("url")
    else:
        return None
    return {
        "dataset": spec.dataset, "raw": spec.raw, "path": raw, "bytes": size,
        "sha256": actual_sha,
        "origin_url": origin_url if isinstance(origin_url, str) else None,
        "lecture_url": manifest.get("lecture_url") if isinstance(manifest.get("lecture_url"), str) else None,
    }


def _source_record(res: Resource, candidate: dict) -> dict:
    return {
        "type": "dataset", "dataset": candidate["dataset"],
        "path": f"storage/datasets/{candidate['dataset']}/{candidate['raw']}",
        "manifest": f"storage/datasets/{candidate['dataset']}/source.json",
        "url": res.url, "origin_url": candidate["origin_url"],
        "lecture_url": candidate["lecture_url"], "sha256": candidate["sha256"],
    }


def _copy_reuse(candidate: dict, work: Path, name: str) -> tuple[Path, int, str]:
    tmp = _new_temp(work, name)
    try:
        digest = hashlib.sha256()
        total = 0
        with candidate["path"].open("rb") as stream, tmp.open("wb") as out:
            while chunk := stream.read(CHUNK):
                total += len(chunk)
                if total > candidate["bytes"]:
                    raise AssetError("размер файла datasets изменился при копировании")
                digest.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        sha = digest.hexdigest()
        if total != candidate["bytes"] or sha != candidate["sha256"]:
            raise AssetError("файл datasets изменился при копировании")
        return tmp, total, sha
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _existing_result(res: Resource, dest: Path) -> dict:
    return {
        "status": "exists", "lecture": res.lecture, "name": res.name,
        "cells": list(res.cells), "url": res.url,
        "destination": f"storage/live/{res.lecture}/{res.dest_name}",
        "bytes": dest.stat().st_size, "sha256": sha256_file(dest),
        "source": {"type": "existing", "url": res.url},
        "hint": "файл уже существует и не перезаписывается",
    }


def _place(res: Resource, dest: Path, tmp: Path, total: int, sha: str, source: dict,
           manifest_path: Path, manifest: dict, status: str) -> dict:
    try:
        if not _publish(tmp, dest):
            return _existing_result(res, dest)
        record = {
            "name": res.name, "lecture": res.lecture, "cells": list(res.cells),
            "url": res.url, "destination": f"storage/live/{res.lecture}/{res.dest_name}",
            "bytes": total, "sha256": sha, "source": source,
            "downloaded": date.today().isoformat(),
        }
        manifest["resources"][res.name] = record
        try:
            _save_manifest(manifest_path, manifest)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        hint = f"скачано {res.url}" if status == "downloaded" else "взято из datasets без сети"
        return {"status": status, **record, "hint": hint}
    finally:
        tmp.unlink(missing_ok=True)


def fetch(lecture: str, name: str, *, root: Path | str | None = None, opener=None,
          timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Подготовить ровно один явно выбранный ресурс в storage/live/Lxx/имя."""
    res = get_resource(lecture, name)
    if res.manual is not None:
        raise AssetError(manual_hint(res))
    root = Path(ROOT if root is None else root)
    work = _work_dir(root, res.lecture, create=True)
    dest = _safe_dest(work, res)
    state, error = _dest_state(dest)
    if state == "unsafe":
        raise AssetError(f"{error}: {dest}")
    if state == "present":
        return _existing_result(res, dest)
    manifest_path = work / MANIFEST_NAME
    manifest = _load_manifest(manifest_path, res.lecture)
    candidate = _reuse_candidate(res, root)
    if candidate is not None:
        tmp, total, sha = _copy_reuse(candidate, work, res.dest_name)
        return _place(res, dest, tmp, total, sha, _source_record(res, candidate),
                      manifest_path, manifest, "reused")
    tmp, total, sha = _download_to_temp(res, work, opener, timeout)
    return _place(res, dest, tmp, total, sha, {"type": "https", "url": res.url},
                  manifest_path, manifest, "downloaded")


def inventory(lecture: str, *, root: Path | str | None = None) -> list[dict]:
    """Read-only инвентаризация ресурсов лекции: без сети и без изменений."""
    lecture = normalize_lecture(lecture)
    root = Path(ROOT if root is None else root)
    work = root / "storage" / "live" / lecture
    work_error = None
    try:
        work = _work_dir(root, lecture, create=False)
    except AssetError as exc:
        work_error = str(exc)
    rows = []
    for name, res in CATALOG[lecture].items():
        row = {
            "lecture": lecture, "name": name, "cells": list(res.cells), "url": res.url,
            "destination": res.destination, "kind": "manual" if res.manual else "data",
        }
        dest = None if (res.manual or work_error) else _safe_dest(work, res)
        candidate = None
        if res.manual is not None:
            row.update(status="manual", manual=res.manual, hint=manual_hint(res))
        elif work_error:
            row.update(status="unsafe", error=work_error)
        else:
            state, error = _dest_state(dest)
            if state == "present":
                row.update(status="present", bytes=dest.stat().st_size, sha256=sha256_file(dest))
            elif state == "unsafe":
                row.update(status="unsafe", error=error)
            elif (candidate := _reuse_candidate(res, root)) is not None:
                row.update(
                    status="reuse", bytes=candidate["bytes"], sha256=candidate["sha256"],
                    reuse=f"storage/datasets/{candidate['dataset']}/{candidate['raw']}",
                    source=_source_record(res, candidate))
            else:
                row.update(status="missing")
        rows.append(row)
    return rows


def _format_inventory(lecture: str, rows: list[dict]) -> list[str]:
    manual = sum(row["kind"] == "manual" for row in rows)
    lines = [f"{lecture}: ресурсов {len(rows)} (данные {len(rows) - manual}, вручную {manual})"]
    counts: dict[str, int] = {}
    for row in rows:
        status = row["status"]
        counts[status] = counts.get(status, 0) + 1
        parts = [f"{status.upper():7} cell={','.join(map(str, row['cells']))}",
                 f"dest={row.get('destination') or '-'}", f"from={row.get('url') or '-'}"]
        for key, label in (("reuse", "via"), ("bytes", "bytes"), ("sha256", "sha256"), ("error", "error")):
            if row.get(key) not in (None, ""):
                parts.append(f"{label}={row[key]}")
        lines.append(" ".join(parts))
        if status == "missing":
            lines.append(f"  подготовить: .venv\\Scripts\\python.exe -m tools.live_assets "
                         f"{lecture} --fetch {row['name']}")
        elif status == "manual":
            lines.append(f"  вручную: {row['hint']}")
    lines.append(f"Итого {lecture}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return lines


def _format_fetch(result: dict) -> str:
    dest = result.get("destination") or "-"
    if result["status"] == "exists":
        return (f"OK {result['lecture']} {result['name']}: уже существует dest={dest} "
                f"(не перезаписан), bytes={result.get('bytes')} sha256={result.get('sha256')}")
    cells = ",".join(str(c) for c in result["cells"])
    line = (f"OK {result['lecture']} {result['name']}: cell={cells} dest={dest} "
            f"from={result.get('url') or '-'} status={result['status']} "
            f"bytes={result.get('bytes')} sha256={result.get('sha256')}")
    source = result.get("source") or {}
    if source.get("type") == "dataset":
        line += f" reuse={source.get('path')} origin={source.get('origin_url')}"
    return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.live_assets",
        description="Инвентаризация и явная подготовка live-ресурсов L04-L15.")
    parser.add_argument("lecture", help="лекция L04..L15")
    parser.add_argument("--fetch", metavar="ИМЯ", help="подготовить только указанный ресурс")
    args = parser.parse_args(argv)
    try:
        lecture = normalize_lecture(args.lecture)
        if args.fetch is not None:
            print(_format_fetch(fetch(lecture, args.fetch, root=ROOT)))
        else:
            for line in _format_inventory(lecture, inventory(lecture, root=ROOT)):
                print(line)
        return 0
    except (AssetError, OSError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
