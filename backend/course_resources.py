"""Read-only catalog of supported course materials and lesson resources.

The catalog is assembled from the real declarations already used by live
lectures, asset/data actions, GitHub originals, CIFAR-10 Python, reading
illustrations and the local ML Studio reserves.  Opening it never writes,
downloads, launches Python/Jupyter, imports model libraries or hashes large
files.  Preparation is delegated to the existing fixed-action APIs only.
"""
from __future__ import annotations

import json
import os
import re
import stat
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Request

from . import (
    cifar10_python,
    l06_weights,
    l13_ddpm,
    live_materials,
    live_setup,
    live_setup_actions,
    reading_ui,
)
from .live import _check_host
from .live_course_io import l05_templates_available
from tools import download_airline, download_mnist, live_assets

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-live"
LECTURES = tuple(f"L{i:02d}" for i in range(1, 16))
BUNDLED_HELP = "Установите полный комплект ноутбуков: .\\install-course.bat --source bundled, затем перезапустите ML Studio."
GITHUB_LABEL = "GitHub авторов курса · EPC-MSU/EduNet-content"
ORIGINAL_LABEL = "Первоисточник · edunet.kea.su"
SOURCE_OPTIONS = [
    {"id": "original", "label": ORIGINAL_LABEL},
    {"id": "github", "label": GITHUB_LABEL},
]
router = APIRouter(prefix="/api/course/resources", tags=["course-resources"])


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


@lru_cache(maxsize=16)
def _requirement_entries(root: str, filename: str, _seen: tuple[str, ...] = ()) -> tuple[tuple[str, str], ...]:
    """Return (canonical, display) requirements from a fixed project file."""
    base = Path(root)
    if filename in _seen or not filename or "/" in filename or "\\" in filename:
        return ()
    path = base / filename
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    result: list[tuple[str, str]] = []
    seen = (*_seen, filename)
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            parts = line.split(None, 1)
            nested = Path(parts[1].strip()).name if len(parts) == 2 else ""
            result.extend(_requirement_entries(root, nested, seen))
            continue
        if line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if match:
            display = match.group(1)
            result.append((_canonical(display), display))
    return tuple(dict.fromkeys(result))


def _is_link(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _probe(root: Path, parts: tuple[str, ...], *, want_dir: bool = False) -> tuple[str, os.stat_result | None]:
    """Return (missing|present|unsafe, stat) without following links."""
    if not parts or any(part in ("", ".", "..") or "/" in part or "\\" in part for part in parts):
        return "unsafe", None
    current = root
    try:
        if not current.exists() or not current.is_dir():
            return "missing", None
        for index, part in enumerate(parts):
            current = current / part
            try:
                st = os.lstat(current)
            except FileNotFoundError:
                return "missing", None
            except OSError:
                return "unsafe", None
            if _is_link(st):
                return "unsafe", None
            last = index == len(parts) - 1
            if not last or want_dir:
                if not stat.S_ISDIR(st.st_mode):
                    return "unsafe", st
                if last:
                    return "present", st
            else:
                if not stat.S_ISREG(st.st_mode):
                    return "unsafe", st
                return "present", st
    except OSError:
        return "unsafe", None
    return "missing", None


def _relative_file_state(root: Path, relative: str) -> tuple[str, int | None]:
    parts = tuple(relative.split("/"))
    state, st = _probe(root, parts)
    if state == "present" and st is not None:
        return "present", int(st.st_size)
    return state, None


def _load_json_file(root: Path, relative: str) -> object | None:
    parts = tuple(relative.split("/"))
    state, _ = _probe(root, parts)
    if state != "present":
        return None
    try:
        return json.loads((root.joinpath(*parts)).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None


def _lecture_title(index: int, catalog_rows: list | None) -> tuple[str, dict | None]:
    if catalog_rows and index < len(catalog_rows):
        row = catalog_rows[index]
        if isinstance(row, dict) and isinstance(row.get("title"), str) and row["title"].strip():
            return row["title"].strip(), row
    return f"Лекция {LECTURES[index]}", None


def _manifest_names() -> list[str]:
    data = _load_json_file(ROOT, "backend/course_manifest.json")
    if not isinstance(data, list):
        return ["" for _ in LECTURES]
    result = []
    for row in data[:15]:
        result.append(row.get("file") if isinstance(row, dict) and isinstance(row.get("file"), str) else "")
    return result + [""] * (15 - len(result))


def _notebook_status(index: int, inspection, manifest_names: list[str]) -> dict:
    paths = getattr(inspection, "notebooks", None) if inspection is not None else None
    available = bool(getattr(inspection, "available", False)) and isinstance(paths, (list, tuple)) and index < len(paths)
    name = manifest_names[index] if index < len(manifest_names) else ""
    if available:
        path = Path(paths[index])
        try:
            st = path.stat()
        except OSError:
            st = None
        if st is not None and st.st_size > 0:
            return {"state": "ready", "name": path.name, "bytes": int(st.st_size)}
        if path.name:
            name = path.name
    return {"state": "manual", "name": name or None, "bytes": None, "hint": BUNDLED_HELP}


def _library_groups(index: int, installed: set[str]) -> dict:
    lecture = LECTURES[index]
    own = f"l{index + 1:02d}"
    candidates = [
        ("install:base", "Базовые библиотеки", "requirements-live-roll.txt"),
        ("install:l03", "Библиотеки L03", "requirements-live-l03.txt"),
        ("install:l06-start", "Минимум L06", "requirements-live-roll-l06-start.txt"),
    ]
    group = live_setup_actions.LECTURE_ACTION_GROUPS.get(own)
    if group:
        filename = live_setup_actions.GROUP_REQUIREMENTS.get(group)
        if filename:
            candidates.append((f"install:{own}", f"Библиотеки {lecture}", filename))
    groups = []
    all_missing = 0
    all_total = 0
    for action, label, filename in candidates:
        if not live_setup_actions.allowed(index, action):
            continue
        entries = _requirement_entries(str(ROOT), filename)
        names = [display for _canonical_name, display in entries]
        missing = [display for canonical, display in entries if canonical not in installed]
        all_missing += len(missing)
        all_total += len(names)
        groups.append({
            "action": action,
            "label": label,
            "packages": names,
            "missing": missing,
            "missing_count": len(missing),
            "total": len(names),
            "state": "ready" if not missing else ("missing" if len(missing) == len(names) else "partial"),
        })
    if all_total == 0:
        state = "ready"
    elif all_missing == 0:
        state = "ready"
    elif all_missing == all_total:
        state = "missing"
    else:
        state = "partial"
    return {
        "state": state,
        "installed": all_total - all_missing,
        "total": all_total,
        "missing": all_missing,
        "groups": groups,
        "note": "Библиотеки Python-ячеек ставятся отдельно в общее .venv-live и не входят в подготовку материалов.",
    }


def _asset_manifest(root: Path, lecture: str) -> dict:
    data = _load_json_file(root, f"storage/live/{lecture}/live_assets.json")
    if not isinstance(data, dict) or data.get("lecture") != lecture or not isinstance(data.get("resources"), dict):
        return {}
    return data["resources"]


def _asset_state(root: Path, res, manifest: dict) -> tuple[str, str | None, bool]:
    """Return (state, reason, offline_capable) for one live asset declaration."""
    if res.manual is not None:
        return "manual", None, False
    if not res.dest_name:
        return "manual", None, False
    state, size = _relative_file_state(root, f"storage/live/{res.lecture}/{res.dest_name}")
    if state == "unsafe":
        return "conflict", "Небезопасный путь файла в папке лекции.", False
    if state == "present":
        record = manifest.get(res.name) if isinstance(manifest, dict) else None
        if isinstance(record, dict) and record.get("destination") == res.destination:
            stored_size = record.get("bytes")
            if isinstance(stored_size, int) and not isinstance(stored_size, bool) and stored_size == size:
                return "ready", "Файл уже есть; размер совпадает с записью подготовки. Целостность при открытии не перепроверяется.", False
        return "unverified", "Файл уже есть на диске; целостность не проверялась.", False
    return "available", None, False


def _manual_hint(res) -> str:
    kind = res.manual
    if kind == "program":
        return "Программный файл .py не скачивается автоматически: подготовьте его вручную в папке лекции."
    if kind == "script":
        return "Shell-скрипт .sh не скачивается и не исполняется автоматически."
    if kind == "dynamic":
        return "Ссылка задаётся динамически: автоматическая загрузка не выполняется; подготовьте файл вручную."
    if kind == "git":
        return "Репозиторий не клонируется автоматически; при необходимости подготовьте его вручную."
    if kind == "html":
        return "HTML-страница не загружается как данные: сохраните или подготовьте её вручную."
    return "Файл переносится вручную в папку лекции."


def _cells(cells) -> list[int]:
    return [int(cell) for cell in cells or () if isinstance(cell, int) and not isinstance(cell, bool)]


def _source(action: str, label: str, *, size_bytes: int | None = None) -> dict:
    return {"id": "default", "label": label, "action": action, "size_bytes": size_bytes}


def _data_meta() -> dict[tuple[int, str], dict]:
    airline_host = urlsplit(download_airline.MIRROR_URL).hostname or "github"
    mnist_host = urlsplit(download_mnist.MIRROR_URL).hostname or "зеркало"
    mnist_bytes = sum(int(spec["bytes"]) for spec in download_mnist.FILES)
    return {
        (1, "data:anscombe"): {
            "name": "anscombe.csv", "title": "Anscombe для №162",
            "purpose": "Данные Anscombe для ячейки №162; файлы для №36, №69, №71, №73 копируются из встроенных ресурсов.",
            "cells": [162], "files": ["anscombe.csv"],
            "source_label": "Внешний источник · GitHub mwaskom/seaborn-data (если нет локальной копии)",
            "size_bytes": None,
        },
        (2, "data:l03"): {
            "name": "heart.csv, cal_housing_py3.pkz", "title": "Наборы L03: Heart Disease и California Housing",
            "purpose": "Данные для ячеек №127, №157, №203, №256, №310, №416.",
            "cells": [127, 157, 203, 256, 310, 416], "files": ["heart.csv", "cal_housing_py3.pkz"],
            "source_label": "Heart Disease · GitHub; California Housing · sklearn",
            "size_bytes": None, "requires_venv": True,
        },
        (4, "data:mnist"): {
            "name": "MNIST", "title": "MNIST для №314",
            "purpose": "Локальная копия MNIST (4 архивных файла) для ячейки №314.",
            "cells": [314], "files": ["MNIST"], "source_label": f"Зеркало MNIST · {mnist_host}",
            "size_bytes": mnist_bytes,
        },
        (6, "data:mnist"): {
            "name": "MNIST", "title": "MNIST для №10",
            "purpose": "Локальная копия MNIST (4 архивных файла) для первого примера №10 и далее.",
            "cells": [10], "files": ["MNIST"], "source_label": f"Зеркало MNIST · {mnist_host}",
            "size_bytes": mnist_bytes,
        },
        (8, "data:airline"): {
            "name": download_airline.FILENAME, "title": "AirPassengers для №27–34",
            "purpose": "Проверяемая временная серия AirPassengers для ячеек №27–34.",
            "cells": [27, 28, 29, 30, 31, 32, 33, 34], "files": [download_airline.FILENAME],
            "source_label": f"Проверяемый источник · {airline_host}",
            "size_bytes": download_airline.BYTES,
        },
        (11, "data:mnist"): {
            "name": "MNIST", "title": "MNIST для №166",
            "purpose": "Локальная копия MNIST (4 архивных файла) для ячейки №166.",
            "cells": [166], "files": ["MNIST"], "source_label": f"Зеркало MNIST · {mnist_host}",
            "size_bytes": mnist_bytes,
        },
    }


def _data_state(root: Path, index: int, action: str, meta: dict, available_files: set[str]) -> tuple[str, str | None, bool, str | None]:
    """Return state, reason, offline-capable, replaced hint."""
    lecture = LECTURES[index]
    if action == "data:anscombe":
        raw_rel = "storage/datasets/anscombe/raw/anscombe.csv"
        raw_state, raw_size = _relative_file_state(root, raw_rel)
        man_state, _ = _relative_file_state(root, "storage/datasets/anscombe/source.json")
        if raw_state == "unsafe" or man_state == "unsafe":
            return "conflict", "Небезопасный путь данных Anscombe.", False, None
        if raw_state == "present":
            try:
                blob = (root / raw_rel).read_bytes()
                valid = blob.startswith(b"dataset,x,y") and len(blob.splitlines()) == 45
            except OSError:
                valid = False
            if not valid:
                return "conflict", "Локальный файл Anscombe повреждён и не перезаписывается.", False, None
            if man_state == "present":
                return "ready", "Данные Anscombe уже есть; метаданные на месте.", False, None
            return "unverified", "Файл Anscombe есть, метаданные отсутствуют; подготовка проверит его локально без сети.", True, None
        if man_state == "present":
            return "conflict", "Есть метаданные Anscombe без файла данных.", False, None
        return "available", None, False, None
    if action == "data:l03":
        paths = [
            "storage/datasets/heart/raw/heart.csv",
            "storage/datasets/heart/source.json",
            "storage/datasets/california_housing/raw/cal_housing_py3.pkz",
            "storage/datasets/california_housing/source.json",
        ]
        states = [_relative_file_state(root, rel)[0] for rel in paths]
        if "unsafe" in states:
            return "conflict", "Небезопасный путь данных L03.", False, None
        if all(state == "present" for state in states):
            return "ready", "Файлы и метаданные L03 уже есть.", False, None
        if any(state == "present" for state in states):
            return "conflict", "Данные L03 подготовлены частично и не перезаписываются; завершите вручную.", False, None
        if not (root / ".venv-live" / "Scripts" / "python.exe").is_file():
            return "manual", "Сначала установите библиотеки L03 в общее .venv-live (кнопка «Установить» в L03).", False, "Сначала установите библиотеки L03 в .venv-live; затем повторите подготовку данных."
        return "available", None, False, None
    if action == "data:mnist":
        if "MNIST" in available_files:
            raw_dir = root / "storage" / "datasets" / "mnist" / "raw"
            state_manifest, _ = _relative_file_state(root, "storage/datasets/mnist/source.json")
            if state_manifest == "present":
                return "ready", "Файлы MNIST есть; размеры совпадают. Полная проверка хешей выполняется при подготовке/запуске.", False, None
            # Check that sizes of all declared files match; no hashing on overview.
            sizes_ok = True
            for spec in download_mnist.FILES:
                probe_state, size = _relative_file_state(root, f"storage/datasets/mnist/raw/{spec['name']}")
                if probe_state != "present" or size != spec["bytes"]:
                    sizes_ok = False
                    break
            if sizes_ok:
                return "unverified", "Файлы MNIST присутствуют; проверка контрольных сумм — по действию подготовки (локально).", True, None
            return "available", None, False, None
        raw_dir = root / "storage" / "datasets" / "mnist" / "raw"
        if raw_dir.exists() and not _is_link(os.lstat(raw_dir)):
            try:
                present = [entry.name for entry in raw_dir.iterdir()]
            except OSError:
                present = []
            expected = {spec["name"] for spec in download_mnist.FILES}
            if any(name in expected for name in present):
                # Partial local files: the fixed action validates them and may download missing ones.
                return "available", "Часть файлов MNIST уже есть; подготовка проверит их и не перезапишет повреждённые.", False, None
        return "available", None, False, None
    if action == "data:airline":
        if download_airline.FILENAME in available_files:
            return "ready", "Проверенная копия AirPassengers уже подготовлена.", False, None
        raw_state, _ = _relative_file_state(root, f"storage/datasets/airline/raw/{download_airline.FILENAME}")
        man_state, _ = _relative_file_state(root, "storage/datasets/airline/source.json")
        if raw_state == "unsafe" or man_state == "unsafe":
            return "conflict", "Небезопасный путь данных AirPassengers.", False, None
        if raw_state == "present" and man_state != "present":
            return "unverified", "Файл AirPassengers есть, метаданные отсутствуют; подготовка проверит его локально без сети.", True, None
        if raw_state == "present" or man_state == "present":
            return "conflict", "Локальные файлы или метаданные AirPassengers не совпадают; они не перезаписываются.", False, None
        return "available", None, False, None
    return "manual", "Действие недоступно.", False, None


def _data_items(root: Path, index: int, available_files: set[str]) -> list[dict]:
    result = []
    for (idx, action), meta in _data_meta().items():
        if idx != index or not live_setup_actions.allowed(index, action):
            continue
        state, reason, offline, hint = _data_state(root, index, action, meta, available_files)
        selectable = state == "available" or (state == "unverified" and offline)
        item_hint = hint
        if state == "unverified" and offline and not item_hint:
            item_hint = "Можно проверить и завершить подготовку локально, без сети; существующие файлы не перезаписываются."
        result.append({
            "id": f"{LECTURES[index]}:data:{action.split(':', 1)[1]}",
            "lecture": LECTURES[index], "lecture_index": index, "kind": "data",
            "name": meta["name"], "title": meta["title"], "purpose": meta["purpose"],
            "cells": list(meta["cells"]), "files": list(meta["files"]),
            "state": state, "state_reason": reason, "selectable": selectable,
            "offline": bool(offline), "size_bytes": meta["size_bytes"],
            "sources": [_source(action, meta["source_label"], size_bytes=meta["size_bytes"])] if state != "conflict" or selectable else [],
            "hint": item_hint, "source_label": meta["source_label"],
        })
    return result


def _assets_items(root: Path, index: int) -> list[dict]:
    lecture = LECTURES[index]
    resources = live_assets.CATALOG.get(lecture, {})
    if not resources:
        return []
    manifest = _asset_manifest(root, lecture)
    github_by_name = {
        material.name: material
        for material in live_materials.MATERIALS
        if material.index == index
    }
    result = []
    for name, res in resources.items():
        if res.manual is not None:
            result.append({
                "id": f"{lecture}:manual:{name}", "lecture": lecture, "lecture_index": index,
                "kind": "manual", "name": name, "title": name,
                "purpose": (f"Ячейки {', '.join('№' + str(c) for c in _cells(res.cells))}" if res.cells else "Дополнительный файл лекции"),
                "cells": _cells(res.cells), "files": [name] if res.dest_name else [],
                "state": "manual", "state_reason": _manual_hint(res), "selectable": False,
                "offline": False, "size_bytes": None, "sources": [],
                "hint": _manual_hint(res), "source_label": "Только вручную",
            })
            continue
        if not res.url or not res.dest_name:
            continue
        state, reason, offline = _asset_state(root, res, manifest)
        material = github_by_name.get(name)
        sources = [{
            "id": "original" if material else "default",
            "label": ORIGINAL_LABEL,
            "action": f"asset:{name}",
            "size_bytes": None,
        }]
        if material is not None:
            # GitHub copy can be verified cheaply (three small declared files).
            gh_state, _ = live_materials._inspect(root, material)
            dest_probe, _dest_st = _probe(root, ("storage", "live", lecture, res.dest_name))
            if dest_probe == "present":
                if gh_state == "verified":
                    state, reason, offline = "ready", "Файл проверен по SHA-256 и совпадает с GitHub авторов курса.", False
                elif gh_state == "conflict":
                    if _dest_st is not None and stat.S_ISREG(_dest_st.st_mode):
                        state, reason, offline = "unverified", "Файл уже есть, но не совпадает с GitHub-копией; он не перезаписывается.", False
                    else:
                        state, reason, offline = "conflict", "Небезопасный путь файла материала.", False
            sources.append({
                "id": "github",
                "label": GITHUB_LABEL,
                "action": material.action,
                "size_bytes": material.bytes,
            })
            if state == "available":
                state_fallback_reason = "Выберите источник вручную; при ошибке он не меняется автоматически."
                reason = state_fallback_reason
        else:
            gh_state = None
        # A file already present cannot be verified/re-downloaded by asset action; keep ready/unverified non-selectable.
        selectable = state == "available"
        size_bytes = material.bytes if material is not None else None
        source_label = (GITHUB_LABEL if material is not None and gh_state == "verified"
                        else ORIGINAL_LABEL)
        item = {
            "id": f"{lecture}:asset:{name}", "lecture": lecture, "lecture_index": index,
            "kind": "asset", "name": name, "title": name,
            "purpose": (f"Ячейки {', '.join('№' + str(c) for c in _cells(res.cells))}" if res.cells else "Файл данных лекции"),
            "cells": _cells(res.cells), "files": [res.dest_name],
            "state": state, "state_reason": reason, "selectable": selectable,
            "offline": bool(offline), "size_bytes": size_bytes,
            "sources": sources if state in ("available", "unverified") else [],
            "hint": ("Если в наборах данных уже есть подготовленная копия, она будет использована без сети."
                     if getattr(res, "reuse", None) else None),
            "source_label": source_label,
        }
        if material is not None:
            # Store both source sizes for the source picker, while item size is known only for GitHub.
            item["purpose"] += " · Есть проверяемый GitHub-исходник."
            if state == "available":
                item["size_bytes"] = None
        result.append(item)
    return result


def _extra_manual_items(root: Path, index: int, existing_names: set[str], available_files: set[str]) -> list[dict]:
    lecture = LECTURES[index]
    names = list(live_setup._EXTRA_FILES.get(index, ()))  # fixed backend declaration
    result = []
    for name in names:
        if name in existing_names:
            continue
        state, _ = _relative_file_state(root, f"storage/live/{lecture}/{name}")
        if state == "present" or name in available_files:
            item_state = "unverified"
            reason = "Файл есть на диске; целостность не проверена."
            hint = "Отдельного действия подготовки нет; проверьте файл вручную."
        elif state == "unsafe":
            item_state = "conflict"
            reason = "Небезопасный путь файла."
            hint = None
        else:
            item_state = "manual"
            reason = "Файл не скачивается автоматически."
            hint = "Подготовьте файл вручную в папке лекции или из наборов данных."
        result.append({
            "id": f"{lecture}:extra:{name}", "lecture": lecture, "lecture_index": index,
            "kind": "manual", "name": name, "title": name,
            "purpose": "Дополнительный файл лекции (ожидается в каталоге лекции)",
            "cells": [], "files": [name], "state": item_state, "state_reason": reason,
            "selectable": False, "offline": False, "size_bytes": None,
            "sources": [], "hint": hint, "source_label": "Только вручную",
        })
    return result


def _example_manifest_items() -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {lecture: [] for lecture in LECTURES}
    data = _load_json_file(ROOT, "course-reserve/examples/manifest.json")
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, list):
        return result
    for row in files:
        if not isinstance(row, dict):
            continue
        lecture = row.get("lecture")
        name = row.get("name")
        rel = row.get("path")
        if lecture not in result or not isinstance(name, str) or not isinstance(rel, str):
            continue
        if lecture == "L06" and name in ("2layer-mlstudio.pt", "2layer-mlstudio.json"):
            continue  # represented by the explicit L06 reserve action item
        state, _ = _probe(ROOT, tuple(rel.split("/")))
        size = row.get("bytes") if isinstance(row.get("bytes"), int) and not isinstance(row.get("bytes"), bool) else None
        purpose = "Встроенный пример/резерв ML Studio"
        if name == "wine_quality.zip":
            purpose = "Локальный резерв Wine Quality для L04 (UCI)"
        result[lecture].append({
            "id": f"{lecture}:builtin:{name}", "lecture": lecture, "lecture_index": LECTURES.index(lecture),
            "kind": "builtin", "name": name, "title": name, "purpose": purpose,
            "cells": [], "files": [name],
            "state": "ready" if state == "present" else ("conflict" if state == "unsafe" else "conflict"),
            "state_reason": "Встроенный файл дистрибутива." if state == "present" else "Встроенный файл отсутствует или недоступен.",
            "selectable": False, "offline": False, "size_bytes": size,
            "sources": [], "hint": "Уже входит в дистрибутив ML Studio; скачивание не требуется.",
            "source_label": "В дистрибутиве ML Studio",
        })
    return result


def _animation_items() -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {lecture: [] for lecture in LECTURES}
    data = _load_json_file(ROOT, "course-reserve/animations/manifest.json")
    files = data.get("files") if isinstance(data, dict) else None
    if isinstance(files, list):
        for row in files:
            if not isinstance(row, dict):
                continue
            lecture = row.get("lecture")
            name = row.get("name")
            rel = row.get("path")
            if lecture not in result or not isinstance(name, str) or not isinstance(rel, str):
                continue
            state, _ = _probe(ROOT, tuple(rel.split("/")))
            size = row.get("bytes") if isinstance(row.get("bytes"), int) and not isinstance(row.get("bytes"), bool) else None
            result[lecture].append({
                "id": f"{lecture}:builtin:{name}", "lecture": lecture, "lecture_index": LECTURES.index(lecture),
                "kind": "builtin", "name": name, "title": name,
                "purpose": "Учебная анимация ML Studio (не авторский GIF)",
                "cells": [], "files": [name],
                "state": "ready" if state == "present" else "conflict",
                "state_reason": "Встроенный учебный аналог." if state == "present" else "Файл анимации отсутствует.",
                "selectable": False, "offline": False, "size_bytes": size,
                "sources": [], "hint": "Входит в дистрибутив ML Studio; не заменяет авторские GIF и пользовательский кэш.",
                "source_label": "В дистрибутиве ML Studio · учебный аналог",
                "not_author_original": True,
            })
    interactive = data.get("interactive") if isinstance(data, dict) else None
    if isinstance(interactive, dict) and interactive.get("lecture") in result:
        lecture = interactive["lecture"]
        result[lecture].append({
            "id": f"{lecture}:builtin:momentum", "lecture": lecture, "lecture_index": LECTURES.index(lecture),
            "kind": "builtin", "name": "Momentum", "title": "Интерактив Momentum (учебный аналог)",
            "purpose": "Интерактивная визуализация для L07 №310",
            "cells": [310], "files": [],
            "state": "ready", "state_reason": "Встроенный интерактив ML Studio.",
            "selectable": False, "offline": False, "size_bytes": None,
            "sources": [], "hint": "Работает без сети и отдельного GIF-файла.",
            "source_label": "Встроенный учебный аналог ML Studio",
            "not_author_original": True,
        })
    return result


def _reserve_items(root: Path, index: int) -> list[dict]:
    lecture = LECTURES[index]
    result = []
    if index == 4:
        try:
            ready = bool(l05_templates_available(root))
        except Exception:
            ready = False
        result.append({
            "id": f"{lecture}:reserve:l05", "lecture": lecture, "lecture_index": index,
            "kind": "reserve", "name": "Резервные веса L05 (2 файла)",
            "title": "Резервные веса L05 ML Studio (не авторские)",
            "purpose": "Выбор для шаблонов №15, №16, №19 в окне подготовки лекции",
            "cells": [15, 16, 19],
            "files": ["mlstudio_alt_l05_mnist_linear_weights.txt", "mlstudio_alt_l05_cifar10_linear_weights.txt"],
            "state": "ready" if ready else "conflict",
            "state_reason": "Проверенные локальные файлы есть в дистрибутиве." if ready else "Файлы резерва L05 отсутствуют или не прошли проверку.",
            "selectable": False, "offline": False, "size_bytes": 94589 + 421766,
            "sources": [], "hint": "Не выбирается автоматически вместо авторских весов; выбор доступен в окне «Установить» лекции.",
            "source_label": "В дистрибутиве ML Studio · учебный резерв",
            "not_author_original": True,
        })
    if index == 5:
        status = l06_weights.status(root)
        available = bool(status.get("reserve_available"))
        ready = bool(status.get("reserve_ready"))
        result.append({
            "id": f"{lecture}:reserve:l06", "lecture": lecture, "lecture_index": index,
            "kind": "reserve", "name": "Резервные веса FCNet ML Studio",
            "title": "Резервные веса FCNet ML Studio (не авторские)",
            "purpose": "Резерв для №10–14; не заменяет авторский 2layer.pt автоматически",
            "cells": [10, 12, 14], "files": ["2layer-mlstudio.pt", "2layer-mlstudio.json"],
            "state": "ready" if ready else ("available" if available else "conflict"),
            "state_reason": ("Резерв уже подготовлен в каталоге лекции." if ready else
                             "Резерв есть в дистрибутиве; можно локально подготовить без сети." if available else
                             "Резервные файлы L06 отсутствуют или повреждены."),
            "selectable": bool(available and not ready), "offline": bool(available and not ready),
            "size_bytes": 791859 + 3886,
            "sources": ([_source("weights:reserve", "Локальный резерв ML Studio (без сети)", size_bytes=791859 + 3886)]
                        if available and not ready else []),
            "hint": "Это собственные веса ML Studio, не авторский 2layer.pt; выбор остаётся за пользователем.",
            "source_label": "Локальный резерв ML Studio (без сети)",
            "not_author_original": True,
        })
    if index == 12:
        status = l13_ddpm.status(root)
        available = bool(status.get("available"))
        ready = bool(status.get("reserve_ready"))
        payload_bytes = sum(int(size) for size, _sha in l13_ddpm.FILES.values())
        result.append({
            "id": f"{lecture}:reserve:l13", "lecture": lecture, "lecture_index": index,
            "kind": "reserve", "name": "Учебный аналог DDPM Fashion-MNIST",
            "title": "Учебный аналог DDPM Fashion-MNIST (не оригинал МГУ)",
            "purpose": "Локальный просмотр и адаптации №332, №333, №335",
            "cells": [332, 333, 335], "files": ["samples/0009.png", "metrics.json"],
            "state": "ready" if ready else ("available" if available else "conflict"),
            "state_reason": (status.get("reason") or ("Аналог уже подготовлен локально." if ready else
                             "Доступен в дистрибутиве; можно подготовить локально без сети.")),
            "selectable": bool(available and not ready), "offline": bool(available and not ready),
            "size_bytes": payload_bytes,
            "sources": ([_source("l13:reserve", "Локальный учебный аналог ML Studio (без сети)", size_bytes=payload_bytes)]
                        if available and not ready else []),
            "hint": "Не заменяет авторский ddpm_fmnist_28.zip и не меняет авторский путь; сеть не используется.",
            "source_label": "Локальный учебный аналог ML Studio (без сети)",
            "not_author_original": True,
        })
    if index == 9:
        result.append({
            "id": f"{lecture}:builtin:l10-translator", "lecture": lecture, "lecture_index": index,
            "kind": "builtin", "name": "Учебный переводчик ML Studio",
            "title": "Учебный переводчик ML Studio · офлайн (не авторская модель)",
            "purpose": "№44, №53–55: просмотр переводов и карты внимания без весов",
            "cells": [44, 53, 54, 55], "files": [],
            "state": "ready", "state_reason": "Встроенный учебный пример ML Studio.",
            "selectable": False, "offline": False, "size_bytes": None,
            "sources": [], "hint": "Доступен без весов; weights.npz не входит в поставку и не скачивается.",
            "source_label": "Встроенный учебный пример ML Studio",
            "not_author_original": True,
        })
    return result


def _illustration_items() -> tuple[dict[str, list[dict]], dict]:
    result: dict[str, list[dict]] = {lecture: [] for lecture in LECTURES}
    try:
        info = reading_ui.info()
    except Exception:
        info = None
    packages = info.get("packages") if isinstance(info, dict) else []
    if not isinstance(packages, list):
        packages = []
    by_lecture = {
        item.get("lecture"): item for item in packages
        if isinstance(item, dict) and isinstance(item.get("lecture"), str)
    }
    for index, lecture in enumerate(LECTURES):
        package = by_lecture.get(lecture)
        if not package:
            continue
        images = package.get("images") if isinstance(package.get("images"), int) else 0
        size = package.get("bytes") if isinstance(package.get("bytes"), int) else None
        result[lecture].append({
            "id": f"{lecture}:illustration:package", "lecture": lecture, "lecture_index": index,
            "kind": "illustration", "name": f"{lecture}.zip",
            "title": f"Иллюстрации для чтения · {lecture}",
            "purpose": f"Пакет {lecture}: {images} иллюстраций; проверка на диске и импорт ZIP — в отдельном окне",
            "cells": [], "files": [f"{lecture}.zip"],
            "state": "unverified",
            "state_reason": "Пакет известен по доверенному индексу; наличие на диске при открытии не проверяется.",
            "selectable": False, "offline": False, "size_bytes": size,
            "sources": [], "hint": "Откройте сценарий «Иллюстрации офлайн»: там явная проверка на диске и предпросмотр ZIP.",
            "source_label": "Локальный ZIP специального формата ML Studio",
        })
    special = {
        "id": "illustrations", "title": "Иллюстрации для чтения (L01–L15)",
        "state": "unverified",
        "note": "Тяжёлая проверка диска и импорт ZIP выполняются по явному действию в существующем окне «Иллюстрации офлайн».",
        "packages": len(packages),
        "bindings": info.get("index_bindings") if isinstance(info, dict) else None,
        "bytes": info.get("index_bytes") if isinstance(info, dict) else None,
    }
    return result, special


def _cifar_special() -> dict:
    try:
        raw = cifar10_python.status(5, ROOT)
    except Exception:
        return {
            "id": "cifar10", "title": "CIFAR-10 Python для torchvision",
            "state": "conflict", "lectures": ["L06", "L07", "L08", "L10", "L13"],
            "note": "Не удалось прочитать состояние CIFAR-10 Python.", "cache_state": "conflict",
        }
    cache = raw.get("cache", {}) if isinstance(raw, dict) else {}
    archive = raw.get("archive", {}) if isinstance(raw, dict) else {}
    lecture_rows = raw.get("lectures", []) if isinstance(raw, dict) else []
    states = [row.get("state") for row in lecture_rows if isinstance(row, dict)]
    cache_state = cache.get("state") if isinstance(cache, dict) else "conflict"
    if cache_state == "conflict" or "conflict" in states:
        state = "conflict"
    elif states and all(item == "installed" for item in states):
        state = "ready"
    elif cache_state == "unverified":
        state = "unverified"
    else:
        state = "available"
    return {
        "id": "cifar10", "title": "CIFAR-10 Python для torchvision",
        "state": state, "lectures": list(cifar10_python.ALL_LECTURES),
        "lecture_index": 5,
        "cache_state": cache_state,
        "cache_reason": cache.get("reason") if isinstance(cache, dict) else None,
        "archive_bytes": archive.get("bytes") if isinstance(archive, dict) else None,
        "per_lecture_bytes": archive.get("per_lecture_bytes") if isinstance(archive, dict) else None,
        "all_lectures_bytes": archive.get("all_lectures_bytes") if isinstance(archive, dict) else None,
        "lectures_status": [
            {"lecture": row.get("lecture"), "state": row.get("state"),
             "files_present": row.get("files_present"), "files_total": row.get("files_total"),
             "bytes_needed": row.get("bytes_needed"), "reason": row.get("reason")}
            for row in lecture_rows if isinstance(row, dict)
        ],
        "note": "Один проверяемый архив на пять лекций; загрузка, локальный импорт и проверка — в существующем блоке CIFAR-10 Python.",
    }


def build_overview(catalog_rows: list | None = None, inspection=None) -> dict:
    catalog_rows = catalog_rows if isinstance(catalog_rows, list) else []
    manifest_names = _manifest_names()
    try:
        installed = set(live_setup.installed_packages(env=ENV, root=ROOT))
    except Exception:
        installed = set()
    try:
        available_by_lecture = {
            index: set(live_setup.available_files(index, root=ROOT)) for index in range(15)
        }
    except Exception:
        available_by_lecture = {index: set() for index in range(15)}
    examples = _example_manifest_items()
    animations = _animation_items()
    illustrations, illustration_special = _illustration_items()
    lectures = []
    by_state = {"ready": 0, "available": 0, "manual": 0, "unverified": 0, "conflict": 0}
    total_selectable = 0
    total_offline = 0
    notebooks_ready = 0
    for index, lecture in enumerate(LECTURES):
        title, _row = _lecture_title(index, catalog_rows)
        notebook = _notebook_status(index, inspection, manifest_names)
        if notebook["state"] == "ready":
            notebooks_ready += 1
        libraries = _library_groups(index, installed)
        items = []
        items.extend(_data_items(ROOT, index, available_by_lecture.get(index, set())))
        items.extend(_assets_items(ROOT, index))
        existing_names = {item.get("name") for item in items if isinstance(item.get("name"), str)}
        # Extra declared files are represented as individual manual notes unless covered above.
        extra = _extra_manual_items(ROOT, index, existing_names, available_by_lecture.get(index, set()))
        # L11 annotation photo parts are represented by the real asset action / manual item only.
        items.extend(extra)
        items.extend(examples.get(lecture, []))
        items.extend(animations.get(lecture, []))
        items.extend(_reserve_items(ROOT, index))
        items.extend(illustrations.get(lecture, []))
        # Deduplicate by id deterministically.
        seen_ids = set()
        unique = []
        for item in items:
            if item["id"] in seen_ids:
                continue
            seen_ids.add(item["id"])
            unique.append(item)
        for item in unique:
            state = item.get("state")
            if state in by_state:
                by_state[state] += 1
            if item.get("selectable"):
                total_selectable += 1
            if item.get("selectable") and item.get("offline"):
                total_offline += 1
        lectures.append({
            "index": index, "lecture": lecture, "title": title,
            "notebook": notebook, "libraries": libraries,
            "items": unique,
        })
    summary = {
        "lectures": len(lectures),
        "notebooks_ready": notebooks_ready,
        "items_total": sum(len(item["items"]) for item in lectures),
        "by_state": by_state,
        "selectable": total_selectable,
        "offline_selectable": total_offline,
        "libraries_ready": sum(1 for item in lectures if item["libraries"]["state"] == "ready"),
    }
    return {
        "schema": "mlstudio.course_resources.overview.v1",
        "read_only": True,
        "source_options": SOURCE_OPTIONS,
        "summary": summary,
        "lectures": lectures,
        "special": {"cifar10": _cifar_special(), "illustrations": illustration_special},
        "notice": "Статусы основаны на наличии файлов и сохранённых метаданных; целостность существующих файлов проверяется при подготовке или запуске. Библиотеки .venv-live в подготовку материалов не входят.",
    }


@router.get("/overview")
def overview(request: Request):
    _check_host(request)
    try:
        from .app import catalog, course_inspection
        rows = catalog()
        inspection = course_inspection()
    except Exception:
        rows = []
        inspection = None
    return build_overview(rows, inspection)
