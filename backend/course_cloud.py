"""Безопасные ссылки на облачный запуск лекций.

URL Google Colab берётся только из backend/course_manifest.json по текущему
индексу лекции; содержимое пользовательских ноутбуков для ссылок не читается.
Имя установленного ноутбука возвращается без пути — только для подсказки о
ручном импорте в DataSphere.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "backend" / "course_manifest.json"
DATASPHERE_URL = "https://datasphere.yandex.cloud/"
EXPECTED_COUNT = 15
COLAB_HOST = "colab.research.google.com"
_COLAB_PATH = re.compile(r"^/drive/[A-Za-z0-9_-]+$")
_NOTEBOOK_NAME = re.compile(r"^L\d{2}_.+\.ipynb$")


def safe_colab_url(value: object) -> str | None:
    """Вернуть исходный URL, только если это https-ссылка Colab /drive/<id>."""
    if not isinstance(value, str) or not value or len(value) > 512 or value != value.strip():
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme != "https" or parts.netloc != COLAB_HOST:
        return None
    if parts.username or parts.password or parts.port:
        return None
    if parts.query or parts.fragment or not _COLAB_PATH.fullmatch(parts.path):
        return None
    return value


def _load_manifest(path: Path | str) -> list | None:
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rows if isinstance(rows, list) and len(rows) == EXPECTED_COUNT else None


def lecture_cloud_links(notebooks, manifest_path: Path | str = MANIFEST_PATH) -> list[dict[str, str | None]]:
    """Сопоставить установленные ноутбуки с manifest по индексу лекции."""
    rows = _load_manifest(manifest_path)
    result: list[dict[str, str | None]] = []
    for index, notebook in enumerate(notebooks):
        code = f"L{index + 1:02d}"
        name = Path(notebook).name
        if not name.startswith(code + "_") or not _NOTEBOOK_NAME.fullmatch(name):
            name = None
        url = None
        if name is not None and rows is not None and index < len(rows):
            row = rows[index]
            if isinstance(row, dict):
                declared = row.get("file")
                if (
                    isinstance(declared, str)
                    and declared.startswith(code + "_")
                    and _NOTEBOOK_NAME.fullmatch(declared)
                ):
                    url = safe_colab_url(row.get("colab_url_on_page"))
        result.append({"colab_url": url, "notebook_name": name})
    return result
