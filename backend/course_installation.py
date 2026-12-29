"""Проверка локального комплекта ноутбуков курса перед показом в ML Studio.

Модуль ничего не скачивает и не исполняет. Он проверяет только имена,
порядковые номера L01..L15, отсутствие дублей и читаемость JSON.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

EXPECTED_COUNT = 15
EXPECTED_CODES = tuple(f"L{number:02d}" for number in range(1, EXPECTED_COUNT + 1))
NOTEBOOK_NAME = re.compile(r"^L(\d{2})_(.+)\.ipynb$")


class _NotebookProblem(ValueError):
    """Понятная причина, по которой конкретный файл не годится для курса."""


@dataclass(frozen=True)
class CourseInspection:
    directory: Path | None
    notebooks: tuple[Path, ...] = ()
    readable: int = 0
    candidates: int = 0
    missing: tuple[str, ...] = ()
    duplicates: dict[str, tuple[str, ...]] = field(default_factory=dict)
    invalid: tuple[str, ...] = ()
    read_errors: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return (
            len(self.notebooks) == EXPECTED_COUNT
            and not self.missing
            and not self.duplicates
            and not self.invalid
            and not self.read_errors
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "expected": EXPECTED_COUNT,
            "candidates": self.candidates,
            "ready": self.readable,
            "missing": list(self.missing),
            "duplicates": {code: list(names) for code, names in self.duplicates.items()},
            "invalid": list(self.invalid),
            "read_errors": list(self.read_errors),
            "issues": list(self.issues),
        }


def _common_parent(paths: list[Path]) -> Path | None:
    parents = {path.parent for path in paths}
    return next(iter(parents)) if len(parents) == 1 else None


def _validate_notebook(path: Path) -> None:
    if not path.exists():
        raise _NotebookProblem("файл не найден")
    if not path.is_file():
        raise _NotebookProblem("это не файл")
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise _NotebookProblem("файл не в кодировке UTF-8") from exc
    except OSError as exc:
        raise _NotebookProblem(f"ошибка чтения: {exc}") from exc
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise _NotebookProblem(f"некорректный JSON (строка {exc.lineno}, столбец {exc.colno})") from exc
    if not isinstance(data, dict):
        raise _NotebookProblem("ожидается JSON-объект ноутбука")
    cells = data.get("cells")
    if not isinstance(cells, list):
        raise _NotebookProblem("нет списка ячеек cells")
    if len(cells) < 2:
        raise _NotebookProblem("слишком мало ячеек (нужно не менее двух)")
    for index, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise _NotebookProblem(f"ячейка {index} не является объектом")
        if not isinstance(cell.get("cell_type"), str) or not cell["cell_type"]:
            raise _NotebookProblem(f"ячейка {index}: не указан cell_type")
        source = cell.get("source")
        if not (
            isinstance(source, str)
            or (isinstance(source, list) and all(isinstance(part, str) for part in source))
        ):
            raise _NotebookProblem(f"ячейка {index}: некорректное поле source")
        if "outputs" in cell:
            outputs = cell["outputs"]
            if not isinstance(outputs, list) or not all(isinstance(item, dict) for item in outputs):
                raise _NotebookProblem(f"ячейка {index}: некорректное поле outputs")


def _missing_message(missing: list[str]) -> str:
    if tuple(missing) == EXPECTED_CODES:
        return "Не найдено ни одного ноутбука курса (L01–L15)."
    return f"Не хватает ноутбуков: {', '.join(missing)} (нет {len(missing)} из {EXPECTED_COUNT})."


def _folder_issue(directory: Path | None) -> str | None:
    if directory is None:
        return "Папка ..\\MSU не найдена (ожидается рядом с папкой ML Studio)."
    try:
        if not directory.exists():
            return "Папка ..\\MSU не найдена (ожидается рядом с папкой ML Studio)."
        if not directory.is_dir():
            return "Путь ..\\MSU существует, но это не папка."
    except OSError as exc:
        return f"Не удалось проверить папку ..\\MSU: {exc}"
    return None


def inspect_course(
    paths: Iterable[Path | str],
    directory: Path | str | None = None,
) -> CourseInspection:
    """Проверить переданные файлы как единый комплект L01..L15.

    Курс доступен только при наличии ровно одного подходящего файла каждого
    номера, без лишних имён и без ошибок чтения. Пути возвращаются строго в
    порядке L01..L15; при любой проблеме список ноутбуков пуст.
    """
    raw_paths = [Path(path) for path in paths]
    directory_path = Path(directory) if directory is not None else _common_parent(raw_paths)
    by_number: dict[int, list[Path]] = {number: [] for number in range(1, EXPECTED_COUNT + 1)}
    invalid: list[str] = []
    duplicates: dict[str, tuple[str, ...]] = {}
    read_errors: list[str] = []
    issues: list[str] = []

    for path in raw_paths:
        match = NOTEBOOK_NAME.fullmatch(path.name)
        if match is None:
            invalid.append(path.name)
            continue
        number = int(match.group(1))
        if not 1 <= number <= EXPECTED_COUNT:
            invalid.append(path.name)
            continue
        by_number[number].append(path)

    if invalid:
        shown = ", ".join(sorted(set(invalid), key=str.casefold))
        issues.append(f"Неподходящие файлы: {shown}. Нужны имена L01_…L15_*.ipynb.")

    ordered: list[Path | None] = [None] * EXPECTED_COUNT
    missing: list[str] = []
    duplicate_groups: list[str] = []
    readable = 0
    for number in range(1, EXPECTED_COUNT + 1):
        code = f"L{number:02d}"
        group = sorted(by_number[number], key=lambda item: (item.name.casefold(), item.name))
        if not group:
            missing.append(code)
            continue
        if len(group) > 1:
            names = tuple(item.name for item in group)
            duplicates[code] = names
            duplicate_groups.append(f"{code} ({', '.join(names)})")
            continue
        path = group[0]
        try:
            _validate_notebook(path)
        except _NotebookProblem as exc:
            message = f"{path.name}: {exc}"
            read_errors.append(message)
            issues.append(f"Не удалось прочитать {message}")
        else:
            ordered[number - 1] = path
            readable += 1

    if duplicate_groups:
        issues.append("Дубликаты номеров: " + "; ".join(duplicate_groups) + ".")
    if missing and raw_paths:
        issues.append(_missing_message(missing))
    if not raw_paths:
        folder_issue = _folder_issue(directory_path)
        issues.insert(0, folder_issue or "Не найдено ни одного ноутбука курса (L01–L15).")

    available = not (missing or duplicates or invalid or read_errors) and all(
        path is not None for path in ordered
    )
    notebooks = tuple(path for path in ordered if path is not None) if available else ()
    return CourseInspection(
        directory=directory_path,
        notebooks=notebooks,
        readable=readable,
        candidates=len(raw_paths),
        missing=tuple(missing),
        duplicates=duplicates,
        invalid=tuple(sorted(set(invalid), key=str.casefold)),
        read_errors=tuple(read_errors),
        issues=tuple(issues),
    )


def discover(directory: Path | str) -> list[Path]:
    """Найти в папке файлы, похожие на L*.ipynb (без чтения содержимого)."""
    folder = Path(directory)
    try:
        entries = list(folder.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(
        (item for item in entries if item.name[:1].lower() == "l" and item.name.lower().endswith(".ipynb")),
        key=lambda item: (item.name.casefold(), item.name),
    )


def inspect_directory(directory: Path | str) -> CourseInspection:
    """Проверить папку курса; ошибки просмотра не превращаются в готовый курс."""
    folder = Path(directory)
    try:
        paths = discover(folder)
    except OSError as exc:
        return CourseInspection(
            directory=folder,
            missing=EXPECTED_CODES,
            issues=(f"Не удалось просмотреть ..\\MSU: {exc}",),
        )
    return inspect_course(paths, directory=folder)


def signature(paths: Iterable[Path | str]) -> tuple[tuple[str, int, int], ...]:
    """Дешёвый ключ кэша по путям и stat, без хеширования содержимого."""
    result: list[tuple[str, int, int]] = []
    for raw in paths:
        path = Path(raw)
        try:
            stat = path.stat()
        except OSError:
            result.append((str(path), -1, -1))
        else:
            result.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(result)
