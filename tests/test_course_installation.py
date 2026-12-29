"""Проверка комплекта курса и изолированного API без реальных MSU/storage."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import course_installation

ORIGINAL_NAMES = [
    "L01_Intro.ipynb",
    "L02_Linear_models.ipynb",
    "L03_Classic_ML.ipynb",
    "L04_Feature_Engineering.ipynb",
    "L05_Neural_networks.ipynb",
    "L06_CNN.ipynb",
    "L07_Learning_techniques.ipynb",
    "L08_NN_architectures.ipynb",
    "L09_RNN.ipynb",
    "L10_Transformers.ipynb",
    "L11_Segmentation_Detection.ipynb",
    "L12_Representation_learning.ipynb",
    "L13_Generative_models.ipynb",
    "L14_Explainability.ipynb",
    "L15_RL.ipynb",
]


def write_notebook(
    path: Path,
    number: int,
    title: str | None = None,
    metadata: dict | None = None,
    cell_metadata: dict | None = None,
    outputs: list | None = None,
) -> None:
    cells = [
        {"cell_type": "markdown", "source": ["Вводный текст"]},
        {"cell_type": "markdown", "source": [title or f"Лекция L{number:02d}"]},
        {"cell_type": "markdown", "source": [f"# Раздел L{number:02d}"]},
        {"cell_type": "code", "source": [f"print('L{number:02d}')"], "outputs": []},
    ]
    if cell_metadata is not None:
        cells[3]["metadata"] = cell_metadata
    if outputs is not None:
        cells[3]["outputs"] = outputs
    path.write_text(
        json.dumps(
            {"cells": cells, "metadata": metadata or {}, "nbformat": 4, "nbformat_minor": 5},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def make_course(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(ORIGINAL_NAMES, 1):
        write_notebook(folder / name, number)


class CourseInspectionTests(unittest.TestCase):
    def test_complete_original_names_are_ordered_by_lesson_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            make_course(folder)
            shuffled = list(reversed(sorted(folder.glob("L*.ipynb"))))
            result = course_installation.inspect_course(shuffled, directory=folder)
            self.assertTrue(result.available)
            self.assertEqual([item.name for item in result.notebooks], ORIGINAL_NAMES)
            self.assertEqual(result.readable, 15)
            self.assertEqual(result.missing, ())
            self.assertEqual(result.duplicates, {})
            self.assertEqual(result.invalid, ())
            self.assertEqual(result.read_errors, ())
            self.assertEqual(result.issues, ())
            self.assertEqual(course_installation.inspect_directory(folder), result)
            data = result.as_dict()
            self.assertEqual((data["available"], data["expected"], data["ready"]), (True, 15, 15))

    def test_partial_set_is_not_shifted_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            folder.mkdir()
            write_notebook(folder / ORIGINAL_NAMES[3], 4)
            write_notebook(folder / ORIGINAL_NAMES[5], 6)
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(result.candidates, 2)
            self.assertEqual(result.missing, tuple(
                f"L{number:02d}" for number in range(1, 16) if number not in (4, 6)
            ))
            self.assertTrue(any("L01" in issue for issue in result.issues))
            self.assertEqual(result.readable, 2)
            self.assertEqual(result.as_dict()["ready"], 2)

    def test_fourteen_readable_files_report_ready_but_keep_notebooks_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            make_course(folder)
            (folder / ORIGINAL_NAMES[2]).unlink()
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(result.readable, 14)
            self.assertEqual(result.missing, ("L03",))
            self.assertEqual(result.issues, ("Не хватает ноутбуков: L03 (нет 1 из 15).",))
            self.assertEqual(result.as_dict()["ready"], 14)

    def test_duplicate_lesson_blocks_the_entire_course(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            make_course(folder)
            write_notebook(folder / "L04_Feature_Engineering - копия.ipynb", 4)
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(set(result.duplicates), {"L04"})
            self.assertEqual(
                result.duplicates["L04"],
                ("L04_Feature_Engineering - копия.ipynb", "L04_Feature_Engineering.ipynb"),
            )
            self.assertEqual(result.readable, 14)
            self.assertTrue(any("Дубликаты" in issue for issue in result.issues))

    def test_invalid_names_and_numbers_are_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            make_course(folder)
            for name in ("L1_Intro.ipynb", "L00_Zero.ipynb", "L16_Bonus.ipynb", "L04.ipynb"):
                write_notebook(folder / name, 4)
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(set(result.invalid), {
                "L1_Intro.ipynb", "L00_Zero.ipynb", "L16_Bonus.ipynb", "L04.ipynb",
            })
            self.assertTrue(any("Неподходящие файлы" in issue for issue in result.issues))

    def test_read_errors_are_reported_and_block_course(self):
        cases = [
            ("json", "L07_Learning_techniques.ipynb", b"{broken", "некорректный JSON"),
            ("structure", "L08_NN_architectures.ipynb", b'{"cells": "nope"}', "нет списка ячеек cells"),
            ("encoding", "L09_RNN.ipynb", b"\xff\xfe\x00", "не в кодировке UTF-8"),
        ]
        for label, name, payload, expected in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "MSU"
                make_course(folder)
                (folder / name).write_bytes(payload)
                result = course_installation.inspect_directory(folder)
                self.assertFalse(result.available)
                self.assertEqual(result.notebooks, ())
                self.assertEqual(result.readable, 14)
                self.assertTrue(result.read_errors)
                self.assertTrue(any(name in error and expected in error for error in result.read_errors))
                self.assertTrue(any(name in issue for issue in result.issues))

    def test_notebook_name_that_is_a_directory_is_a_read_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            make_course(folder)
            path = folder / "L04_Feature_Engineering.ipynb"
            path.unlink()
            path.mkdir()
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(result.missing, ())
            self.assertTrue(any("L04_Feature_Engineering.ipynb" in error and "не файл" in error
                                for error in result.read_errors))

    def test_missing_folder_is_diagnosed_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(result.readable, 0)
            self.assertEqual(result.missing, tuple(f"L{number:02d}" for number in range(1, 16)))
            self.assertEqual(result.issues, ("Папка ..\\MSU не найдена (ожидается рядом с папкой ML Studio).",))

    def test_empty_folder_reports_single_not_found_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            folder.mkdir()
            result = course_installation.inspect_directory(folder)
            self.assertFalse(result.available)
            self.assertEqual(result.notebooks, ())
            self.assertEqual(result.readable, 0)
            self.assertEqual(result.issues, ("Не найдено ни одного ноутбука курса (L01–L15).",))

    def test_signature_changes_when_file_stat_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MSU"
            make_course(folder)
            paths = sorted(folder.glob("L*.ipynb"))
            before = course_installation.signature(paths)
            (paths[0]).write_text((paths[0]).read_text(encoding="utf-8") + " ", encoding="utf-8")
            after = course_installation.signature(paths)
            self.assertNotEqual(before, after)
            self.assertEqual(len(before), 15)


ISOLATED_API_SCRIPT = r'''
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import backend.app as studio

root = Path(sys.argv[1])
client = TestClient(studio.app)
missing_codes = [f"L{number:02d}" for number in range(1, 16)]
assert studio._notebook_cells.cache_info().maxsize == 3

def set_course(directory):
    studio.COURSE_DIR = Path(directory)
    studio.NOTEBOOKS = sorted(Path(directory).glob("L*.ipynb"))

# Нет папки курса: API курса пуст, диагностика объясняет причину, materials продолжает работать.
set_course(root / "no-such-msu")
response = client.get("/api/course")
assert response.status_code == 200 and response.json() == [], response.text
response = client.get("/api/course/status")
assert response.status_code == 200, response.text
status = response.json()
assert status["available"] is False and status["ready"] == 0
assert status["missing"] == missing_codes, status["missing"]
assert len(status["issues"]) == 1 and "..\\MSU" in status["issues"][0], status["issues"]
assert client.get("/api/course/0/0").status_code == 404
assert client.get("/api/materials").status_code == 200

# Неполный набор: даже существующий L04 не должен открываться по индексу 3 и не сдвигать индексы.
set_course(root / "courses" / "partial")
assert client.get("/api/course").json() == []
status = client.get("/api/course/status").json()
assert status["available"] is False and status["candidates"] == 2 and status["ready"] == 2
assert status["missing"] == [code for code in missing_codes if code not in ("L04", "L06")], status
assert client.get("/api/course/0/0").status_code == 404
assert client.get("/api/course/3/0").status_code == 404
assert client.get("/api/course/5/0").status_code == 404
assert client.get("/api/materials").status_code == 200

# 14 из 15 читаемых файлов: ready показывает 14, но курс по-прежнему скрыт целиком.
set_course(root / "courses" / "almost")
assert client.get("/api/course").json() == []
status = client.get("/api/course/status").json()
assert status["available"] is False and status["ready"] == 14 and status["missing"] == ["L03"], status
assert client.get("/api/course/2/0").status_code == 404
assert client.get("/api/course/14/0").status_code == 404
assert client.get("/api/materials").status_code == 200

# Полный набор, переданный как studio.NOTEBOOKS, работает даже без COURSE_DIR.
studio.COURSE_DIR = root / "unused-msu"
studio.NOTEBOOKS = sorted((root / "courses" / "full").glob("L*.ipynb"))
response = client.get("/api/course")
assert response.status_code == 200, response.text
catalog = response.json()
assert len(catalog) == 15, len(catalog)
assert [item["title"] for item in catalog] == [f"Лекция L{i:02d}" for i in range(1, 16)]
assert all(item.get("github") is False for item in catalog), [item.get("github") for item in catalog]
status = client.get("/api/course/status").json()
assert status["available"] is True and status["ready"] == 15
assert status["missing"] == [] and status["issues"] == []
for index, number in ((0, 1), (14, 15)):
    response = client.get(f"/api/course/{index}/0")
    assert response.status_code == 200, response.text
    code = [cell for cell in response.json() if cell["type"] == "code"]
    assert len(code) == 1 and code[0]["id"] == 3, code
    assert f"L{number:02d}" in code[0]["source"], code[0]["source"]
assert client.get("/api/course/15/0").status_code == 404
assert client.get("/api/materials").status_code == 200

# Искусственный маркер GitHub читается только из metadata.mlstudio_source верхнего уровня ipynb.
set_course(root / "courses" / "github")
response = client.get("/api/course")
assert response.status_code == 200, response.text
github_catalog = response.json()
assert [item["github"] for item in github_catalog] == [i == 3 for i in range(15)], [item["github"] for item in github_catalog]
assert github_catalog[3]["github"] is True
assert all(chapter["images"] == 0 for chapter in github_catalog[3]["chapters"]), github_catalog[3]
assert github_catalog[4]["github"] is False  # маркер только в metadata ячейки
assert sum(chapter["images"] for chapter in github_catalog[4]["chapters"]) == 1, github_catalog[4]
assert github_catalog[5]["github"] is False  # значение не строго 'github'
github_code = [cell for cell in client.get("/api/course/3/0").json() if cell["type"] == "code"]
assert github_code and all(cell["results"] == [] for cell in github_code), github_code
local_code = [cell for cell in client.get("/api/course/4/0").json() if cell["type"] == "code"]
assert len(local_code) == 1 and len(local_code[0]["results"]) == 2, local_code
assert local_code[0]["results"][0]["text"] == "L05 output", local_code
assert local_code[0]["results"][1]["image"] == "AAAA", local_code
assert client.get("/api/course/5/0").json()[1]["results"][0]["text"] == "L06 output"
assert client.get("/api/course/14/0").status_code == 200

# Дубликат номера: курс скрыт целиком.
set_course(root / "courses" / "duplicate")
assert client.get("/api/course").json() == []
status = client.get("/api/course/status").json()
assert status["available"] is False and status["ready"] == 14
assert len(status["duplicates"].get("L04", [])) == 2, status
assert client.get("/api/course/3/0").status_code == 404

# Ошибка чтения не проглатывается: есть в диагностике, курс не показывается.
set_course(root / "courses" / "corrupt")
assert client.get("/api/course").json() == []
status = client.get("/api/course/status").json()
assert status["available"] is False and status["ready"] == 14
assert any("L08_NN_architectures.ipynb" in error and "JSON" in error
           for error in status["read_errors"]), status
assert any("L08_NN_architectures.ipynb" in issue for issue in status["issues"]), status
assert client.get("/api/course/7/0").status_code == 404

# Возврат к полному набору после ошибки снова открывает курс (кэш не залип).
set_course(root / "courses" / "full")
restored = client.get("/api/course").json()
assert len(restored) == 15 and all(item["github"] is False for item in restored)
assert client.get("/api/course/14/0").status_code == 200
print(json.dumps({"ok": True}))
'''


class IsolatedCourseApiTests(unittest.TestCase):
    def setUp(self):
        for name in ("fastapi", "httpx", "multipart"):
            if find_spec(name) is None:
                self.skipTest(f"requires {name} (.venv)")

    def test_course_api_on_temporary_copy(self):
        with tempfile.TemporaryDirectory(prefix="course-install-api-") as tmp:
            root = Path(tmp)
            ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
            shutil.copytree(ROOT / "backend", root / "backend", ignore=ignore)
            shutil.copytree(ROOT / "tools", root / "tools", ignore=ignore)
            if not (root / "tools" / "__init__.py").is_file():
                (root / "tools" / "__init__.py").write_text("", encoding="utf-8")
            (root / "frontend" / "dist").mkdir(parents=True)
            (root / "frontend" / "dist" / "index.html").write_text(
                "<!doctype html><title>ML Studio</title>", encoding="utf-8"
            )
            (root / "storage" / "datasets").mkdir(parents=True)
            courses = root / "courses"
            make_course(courses / "full")
            partial = courses / "partial"
            partial.mkdir()
            write_notebook(partial / ORIGINAL_NAMES[3], 4)
            write_notebook(partial / ORIGINAL_NAMES[5], 6)
            shutil.copytree(courses / "full", courses / "almost")
            (courses / "almost" / ORIGINAL_NAMES[2]).unlink()
            shutil.copytree(courses / "full", courses / "duplicate")
            write_notebook(courses / "duplicate" / "L04_Feature_Engineering - copy.ipynb", 4)
            shutil.copytree(courses / "full", courses / "corrupt")
            (courses / "corrupt" / "L08_NN_architectures.ipynb").write_text("{broken", encoding="utf-8")
            shutil.copytree(courses / "full", courses / "github")
            write_notebook(
                courses / "github" / ORIGINAL_NAMES[3], 4,
                metadata={"mlstudio_source": "github"},
                outputs=[
                    {"output_type": "stream", "name": "stdout", "text": ["Ложный сохранённый вывод GitHub"]},
                    {"output_type": "display_data", "data": {"image/png": ["AAAA"]}},
                ],
            )
            write_notebook(
                courses / "github" / ORIGINAL_NAMES[4], 5,
                cell_metadata={"mlstudio_source": "github"},
                outputs=[
                    {"output_type": "stream", "name": "stdout", "text": ["L05 output"]},
                    {"output_type": "display_data", "data": {"image/png": ["AAAA"]}},
                ],
            )
            write_notebook(
                courses / "github" / ORIGINAL_NAMES[5], 6,
                metadata={"mlstudio_source": "GitHub"},
                outputs=[{"output_type": "stream", "name": "stdout", "text": ["L06 output"]}],
            )

            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONPATH"] = str(root)
            completed = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", textwrap.dedent(ISOLATED_API_SCRIPT), str(root)],
                cwd=str(root), env=env, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=120,
            )
            self.assertEqual(
                completed.returncode, 0,
                f"isolated API failed:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}",
            )
            self.assertTrue(json.loads(completed.stdout.strip().splitlines()[-1])["ok"])


if __name__ == "__main__":
    unittest.main()
