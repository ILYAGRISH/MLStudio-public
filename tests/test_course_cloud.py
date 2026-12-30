"""Проверка безопасных облачных ссылок и метаданных лекций без реальных MSU/storage."""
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

from backend import course_cloud

ORIGINAL_NAMES = [
    "L01_Intro.ipynb", "L02_Linear_models.ipynb", "L03_Classic_ML.ipynb",
    "L04_Feature_Engineering.ipynb", "L05_Neural_networks.ipynb", "L06_CNN.ipynb",
    "L07_Learning_techniques.ipynb", "L08_NN_architectures.ipynb", "L09_RNN.ipynb",
    "L10_Transformers.ipynb", "L11_Segmentation_Detection.ipynb",
    "L12_Representation_learning.ipynb", "L13_Generative_models.ipynb",
    "L14_Explainability.ipynb", "L15_RL.ipynb",
]


def write_notebook(path: Path, number: int) -> None:
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": ["Вводный текст"]},
                    {"cell_type": "markdown", "source": [f"Лекция L{number:02d}"]},
                    {"cell_type": "markdown", "source": [f"# Раздел L{number:02d}"]},
                    {"cell_type": "code", "source": [f"print('L{number:02d}')"], "outputs": []},
                ],
                "metadata": {"colab_url": "https://evil.example/drive/injected"},
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


class CourseCloudTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((ROOT / "backend" / "course_manifest.json").read_text(encoding="utf-8"))

    def test_manifest_has_15_safe_urls(self):
        self.assertEqual(len(self.manifest), 15)
        self.assertEqual([row["file"] for row in self.manifest], ORIGINAL_NAMES)
        for row in self.manifest:
            self.assertEqual(course_cloud.safe_colab_url(row["colab_url_on_page"]), row["colab_url_on_page"])

    def test_links_follow_index_and_use_manifest_only(self):
        paths = [Path("C:/private/MSU") / name for name in ORIGINAL_NAMES]
        links = course_cloud.lecture_cloud_links(paths)
        self.assertEqual(len(links), 15)
        for index, (link, row, name) in enumerate(zip(links, self.manifest, ORIGINAL_NAMES)):
            self.assertEqual(link["colab_url"], row["colab_url_on_page"], index)
            self.assertEqual(link["notebook_name"], name, index)
            self.assertNotIn("/", link["notebook_name"])
            self.assertNotIn("\\", link["notebook_name"])
        self.assertEqual(course_cloud.DATASPHERE_URL, "https://datasphere.yandex.cloud/")

    def test_wrong_order_does_not_guess_url_by_name(self):
        shifted = ORIGINAL_NAMES[1:] + ORIGINAL_NAMES[:1]
        paths = [Path(name) for name in shifted]
        links = course_cloud.lecture_cloud_links(paths)
        self.assertTrue(all(link["colab_url"] is None for link in links))
        self.assertTrue(all(link["notebook_name"] is None for link in links))

    def test_bad_or_short_manifest_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            short = Path(tmp) / "manifest.json"
            short.write_text(json.dumps(self.manifest[:2]), encoding="utf-8")
            links = course_cloud.lecture_cloud_links([Path(name) for name in ORIGINAL_NAMES], short)
            self.assertTrue(all(link["colab_url"] is None for link in links))
            self.assertEqual(links[0]["notebook_name"], "L01_Intro.ipynb")

            damaged = [dict(row) for row in self.manifest]
            damaged[3] = dict(damaged[3], colab_url_on_page="https://evil.example/drive/x")
            damaged[4] = dict(damaged[4], file="L99_wrong.ipynb")
            path = Path(tmp) / "damaged.json"
            path.write_text(json.dumps(damaged), encoding="utf-8")
            links = course_cloud.lecture_cloud_links([Path(name) for name in ORIGINAL_NAMES], path)
            self.assertIsNone(links[3]["colab_url"])
            self.assertIsNone(links[4]["colab_url"])
            self.assertEqual(links[0]["colab_url"], self.manifest[0]["colab_url_on_page"])
            self.assertEqual(links[14]["colab_url"], self.manifest[14]["colab_url_on_page"])

    def test_safe_url_rejects_non_colab_and_tricky_forms(self):
        for bad in (
            None, "", 123, "http://colab.research.google.com/drive/abc",
            "https://colab.research.google.com.evil.example/drive/abc",
            "https://colab.research.google.com@evil.example/drive/abc",
            "https://user:pass@colab.research.google.com/drive/abc",
            "https://colab.research.google.com:443/drive/abc",
            "https://colab.research.google.com/drive/", "https://colab.research.google.com/drive/a/b",
            "https://colab.research.google.com/drive/abc?x=1",
            "https://colab.research.google.com/drive/abc#frag",
            " https://colab.research.google.com/drive/abc", "javascript:alert(1)",
        ):
            self.assertIsNone(course_cloud.safe_colab_url(bad), bad)


ISOLATED_API_SCRIPT = r'''
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import backend.app as studio

root = Path(sys.argv[1])
studio.COURSE_DIR = root / "MSU"
studio.NOTEBOOKS = sorted((root / "MSU").glob("L*.ipynb"))
client = TestClient(studio.app)
response = client.get("/api/course")
assert response.status_code == 200, response.text
catalog = response.json()
manifest = json.loads((root / "backend" / "course_manifest.json").read_text(encoding="utf-8"))
assert len(catalog) == 15 and len(manifest) == 15
for index, (item, row) in enumerate(zip(catalog, manifest)):
    assert item["colab_url"] == row["colab_url_on_page"], (index, item.get("colab_url"), row["colab_url_on_page"])
    assert item["notebook_name"] == studio.NOTEBOOKS[index].name, (index, item.get("notebook_name"))
    assert item["colab_url"].startswith("https://colab.research.google.com/drive/")
    assert item["notebook_name"] == row["file"]
    assert "/" not in item["notebook_name"] and "\\" not in item["notebook_name"]
    assert "evil.example" not in json.dumps(item)
print(json.dumps({"ok": True}))
'''


class IsolatedCourseCloudApiTests(unittest.TestCase):
    def setUp(self):
        for name in ("fastapi", "httpx", "multipart"):
            if find_spec(name) is None:
                self.skipTest(f"requires {name} (.venv)")

    def test_course_api_exposes_manifest_links_not_notebook_urls(self):
        with tempfile.TemporaryDirectory(prefix="course-cloud-api-") as tmp:
            root = Path(tmp)
            ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
            shutil.copytree(ROOT / "backend", root / "backend", ignore=ignore)
            shutil.copytree(ROOT / "tools", root / "tools", ignore=ignore)
            if not (root / "tools" / "__init__.py").is_file():
                (root / "tools" / "__init__.py").write_text("", encoding="utf-8")
            (root / "frontend" / "dist").mkdir(parents=True)
            (root / "frontend" / "dist" / "index.html").write_text("<!doctype html><title>ML Studio</title>", encoding="utf-8")
            (root / "storage" / "datasets").mkdir(parents=True)
            (root / "MSU").mkdir()
            for number, name in enumerate(ORIGINAL_NAMES, 1):
                write_notebook(root / "MSU" / name, number)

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
