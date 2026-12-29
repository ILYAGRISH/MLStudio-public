from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESERVE_DIR = ROOT / "course-reserve" / "notebooks"
ARCHIVE = RESERVE_DIR / "msu-ai-course-bundled.zip"
README = RESERVE_DIR / "README.md"
MANIFEST = ROOT / "backend" / "course_manifest.json"
GITHUB_MANIFEST = ROOT / "tools" / "course_github.json"
EXPECTED_FILES = [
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
EXPECTED_CELLS = 6115
EXPECTED_CODE = 1563


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_tree(root: Path) -> dict[str, bytes | None]:
    if not root.exists():
        return {}
    result: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        result[rel] = None if path.is_dir() else path.read_bytes()
    return result


def make_zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def corrupt_deflate_zip(archive_bytes: bytes, member: str) -> bytes:
    """Corrupt compressed data while keeping the central directory intact."""
    data = bytearray(archive_bytes)
    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        info = zf.getinfo(member)
    offset = info.header_offset
    name_len = int.from_bytes(data[offset + 26:offset + 28], "little")
    extra_len = int.from_bytes(data[offset + 28:offset + 30], "little")
    start = offset + 30 + name_len + extra_len
    for index in range(min(8, max(1, info.compress_size))):
        data[start + index] ^= 0xFF
    return bytes(data)


def tiny_notebook(name: str, *, pretty: bool, outputs: bool = False) -> bytes:
    cell_list = [
        {"cell_type": "markdown", "metadata": {}, "source": [f"# {name}\n"]},
        {
            "cell_type": "code",
            "execution_count": 1 if outputs else None,
            "metadata": {},
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": ["ok\n"]}
            ] if outputs else [],
            "source": [f"print({name!r})\n"],
        },
    ]
    notebook = {
        "cells": cell_list,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if pretty:
        text = json.dumps(notebook, ensure_ascii=False, indent=2) + "\n"
    else:
        text = json.dumps(notebook, ensure_ascii=False, separators=(",", ":"))
    return text.encode("utf-8")


def run_cli(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HTTP_PROXY"] = "http://127.0.0.1:1"
    env["HTTPS_PROXY"] = "http://127.0.0.1:1"
    env["ALL_PROXY"] = "http://127.0.0.1:1"
    env["NO_PROXY"] = ""
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(repo_root / "tools" / "install_course.py"), *args],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


class ReserveBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive_bytes = ARCHIVE.read_bytes()
        with zipfile.ZipFile(ARCHIVE, "r") as zf:
            cls.infos = zf.infolist()
            cls.files = {info.filename: zf.read(info) for info in cls.infos}
        cls.rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.github = {
            row["file"]: row
            for row in json.loads(GITHUB_MANIFEST.read_text(encoding="utf-8"))["files"]
        }

    def test_reserve_directory_contains_only_archive_and_readme(self):
        self.assertEqual(
            sorted(path.name for path in RESERVE_DIR.iterdir()),
            ["README.md", "msu-ai-course-bundled.zip"],
        )
        self.assertTrue(README.is_file())
        self.assertGreater(len(self.archive_bytes), 0)
        self.assertLess(len(self.archive_bytes), 2 * 1024 * 1024)

    def test_archive_has_exact_15_canonical_notebooks_without_paths_or_metadata(self):
        self.assertEqual(len(self.infos), 15)
        self.assertEqual([info.filename for info in self.infos], EXPECTED_FILES)
        with zipfile.ZipFile(ARCHIVE, "r") as zf:
            self.assertIsNone(zf.comment or None)
        total = 0
        for info in self.infos:
            self.assertFalse(info.is_dir())
            self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
            self.assertEqual(info.create_system, 0)
            self.assertNotIn("/", info.filename)
            self.assertNotIn("\\", info.filename)
            self.assertEqual(Path(info.filename).name, info.filename)
            total += info.file_size
        self.assertEqual(total, 3053550)
        self.assertEqual(sorted(self.files), sorted(EXPECTED_FILES))

    def test_all_hashes_match_github_manifest_and_are_clean(self):
        total_cells = 0
        total_code = 0
        secret_patterns = (
            r"AKIA[0-9A-Z]{16}",
            r"ghp_[A-Za-z0-9]{30,}",
            r"github_pat_[A-Za-z0-9_]{20,}",
            r"sk-[A-Za-z0-9]{20,}",
            r"AIza[0-9A-Za-z_-]{30,}",
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
            r"C:\\\\Users\\\\",
            r"/home/[A-Za-z0-9_-]+/",
            r"ssh-rsa AAAA",
        )
        for row in self.rows:
            name = row["file"]
            data = self.files[name]
            self.assertEqual(sha256(data), self.github[name]["final_sha256"], name)
            self.assertEqual(len(data), self.github[name]["final_bytes"], name)
            text = data.decode("utf-8")
            notebook = json.loads(text)
            self.assertEqual(notebook["nbformat"], 4)
            self.assertEqual(notebook["metadata"], {"mlstudio_source": "github"}, name)
            cells = notebook["cells"]
            self.assertEqual(len(cells), row["cells_published"], name)
            for index, cell in enumerate(cells):
                self.assertIn(cell["cell_type"], {"markdown", "code", "raw"})
                self.assertEqual(cell.get("metadata", {}), {}, f"{name}[{index}]")
                self.assertNotIn("attachments", cell, f"{name}[{index}]")
                source = cell.get("source")
                self.assertTrue(
                    isinstance(source, str)
                    or (isinstance(source, list) and all(isinstance(x, str) for x in source)),
                    f"{name}[{index}]",
                )
                if cell["cell_type"] == "code":
                    self.assertEqual(cell.get("outputs"), [], f"{name}[{index}]")
                    self.assertIsNone(cell.get("execution_count"), f"{name}[{index}]")
                    total_code += 1
                total_cells += 1
            for pattern in secret_patterns:
                self.assertIsNone(re.search(pattern, text), f"{name}: {pattern}")
        self.assertEqual(total_cells, EXPECTED_CELLS)
        self.assertEqual(total_code, EXPECTED_CODE)

    def test_readme_records_provenance_cc0_and_volume(self):
        text = README.read_text(encoding="utf-8")
        for token in (
            "CC0 1.0",
            "https://creativecommons.org/publicdomain/zero/1.0/",
            "https://github.com/msu-ai-course/msu-ai-lectures",
            "0cbec3f64bf0fbeb9729a09273f472142fdab8b8",
            "b6ae9f653ac49600d18a2a86de96f897103ddc6f",
            "6115",
            "1563",
            "--source bundled",
            "L01_Intro.ipynb",
            "L15_RL.ipynb",
            "Собственные тексты и код",
            "внешние материалы",
        ):
            self.assertIn(token, text)
        self.assertNotIn("C:\\", text)
        self.assertNotIn("/home/", text)

    @unittest.skipUnless((ROOT.parent / "MSU").is_dir(), "локальная папка ../MSU отсутствует")
    def test_cells_match_local_msu_read_only(self):
        local = ROOT.parent / "MSU"
        before_names = sorted(path.name for path in local.iterdir())
        for row in self.rows:
            name = row["file"]
            with open(local / name, "rb") as fh:
                local_data = fh.read()
            local_nb = json.loads(local_data)
            reserve_nb = json.loads(self.files[name])
            local_cells = [
                (cell["cell_type"], cell.get("source")) for cell in local_nb["cells"]
            ]
            reserve_cells = [
                (cell["cell_type"], cell.get("source")) for cell in reserve_nb["cells"]
            ]
            self.assertEqual(reserve_cells, local_cells, name)
        self.assertEqual(sorted(path.name for path in local.iterdir()), before_names)


class FakeRepo:
    def __init__(self, base: Path):
        self.root = base / "MLStudio"
        self.target = base / "MSU"
        (self.root / "tools").mkdir(parents=True)
        (self.root / "backend").mkdir(parents=True)
        (self.root / "course-reserve" / "notebooks").mkdir(parents=True)
        shutil.copy2(ROOT / "tools" / "install_course.py", self.root / "tools" / "install_course.py")
        shutil.copy2(ROOT / "install-course.bat", self.root / "install-course.bat")
        rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.github: dict[str, bytes] = {}
        self.local: dict[str, bytes] = {}
        self.published: dict[str, bytes] = {}
        for row in rows:
            name = row["file"]
            github_data = tiny_notebook(name, pretty=False, outputs=False)
            local_data = tiny_notebook(name, pretty=True, outputs=False)
            published_data = tiny_notebook(name, pretty=False, outputs=True)
            self.github[name] = github_data
            self.local[name] = local_data
            self.published[name] = published_data
            row["published_sha256"] = sha256(published_data)
            row["published_bytes"] = len(published_data)
            row["local_sha256"] = sha256(local_data)
            row["cells_published"] = 2
        (self.root / "backend" / "course_manifest.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (self.root / "tools" / "reserve_hashes.json").write_text(
            json.dumps({name: sha256(data) for name, data in self.github.items()}, indent=2),
            encoding="utf-8",
        )
        (self.root / "tools" / "course_github.py").write_text(
            "import json\n"
            "from pathlib import Path\n"
            "ROOT = Path(__file__).resolve().parents[1]\n"
            "HASHES = json.loads((ROOT / 'tools' / 'reserve_hashes.json').read_text(encoding='utf-8'))\n"
            "CALLS = ROOT / 'tools' / 'reserve_calls.txt'\n"
            "def github_sha256(filename):\n"
            "    return HASHES.get(filename)\n"
            "def install_github(filename, destination, originals_dir):\n"
            "    with CALLS.open('a', encoding='utf-8') as fh:\n"
            "        fh.write('install_github ' + filename + '\\n')\n"
            "    raise AssertionError('GitHub network adapter must not be called')\n",
            encoding="utf-8",
        )
        self.archive = self.root / "course-reserve" / "notebooks" / "msu-ai-course-bundled.zip"
        self.write_archive(self.github)

    def write_archive(self, files: dict[str, bytes]) -> None:
        self.archive.write_bytes(make_zip_bytes(files))

    def calls_exist(self) -> bool:
        return (self.root / "tools" / "reserve_calls.txt").exists()


class BundledInstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = FakeRepo(self.base)

    def test_bundled_installs_only_missing_and_repeat_is_noop(self):
        target = self.repo.target
        target.mkdir()
        (target / "L01_Intro.ipynb").write_bytes(self.repo.local["L01_Intro.ipynb"])
        (target / "L02_Linear_models.ipynb").write_bytes(self.repo.published["L02_Linear_models.ipynb"])
        existing = {
            "L01_Intro.ipynb": self.repo.local["L01_Intro.ipynb"],
            "L02_Linear_models.ipynb": self.repo.published["L02_Linear_models.ipynb"],
        }
        archive_before = self.repo.archive.read_bytes()

        result = run_cli(self.repo.root, "--source", "bundled")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Уже было на месте: 2; скопировано из локального резерва: 13.", result.stdout)
        self.assertIn("Сеть не использовалась", result.stdout)
        self.assertIn("других проверенных источников (2)", result.stdout)
        self.assertIn("L01_Intro.ipynb (local вместо github)", result.stdout)
        self.assertIn("L02_Linear_models.ipynb (published вместо github)", result.stdout)
        for name, data in existing.items():
            self.assertEqual((target / name).read_bytes(), data)
        for name, data in self.repo.github.items():
            if name not in existing:
                self.assertEqual((target / name).read_bytes(), data)
        self.assertEqual(
            sorted(path.name for path in target.iterdir()), sorted(EXPECTED_FILES)
        )
        self.assertFalse((target / "github-originals").exists())
        self.assertFalse(self.repo.calls_exist())
        self.assertEqual(self.repo.archive.read_bytes(), archive_before)
        self.assertFalse(list(target.glob(".msu-install-*.part")))

        checked = run_cli(self.repo.root, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertIn("Проверка пройдена", checked.stdout)
        before = snapshot_tree(target)
        again = run_cli(self.repo.root, "--source", "bundled")
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertIn("Уже было на месте: 15; скопировано из локального резерва: 0.", again.stdout)
        self.assertEqual(snapshot_tree(target), before)
        self.assertEqual(self.repo.archive.read_bytes(), archive_before)
        self.assertFalse(self.repo.calls_exist())

    def test_bundled_rejects_corrupt_missing_extra_or_nonzip_archive_without_writes(self):
        cases: list[tuple[str, bytes, list[str]]] = []
        corrupted = dict(self.repo.github)
        corrupted["L07_Learning_techniques.ipynb"] = tiny_notebook(
            "bad", pretty=False, outputs=False
        )
        cases.append(("hash", make_zip_bytes(corrupted), ["SHA-256"]))
        missing = {name: data for name, data in self.repo.github.items() if name != "L15_RL.ipynb"}
        cases.append(("missing", make_zip_bytes(missing), ["не хватает", "L15_RL.ipynb"]))
        extra = dict(self.repo.github)
        extra["extra.txt"] = b"not allowed"
        cases.append(("extra", make_zip_bytes(extra), ["лишний файл", "extra.txt"]))
        cases.append(("not-zip", b"not a zip archive", ["не удалось открыть"]))
        cases.append(("truncated", self.repo.archive.read_bytes()[:-40], ["не удалось открыть"]))
        bad_deflate = corrupt_deflate_zip(self.repo.archive.read_bytes(), "L01_Intro.ipynb")
        cases.append(("deflate", bad_deflate, ["не удалось прочитать"]))

        self.repo.archive.write_bytes(make_zip_bytes(corrupted))
        self.assertFalse(self.repo.target.exists())
        absent = run_cli(self.repo.root, "--source", "bundled")
        self.assertEqual(absent.returncode, 1, absent.stdout + absent.stderr)
        self.assertFalse(self.repo.target.exists())
        self.assertFalse(self.repo.calls_exist())

        for label, archive_data, expected_messages in cases:
            with self.subTest(case=label):
                self.repo.archive.write_bytes(archive_data)
                self.repo.target.mkdir(exist_ok=True)
                seed = self.repo.github["L01_Intro.ipynb"]
                (self.repo.target / "L01_Intro.ipynb").write_bytes(seed)
                before = snapshot_tree(self.repo.target)
                result = run_cli(self.repo.root, "--source", "bundled")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                for message in expected_messages:
                    self.assertIn(message, result.stderr)
                self.assertIn("ничего не изменено", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(snapshot_tree(self.repo.target), before)
                self.assertEqual(self.repo.archive.read_bytes(), archive_data)
                self.assertFalse(self.repo.calls_exist())
                self.assertFalse(list(self.repo.target.glob(".msu-install-*.part")))

    def test_bundled_requires_github_compatible_hashes_and_forbids_outputs(self):
        local_sub = dict(self.repo.github)
        local_sub["L01_Intro.ipynb"] = self.repo.local["L01_Intro.ipynb"]
        published_sub = dict(self.repo.github)
        published_sub["L01_Intro.ipynb"] = self.repo.published["L01_Intro.ipynb"]
        for label, files in (("local", local_sub), ("published", published_sub)):
            with self.subTest(case=label):
                self.repo.write_archive(files)
                result = run_cli(self.repo.root, "--source", "bundled")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("GitHub-совместимой", result.stderr)
                self.assertIn("ничего не изменено", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(self.repo.target.exists())
                self.assertFalse(self.repo.calls_exist())

        with_outputs = dict(self.repo.github)
        with_outputs["L01_Intro.ipynb"] = self.repo.published["L01_Intro.ipynb"]
        hashes = {
            name: sha256(data) for name, data in with_outputs.items()
        }
        (self.repo.root / "tools" / "reserve_hashes.json").write_text(
            json.dumps(hashes, indent=2), encoding="utf-8"
        )
        self.repo.write_archive(with_outputs)
        result = run_cli(self.repo.root, "--source", "bundled")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("outputs", result.stderr)
        self.assertIn("ничего не изменено", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.repo.target.exists())
        self.assertFalse(self.repo.calls_exist())

    def test_bundled_missing_github_manifest_blocks_before_writing(self):
        (self.repo.root / "tools" / "course_github.py").unlink()
        result = run_cli(self.repo.root, "--source", "bundled")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("course_github", result.stderr)
        self.assertFalse(self.repo.target.exists())
        self.assertFalse(self.repo.calls_exist())

    def test_bundled_preserves_existing_conflicting_target_without_copying(self):
        self.repo.target.mkdir()
        bad = self.repo.target / "L07_Learning_techniques.ipynb"
        bad.write_bytes(b"broken-target")
        before = snapshot_tree(self.repo.target)
        result = run_cli(self.repo.root, "--source", "bundled")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("конфликты в папке MSU", result.stderr)
        self.assertIn("файлы не изменены", result.stderr.lower())
        self.assertEqual(snapshot_tree(self.repo.target), before)
        self.assertFalse(self.repo.calls_exist())

    def test_source_selection_and_mutually_exclusive_arguments(self):
        for args in (
            ("--source", "bundled", "--check"),
            ("--source", "bundled", "--from-folder", str(self.base)),
            ("--source", "bundled", "--backup", str(self.base / "backup")),
            ("--source", "other"),
            ("--source", "bundled", "--source", "bundled"),
        ):
            with self.subTest(args=args):
                result = run_cli(self.repo.root, *args)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("usage:", result.stderr)
                self.assertFalse(self.repo.target.exists())
        helped = run_cli(self.repo.root, "--help")
        self.assertEqual(helped.returncode, 0)
        self.assertIn("--source bundled", helped.stdout)
        self.assertIn("{colab,github,bundled}", helped.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows batch test")
    def test_batch_bundled_is_offline_and_never_downloads_python(self):
        text = (ROOT / "install-course.bat").read_text(encoding="utf-8")
        self.assertIn("--source bundled are offline", text)
        self.assertIn('if not exist ".venv\\Scripts\\python.exe" goto use_uv', text)
        self.assertLess(text.index('if not exist ".venv\\Scripts\\python.exe" goto use_uv'),
                        text.index(":use_uv"))
        self.assertNotIn("uv python install", text)
        raw = (ROOT / "install-course.bat").read_bytes()
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))

        fake_bin = self.base / "fakebin"
        fake_bin.mkdir()
        log = self.base / "uv-log.txt"
        (fake_bin / "uv.cmd").write_text(
            '@echo off\r\necho %* >> "%UV_LOG%"\r\nexit /b 0\r\n', encoding="ascii"
        )
        env = os.environ.copy()
        env["PATH"] = str(fake_bin) + os.pathsep + env.get("PATH", "")
        env["UV_LOG"] = str(log)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for args in (
            ("--source", "bundled"),
            ("--source=bundled",),
            ("--source", "bundled", "--check"),
        ):
            with self.subTest(args=args):
                if log.exists():
                    log.unlink()
                result = subprocess.run(
                    ["cmd", "/c", "install-course.bat", *args],
                    cwd=self.repo.root,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                lines = [line.strip() for line in log.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
                self.assertGreaterEqual(len(lines), 1)
                for line in lines:
                    self.assertIn("--offline", line)
                    self.assertIn("--no-python-downloads", line)
                    self.assertIn("--no-project", line)
                    self.assertIn("--python 3.12", line)


class RealBundleIntegrationTests(unittest.TestCase):
    def test_real_archive_installs_offline_into_isolated_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "MLStudio"
            (root / "tools").mkdir(parents=True)
            (root / "backend").mkdir(parents=True)
            (root / "course-reserve" / "notebooks").mkdir(parents=True)
            for rel in (
                "tools/install_course.py",
                "tools/course_github.py",
                "tools/course_github.json",
                "backend/course_manifest.json",
                "course-reserve/notebooks/msu-ai-course-bundled.zip",
            ):
                shutil.copy2(ROOT / rel, root / rel)
            result = run_cli(root, "--source", "bundled")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("скопировано из локального резерва: 15", result.stdout)
            target = base / "MSU"
            self.assertEqual(sorted(path.name for path in target.iterdir()), sorted(EXPECTED_FILES))
            with zipfile.ZipFile(ARCHIVE, "r") as zf:
                for name in EXPECTED_FILES:
                    self.assertEqual((target / name).read_bytes(), zf.read(name))
            checked = run_cli(root, "--check")
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            before = snapshot_tree(target)
            again = run_cli(root, "--source", "bundled")
            self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
            self.assertIn("скопировано из локального резерва: 0", again.stdout)
            self.assertEqual(snapshot_tree(target), before)


if __name__ == "__main__":
    unittest.main()
