from __future__ import annotations

import contextlib
import email.message
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

from tools import install_course as ic

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "install_course.py"
MANIFEST = ROOT / "backend" / "course_manifest.json"
EXPECTED_MANIFEST_FIELDS = {
    "file",
    "lecture_page",
    "colab_url_on_page",
    "direct_download_url",
    "published_sha256",
    "published_bytes",
    "local_sha256",
    "cells_published",
}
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


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tiny_notebook(name: str, *, pretty: bool, cells: int = 1, outputs: bool = False) -> bytes:
    cell_list = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"{name} cell {index}\n"],
        }
        for index in range(cells)
    ]
    if outputs:
        cell_list = [
            {
                "cell_type": "code",
                "metadata": {},
                "source": [f"print({name!r})\n"],
                "outputs": [{"output_type": "stream", "name": "stdout", "text": ["ok\n"]}],
                "execution_count": 1,
            }
        ] + cell_list[1:]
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


@dataclass
class FakeRepo:
    root: Path
    target: Path
    entries: list[ic.Entry]
    published: dict[str, bytes]
    local: dict[str, bytes]


def make_fake_repo(base: Path) -> FakeRepo:
    root = base / "MLStudio"
    (root / "tools").mkdir(parents=True)
    (root / "backend").mkdir()
    shutil.copy2(SCRIPT, root / "tools" / "install_course.py")
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    published: dict[str, bytes] = {}
    local: dict[str, bytes] = {}
    for row in rows:
        name = row["file"]
        pub = tiny_notebook(name, pretty=False)
        loc = tiny_notebook(name, pretty=True)
        published[name] = pub
        local[name] = loc
        row["published_sha256"] = sha256(pub)
        row["published_bytes"] = len(pub)
        row["local_sha256"] = sha256(loc)
        row["cells_published"] = 1
    (root / "backend" / "course_manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    entries = ic.load_manifest(root / "backend" / "course_manifest.json")
    return FakeRepo(root, base / "MSU", entries, published, local)


def seed(repo: FakeRepo, names: list[str] | None = None, *, kind: str = "mixed") -> dict[str, bytes]:
    repo.target.mkdir(exist_ok=True)
    written: dict[str, bytes] = {}
    for index, name in enumerate(names or [entry.file for entry in repo.entries]):
        if kind == "local" or (kind == "mixed" and index % 2 == 0):
            data = repo.local[name]
        elif kind == "published" or (kind == "mixed" and index % 2 == 1):
            data = repo.published[name]
        else:
            raise ValueError(kind)
        (repo.target / name).write_bytes(data)
        written[name] = data
    return written


def run_cli(repo: FakeRepo, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Offline guard: an accidental network call must fail fast instead of leaving the test host.
    env["HTTP_PROXY"] = "http://127.0.0.1:1"
    env["HTTPS_PROXY"] = "http://127.0.0.1:1"
    env["ALL_PROXY"] = "http://127.0.0.1:1"
    env["NO_PROXY"] = ""
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(repo.root / "tools" / "install_course.py"), *args],
        cwd=repo.root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


GITHUB_MOCK_SOURCE = '''\
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tools" / "github_mock_data"
HASHES = json.loads((DATA / "hashes.json").read_text(encoding="utf-8"))
LOG = DATA / "calls.jsonl"


def github_sha256(filename):
    return HASHES.get(filename)


def install_github(filename, destination, originals_dir):
    destination = Path(destination)
    originals_dir = Path(originals_dir)
    if destination.suffix != ".part" or not destination.is_file():
        raise ValueError("destination must be an existing temporary .part file")
    fail = (DATA / "fail.txt").read_text(encoding="utf-8").split()
    if filename in fail:
        raise OSError("mock network failure for " + filename)
    data = (DATA / "files" / filename).read_bytes()
    originals_dir.mkdir(parents=True, exist_ok=True)
    original = originals_dir / filename
    original_data = b"ORIGINAL\\n" + data
    if original.exists():
        if original.read_bytes() != original_data:
            raise ValueError("existing original differs: " + filename)
    else:
        original.write_bytes(original_data)
    destination.write_bytes(data)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "file": filename,
            "destination": str(destination),
            "originals_dir": str(originals_dir),
        }) + "\\n")
'''


def add_github_mock(
    repo: FakeRepo,
    *,
    files: dict[str, bytes] | None = None,
    hashes: dict[str, str | None] | None = None,
    fail_files: tuple[str, ...] = (),
) -> dict[str, bytes]:
    if files is None:
        files = {
            entry.file: tiny_notebook(entry.file, pretty=False) + b"\n"
            for entry in repo.entries
        }
    data_dir = repo.root / "tools" / "github_mock_data"
    files_dir = data_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (files_dir / name).write_bytes(data)
    if hashes is None:
        hashes = {name: sha256(data) for name, data in files.items()}
    (data_dir / "hashes.json").write_text(
        json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (data_dir / "fail.txt").write_text("\n".join(fail_files), encoding="utf-8")
    (repo.root / "tools" / "course_github.py").write_text(
        GITHUB_MOCK_SOURCE, encoding="utf-8"
    )
    return files


def seed_in(directory: Path, repo: FakeRepo, names: list[str] | None = None) -> dict[str, bytes]:
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, bytes] = {}
    for index, name in enumerate(names or [entry.file for entry in repo.entries]):
        data = repo.local[name] if index % 2 == 0 else repo.published[name]
        (directory / name).write_bytes(data)
        written[name] = data
    return written


def snapshot_tree(root: Path) -> dict[str, bytes | None]:
    if not root.exists():
        return {}
    result: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        result[rel] = None if path.is_dir() else path.read_bytes()
    return result


def read_github_calls(repo: FakeRepo) -> list[dict]:
    log = repo.root / "tools" / "github_mock_data" / "calls.jsonl"
    if not log.exists():
        return []
    return [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_entries(count: int = 15):
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))[:count]
    entries: list[ic.Entry] = []
    published: dict[str, bytes] = {}
    local: dict[str, bytes] = {}
    for row in rows:
        name = row["file"]
        pub = tiny_notebook(name, pretty=False)
        loc = tiny_notebook(name, pretty=True)
        published[name] = pub
        local[name] = loc
        entries.append(
            ic.Entry(
                file=name,
                lecture_page=row["lecture_page"],
                colab_url_on_page=row["colab_url_on_page"],
                direct_download_url=row["direct_download_url"],
                published_sha256=sha256(pub),
                published_bytes=len(pub),
                local_sha256=sha256(loc),
                cells_published=1,
            )
        )
    return entries, published, local


def make_junction(link: Path, target: Path) -> None:
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            raise OSError(f"mklink /J failed: {result.stderr or result.stdout}")
    else:
        os.symlink(target, link, target_is_directory=True)


class ManifestAndPolicyTests(unittest.TestCase):
    def test_curated_manifest_has_exactly_15_required_entries(self):
        raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertIsInstance(raw, list)
        self.assertEqual(len(raw), 15)
        self.assertEqual([row["file"] for row in raw], EXPECTED_FILES)
        for index, row in enumerate(raw):
            self.assertEqual(set(row), EXPECTED_MANIFEST_FIELDS)
            self.assertEqual(row["file"], EXPECTED_FILES[index])
            self.assertRegex(row["file"], r"^L\d{2}_[A-Za-z0-9_]+\.ipynb$")
            self.assertTrue(row["lecture_page"].startswith("https://"))
            self.assertTrue(row["colab_url_on_page"].startswith("https://colab.research.google.com/drive/"))
            self.assertRegex(row["published_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(row["local_sha256"], r"^[0-9a-f]{64}$")
            self.assertNotEqual(row["published_sha256"], row["local_sha256"])
            self.assertIsInstance(row["published_bytes"], int)
            self.assertGreater(row["published_bytes"], 0)
            self.assertIsInstance(row["cells_published"], int)
            self.assertGreater(row["cells_published"], 0)
            colab_id = row["colab_url_on_page"].rsplit("/", 1)[-1]
            drive_id = parse_qs(urlsplit(row["direct_download_url"]).query)["id"][0]
            self.assertEqual(colab_id, drive_id)
        self.assertEqual(set(ic.REQUIRED_FIELDS), EXPECTED_MANIFEST_FIELDS)
        entries = ic.load_manifest(MANIFEST)
        self.assertEqual(len(entries), 15)
        self.assertTrue(all(entry.published_bytes > 0 for entry in entries))

    def test_manifest_rejects_colab_direct_id_mismatch(self):
        raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
        prefix = raw[0]["colab_url_on_page"].rsplit("/", 1)[0]
        raw[0]["colab_url_on_page"] = prefix + "/different-id"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "course_manifest.json"
            path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ic.CourseInstallError, "не совпадает"):
                ic.load_manifest(path)

    def test_url_policy_is_https_and_host_limited(self):
        good = "https://drive.google.com/uc?export=download&id=example-id"
        ic.validate_download_url(good)
        for bad in (
            "http://drive.google.com/uc?export=download&id=x",
            "https://evil.example/uc?export=download&id=x",
            "https://drive.google.com.evil.example/uc?export=download&id=x",
            "https://user:pass@drive.google.com/uc?export=download&id=x",
            "https://drive.google.com:444/uc?export=download&id=x",
            "https://drive.google.com/file/d/x",
            "https://drive.google.com/uc?export=download",
            "https://drive.google.com/uc?id=x",
        ):
            with self.subTest(bad=bad), self.assertRaises(ic.CourseInstallError):
                ic.validate_download_url(bad)
        ic.validate_redirect_url("https://drive.usercontent.google.com/download?id=x&export=download")
        for bad in (
            "http://drive.usercontent.google.com/download?id=x",
            "https://evil.example/download?id=x",
            "https://drive.usercontent.google.com.evil.example/download?id=x",
            "https://user@drive.usercontent.google.com/download?id=x",
            "https://drive.usercontent.google.com:444/download?id=x",
        ):
            with self.subTest(bad=bad), self.assertRaises(ic.CourseInstallError):
                ic.validate_redirect_url(bad)

    def test_redirect_handler_checks_hosts_and_limit(self):
        req = Request("https://drive.google.com/uc?export=download&id=x")
        headers = email.message.Message()
        handler = ic._SafeRedirectHandler(max_redirects=1)
        new_request = handler.redirect_request(
            req, None, 302, "Found", headers,
            "https://drive.usercontent.google.com/download?id=x&export=download",
        )
        self.assertIn("drive.usercontent.google.com", new_request.full_url)
        with self.assertRaises(ic.CourseInstallError):
            handler.redirect_request(
                req, None, 302, "Found", headers,
                "https://drive.usercontent.google.com/download?id=x&export=download",
            )
        with self.assertRaises(ic.CourseInstallError):
            ic._SafeRedirectHandler().redirect_request(req, None, 302, "Found", headers, "https://evil.example/x")


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = make_fake_repo(self.base)

    def test_help_and_check_empty_offline_no_write(self):
        helped = run_cli(self.repo, "--help")
        self.assertEqual(helped.returncode, 0)
        self.assertIn("--check", helped.stdout)
        self.assertIn("install-course.bat", helped.stdout)
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 1)
        self.assertIn("ещё не создана", checked.stdout)
        self.assertIn("install-course.bat", checked.stdout)
        self.assertFalse(self.repo.target.exists())
        self.assertFalse((self.base / "MSU").exists())

    def test_check_unknown_target_option_is_rejected(self):
        outside = self.base / "outside"
        result = run_cli(self.repo, "--target", str(outside))
        self.assertEqual(result.returncode, 2)
        self.assertFalse(outside.exists())
        self.assertFalse(self.repo.target.exists())

    def test_full_valid_mixed_local_and_published_hashes(self):
        seed(self.repo, kind="mixed")
        before = {path.name: path.read_bytes() for path in self.repo.target.iterdir()}
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertIn("15 из 15", checked.stdout)
        self.assertEqual(checked.stdout.count("[OK]"), 15)
        self.assertIn("локальный исходник", checked.stdout)
        self.assertIn("опубликованная версия", checked.stdout)
        installed = run_cli(self.repo)
        self.assertEqual(installed.returncode, 0, installed.stdout + installed.stderr)
        self.assertIn("скачано сейчас: 0", installed.stdout)
        self.assertIn("перезапустите", installed.stdout.lower())
        after = {path.name: path.read_bytes() for path in self.repo.target.iterdir()}
        self.assertEqual(before, after)
        self.assertEqual(sorted(after), sorted(EXPECTED_FILES))

    def test_partial_check_reports_missing_without_writing(self):
        seed(self.repo, names=["L01_Intro.ipynb", "L02_Linear_models.ipynb"])
        before = sorted(path.name for path in self.repo.target.iterdir())
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 1)
        self.assertIn("готово 2 из 15", checked.stdout)
        self.assertIn("не хватает 13", checked.stdout)
        self.assertIn("install-course.bat", checked.stdout)
        self.assertEqual(sorted(path.name for path in self.repo.target.iterdir()), before)

    def test_wrong_sha_is_rejected_and_file_is_preserved(self):
        seed(self.repo)
        bad = self.repo.target / "L07_Learning_techniques.ipynb"
        bad.write_bytes(b"broken notebook")
        before = {path.name: path.read_bytes() for path in self.repo.target.iterdir()}
        result = run_cli(self.repo)
        self.assertEqual(result.returncode, 1)
        self.assertIn("SHA-256", result.stderr)
        self.assertIn("сохранён", result.stderr)
        self.assertIn("файлы не изменены", result.stderr.lower())
        self.assertEqual(bad.read_bytes(), b"broken notebook")
        after = {path.name: path.read_bytes() for path in self.repo.target.iterdir()}
        self.assertEqual(before, after)
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 1)
        self.assertIn("SHA-256", checked.stdout)
        self.assertEqual(bad.read_bytes(), b"broken notebook")

    def test_name_mismatch_is_reported_and_both_files_preserved(self):
        seed(self.repo)
        l07 = self.repo.target / "L07_Learning_techniques.ipynb"
        l14 = self.repo.target / "L14_Explainability.ipynb"
        original_l07 = l07.read_bytes()
        l14.write_bytes(original_l07)
        before = {path.name: path.read_bytes() for path in self.repo.target.iterdir()}
        result = run_cli(self.repo, "--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn("несоответствие имени", result.stdout)
        self.assertIn("L07_Learning_techniques.ipynb", result.stdout)
        self.assertEqual({p.name: p.read_bytes() for p in self.repo.target.iterdir()}, before)

    def test_extra_lesson_and_content_duplicates_block_without_deleting(self):
        seed(self.repo)
        extra = self.repo.target / "L07_Learning_techniques (1).ipynb"
        extra.write_bytes((self.repo.target / "L07_Learning_techniques.ipynb").read_bytes())
        duplicate = self.repo.target / "backup.ipynb"
        duplicate.write_bytes((self.repo.target / "L14_Explainability.ipynb").read_bytes())
        before = {path.name: path.read_bytes() for path in self.repo.target.iterdir()}
        result = run_cli(self.repo)
        self.assertEqual(result.returncode, 1)
        self.assertIn("лишний или дублирующий", result.stderr)
        self.assertIn("дубликат", result.stderr)
        self.assertIn("файлы не изменены", result.stderr.lower())
        self.assertEqual({p.name: p.read_bytes() for p in self.repo.target.iterdir()}, before)

    def test_file_junction_is_not_replaced_or_written_through(self):
        seed(self.repo, names=[entry.file for entry in self.repo.entries if entry.file != "L01_Intro.ipynb"])
        outside = self.base / "outside"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        link = self.repo.target / "L01_Intro.ipynb"
        try:
            make_junction(link, outside)
        except OSError as exc:
            self.skipTest(f"junction/symlink is not available: {exc}")
        try:
            before_link_names = sorted(path.name for path in self.repo.target.iterdir())
            checked = run_cli(self.repo, "--check")
            self.assertEqual(checked.returncode, 1)
            self.assertIn("ссылкой или junction", checked.stdout)
            self.assertTrue(os.path.lexists(link))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertFalse((outside / "L01_Intro.ipynb").exists())
            installed = run_cli(self.repo)
            self.assertEqual(installed.returncode, 1)
            self.assertIn("ссылкой или junction", installed.stderr)
            self.assertEqual(sorted(path.name for path in self.repo.target.iterdir()), before_link_names)
            self.assertEqual(sorted(path.name for path in outside.iterdir()), ["keep.txt"])
        finally:
            if os.path.lexists(link) and not link.is_file():
                os.rmdir(link)

    def test_target_directory_junction_is_not_modified(self):
        outside = self.base / "outside-target"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        try:
            make_junction(self.repo.target, outside)
        except OSError as exc:
            self.skipTest(f"junction/symlink is not available: {exc}")
        try:
            result = run_cli(self.repo, "--check")
            self.assertEqual(result.returncode, 1)
            self.assertIn("папка назначения", result.stdout)
            self.assertIn("ссылкой или junction", result.stdout)
            installed = run_cli(self.repo)
            self.assertEqual(installed.returncode, 1)
            self.assertIn("ссылкой или junction", installed.stderr)
            self.assertEqual(sorted(path.name for path in outside.iterdir()), ["keep.txt"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        finally:
            if os.path.lexists(self.repo.target) and not self.repo.target.is_file():
                os.rmdir(self.repo.target)

    def test_file_symlink_is_not_replaced_when_supported(self):
        seed(self.repo, names=[entry.file for entry in self.repo.entries if entry.file != "L01_Intro.ipynb"])
        outside = self.base / "outside-file"
        outside.write_text("outside", encoding="utf-8")
        link = self.repo.target / "L01_Intro.ipynb"
        try:
            os.symlink(outside, link)
        except OSError as exc:
            self.skipTest(f"file symlinks are not available: {exc}")
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 1)
        self.assertIn("ссылкой или junction", checked.stdout)
        self.assertEqual(outside.read_text(encoding="utf-8"), "outside")
        self.assertTrue(link.is_symlink())


class InstallerLogicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.entries, self.published, self.local = build_entries()

    def fetcher(self, calls: list[str] | None = None, *, fail_on: str | None = None):
        def fetch(entry: ic.Entry, dest: Path) -> None:
            if calls is not None:
                calls.append(entry.file)
            if entry.file == fail_on:
                raise ic.CourseInstallError("тестовый сбой сети")
            dest.write_bytes(self.published[entry.file])
        return fetch

    def test_resume_partial_fills_only_missing_and_keeps_existing(self):
        target = self.base / "MSU"
        target.mkdir()
        l01 = target / "L01_Intro.ipynb"
        l02 = target / "L02_Linear_models.ipynb"
        l01.write_bytes(self.local["L01_Intro.ipynb"])
        l02.write_bytes(self.published["L02_Linear_models.ipynb"])
        before_l01, before_l02 = l01.read_bytes(), l02.read_bytes()
        calls: list[str] = []
        result = ic.install_entries(self.entries, target, fetcher=self.fetcher(calls))
        self.assertEqual(result.already, 2)
        self.assertEqual(len(result.downloaded), 13)
        self.assertNotIn("L01_Intro.ipynb", calls)
        self.assertNotIn("L02_Linear_models.ipynb", calls)
        self.assertEqual(l01.read_bytes(), before_l01)
        self.assertEqual(l02.read_bytes(), before_l02)
        self.assertEqual(sorted(path.name for path in target.iterdir()), sorted(EXPECTED_FILES))
        self.assertFalse(list(target.glob(".msu-install-*.part")))
        inspected = ic.inspect_target(self.entries, target)
        self.assertFalse(inspected.missing)
        self.assertFalse(inspected.problems)
        self.assertEqual(inspected.present["L01_Intro.ipynb"], "local")
        self.assertEqual(inspected.present["L02_Linear_models.ipynb"], "published")

        def must_not_download(entry: ic.Entry, dest: Path) -> None:
            raise AssertionError("complete set must not download")

        again = ic.install_entries(self.entries, target, fetcher=must_not_download)
        self.assertEqual(again.already, 15)
        self.assertEqual(again.downloaded, [])

    def test_failure_midway_then_resume_without_duplicates(self):
        target = self.base / "MSU"
        calls: list[str] = []
        with self.assertRaises(ic.CourseInstallError):
            ic.install_entries(
                self.entries, target, fetcher=self.fetcher(calls, fail_on="L03_Classic_ML.ipynb")
            )
        self.assertEqual(calls, ["L01_Intro.ipynb", "L02_Linear_models.ipynb", "L03_Classic_ML.ipynb"])
        self.assertEqual(sorted(path.name for path in target.iterdir()),
                         ["L01_Intro.ipynb", "L02_Linear_models.ipynb"])
        self.assertFalse(list(target.glob(".msu-install-*.part")))

        resume_calls: list[str] = []
        result = ic.install_entries(self.entries, target, fetcher=self.fetcher(resume_calls))
        self.assertEqual(result.already, 2)
        self.assertEqual(len(result.downloaded), 13)
        self.assertEqual(resume_calls[0], "L03_Classic_ML.ipynb")
        self.assertNotIn("L01_Intro.ipynb", resume_calls)
        self.assertNotIn("L02_Linear_models.ipynb", resume_calls)
        self.assertEqual(sorted(path.name for path in target.iterdir()), sorted(EXPECTED_FILES))
        inspected = ic.inspect_target(self.entries, target)
        self.assertFalse(inspected.problems)
        self.assertFalse(inspected.missing)

    def test_download_validation_rejects_hash_size_structure_and_cleans_temp(self):
        entry = self.entries[0]
        pub = self.published[entry.file]

        def fetch_bytes(data: bytes):
            def fetch(_entry: ic.Entry, dest: Path) -> None:
                dest.write_bytes(data)
            return fetch

        def entry_with(pub_data: bytes, *, cells: int = 1) -> ic.Entry:
            return ic.Entry(
                file=entry.file,
                lecture_page=entry.lecture_page,
                colab_url_on_page=entry.colab_url_on_page,
                direct_download_url=entry.direct_download_url,
                published_sha256=sha256(pub_data),
                published_bytes=len(pub_data),
                local_sha256=entry.local_sha256,
                cells_published=cells,
            )

        invalid_json = b"{not json"
        wrong_cells = tiny_notebook(entry.file, pretty=False, cells=2)
        wrong_same_size = b"x" * len(pub)

        cases = [
            ("hash", entry, fetch_bytes(wrong_same_size), "SHA-256"),
            ("json", entry_with(invalid_json), fetch_bytes(invalid_json), "JSON"),
            ("cells", entry_with(wrong_cells, cells=1), fetch_bytes(wrong_cells), "ячеек"),
        ]
        for label, test_entry, fetcher, expected in cases:
            with self.subTest(case=label):
                target = self.base / f"case-{label}"
                with self.assertRaisesRegex(ic.CourseInstallError, expected):
                    ic.install_entries([test_entry], target, fetcher=fetcher)
                self.assertTrue(target.is_dir())
                self.assertEqual(list(target.iterdir()), [])

        size_entry = replace(entry, published_bytes=len(pub) + 1)
        target = self.base / "case-size"
        with self.assertRaisesRegex(ic.CourseInstallError, "размер"):
            ic.install_entries([size_entry], target, fetcher=fetch_bytes(pub))
        self.assertTrue(target.is_dir())
        self.assertEqual(list(target.iterdir()), [])

    def test_existing_valid_file_is_never_overwritten_even_if_fetcher_called(self):
        target = self.base / "MSU"
        target.mkdir()
        existing = target / self.entries[0].file
        existing.write_bytes(self.local[self.entries[0].file])

        def must_not_download(_entry: ic.Entry, _dest: Path) -> None:
            raise AssertionError("existing file must not be replaced")

        with self.assertRaisesRegex(ic.CourseInstallError, "не заменяются"):
            ic.install_entry(self.entries[0], target, fetcher=must_not_download)
        self.assertEqual(existing.read_bytes(), self.local[self.entries[0].file])
        self.assertEqual(list(target.iterdir()), [existing])

    def test_delivered_batch_uses_venv_or_uv_python312(self):
        text = (ROOT / "install-course.bat").read_text(encoding="utf-8")
        self.assertIn(".venv\\Scripts\\python.exe", text)
        self.assertIn("uv run --no-project --python 3.12", text)
        self.assertIn("uv run --offline --no-python-downloads --no-project --python 3.12", text)
        self.assertIn("Нужен установленный Python 3.12", text)
        self.assertIn("--check", text)
        self.assertIn("--help", text)
        self.assertIn("tools\\install_course.py", text)
        self.assertIn("chcp 65001", text)
        self.assertNotIn("--target", text)


class MultiSourceCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = make_fake_repo(self.base)

    def seed_folder(self, directory: Path, *, skip: str | None = None) -> dict[str, bytes]:
        directory.mkdir(parents=True, exist_ok=True)
        written = {}
        for index, entry in enumerate(self.repo.entries):
            if entry.file == skip:
                continue
            data = self.repo.local[entry.file] if index % 2 == 0 else self.repo.published[entry.file]
            (directory / entry.file).write_bytes(data)
            written[entry.file] = data
        return written

    def test_mutually_exclusive_commands_are_rejected_without_changes(self):
        source = self.base / "source"
        source.mkdir()
        backup = self.base / "backup"
        cases = [
            ("--check", "--backup", str(backup)),
            ("--check", "--from-folder", str(source)),
            ("--from-folder", str(source), "--backup", str(backup)),
            ("--source", "github", "--check"),
            ("--source", "github", "--from-folder", str(source)),
            ("--source", "github", "--backup", str(backup)),
            ("--source", "other"),
            ("--source", "colab", "--source", "github"),
            ("--fr", str(source)),
            ("--bac", str(backup)),
            ("--sou", "github"),
            ("--chec",),
            ("--from-folder", str(source), "--from-folder", str(source)),
            ("--backup", str(backup), "--backup", str(backup)),
            ("--check", "--check"),
            ("--from-folder", ""),
            ("--from-folder=",),
            ("--from-folder", "   "),
            ("--backup", ""),
            ("--backup=",),
            ("--backup", "   "),
            ("--source", ""),
        ]
        for args in cases:
            with self.subTest(args=args):
                result = run_cli(self.repo, *args)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("usage:", result.stderr)
                self.assertFalse(backup.exists())
                self.assertFalse(self.repo.target.exists())
        self.assertEqual(list(source.iterdir()), [])

    def test_from_folder_complete_set_copies_only_missing_and_is_read_only(self):
        source = self.base / "source folder with space"
        source_files = self.seed_folder(source)
        (source / "L01_Intro.pdf").write_bytes(b"%PDF")
        (source / "github-originals").mkdir()
        (source / "github-originals" / "L01_Intro.ipynb").write_bytes(b"keep-original")
        source_before = snapshot_tree(source)

        self.repo.target.mkdir()
        for name, data in list(source_files.items())[:2]:
            (self.repo.target / name).write_bytes(data)
        existing_before = {
            name: (self.repo.target / name).read_bytes() for name in sorted(source_files)[:2]
        }

        result = run_cli(self.repo, "--from-folder", str(source))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("скопировано из папки: 13", result.stdout)
        self.assertIn("Происхождение: Colab (публичные) — 7, локальные исходники — 8, "
                      "GitHub (без авторских выводов) — 0.", result.stdout)
        self.assertNotIn("код не скачивался", result.stdout)
        self.assertIn("код не выполнялся", result.stdout)
        self.assertEqual(sorted(path.name for path in self.repo.target.iterdir()
                                if path.is_file()), sorted(EXPECTED_FILES))
        for name, data in source_files.items():
            self.assertEqual((self.repo.target / name).read_bytes(), data)
        for name, data in existing_before.items():
            self.assertEqual((self.repo.target / name).read_bytes(), data)
        self.assertEqual(snapshot_tree(source), source_before)
        self.assertNotIn("L01_Intro.pdf", [p.name for p in self.repo.target.iterdir()])

        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        before = snapshot_tree(self.repo.target)
        again = run_cli(self.repo, "--from-folder", str(source))
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertIn("скопировано из папки: 0", again.stdout)
        self.assertEqual(snapshot_tree(self.repo.target), before)

    def test_from_folder_rejects_incomplete_corrupt_extra_or_linked_source(self):
        source = self.base / "incomplete"
        self.seed_folder(source, skip="L15_RL.ipynb")
        before = snapshot_tree(source)
        result = run_cli(self.repo, "--from-folder", str(source))
        self.assertEqual(result.returncode, 1)
        self.assertIn("не хватает 1 из 15", result.stderr)
        self.assertIn("L15_RL.ipynb", result.stderr)
        self.assertIn("ничего не скопировано", result.stderr)
        self.assertFalse(self.repo.target.exists())
        self.assertEqual(snapshot_tree(source), before)

        corrupt = self.base / "corrupt-source"
        self.seed_folder(corrupt)
        (corrupt / "L07_Learning_techniques.ipynb").write_bytes(b"broken")
        before_corrupt = snapshot_tree(corrupt)
        result = run_cli(self.repo, "--from-folder", str(corrupt))
        self.assertEqual(result.returncode, 1)
        self.assertIn("папка-источник не прошла проверку", result.stderr)
        self.assertIn("SHA-256", result.stderr)
        self.assertFalse(self.repo.target.exists())
        self.assertEqual(snapshot_tree(corrupt), before_corrupt)

        extra = self.base / "extra-source"
        self.seed_folder(extra)
        (extra / "L01_Intro (1).ipynb").write_bytes((extra / "L01_Intro.ipynb").read_bytes())
        result = run_cli(self.repo, "--from-folder", str(extra))
        self.assertEqual(result.returncode, 1)
        self.assertIn("лишний или дублирующий", result.stderr)
        self.assertFalse(self.repo.target.exists())

        linked = self.base / "linked-source"
        self.seed_folder(linked)
        outside = self.base / "outside-source-file"
        outside.write_bytes((linked / "L01_Intro.ipynb").read_bytes())
        (linked / "L01_Intro.ipynb").unlink()
        try:
            os.symlink(outside, linked / "L01_Intro.ipynb")
        except OSError:
            pass
        else:
            result = run_cli(self.repo, "--from-folder", str(linked))
            self.assertEqual(result.returncode, 1)
            self.assertIn("ссылкой или junction", result.stderr)
            self.assertFalse(self.repo.target.exists())
            self.assertEqual(outside.read_bytes(), snapshot_tree(linked)["L01_Intro.ipynb"])

    def test_from_folder_reports_existing_other_source_and_final_origin(self):
        source = self.base / "source"
        self.seed_folder(source)
        self.repo.target.mkdir()
        existing = {}
        for name in ("L01_Intro.ipynb", "L03_Classic_ML.ipynb"):
            data = self.repo.published[name]
            (self.repo.target / name).write_bytes(data)
            existing[name] = data
        result = run_cli(self.repo, "--from-folder", str(source))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("других проверенных источников (2)", result.stdout)
        self.assertIn("L01_Intro.ipynb (published вместо local)", result.stdout)
        self.assertIn("L03_Classic_ML.ipynb (published вместо local)", result.stdout)
        self.assertIn("Происхождение: Colab (публичные) — 9, локальные исходники — 6, "
                      "GitHub (без авторских выводов) — 0.", result.stdout)
        self.assertIn("скопировано из папки: 13", result.stdout)
        for name, data in existing.items():
            self.assertEqual((self.repo.target / name).read_bytes(), data)

    def test_from_folder_preserves_existing_conflicting_target_without_copying(self):
        source = self.base / "source"
        self.seed_folder(source)
        source_before = snapshot_tree(source)
        self.repo.target.mkdir()
        (self.repo.target / "L07_Learning_techniques.ipynb").write_bytes(b"broken-target")
        before_target = snapshot_tree(self.repo.target)
        result = run_cli(self.repo, "--from-folder", str(source))
        self.assertEqual(result.returncode, 1)
        self.assertIn("конфликты в папке MSU", result.stderr)
        self.assertIn("файлы не изменены", result.stderr.lower())
        self.assertEqual(snapshot_tree(self.repo.target), before_target)
        self.assertEqual(snapshot_tree(source), source_before)

    def test_backup_copies_only_15_notebooks_and_requires_empty_new_destination(self):
        seed(self.repo, kind="mixed")
        (self.repo.target / "L01_Intro.pdf").write_bytes(b"%PDF")
        (self.repo.target / "model.pt").write_bytes(b"model")
        (self.repo.target / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        (self.repo.target / "assets").mkdir()
        (self.repo.target / "assets" / "image.png").write_bytes(b"png")
        (self.repo.target / "github-originals").mkdir()
        (self.repo.target / "github-originals" / "L01_Intro.ipynb").write_bytes(b"original")
        target_before = snapshot_tree(self.repo.target)

        backup = self.base / "backup with space" / "nested" / "MSU backup"
        result = run_cli(self.repo, "--backup", str(backup))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("сохранено 15 из 15", result.stdout)
        self.assertEqual(sorted(path.name for path in backup.iterdir()), sorted(EXPECTED_FILES))
        self.assertEqual(snapshot_tree(backup), {
            name: (self.repo.target / name).read_bytes() for name in EXPECTED_FILES
        })
        self.assertEqual(snapshot_tree(self.repo.target), target_before)

        empty = self.base / "existing-empty"
        empty.mkdir()
        second = run_cli(self.repo, "--backup", str(empty))
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(sorted(path.name for path in empty.iterdir()), sorted(EXPECTED_FILES))
        empty_before = snapshot_tree(empty)
        non_empty_result = run_cli(self.repo, "--backup", str(empty))
        self.assertEqual(non_empty_result.returncode, 1)
        self.assertIn("пустой или новой", non_empty_result.stderr)
        self.assertEqual(snapshot_tree(empty), empty_before)

        non_empty = self.base / "non-empty"
        non_empty.mkdir()
        sentinel = non_empty / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        result = run_cli(self.repo, "--backup", str(non_empty))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(snapshot_tree(non_empty), {"keep.txt": b"keep"})

        existing_file = self.base / "a-file"
        existing_file.write_bytes(b"keep-file")
        result = run_cli(self.repo, "--backup", str(existing_file))
        self.assertEqual(result.returncode, 1)
        self.assertIn("не папка", result.stderr)
        self.assertEqual(existing_file.read_bytes(), b"keep-file")

        same = run_cli(self.repo, "--backup", str(self.repo.target))
        self.assertEqual(same.returncode, 1)
        self.assertIn("отдельной", same.stderr)
        inside = self.repo.target / "backup-inside"
        nested = run_cli(self.repo, "--backup", str(inside))
        self.assertEqual(nested.returncode, 1)
        self.assertFalse(inside.exists())
        self.assertEqual(snapshot_tree(self.repo.target), target_before)

    def test_backup_requires_complete_conflict_free_installed_course(self):
        missing_target = make_fake_repo(self.base / "missing")
        missing_backup = self.base / "missing-backup"
        result = run_cli(missing_target, "--backup", str(missing_backup))
        self.assertEqual(result.returncode, 1)
        self.assertIn("не найдена", result.stderr)
        self.assertFalse(missing_backup.exists())

        partial = make_fake_repo(self.base / "partial")
        partial.target.mkdir()
        for index, entry in enumerate(partial.entries[:14]):
            (partial.target / entry.file).write_bytes(
                partial.local[entry.file] if index % 2 == 0 else partial.published[entry.file]
            )
        partial_backup = self.base / "partial-backup"
        before = snapshot_tree(partial.target)
        result = run_cli(partial, "--backup", str(partial_backup))
        self.assertEqual(result.returncode, 1)
        self.assertIn("неполный", result.stderr)
        self.assertIn("L15_RL.ipynb", result.stderr)
        self.assertFalse(partial_backup.exists())
        self.assertEqual(snapshot_tree(partial.target), before)

        conflict = make_fake_repo(self.base / "conflict")
        seed(conflict, kind="local")
        (conflict.target / "L07_Learning_techniques.ipynb").write_bytes(b"broken")
        conflict_backup = self.base / "conflict-backup"
        result = run_cli(conflict, "--backup", str(conflict_backup))
        self.assertEqual(result.returncode, 1)
        self.assertIn("конфликты в папке MSU", result.stderr)
        self.assertFalse(conflict_backup.exists())

    def test_backup_rejects_destination_under_parent_junction_to_msu(self):
        seed(self.repo, kind="published")
        before = snapshot_tree(self.repo.target)
        parent_link = self.base / "parent-junction"
        try:
            make_junction(parent_link, self.repo.target)
        except OSError as exc:
            self.skipTest(f"junction/symlink is not available: {exc}")
        try:
            dest = parent_link / "backup-through-junction"
            result = run_cli(self.repo, "--backup", str(dest))
            self.assertEqual(result.returncode, 1)
            self.assertIn("отдельной", result.stderr)
            self.assertFalse((self.repo.target / "backup-through-junction").exists())
            self.assertEqual(snapshot_tree(self.repo.target), before)
        finally:
            if os.path.lexists(parent_link):
                os.rmdir(parent_link)

    def test_backup_rejects_destination_junction(self):
        seed(self.repo, kind="published")
        outside = self.base / "outside-backup-target"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        link = self.base / "junction-backup"
        try:
            make_junction(link, outside)
        except OSError as exc:
            self.skipTest(f"junction/symlink is not available: {exc}")
        try:
            result = run_cli(self.repo, "--backup", str(link))
            self.assertEqual(result.returncode, 1)
            self.assertIn("ссылкой или junction", result.stderr)
            self.assertEqual(snapshot_tree(outside), {"keep.txt": b"keep"})
        finally:
            if os.path.lexists(link):
                os.rmdir(link)

    def test_check_accepts_all_sources_and_mixtures_without_writes(self):
        add_github_mock(self.repo)
        seed(self.repo, kind="mixed")
        gh_files = {
            entry.file: tiny_notebook(entry.file, pretty=False) + b"\n"
            for entry in self.repo.entries
        }
        for name in EXPECTED_FILES[10:]:
            (self.repo.target / name).write_bytes(gh_files[name])
        before = snapshot_tree(self.repo.target)
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertEqual(checked.stdout.count("[OK]"), 15)
        self.assertEqual(checked.stdout.count("GitHub-совместимая копия"), 5)
        self.assertIn("Colab (публичные) — 5, локальные исходники — 5, "
                      "GitHub (без авторских выводов) — 5.", checked.stdout)
        self.assertEqual(snapshot_tree(self.repo.target), before)
        self.assertEqual(read_github_calls(self.repo), [])

        installed = run_cli(self.repo)
        self.assertEqual(installed.returncode, 0, installed.stdout + installed.stderr)
        self.assertIn("скачано сейчас: 0", installed.stdout)
        self.assertIn("не заменяются", installed.stdout)
        self.assertEqual(snapshot_tree(self.repo.target), before)

    def test_check_rejects_github_copy_with_outputs_even_with_matching_hash(self):
        outputs_data = tiny_notebook("L01_Intro.ipynb", pretty=False, outputs=True) + b"\n"
        add_github_mock(
            self.repo,
            files={"L01_Intro.ipynb": outputs_data},
            hashes={"L01_Intro.ipynb": sha256(outputs_data)},
        )
        seed(self.repo, kind="published")
        (self.repo.target / "L01_Intro.ipynb").write_bytes(outputs_data)
        result = run_cli(self.repo, "--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn("GitHub-копия не должна содержать", result.stdout)
        self.assertEqual((self.repo.target / "L01_Intro.ipynb").read_bytes(), outputs_data)

    def test_check_without_github_module_flags_github_copy_conflict(self):
        seed(self.repo, kind="published")
        gh_data = tiny_notebook("L01_Intro.ipynb", pretty=False) + b"\n"
        (self.repo.target / "L01_Intro.ipynb").write_bytes(gh_data)
        result = run_cli(self.repo, "--check")
        self.assertEqual(result.returncode, 1)
        self.assertIn("SHA-256", result.stdout)
        self.assertEqual((self.repo.target / "L01_Intro.ipynb").read_bytes(), gh_data)


class GitHubCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = make_fake_repo(self.base)

    def test_github_install_uses_contract_originals_and_repeat_is_noop(self):
        gh_files = add_github_mock(self.repo)
        result = run_cli(self.repo, "--source", "github")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("скачано сейчас: 15", result.stdout)
        self.assertIn("github-originals", result.stdout)
        self.assertNotIn("код не скачивался", result.stdout)
        self.assertIn("код не выполнялся", result.stdout)
        self.assertIn("Повторный запуск install-course.bat --source github", result.stdout)
        notebooks = sorted(
            path.name for path in self.repo.target.iterdir()
            if path.is_file() and path.suffix == ".ipynb"
        )
        self.assertEqual(notebooks, sorted(EXPECTED_FILES))
        for name in EXPECTED_FILES:
            self.assertEqual((self.repo.target / name).read_bytes(), gh_files[name])
            self.assertNotEqual(gh_files[name], self.repo.published[name])
            self.assertNotEqual(gh_files[name], self.repo.local[name])

        originals = self.repo.target / "github-originals"
        self.assertTrue(originals.is_dir())
        self.assertEqual(
            sorted(path.name for path in originals.iterdir()), sorted(EXPECTED_FILES)
        )
        for name in EXPECTED_FILES:
            self.assertEqual((originals / name).read_bytes(), b"ORIGINAL\n" + gh_files[name])

        calls = read_github_calls(self.repo)
        self.assertEqual([call["file"] for call in calls], EXPECTED_FILES)
        for call in calls:
            destination = Path(call["destination"])
            self.assertEqual(destination.suffix, ".part")
            self.assertEqual(destination.parent, self.repo.target)
            self.assertTrue(destination.name.startswith(".msu-install-"))
            self.assertFalse(destination.exists())
            self.assertEqual(Path(call["originals_dir"]), originals)
        self.assertFalse(list(self.repo.target.glob(".msu-install-*.part")))

        before = snapshot_tree(self.repo.target)
        again = run_cli(self.repo, "--source", "github")
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertIn("скачано сейчас: 0", again.stdout)
        self.assertEqual(len(read_github_calls(self.repo)), 15)
        self.assertEqual(snapshot_tree(self.repo.target), before)

        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertEqual(checked.stdout.count("GitHub-совместимая копия"), 15)
        self.assertIn("GitHub (без авторских выводов) — 15.", checked.stdout)
        self.assertEqual(checked.stdout.count("[OK]"), 15)

        colab = run_cli(self.repo)
        self.assertEqual(colab.returncode, 0, colab.stdout + colab.stderr)
        self.assertIn("скачано сейчас: 0", colab.stdout)
        self.assertIn("не заменяются", colab.stdout)
        self.assertEqual(snapshot_tree(self.repo.target), before)

    def test_github_install_fills_only_missing_and_preserves_other_source_files(self):
        self.repo.target.mkdir()
        existing = {}
        for name in EXPECTED_FILES[:5]:
            (self.repo.target / name).write_bytes(self.repo.published[name])
            existing[name] = self.repo.published[name]
        gh_files = add_github_mock(self.repo)
        result = run_cli(self.repo, "--source", "github")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("скачано сейчас: 10", result.stdout)
        self.assertIn("Источник отличается", result.stdout)
        self.assertIn("не заменяются", result.stdout)
        for name, data in existing.items():
            self.assertEqual((self.repo.target / name).read_bytes(), data)
        for name in EXPECTED_FILES[5:]:
            self.assertEqual((self.repo.target / name).read_bytes(), gh_files[name])
        self.assertEqual(
            [call["file"] for call in read_github_calls(self.repo)], EXPECTED_FILES[5:]
        )
        originals = self.repo.target / "github-originals"
        self.assertEqual(sorted(p.name for p in originals.iterdir()), sorted(EXPECTED_FILES[5:]))
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertIn("Colab (публичные) — 5, локальные исходники — 0, "
                      "GitHub (без авторских выводов) — 10.", checked.stdout)

    def test_github_source_on_complete_colab_set_reports_mismatch_without_switch(self):
        seed(self.repo, kind="published")
        add_github_mock(self.repo)
        before = snapshot_tree(self.repo.target)
        result = run_cli(self.repo, "--source", "github")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("скачано сейчас: 0", result.stdout)
        self.assertIn("Источник отличается", result.stdout)
        self.assertIn("не заменяются", result.stdout)
        self.assertEqual(snapshot_tree(self.repo.target), before)
        self.assertFalse((self.repo.target / "github-originals").exists())
        self.assertEqual(read_github_calls(self.repo), [])

    def test_github_install_cleans_temp_on_oserror_and_resumes(self):
        add_github_mock(self.repo, fail_files=("L03_Classic_ML.ipynb",))
        result = run_cli(self.repo, "--source", "github")
        self.assertEqual(result.returncode, 1)
        self.assertIn("не удалось получить GitHub-копию «L03_Classic_ML.ipynb»", result.stderr)
        self.assertIn("install-course.bat --source github", result.stderr)
        self.assertNotIn("запустите install-course.bat повторно", result.stderr)
        self.assertEqual(
            sorted(path.name for path in self.repo.target.iterdir()
                   if path.is_file() and path.suffix == ".ipynb"),
            EXPECTED_FILES[:2],
        )
        self.assertFalse(list(self.repo.target.glob(".msu-install-*.part")))
        originals = self.repo.target / "github-originals"
        self.assertEqual(sorted(path.name for path in originals.iterdir()), EXPECTED_FILES[:2])

        (self.repo.root / "tools" / "github_mock_data" / "fail.txt").write_text("", encoding="utf-8")
        resumed = run_cli(self.repo, "--source", "github")
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        self.assertIn("скачано сейчас: 13", resumed.stdout)
        self.assertEqual(len(read_github_calls(self.repo)), 15)
        self.assertEqual(
            sorted(path.name for path in self.repo.target.iterdir()
                   if path.is_file() and path.suffix == ".ipynb"),
            sorted(EXPECTED_FILES),
        )

    def test_github_original_conflict_is_preserved_and_no_notebook_written(self):
        add_github_mock(self.repo)
        originals = self.repo.target / "github-originals"
        originals.mkdir(parents=True)
        keep = originals / "L01_Intro.ipynb"
        keep.write_bytes(b"existing-original")
        result = run_cli(self.repo, "--source", "github")
        self.assertEqual(result.returncode, 1)
        self.assertIn("не удалось получить GitHub-копию «L01_Intro.ipynb»", result.stderr)
        self.assertIn("existing original differs", result.stderr)
        self.assertEqual(keep.read_bytes(), b"existing-original")
        self.assertFalse((self.repo.target / "L01_Intro.ipynb").exists())
        self.assertEqual(sorted(path.name for path in self.repo.target.iterdir()), ["github-originals"])
        self.assertEqual(sorted(path.name for path in originals.iterdir()), ["L01_Intro.ipynb"])

    def test_github_hash_or_module_errors_stop_before_target_creation(self):
        cases = []
        repo_missing = make_fake_repo(self.base / "hash-missing")
        files = add_github_mock(repo_missing)
        hashes = {name: sha256(data) for name, data in files.items()}
        hashes.pop("L01_Intro.ipynb")
        (repo_missing.root / "tools" / "github_mock_data" / "hashes.json").write_text(
            json.dumps(hashes), encoding="utf-8"
        )
        cases.append(("missing-hash", repo_missing, "нет GitHub-эталона SHA-256"))

        repo_invalid = make_fake_repo(self.base / "hash-invalid")
        files = add_github_mock(repo_invalid)
        hashes = {name: sha256(data) for name, data in files.items()}
        hashes["L01_Intro.ipynb"] = "not-a-sha"
        (repo_invalid.root / "tools" / "github_mock_data" / "hashes.json").write_text(
            json.dumps(hashes), encoding="utf-8"
        )
        cases.append(("invalid-hash", repo_invalid, "некорректный SHA-256"))

        repo_nomodule = make_fake_repo(self.base / "no-module")
        cases.append(("no-module", repo_nomodule, "tools/course_github.py"))

        for label, repo, expected in cases:
            with self.subTest(case=label):
                result = run_cli(repo, "--source", "github")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(expected, result.stderr)
                self.assertFalse(repo.target.exists())

    def test_github_source_never_falls_back_to_colab_if_file_disappears(self):
        gh_files = {
            entry.file: tiny_notebook(entry.file, pretty=False) + b"\n"
            for entry in self.repo.entries
        }

        class FakeGitHubModule:
            def __init__(self):
                self.calls = []

            def github_sha256(self, filename):
                data = gh_files.get(filename)
                return sha256(data) if data is not None else None

            def install_github(self, filename, destination, originals_dir):
                self.calls.append((filename, Path(destination), Path(originals_dir)))
                Path(destination).write_bytes(gh_files[filename])

        fake = FakeGitHubModule()
        self.repo.target.mkdir()
        for entry in self.repo.entries[:14]:
            (self.repo.target / entry.file).write_bytes(self.repo.published[entry.file])
        real_inspect = ic.inspect_target
        state = {"calls": 0}

        def racy_inspect(manifest, target_dir, *, github_hashes=None):
            state["calls"] += 1
            if state["calls"] == 1:
                return ic.Inspection(
                    target_dir=Path(target_dir),
                    dir_exists=True,
                    present={entry.file: "published" for entry in self.repo.entries},
                    missing=[],
                    problems=[],
                )
            return real_inspect(manifest, target_dir, github_hashes=github_hashes)

        fallback = mock.Mock(side_effect=AssertionError("Colab fallback must not be used"))
        stderr = io.StringIO()
        with mock.patch.object(ic, "_load_github_module", return_value=fake), \
                mock.patch.object(ic, "_fetch_download", fallback), \
                mock.patch.object(ic, "inspect_target", side_effect=racy_inspect), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(stderr):
            code = ic.run_install(self.repo.entries, self.repo.target, source="github")
        self.assertEqual(code, 1)
        fallback.assert_not_called()
        self.assertEqual(fake.calls, [])
        self.assertIn("итоговая проверка не прошла", stderr.getvalue())
        self.assertFalse((self.repo.target / self.repo.entries[14].file).exists())

    def test_github_originals_directory_link_is_rejected(self):
        add_github_mock(self.repo)
        self.repo.target.mkdir()
        outside = self.base / "outside-originals"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        link = self.repo.target / "github-originals"
        try:
            make_junction(link, outside)
        except OSError as exc:
            self.skipTest(f"junction/symlink is not available: {exc}")
        try:
            result = run_cli(self.repo, "--source", "github")
            self.assertEqual(result.returncode, 1)
            self.assertIn("ссылкой или junction", result.stderr)
            self.assertEqual(snapshot_tree(outside), {"keep.txt": b"keep"})
            self.assertEqual(sorted(path.name for path in self.repo.target.iterdir()),
                             ["github-originals"])
        finally:
            if os.path.lexists(link):
                os.rmdir(link)

    def test_from_folder_accepts_verified_github_mix_offline_without_adapter_call(self):
        gh_files = add_github_mock(self.repo)
        source = self.base / "mixed github source"
        source.mkdir()
        source_files = {}
        for index, entry in enumerate(self.repo.entries):
            if index >= 10:
                data = gh_files[entry.file]
            else:
                data = self.repo.local[entry.file] if index % 2 == 0 else self.repo.published[entry.file]
            (source / entry.file).write_bytes(data)
            source_files[entry.file] = data
        before_source = snapshot_tree(source)
        result = run_cli(self.repo, "--from-folder", str(source))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(read_github_calls(self.repo), [])
        self.assertFalse((self.repo.target / "github-originals").exists())
        for name, data in source_files.items():
            self.assertEqual((self.repo.target / name).read_bytes(), data)
        self.assertEqual(snapshot_tree(source), before_source)
        checked = run_cli(self.repo, "--check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertIn("Colab (публичные) — 5, локальные исходники — 5, "
                      "GitHub (без авторских выводов) — 5.", checked.stdout)


class BatchOfflineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = make_fake_repo(self.base)
        shutil.copy2(ROOT / "install-course.bat", self.repo.root / "install-course.bat")

    def test_batch_text_covers_all_commands_and_offline_flags(self):
        text = (ROOT / "install-course.bat").read_text(encoding="utf-8")
        for token in (
            "--check", "--help", "--from-folder", "--backup",
            'set "NETWORK=0"', 'if "%~1"=="" set "NETWORK=1"',
            'if /I "%~1"=="--source" goto check_source',
            'if /I "%~1"=="--source=github" goto check_source_equals',
            "--offline", "--no-python-downloads",
            ".venv\\Scripts\\python.exe", "uv run --no-project --python 3.12",
        ):
            self.assertIn(token, text)
        self.assertNotIn("for %%A", text)
        self.assertNotIn("call :scan_arg", text)

    @unittest.skipUnless(os.name == "nt", "Windows batch test")
    def test_batch_offline_commands_use_uv_offline_without_python_download(self):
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
        offline_args = [
            ("--check",),
            ("--help",),
            ("--from-folder", str(self.base / "source with space")),
            ("--backup", str(self.base / "backup with space")),
            ("--from-folder", str(self.base / "src & special (with space)")),
            (f"--from-folder={self.base / 'src'}",),
            (f"--backup={self.base / 'bak'}",),
            ("--fr", str(self.base / "src")),
            ("--sou", "github"),
            ("--bac", str(self.base / "bak")),
            ("--source", "github", "--from-folder", str(self.base / "src")),
            ("--source=github", "extra"),
        ]
        for args in offline_args:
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

        online_args = [
            (),
            ("--source", "github"),
            ("--source", "colab"),
            ("--source=github",),
        ]
        for args in online_args:
            with self.subTest(online_args=args):
                if log.exists():
                    log.unlink()
                online = subprocess.run(
                    ["cmd", "/c", "install-course.bat", *args],
                    cwd=self.repo.root,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                )
                self.assertEqual(online.returncode, 0, online.stdout + online.stderr)
                lines = [line.strip() for line in log.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
                self.assertEqual(len(lines), 1)
                self.assertNotIn("--offline", lines[0])
                self.assertNotIn("--no-python-downloads", lines[0])
                self.assertIn("--no-project", lines[0])
                self.assertIn("--python 3.12", lines[0])


if __name__ == "__main__":
    unittest.main()
