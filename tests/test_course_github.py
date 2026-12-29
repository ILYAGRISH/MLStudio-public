"""Offline tests for the pinned GitHub notebook adapter (no code execution)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import course_github as cg

FILES = [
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
DEV23 = "0cbec3f64bf0fbeb9729a09273f472142fdab8b8"
DEV24 = "b6ae9f653ac49600d18a2a86de96f897103ddc6f"
CACHE = Path(tempfile.gettempdir()) / "opencode" / "gh_compare"
REFERENCE = ROOT.parent / "MSU"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_text(cell: dict) -> str:
    source = cell.get("source", [])
    return "".join(source) if isinstance(source, list) else (source or "")


def dump_notebook(notebook: dict) -> bytes:
    return (
        json.dumps(notebook, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    ).encode("utf-8")


class FakeResponse:
    def __init__(self, data: bytes, *, status: int = 200, headers: dict | None = None):
        self._data = bytearray(data)
        self.status = status
        self.headers = headers if headers is not None else {"Content-Length": str(len(data))}

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            result = bytes(self._data)
            self._data.clear()
            return result
        result = bytes(self._data[:size])
        del self._data[:size]
        return result

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args) -> bool:
        return False


def make_synthetic():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {"id": "cell-1", "colab": {"base_uri": "https://localhost:8080/"}},
            "attachments": {"image.png": {"image/png": "AAAA"}},
            "source": ["# Title\n", "\n", "Hello\n"],
        },
        {
            "cell_type": "code",
            "execution_count": 7,
            "metadata": {"id": "cell-2", "outputId": "abc"},
            "outputs": [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}],
            "source": ["print(1)\n"],
        },
        {
            "cell_type": "raw",
            "metadata": {},
            "source": ["raw text"],
        },
    ]
    original_notebook = {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    original = (json.dumps(original_notebook, ensure_ascii=False, indent=1) + "\n").encode(
        "utf-8"
    )
    clean_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Title\n", "\n", "Hello\n"]},
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["print(1)\n"],
        },
        {"cell_type": "raw", "metadata": {}, "source": ["raw text"]},
    ]
    final_notebook = {
        "cells": clean_cells,
        "metadata": {"mlstudio_source": "github"},
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    final = dump_notebook(final_notebook)
    filename = "L99_Synthetic.ipynb"
    spec = {
        "file": filename,
        "branch": "dev-2.3",
        "commit": DEV23,
        "url": f"https://raw.githubusercontent.com/msu-ai-course/msu-ai-lectures/{DEV23}/out/{filename}",
        "original_sha256": sha256(original),
        "original_bytes": len(original),
        "final_sha256": sha256(final),
        "final_bytes": len(final),
        "cells": len(clean_cells),
    }
    manifest = {
        "schema": 1,
        "repository": "msu-ai-course/msu-ai-lectures",
        "source_dir": "out",
        "files": [spec],
    }
    return filename, original, final, manifest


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


class ManifestTests(unittest.TestCase):
    def test_pins_fifteen_notebooks_with_branches_commits_and_urls(self):
        manifest = json.loads(cg.MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["repository"], "msu-ai-course/msu-ai-lectures")
        self.assertEqual(manifest["source_dir"], "out")
        self.assertEqual(len(manifest["files"]), 15)
        self.assertEqual([entry["file"] for entry in manifest["files"]], FILES)
        originals = set()
        finals = set()
        for index, entry in enumerate(manifest["files"]):
            expected_branch = "dev-2.3" if index < 8 else "dev-2.4"
            expected_commit = DEV23 if index < 8 else DEV24
            self.assertEqual(entry["branch"], expected_branch)
            self.assertEqual(entry["commit"], expected_commit)
            self.assertEqual(
                entry["url"],
                f"https://raw.githubusercontent.com/msu-ai-course/msu-ai-lectures/"
                f"{expected_commit}/out/{entry['file']}",
            )
            self.assertRegex(entry["original_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(entry["final_sha256"], r"^[0-9a-f]{64}$")
            self.assertNotEqual(entry["original_sha256"], entry["final_sha256"])
            self.assertEqual(cg.github_sha256(entry["file"]), entry["final_sha256"])
            originals.add(entry["original_sha256"])
            finals.add(entry["final_sha256"])
        self.assertEqual(len(originals), 15)
        self.assertEqual(len(finals), 15)
        self.assertEqual(cg._load_manifest()["files"][0]["file"], FILES[0])
        literal_count = 0
        for entry in manifest["files"]:
            layout = entry.get("layout")
            if layout is None:
                continue
            previous_keep_end: int | None = None
            for part in layout:
                if "keep" in part:
                    start, end = part["keep"]
                    self.assertLess(start, end)
                    if previous_keep_end is not None:
                        self.assertNotEqual(previous_keep_end, start)
                    previous_keep_end = end
                else:
                    literal_count += 1
                    previous_keep_end = None
            if entry["file"] == "L07_Learning_techniques.ipynb":
                self.assertEqual(sum("keep" not in part for part in layout), 67)
        self.assertEqual(literal_count, 110)

    def test_manifest_rejects_other_commits_for_corresponding_groups(self):
        raw = json.loads(cg.MANIFEST_PATH.read_text(encoding="utf-8"))
        for index, bad_branch, bad_commit in (
            (0, "dev-2.4", DEV24),
            (8, "dev-2.3", DEV23),
        ):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as tmp:
                tampered = json.loads(json.dumps(raw))
                entry = tampered["files"][index]
                entry["branch"] = bad_branch
                entry["commit"] = bad_commit
                entry["url"] = (
                    "https://raw.githubusercontent.com/msu-ai-course/msu-ai-lectures/"
                    f"{bad_commit}/out/{entry['file']}"
                )
                path = Path(tmp) / "course_github.json"
                path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
                with self.assertRaises((ValueError, OSError)):
                    cg._load_manifest(path)
        with tempfile.TemporaryDirectory() as tmp:
            tampered = json.loads(json.dumps(raw))
            tampered["branches"]["dev-2.3"]["commit"] = DEV24
            path = Path(tmp) / "course_github.json"
            path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises((ValueError, OSError)):
                cg._load_manifest(path)

    def test_unknown_names_return_none(self):
        for name in ("", "nope.ipynb", "../L01_Intro.ipynb", "L01_Intro.ipynb/", "L1_Intro.ipynb"):
            self.assertIsNone(cg.github_sha256(name))
        self.assertIsNone(cg.github_sha256(None))  # type: ignore[arg-type]


class SyntheticInstallTests(unittest.TestCase):
    def setUp(self):
        self.filename, self.original, self.final, self.manifest = make_synthetic()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.originals = self.base / "github-originals"
        self.destination = self.base / "target.ipynb.part"

    def install(self, *, data: bytes | None = None):
        payload = self.original if data is None else data
        patcher = mock.patch.object(cg, "_load_manifest", return_value=self.manifest)
        patcher.start()
        self.addCleanup(patcher.stop)
        urlpatcher = mock.patch(
            "urllib.request.urlopen",
            side_effect=lambda request, timeout=None: FakeResponse(payload),
        )
        urlpatcher.start()
        self.addCleanup(urlpatcher.stop)

    def test_install_writes_clean_deterministic_notebook_and_untouched_original(self):
        self.install()
        self.destination.write_bytes(b"")
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            cg.install_github(self.filename, self.destination, self.originals)
            self.assertEqual(self.destination.read_bytes(), self.final)
            self.assertEqual(sha256(self.destination.read_bytes()), self.manifest["files"][0]["final_sha256"])
            self.assertEqual((self.originals / self.filename).read_bytes(), self.original)
            # Repeat: existing verified original is read, never replaced or touched.
            before_stat = (self.originals / self.filename).stat()
            first_dest = self.destination.read_bytes()
            second_destination = self.base / "second.ipynb.part"
            second_destination.write_bytes(b"")
            cg.install_github(self.filename, second_destination, self.originals)
            after_stat = (self.originals / self.filename).stat()
            self.assertEqual(second_destination.read_bytes(), first_dest)
            self.assertEqual((self.originals / self.filename).read_bytes(), self.original)
            self.assertEqual(after_stat.st_mtime_ns, before_stat.st_mtime_ns)

        notebook = json.loads(self.destination.read_text(encoding="utf-8"))
        self.assertEqual(notebook["metadata"], {"mlstudio_source": "github"})
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(notebook["nbformat_minor"], 0)
        self.assertEqual(set(notebook), {"cells", "metadata", "nbformat", "nbformat_minor"})
        for cell in notebook["cells"]:
            self.assertEqual(cell["metadata"], {})
            self.assertNotIn("attachments", cell)
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
            else:
                self.assertNotIn("outputs", cell)
                self.assertNotIn("execution_count", cell)
        self.assertEqual([cell["cell_type"] for cell in notebook["cells"]],
                         ["markdown", "code", "raw"])
        self.assertEqual(notebook["cells"][0]["source"], ["# Title\n", "\n", "Hello\n"])

    def test_existing_verified_original_is_reused_without_network_or_replacement(self):
        self.originals.mkdir()
        existing = self.originals / self.filename
        existing.write_bytes(self.original)
        before = existing.stat()
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network")):
                cg.install_github(self.filename, self.destination, self.originals)
        after = existing.stat()
        self.assertEqual(existing.read_bytes(), self.original)
        self.assertEqual(after.st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(self.destination.read_bytes(), self.final)

    def test_install_creates_destination_when_missing_and_unknown_is_rejected(self):
        self.install()
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            cg.install_github(self.filename, self.destination, self.originals)
            self.assertEqual(self.destination.read_bytes(), self.final)
            with self.assertRaises((ValueError, OSError)):
                cg.install_github("L00_Unknown.ipynb", self.destination, self.originals)

    def test_existing_conflicting_original_blocks_without_replacing_it_or_destination(self):
        self.install()
        self.originals.mkdir()
        existing = self.originals / self.filename
        existing.write_bytes(b"other content")
        self.destination.write_bytes(b"")
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with self.assertRaises((ValueError, OSError)):
                cg.install_github(self.filename, self.destination, self.originals)
        self.assertEqual(existing.read_bytes(), b"other content")
        self.assertEqual(self.destination.read_bytes(), b"")

    def test_bad_download_hash_leaves_no_original_or_destination_content(self):
        corrupted = bytearray(self.original)
        corrupted[0] ^= 0x01
        self.install(data=bytes(corrupted))
        self.destination.write_bytes(b"")
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with self.assertRaises((ValueError, OSError)):
                cg.install_github(self.filename, self.destination, self.originals)
        self.assertFalse(self.originals.exists())
        self.assertEqual(self.destination.read_bytes(), b"")

    def test_destination_must_not_be_the_original_path(self):
        self.originals.mkdir()
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with mock.patch("urllib.request.urlopen") as urlopen:
                with self.assertRaises((ValueError, OSError)):
                    cg.install_github(
                        self.filename, self.originals / self.filename, self.originals
                    )
        urlopen.assert_not_called()
        self.assertEqual(list(self.originals.iterdir()), [])

    def test_originals_directory_link_is_not_followed(self):
        outside = self.base / "outside"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        link = self.base / "originals-link"
        try:
            make_junction(link, outside)
        except OSError as exc:
            self.skipTest(f"junction/symlink is not available: {exc}")
        try:
            self.install()
            with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
                with self.assertRaises((ValueError, OSError)):
                    cg.install_github(self.filename, self.destination, link)
            self.assertEqual(sorted(path.name for path in outside.iterdir()), ["keep.txt"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertFalse(self.destination.exists())
        finally:
            if os.path.lexists(link) and not link.is_file():
                os.rmdir(link)

    def test_existing_original_symlink_is_not_replaced_when_supported(self):
        self.install()
        self.originals.mkdir()
        outside = self.base / "outside-original.ipynb"
        outside.write_bytes(self.original)
        link = self.originals / self.filename
        try:
            os.symlink(outside, link)
        except OSError as exc:
            self.skipTest(f"file symlinks are not available: {exc}")
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with self.assertRaises((ValueError, OSError)):
                cg.install_github(self.filename, self.destination, self.originals)
        self.assertTrue(link.is_symlink())
        self.assertEqual(outside.read_bytes(), self.original)
        self.assertFalse(self.destination.exists())

    def test_destination_link_or_directory_is_rejected(self):
        self.install()
        directory_dest = self.base / "dest-dir"
        directory_dest.mkdir()
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with self.assertRaises((ValueError, OSError)):
                cg.install_github(self.filename, directory_dest, self.originals)
        self.assertEqual(list(directory_dest.iterdir()), [])

    def test_non_empty_destination_is_rejected_without_truncation(self):
        self.install()
        self.destination.write_bytes(b"existing data")
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with self.assertRaises((ValueError, OSError)):
                cg.install_github(self.filename, self.destination, self.originals)
        self.assertEqual(self.destination.read_bytes(), b"existing data")

    def test_empty_hardlink_destination_is_rejected(self):
        self.install()
        victim = self.base / "victim.ipynb"
        victim.write_bytes(b"")
        try:
            os.link(victim, self.destination)
        except OSError as exc:
            self.skipTest(f"hard links are not available: {exc}")
        with mock.patch.object(cg, "_load_manifest", return_value=self.manifest):
            with self.assertRaises((ValueError, OSError)):
                cg.install_github(self.filename, self.destination, self.originals)
        self.assertEqual(victim.read_bytes(), b"")
        self.assertEqual(self.destination.read_bytes(), b"")


class PinnedCorpusTests(unittest.TestCase):
    def _cached_files(self) -> dict[str, bytes] | None:
        result: dict[str, bytes] = {}
        for index, name in enumerate(FILES):
            branch = "dev-2.3" if index < 8 else "dev-2.4"
            path = CACHE / branch / name
            if not path.is_file():
                return None
            result[name] = path.read_bytes()
        return result

    def test_all_fifteen_cached_originals_and_all_6115_reference_cells(self):
        raw_files = self._cached_files()
        if raw_files is None:
            self.skipTest("TEMP/opencode/gh_compare cache is not available")
        if not all((REFERENCE / name).is_file() for name in FILES):
            self.skipTest("../MSU reference is not available")

        def fake_urlopen(request, timeout=None):
            name = request.full_url.rsplit("/", 1)[-1]
            return FakeResponse(raw_files[name])

        total = 0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            originals = root / "github-originals"
            target = root / "MSU"
            target.mkdir()
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                for name in FILES:
                    destination = target / (name + ".part")
                    destination.write_bytes(b"")
                    cg.install_github(name, destination, originals)
                    compatible = destination.read_bytes()
                    self.assertEqual(sha256(compatible), cg.github_sha256(name))
                    self.assertEqual((originals / name).read_bytes(), raw_files[name])
                    self.assertEqual(sha256((originals / name).read_bytes()),
                                     cg._find_spec(name)["original_sha256"])
                    notebook = json.loads(compatible.decode("utf-8"))
                    reference = json.loads(
                        (REFERENCE / name).read_text(encoding="utf-8")
                    )["cells"]
                    self.assertEqual(
                        [(cell["cell_type"], source_text(cell)) for cell in notebook["cells"]],
                        [(cell["cell_type"], source_text(cell)) for cell in reference],
                        name,
                    )
                    total += len(notebook["cells"])
                    for cell in notebook["cells"]:
                        self.assertEqual(cell["metadata"], {})
                        self.assertNotIn("attachments", cell)
                        if cell["cell_type"] == "code":
                            self.assertIsNone(cell["execution_count"])
                            self.assertEqual(cell["outputs"], [])
        self.assertEqual(total, 6115)


if __name__ == "__main__":
    unittest.main()
