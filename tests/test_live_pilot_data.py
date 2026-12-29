"""Offline checks for L02/L03 live pilot data preparation and package errors."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend import live_l02, live_l03


class LivePilotDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.work = self.tmp / "work"
        self.work.mkdir()

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_l02_prepare_preserves_user_file_and_copies_missing(self):
        root = self.tmp / "root"
        for relative, data in {
            "backend/student_scores.csv": b"hours,score\n1,2\n",
            "backend/interactive_visualization.py": b"# local visualization\n",
            "storage/datasets/anscombe/raw/anscombe.csv": b"dataset,x,y\nI,1,2\n",
        }.items():
            self.write(root / relative, data)
        existing = self.write(self.work / "student_scores.csv", b"user table\n")
        with mock.patch.object(live_l02, "ROOT", root):
            live_l02.prepare(self.work)
        self.assertEqual(existing.read_bytes(), b"user table\n")
        self.assertTrue((self.work / "anscombe.csv").is_file())
        self.assertTrue((self.work / "interactive_visualization.py").is_file())

    def test_l02_prepare_without_sources_does_not_fail_or_overwrite(self):
        missing = self.tmp / "missing"
        missing.mkdir()
        existing = self.write(self.work / "student_scores.csv", b"user table\n")
        with mock.patch.object(live_l02, "ROOT", missing):
            live_l02.prepare(self.work)
        self.assertEqual(existing.read_bytes(), b"user table\n")
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), ["student_scores.csv"])

    def test_l03_prepare_copies_heart_when_missing_and_california_absent(self):
        data = self.tmp / "datasets"
        self.write(data / "heart/raw/heart.csv", b"age,target\n1,0\n")
        with mock.patch.object(live_l03, "DATA", data):
            live_l03.prepare(self.work)
        self.assertEqual((self.work / "heart.csv").read_bytes(), b"age,target\n1,0\n")

    def test_l03_prepare_preserves_user_heart_and_ignores_missing_data(self):
        data = self.tmp / "datasets"
        data.mkdir()
        target = self.write(self.work / "heart.csv", b"user heart\n")
        with mock.patch.object(live_l03, "DATA", data):
            live_l03.prepare(self.work)
        self.assertEqual(target.read_bytes(), b"user heart\n")

    def test_notes_point_to_installers_without_claiming_unverified_install(self):
        for index in (36, 69, 162):
            self.assertIn("install-live.bat", live_l02.NOTES[index])
        for index in (127, 157, 203, 256, 310, 416):
            self.assertIn("install-live-l03.bat", live_l03.NOTES[index])
        for index in live_l03.PACKAGE_CHECKS:
            note = live_l03.NOTES[index]
            self.assertIn("install-live-l03.bat", note)
            self.assertNotIn("установлен", note.lower())

    def test_package_cells_import_software_and_fail_when_missing(self):
        codes = live_l03.sources()
        for index, (_, module) in live_l03.PACKAGE_CHECKS.items():
            code = codes[index]
            self.assertNotIn("!pip", code)
            self.assertTrue(code.lstrip().startswith(f"import {module}"))
            with mock.patch("builtins.__import__", side_effect=ModuleNotFoundError(module, name=module)):
                with self.assertRaises(ModuleNotFoundError):
                    exec(code, {})


if __name__ == "__main__":
    unittest.main()
