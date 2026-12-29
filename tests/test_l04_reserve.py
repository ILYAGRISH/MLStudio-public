"""Isolated tests for the L04 Wine Quality course-reserve loader."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import pandas as pd

from backend import l04_data, live_course
from tools import download_l04

ROOT = Path(__file__).resolve().parents[1]
RESERVE = ROOT / "course-reserve" / "examples" / "L04" / "wine_quality.zip"
RESERVE_SHA = "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
UCI_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
OLD_TIME = 946684800  # 2000-01-01, detects any rewrite of existing data files


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def age(path: Path) -> None:
    os.utime(path, (OLD_TIME, OLD_TIME))


class L04ReserveLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.data = self.base / "datasets"
        self.enterContext(mock.patch.object(download_l04, "DATA", self.data))
        self.enterContext(mock.patch.object(l04_data, "DATA", self.data))
        self.enterContext(mock.patch.object(live_course, "DATA", self.data))
        self.no_network = mock.patch.object(
            download_l04, "urlopen", side_effect=AssertionError("network is forbidden")
        )
        self.reserve_bytes = RESERVE.read_bytes()

    def raw(self) -> Path:
        return self.data / "wine_quality" / "raw" / "wine_quality.zip"

    def processed(self) -> Path:
        return self.data / "wine_quality" / "processed" / "table.parquet"

    def manifest(self) -> Path:
        return self.data / "wine_quality" / "source.json"

    def assert_no_partial(self) -> None:
        self.assertEqual(list(self.data.rglob("*.part")), [])

    def test_offline_reserve_builds_valid_archive_parquet_and_live_course_csv(self):
        with self.no_network:
            self.assertTrue(quiet(download_l04.fetch, "wine_quality", True))

        raw = self.raw()
        self.assertEqual(raw.read_bytes(), self.reserve_bytes)
        self.assertEqual(digest(raw), RESERVE_SHA)
        self.assertEqual(raw.stat().st_size, 91353)
        self.assert_no_partial()

        manifest = json.loads(self.manifest().read_text(encoding="utf8"))
        self.assertEqual(manifest["url"], UCI_URL)
        self.assertEqual(manifest["sha256"], RESERVE_SHA)
        self.assertEqual(manifest["rows"], 6497)
        self.assertEqual(manifest["columns"], 13)
        self.assertEqual(manifest["processed_sha256"], digest(self.processed()))
        self.assertEqual(manifest["reserve"]["path"], "course-reserve/examples/L04/wine_quality.zip")
        self.assertEqual(manifest["reserve_path"], "course-reserve/examples/L04/wine_quality.zip")
        self.assertEqual(manifest["reserve"]["sha256"], RESERVE_SHA)
        self.assertEqual(manifest["reserve"]["bytes"], 91353)
        self.assertIn("CC BY 4.0", manifest["reserve"]["license"])
        self.assertIn("Cortez", manifest["reserve"]["attribution"])

        # Both raw CSV members stay present and parse as the expected 12-column tables.
        with ZipFile(raw) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"winequality-red.csv", "winequality-white.csv", "winequality.names"},
            )
            for member, expected_lines in (("winequality-red.csv", 1600), ("winequality-white.csv", 4899)):
                with self.subTest(member=member):
                    rows = list(csv.reader(
                        io.StringIO(archive.read(member).decode("utf-8-sig")), delimiter=";"
                    ))
                    self.assertEqual(len(rows), expected_lines)
                    self.assertEqual(len(rows[0]), 12)
                    self.assertTrue(all(len(row) == 12 for row in rows[1:]))

        frame = pd.read_parquet(self.processed())
        self.assertEqual(frame.shape, (6497, 13))
        self.assertEqual(frame.columns[-1], "is_red")
        self.assertEqual(frame["is_red"].value_counts().to_dict(), {1: 4898, 0: 1599})
        self.assertEqual(frame.fixed_acidity.iloc[0], 7.4)

        work = self.base / "work"
        live_course.prepare(3, work)
        csv_path = work / "wine_quality_data.csv"
        self.assertTrue(csv_path.is_file())
        rows = list(csv.reader(csv_path.read_text(encoding="utf8").splitlines()))
        self.assertEqual((len(rows), len(rows[0])), (6498, 13))
        self.assertEqual(rows[0][0], "fixed_acidity")
        self.assertEqual(rows[0][-1], "is_red")
        self.assertEqual((rows[1][0], rows[1][-1]), ("7.4", "0"))
        self.assertEqual(rows[-1][-1], "1")
        self.assertEqual(sum(row[-1] == "0" for row in rows[1:]), 1599)
        self.assertEqual(sum(row[-1] == "1" for row in rows[1:]), 4898)

    def test_repeat_does_not_rewrite_existing_data_or_manifest(self):
        with self.no_network:
            self.assertTrue(quiet(download_l04.fetch, "wine_quality", True))
        tracked = (self.raw(), self.processed(), self.manifest())
        for path in tracked:
            age(path)
        before = {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in tracked
        }
        tree_before = {
            path.relative_to(self.data): path.read_bytes()
            for path in sorted(self.data.rglob("*")) if path.is_file()
        }
        with self.no_network:
            self.assertTrue(quiet(download_l04.fetch, "wine_quality", True))
        for path in tracked:
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before[path])
        after = {
            path.relative_to(self.data): path.read_bytes()
            for path in sorted(self.data.rglob("*")) if path.is_file()
        }
        self.assertEqual(after, tree_before)
        self.assert_no_partial()

    def test_existing_raw_archive_has_priority_and_is_not_overwritten(self):
        raw = self.raw()
        raw.parent.mkdir(parents=True)
        raw.write_bytes(self.reserve_bytes)
        age(raw)
        extra = raw.parent / "keep.txt"
        extra.write_bytes(b"existing data")
        old_mtime = raw.stat().st_mtime_ns

        with self.no_network:
            self.assertTrue(quiet(download_l04.fetch, "wine_quality", True))

        self.assertEqual(raw.stat().st_mtime_ns, old_mtime)
        self.assertEqual(raw.read_bytes(), self.reserve_bytes)
        self.assertEqual(extra.read_bytes(), b"existing data")
        self.assertEqual(self.processed().exists(), True)
        manifest = json.loads(self.manifest().read_text(encoding="utf8"))
        self.assertEqual(manifest["url"], UCI_URL)
        self.assertEqual(manifest["sha256"], RESERVE_SHA)
        self.assertNotIn("reserve", manifest)
        self.assertNotIn("reserve_path", manifest)

    def test_corrupt_existing_raw_is_rejected_and_not_replaced_by_reserve(self):
        raw = self.raw()
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b"broken existing archive")
        self.manifest().write_text(
            json.dumps({"sha256": RESERVE_SHA}, ensure_ascii=False), encoding="utf8"
        )
        with self.no_network:
            self.assertFalse(quiet(download_l04.fetch, "wine_quality", True))
        self.assertEqual(raw.read_bytes(), b"broken existing archive")
        self.assertFalse(self.processed().exists())
        self.assertEqual(self.manifest().read_text(encoding="utf8"), json.dumps(
            {"sha256": RESERVE_SHA}, ensure_ascii=False
        ))
        self.assert_no_partial()

    def test_missing_reserve_keeps_previous_offline_and_network_behavior(self):
        missing_root = self.base / "repo-without-reserve"
        missing_root.mkdir()
        with mock.patch.object(download_l04, "ROOT", missing_root), self.no_network:
            self.assertFalse(quiet(download_l04.fetch, "wine_quality", True))
        self.assertFalse(self.raw().exists())
        self.assertFalse(self.processed().exists())
        self.assertFalse(self.manifest().exists())

        with mock.patch.object(download_l04, "ROOT", missing_root):
            with mock.patch.object(download_l04, "urlopen", return_value=io.BytesIO(self.reserve_bytes)):
                self.assertTrue(quiet(download_l04.fetch, "wine_quality", False))
        self.assertEqual(self.raw().read_bytes(), self.reserve_bytes)
        manifest = json.loads(self.manifest().read_text(encoding="utf8"))
        self.assertEqual(manifest["url"], UCI_URL)
        self.assertEqual(manifest["sha256"], RESERVE_SHA)
        self.assertNotIn("reserve", manifest)
        self.assertNotIn("reserve_path", manifest)

    def test_corrupt_reserve_is_never_silently_used(self):
        cases = {
            "hash": bytes([self.reserve_bytes[0] ^ 0xFF]) + self.reserve_bytes[1:],
            "truncated": self.reserve_bytes[:-10],
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                shutil.rmtree(self.data, ignore_errors=True)
                fake_root = self.base / f"root-{label}"
                reserve = fake_root / "course-reserve" / "examples" / "L04" / "wine_quality.zip"
                reserve.parent.mkdir(parents=True)
                reserve.write_bytes(payload)
                with mock.patch.object(download_l04, "ROOT", fake_root), self.no_network:
                    self.assertFalse(quiet(download_l04.fetch, "wine_quality", True))
                    self.assertFalse(quiet(download_l04.fetch, "wine_quality", False))
                self.assertFalse(self.raw().exists())
                self.assertFalse(self.processed().exists())
                self.assertFalse(self.manifest().exists())
                self.assert_no_partial()

    def test_cli_offline_wine_branch_and_examples_only_branch(self):
        with self.no_network:
            quiet(download_l04.main, True, ["wine_quality"])
        self.assertEqual(digest(self.raw()), RESERVE_SHA)
        self.assertTrue(self.processed().is_file())
        self.assertEqual(json.loads(self.manifest().read_text(encoding="utf8"))["url"], UCI_URL)

        # install.bat runs this exact examples-only branch; verify it works offline too.
        bat = (ROOT / "install.bat").read_text(encoding="utf-8")
        self.assertRegex(
            bat,
            r"(?m)^\s*\.venv-ml\\Scripts\\python\.exe\s+-X\s+utf8\s+-m\s+tools\.download_l04\s+--examples-only\b",
        )
        with self.no_network:
            quiet(download_l04.main, True, [])
        for key in ("blobs", "moons04", "circles", "outliers", "wine_skew", "digits"):
            self.assertTrue((self.data / key / "processed" / "table.parquet").is_file(), key)


if __name__ == "__main__":
    unittest.main()
