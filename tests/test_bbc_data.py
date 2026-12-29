import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.material_datasets import dataset_records
from tools import download_bbc as bbc


class BBCDataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "bbc"
        self.archive = self.root / bbc.RAW
        self.archive.parent.mkdir(parents=True)

    @patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network access"))
    def test_missing_offline_or_bad_local_copy_never_triggers_fetch(self, _):
        with self.assertRaises(ValueError):
            bbc.ensure_dataset(self.root, offline=True)
        self.archive.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bbc.ensure_dataset(self.root)
        self.assertEqual(self.archive.read_bytes(), b"bad")

    @patch("urllib.request.urlopen")
    def test_incomplete_download_is_not_published(self, opener):
        opener.return_value.__enter__.return_value.read.return_value = b"PK"
        with self.assertRaises(ValueError):
            bbc.ensure_dataset(self.root)
        self.assertFalse(self.archive.exists())
        self.assertFalse((self.root / "source.json").exists())

    @unittest.skipUnless((bbc.DATASET_DIR / bbc.RAW).is_file(), "BBC не загружен")
    @patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network access"))
    def test_reuse_offline_integrity_and_course_link(self, _):
        self.archive.write_bytes((bbc.DATASET_DIR / bbc.RAW).read_bytes())
        bbc.ensure_dataset(self.root)
        bbc.ensure_dataset(self.root, offline=True)
        record, = dataset_records(self.root.parent)
        self.assertTrue(record["local"])
        self.assertEqual(record["locations"], [{"lecture": 9, "chapter": 3, "href": "#lab/l10/news"}])
        self.assertEqual(record["files"], [{"name": bbc.RAW, "present": True, "sha256": bbc.SHA256}])
        self.assertIn(bbc.URL, [item["href"] for item in record["links"]])
        source = self.root / "source.json"
        payload = json.loads(source.read_text(encoding="utf8"))
        payload["sha256"] = "0" * 64
        source.write_text(json.dumps(payload), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "source.json"):
            bbc.ensure_dataset(self.root, offline=True)
