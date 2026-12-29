import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import download_airline as airline

REAL_ROOT = Path(__file__).resolve().parents[1] / "storage" / "datasets" / "airline"


def make_payload(rows=144, header=("Month", "Passengers"), first=None, last=None):
    values = [200] * rows
    first = first if first is not None else airline.FIRST
    last = last if last is not None else airline.LAST
    if rows >= len(first):
        values[:len(first)] = first
    if rows >= len(last):
        values[-len(last):] = last
    lines = ['"%s","%s"' % header]
    year, month = 1949, 1
    for value in values:
        lines.append(f'"{year:04d}-{month:02d}",{value}')
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return ("\r\n".join(lines)).encode("utf-8")


def forbidden(*args, **kwargs):
    raise AssertionError("network access is not allowed")


class Response:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200
        self.headers = {"Content-Length": str(len(payload))}
        self.offset = 0

    def read(self, size=-1):
        end = None if size is None or size < 0 else self.offset + size
        chunk = self.payload[self.offset:end]
        self.offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class LocalDatasetTests(unittest.TestCase):
    def test_installed_airline_dataset_verifies_offline(self):
        if not (REAL_ROOT / "raw" / "airline-passengers.csv").is_file():
            self.skipTest("AirPassengers is not installed")
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            manifest = airline.verify_dataset(REAL_ROOT)
        raw = REAL_ROOT / "raw" / "airline-passengers.csv"
        self.assertEqual(raw.stat().st_size, airline.BYTES)
        self.assertEqual(airline.sha256_file(raw), airline.SHA256)
        self.assertEqual(airline.sha256_file(raw),
                         "8cb51be753a718d9be5d76d7e238cc224792754676adc21faa59e954b0201621")
        self.assertEqual(manifest["sha256"], airline.SHA256)
        self.assertEqual(manifest["title"], "Авиапассажиры · AirPassengers")
        self.assertEqual((manifest["rows"], manifest["columns"]), (144, 2))
        self.assertEqual(manifest["url"], airline.MIRROR_URL)
        self.assertEqual(manifest["lecture_url"], airline.LECTURE_URL)
        self.assertEqual(manifest["source_bytes"], 2180)
        parsed = airline.parse_csv(raw.read_bytes())
        self.assertEqual(len(parsed), 144)
        self.assertEqual(parsed[0], ("1949-01", 112))
        self.assertEqual(parsed[-1], ("1960-12", 432))
        values = [value for _, value in parsed]
        self.assertEqual(tuple(values[:12]), airline.FIRST)
        self.assertEqual(tuple(values[-12:]), airline.LAST)


class CsvValidationTests(unittest.TestCase):
    def test_valid_synthetic_payload_parses(self):
        rows = airline.parse_csv(make_payload())
        self.assertEqual(len(rows), 144)
        self.assertEqual(rows[0], ("1949-01", 112))
        self.assertEqual(rows[-1], ("1960-12", 432))

    def test_bad_shape_header_month_and_landmarks_are_rejected(self):
        cases = [
            (make_payload(rows=143), r"строк 143"),
            (make_payload(header=("month", "passengers")), r"заголовок"),
            (make_payload().replace(b'"1950-01"', b'"1950-13"'), r"месяц"),
            (make_payload().replace(b'"1949-01",112', b'"1949-01",999'), r"первые значения"),
            (make_payload().replace(b'"1960-12",432', b'"1960-12",999'), r"последние значения"),
            (make_payload().replace(b'"1949-01",112', b'"1949-01",abc'), r"целое"),
            (b"", r"пустой"),
        ]
        for payload, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    airline.parse_csv(payload)


class TempDatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.payload = make_payload()
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.patch = mock.patch.multiple(airline, SHA256=self.sha, BYTES=len(self.payload),
                                         MAX_DOWNLOAD=max(len(self.payload), airline.MAX_DOWNLOAD))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def download(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return airline.download_dataset(self.root, **kwargs)

    def test_offline_missing_dataset_never_uses_network(self):
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, r"raw/airline-passengers\.csv"):
                airline.verify_dataset(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_download_manifest_reuse_and_offline_verify(self):
        calls = []

        def open_url(request, timeout=60):
            calls.append(getattr(request, "full_url", request))
            return Response(self.payload)

        manifest = self.download(opener=open_url, downloaded="2026-12-17")
        self.assertEqual(calls, [airline.MIRROR_URL])
        target = self.root / "raw" / "airline-passengers.csv"
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertEqual(manifest["title"], "Авиапассажиры · AirPassengers")
        self.assertEqual((manifest["rows"], manifest["columns"]), (144, 2))
        self.assertEqual(manifest["lecture"], 8)
        self.assertEqual(manifest["url"], airline.MIRROR_URL)
        self.assertEqual(manifest["lecture_url"], airline.LECTURE_URL)
        self.assertEqual(manifest["sha256"], self.sha)
        self.assertEqual(manifest["raw"], "raw/airline-passengers.csv")
        self.assertEqual(manifest["files"], [{
            "name": "raw/airline-passengers.csv", "url": airline.MIRROR_URL,
            "sha256": self.sha, "bytes": len(self.payload),
        }])
        self.assertIn("тыс.", manifest["origin"])
        self.assertIn(str(len(self.payload)), manifest["origin"])
        saved = json.loads((self.root / "source.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, manifest)

        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            self.assertEqual(airline.verify_dataset(self.root), manifest)
        reused = self.download(opener=forbidden)
        self.assertEqual(reused, manifest)
        self.assertFalse(any(path.name.endswith(".part") for path in (self.root / "raw").iterdir()))

    def test_corrupt_user_file_is_reported_and_never_overwritten(self):
        raw = self.root / "raw"
        raw.mkdir(parents=True)
        target = raw / "airline-passengers.csv"
        target.write_bytes(b"my important broken file")
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, "не перезаписываю"):
                self.download(opener=forbidden)
        self.assertEqual(target.read_bytes(), b"my important broken file")
        self.assertFalse(any(path.name.endswith(".part") for path in raw.iterdir()))
        self.assertFalse((self.root / "source.json").exists())
        with self.assertRaisesRegex(ValueError, "Повреждён|размер|SHA"):
            self.download(opener=forbidden)

    def test_bad_download_leaves_no_target_and_keeps_existing_valid_manifest(self):
        wrong = b"wrong" * 100
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, "Content-Length|размер"):
                self.download(opener=lambda request, timeout=60: Response(wrong),
                              downloaded="2026-12-17")
        self.assertFalse((self.root / "raw" / "airline-passengers.csv").exists())
        self.assertFalse(any(path.name.endswith(".part") for path in (self.root / "raw").iterdir()))

        manifest = self.download(opener=lambda request, timeout=60: Response(self.payload),
                                 downloaded="2026-12-17")
        manifest_path = self.root / "source.json"
        for payload in (
            manifest | {"title": "Other"},
            manifest | {"rows": 1},
            manifest | {"sha256": "0" * 64},
            manifest | {"files": []},
            manifest | {"downloaded": "17.12.2026"},
        ):
            manifest_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    airline.verify_dataset(self.root)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        (self.root / "raw" / "airline-passengers.csv").unlink()
        with self.assertRaisesRegex(ValueError, r"raw/airline-passengers\.csv"):
            airline.verify_dataset(self.root)


if __name__ == "__main__":
    unittest.main()
