import contextlib
import gzip
import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import download_mnist as mnist

NAMES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)


def gz(data):
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as stream:
        stream.write(data)
    return buffer.getvalue()


def idx_images(count, rows=2, cols=2, magic=2051, extra=0):
    return (struct.pack(">IIII", magic, count, rows, cols)
            + bytes(i % 256 for i in range(count * rows * cols + extra)))


def idx_labels(values, magic=2049):
    return struct.pack(">II", magic, len(values)) + bytes(values)


def spec(name, kind, payload, count, rows=None, cols=None, **override):
    result = {
        "name": name,
        "url": "https://example.invalid/" + name,
        "md5": hashlib.md5(payload).hexdigest(),
        "bytes": len(payload),
        "kind": kind,
        "count": count,
    }
    if kind == "images":
        result |= {"rows": rows, "columns": cols}
    return result | override


def tiny_dataset():
    payloads = {
        NAMES[0]: gz(idx_images(2)),
        NAMES[1]: gz(idx_labels([0, 9])),
        NAMES[2]: gz(idx_images(1)),
        NAMES[3]: gz(idx_labels([3])),
    }
    specs = [
        spec(NAMES[0], "images", payloads[NAMES[0]], 2, 2, 2),
        spec(NAMES[1], "labels", payloads[NAMES[1]], 2),
        spec(NAMES[2], "images", payloads[NAMES[2]], 1, 2, 2),
        spec(NAMES[3], "labels", payloads[NAMES[3]], 1),
    ]
    return payloads, specs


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


def forbidden(*args, **kwargs):
    raise AssertionError("network access is not allowed")


class DatasetFlowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.payloads, self.specs = tiny_dataset()

    def opener(self, calls=None, override=None):
        override = override or {}

        def open_url(request, timeout=60):
            url = getattr(request, "full_url", request)
            if calls is not None:
                calls.append(url)
            for item in self.specs:
                if item["url"] == url:
                    return Response(override.get(url, self.payloads[item["name"]]))
            raise AssertionError("unexpected URL " + url)

        return open_url

    def download(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return mnist.download_dataset(self.root, self.specs, **kwargs)

    def test_offline_missing_dataset_never_uses_network(self):
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, r"raw/train-images"):
                mnist.verify_dataset(self.root, self.specs)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_fashion_offline_distinct_from_mnist(self):
        from tools import download_fashion as fashion
        from backend.material_datasets import dataset_records
        self.root = self.root / "fashion"
        self.download(opener=self.opener(), metadata=fashion.META)
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            self.download(opener=forbidden, metadata=fashion.META)
            self.assertEqual(mnist.verify_dataset(self.root, self.specs, metadata=fashion.META)["lecture"], "L13")
            with self.assertRaisesRegex(ValueError, "MNIST"):
                mnist.verify_dataset(self.root, self.specs)
        record, = dataset_records(self.root.parent)
        self.assertTrue(record["local"])
        self.assertEqual({loc["lecture"] for loc in record["locations"]}, {12})
        (self.root / "raw" / NAMES[1]).unlink()
        self.assertFalse(dataset_records(self.root.parent)[0]["local"])

    def test_online_writes_manifest_reuses_files_and_verifies_offline(self):
        calls = []
        manifest = self.download(opener=self.opener(calls), downloaded="2026-12-17")
        self.assertEqual(calls, [item["url"] for item in self.specs])
        self.assertEqual(set(manifest), {"title", "lecture", "url", "downloaded",
                                         "rows", "columns", "files"})
        self.assertEqual(manifest["title"], "MNIST")
        self.assertEqual(manifest["lecture"], "L05")
        self.assertEqual((manifest["rows"], manifest["columns"]), (70000, 785))
        self.assertEqual(manifest["downloaded"], "2026-12-17")
        self.assertEqual(manifest["url"], mnist.DESCRIPTION_URL)
        self.assertEqual([item["name"] for item in manifest["files"]],
                         ["raw/" + name for name in NAMES])
        for entry, item in zip(manifest["files"], self.specs):
            self.assertEqual(set(entry), {"name", "url", "sha256", "bytes"})
            payload = self.payloads[item["name"]]
            self.assertEqual(entry["url"], item["url"])
            self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(entry["bytes"], len(payload))
        self.assertEqual({path.name for path in (self.root / "raw").iterdir()}, set(NAMES))
        saved = json.loads((self.root / "source.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, manifest)

        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            self.assertEqual(mnist.verify_dataset(self.root, self.specs), manifest)
        reused = self.download(opener=forbidden)
        self.assertEqual(reused, manifest)

    def test_corrupt_file_is_rejected_and_repaired_atomically(self):
        self.download(opener=self.opener(), downloaded="2026-12-17")
        target = self.root / "raw" / NAMES[0]
        target.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "размер|MD5"):
            mnist.verify_dataset(self.root, self.specs)

        def bad_network(request, timeout=60):
            return Response(b"wrong")

        with self.assertRaisesRegex(ValueError, "Content-Length|размер"):
            self.download(opener=bad_network)
        self.assertEqual(target.read_bytes(), b"broken")
        self.assertFalse(any(path.name.endswith(".part") for path in (self.root / "raw").iterdir()))

        calls = []
        repaired = self.download(opener=self.opener(calls), downloaded="2026-12-18")
        self.assertEqual(calls, [self.specs[0]["url"]])
        self.assertEqual(target.read_bytes(), self.payloads[NAMES[0]])
        self.assertEqual(repaired["downloaded"], "2026-12-18")
        self.assertEqual(mnist.verify_dataset(self.root, self.specs), repaired)
        self.assertFalse(any(path.name.endswith(".part") for path in (self.root / "raw").iterdir()))

    def test_tampered_manifest_and_missing_file_fail_offline(self):
        manifest = self.download(opener=self.opener(), downloaded="2026-12-17")
        bad_values = [
            manifest | {"title": "Other"},
            manifest | {"rows": 1},
            manifest | {"downloaded": "17.12.2026"},
            manifest | {"files": manifest["files"][:-1]},
            manifest | {"files": [manifest["files"][0] | {"sha256": "0" * 64}]
                                  + manifest["files"][1:]},
        ]
        manifest_path = self.root / "source.json"
        for payload in bad_values:
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.subTest(payload=payload) as _:
                with self.assertRaises(ValueError):
                    mnist.verify_dataset(self.root, self.specs)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        (self.root / "raw" / NAMES[-1]).unlink()
        with self.assertRaisesRegex(ValueError, NAMES[-1]):
            mnist.verify_dataset(self.root, self.specs)


class InvalidFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sample.gz"

    def check(self, payload, item, pattern=r"IDX|gzip|MD5|размер"):
        self.path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, pattern):
            mnist.validate_file(self.path, item)

    def test_valid_tiny_files_pass(self):
        image = gz(idx_images(2))
        label = gz(idx_labels([0, 9]))
        self.path.write_bytes(image)
        mnist.validate_file(self.path, spec("sample.gz", "images", image, 2, 2, 2))
        self.path.write_bytes(label)
        mnist.validate_file(self.path, spec("sample.gz", "labels", label, 2))
        self.assertEqual([p.name for p in self.root.iterdir()], ["sample.gz"])

    def test_bad_checksum_size_gzip_magic_shape_and_labels(self):
        good = gz(idx_images(2))
        base = spec(self.path.name, "images", good, 2, 2, 2)
        cases = [
            (good, base | {"bytes": len(good) + 1}, "размер"),
            (good, base | {"md5": "0" * 32}, "MD5"),
            (b"not a gzip", spec(self.path.name, "images", b"not a gzip", 2, 2, 2), "IDX|gzip"),
        ]
        for raw, item, pattern in cases:
            with self.subTest(pattern=pattern, item=item):
                self.check(raw, item, pattern)
        for name, bad_payload in (
            ("magic", gz(idx_images(2, magic=2050))),
            ("shape", gz(idx_images(2, rows=2, cols=3))),
            ("longer", gz(idx_images(2, extra=1))),
            ("truncated", gz(idx_images(2)[:-1])),
        ):
            with self.subTest(name=name):
                item = spec(self.path.name, "images", bad_payload, 2, 2, 2)
                self.check(bad_payload, item)
        bad_labels = gz(idx_labels([0, 10]))
        self.check(bad_labels, spec(self.path.name, "labels", bad_labels, 2))


if __name__ == "__main__":
    unittest.main()
