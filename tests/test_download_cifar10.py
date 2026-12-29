"""Isolated tests for the checked CIFAR-10 BINARY downloader (no real network/data)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from unittest import mock

from tools import download_cifar10 as cifar


def forbidden(*args, **kwargs):
    raise AssertionError("network access is forbidden in tests")


class FakeResponse:
    def __init__(self, payload: bytes, *, status: int = 200, content_length=None,
                 final_url: str | None = None):
        self.payload = payload
        self.offset = 0
        self.status = status
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.final_url = final_url

    def read(self, size=-1):
        end = None if size is None or size < 0 else self.offset + size
        chunk = self.payload[self.offset:end]
        self.offset += len(chunk)
        return chunk

    def geturl(self):
        return self.final_url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def make_junction(link: Path, target: Path) -> None:
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            raise OSError(result.stderr or result.stdout or "mklink /J failed")
    else:
        os.symlink(target, link, target_is_directory=True)


class OfficialCifarConstantsTests(unittest.TestCase):
    def test_official_constants_urls_and_timeout(self):
        self.assertEqual(cifar.SIZE, 170_052_171)
        self.assertEqual(
            cifar.SHA256,
            "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
        )
        self.assertEqual(
            cifar.PRIMARY_URL,
            "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
        )
        self.assertEqual(
            cifar.FALLBACK_URL,
            "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
        )
        self.assertEqual(cifar.CANDIDATE_URLS, (cifar.PRIMARY_URL, cifar.FALLBACK_URL))
        self.assertTrue(all(url.startswith("https://") for url in cifar.CANDIDATE_URLS))
        self.assertNotIn("http://", cifar.PRIMARY_URL + cifar.FALLBACK_URL + cifar.SOURCE_PAGE)
        self.assertEqual(cifar.TIMEOUT, 60)
        self.assertIn("tensorflow/datasets", cifar.CHECKSUM_SOURCE)


class CifarArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "project"
        self.root.mkdir()
        self.payload = b"small fake cifar-10 binary bytes" * 7
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.patch = mock.patch.multiple(
            cifar,
            SIZE=len(self.payload),
            SHA256=self.sha,
            CHUNK=16,
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)

    @property
    def target(self) -> Path:
        return (self.root / "storage" / "datasets" / "cifar10" / "raw"
                / "cifar-10-binary.tar.gz")

    @property
    def source(self) -> Path:
        return self.root / "storage" / "datasets" / "cifar10" / "source.json"

    def test_download_verifies_hash_writes_archive_and_source_json(self):
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append((request.full_url, timeout))
            return FakeResponse(self.payload, content_length=len(self.payload))

        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            path = cifar.ensure_archive(self.root)

        self.assertEqual(path, self.target)
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(calls, [(cifar.PRIMARY_URL, cifar.TIMEOUT)])
        manifest = json.loads(self.source.read_text(encoding="utf8"))
        self.assertEqual(manifest["url"], cifar.PRIMARY_URL)
        self.assertEqual(manifest["source"], "https://www.cs.toronto.edu/~kriz/cifar.html")
        self.assertEqual(manifest["homepage"], manifest["source"])
        self.assertIn("Krizhevsky", manifest["authors"])
        self.assertEqual(manifest["downloaded"], date.today().isoformat())
        self.assertEqual(manifest["bytes"], len(self.payload))
        self.assertEqual(manifest["size"], len(self.payload))
        self.assertEqual(manifest["sha256"], self.sha)
        self.assertEqual(manifest["raw"], "raw/cifar-10-binary.tar.gz")
        self.assertEqual(manifest["files"], [{
            "name": "raw/cifar-10-binary.tar.gz",
            "url": cifar.PRIMARY_URL,
            "bytes": len(self.payload),
            "sha256": self.sha,
        }])
        self.assertEqual(list(self.target.parent.glob("*.part")), [])
        self.assertEqual(list(self.target.parent.glob("source.json.*.tmp")), [])

    def test_existing_valid_archive_is_reused_unchanged_without_network(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(self.payload)
        os.utime(self.target, (946684800, 946684800))
        extra = self.target.parent / "keep.txt"
        extra.write_bytes(b"user file")
        self.source.parent.mkdir(parents=True, exist_ok=True)
        self.source.write_text('{"custom": "keep me"}\n', encoding="utf8")
        before = self.target.stat().st_mtime_ns

        with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
            self.assertEqual(cifar.ensure_archive(self.root, offline=True), self.target)
            self.assertEqual(cifar.ensure_archive(self.root), self.target)

        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.target.stat().st_mtime_ns, before)
        self.assertEqual(extra.read_bytes(), b"user file")
        self.assertEqual(self.source.read_text(encoding="utf8"), '{"custom": "keep me"}\n')

    def test_existing_valid_archive_without_manifest_gets_manifest_offline(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(self.payload)
        with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
            self.assertEqual(cifar.ensure_archive(self.root, offline=True), self.target)
        manifest = json.loads(self.source.read_text(encoding="utf8"))
        self.assertEqual(manifest["url"], cifar.PRIMARY_URL)
        self.assertEqual(manifest["sha256"], self.sha)
        before = self.source.read_bytes()
        with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
            self.assertEqual(cifar.ensure_archive(self.root), self.target)
        self.assertEqual(self.source.read_bytes(), before)

    def test_corrupt_existing_archive_is_not_overwritten_or_replaced(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"corrupt user archive")
        with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
            for offline in (True, False):
                with self.subTest(offline=offline):
                    with self.assertRaisesRegex(ValueError, "не перезаписываю"):
                        cifar.ensure_archive(self.root, offline=offline)
        self.assertEqual(self.target.read_bytes(), b"corrupt user archive")
        self.assertFalse(self.source.exists())
        self.assertEqual(list(self.target.parent.glob("*.part")), [])

    def test_offline_missing_archive_never_uses_network_or_creates_files(self):
        with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, "offline|Нет локального"):
                cifar.ensure_archive(self.root, offline=True)
        self.assertFalse((self.root / "storage").exists())
        self.assertFalse(self.source.exists())

    def test_existing_source_json_and_other_files_are_never_overwritten(self):
        self.source.parent.mkdir(parents=True)
        self.source.write_text('{"old": true}\n', encoding="utf8")
        other = self.source.parent / "notes.txt"
        other.write_bytes(b"mine")
        with mock.patch.object(
            urllib.request, "urlopen",
            return_value=FakeResponse(self.payload, content_length=len(self.payload)),
        ):
            self.assertEqual(cifar.ensure_archive(self.root), self.target)
        self.assertEqual(self.source.read_text(encoding="utf8"), '{"old": true}\n')
        self.assertEqual(other.read_bytes(), b"mine")
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(list(self.source.parent.glob("source.json.*.tmp")), [])

    def test_bad_downloads_are_rejected_and_temp_files_cleaned(self):
        cases = [
            ("hash", self.payload[:-1] + bytes([self.payload[-1] ^ 0xFF]), None, "SHA-256"),
            ("short", self.payload[:-5], None, "размер|получено"),
            ("long", self.payload + b"extra", None, "длиннее|Content-Length"),
            ("content-length", self.payload, len(self.payload) + 1, "Content-Length"),
            ("status", self.payload, len(self.payload), "HTTP 404"),
        ]
        for label, payload, content_length, pattern in cases:
            with self.subTest(case=label):
                root = Path(self.tmp.name) / f"bad-{label}"
                root.mkdir()
                target = (root / "storage" / "datasets" / "cifar10" / "raw"
                          / "cifar-10-binary.tar.gz")
                source = root / "storage" / "datasets" / "cifar10" / "source.json"

                def fake(request, timeout=None):
                    status = 404 if label == "status" else 200
                    return FakeResponse(
                        payload, status=status, content_length=content_length,
                        final_url=request.full_url,
                    )

                with mock.patch.object(urllib.request, "urlopen", side_effect=fake):
                    with self.assertRaisesRegex(ValueError, pattern):
                        cifar.ensure_archive(root)
                self.assertFalse(target.exists())
                self.assertFalse(source.exists())
                self.assertEqual(list(root.rglob("*.part")), [])
                self.assertEqual(list(root.rglob("*.tmp")), [])

    def test_http_or_foreign_final_url_is_rejected(self):
        root = Path(self.tmp.name) / "redirect-final"
        root.mkdir()
        with mock.patch.object(
            urllib.request, "urlopen",
            return_value=FakeResponse(
                self.payload, content_length=len(self.payload),
                final_url="http://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
            ),
        ):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                cifar.ensure_archive(root)
        target = (root / "storage" / "datasets" / "cifar10" / "raw"
                  / "cifar-10-binary.tar.gz")
        source = root / "storage" / "datasets" / "cifar10" / "source.json"
        self.assertFalse(target.exists())
        self.assertFalse(source.exists())
        self.assertEqual(list(root.rglob("*.part")), [])

    def test_fallback_to_direct_https_cave_is_recorded(self):
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(request.full_url)
            if request.full_url == cifar.PRIMARY_URL:
                raise ValueError("HTTP redirect rejected")
            return FakeResponse(self.payload, content_length=len(self.payload))

        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            path = cifar.ensure_archive(self.root)

        self.assertEqual(path, self.target)
        self.assertEqual(calls, [cifar.PRIMARY_URL, cifar.FALLBACK_URL])
        self.assertTrue(all(url.startswith("https://") for url in calls))
        manifest = json.loads(self.source.read_text(encoding="utf8"))
        self.assertEqual(manifest["url"], cifar.FALLBACK_URL)
        self.assertEqual(manifest["files"][0]["url"], cifar.FALLBACK_URL)
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(list(self.target.parent.glob("*.part")), [])

    def test_redirect_handler_and_url_validation_reject_http_and_foreign_hosts(self):
        for url in (
            "http://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
            "http://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
            "https://example.com/cifar-10-binary.tar.gz",
            "https://www.cs.toronto.edu/~kriz/other.tar.gz",
            "https://user:pass@www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    cifar._check_url(url)

        handler = cifar._SafeRedirectHandler()
        request = urllib.request.Request(cifar.PRIMARY_URL)
        for target in (
            "http://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
            "https://example.com/cifar-10-binary.tar.gz",
        ):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "redirect"):
                    handler.redirect_request(request, None, 302, "Found", {}, target)
        redirect = handler.redirect_request(
            request, None, 302, "Found", {}, cifar.FALLBACK_URL
        )
        self.assertEqual(redirect.full_url, cifar.FALLBACK_URL)

    def test_symlink_or_junction_directory_is_rejected_without_writes(self):
        outside = Path(self.tmp.name) / "outside-raw"
        outside.mkdir()
        base = self.root / "storage" / "datasets" / "cifar10"
        base.mkdir(parents=True)
        link = base / "raw"
        try:
            make_junction(link, outside)
        except OSError:
            self.skipTest("junction/symlink is not available")
        try:
            with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
                for offline in (True, False):
                    with self.subTest(offline=offline):
                        with self.assertRaisesRegex(ValueError, "ссылка|монтирован"):
                            cifar.ensure_archive(self.root, offline=offline)
            self.assertEqual(list(outside.iterdir()), [])
            self.assertFalse(self.source.exists())
        finally:
            if os.path.lexists(link):
                os.rmdir(link)

    def test_symlink_archive_or_manifest_is_rejected(self):
        self.target.parent.mkdir(parents=True)
        outside = Path(self.tmp.name) / "outside.tar.gz"
        outside.write_bytes(self.payload)
        try:
            os.symlink(outside, self.target)
        except OSError:
            self.skipTest("symlink is not available")
        with mock.patch.object(urllib.request, "urlopen", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, "ссылка|монтирован"):
                cifar.ensure_archive(self.root, offline=True)
        self.assertEqual(outside.read_bytes(), self.payload)
        self.assertFalse(self.source.exists())

    def test_cli_offline_and_error_without_real_network(self):
        with mock.patch.object(cifar, "ensure_archive", return_value=self.target) as mocked:
            with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(cifar.main(["--offline"]), 0)
            self.assertEqual(mocked.call_args.kwargs, {"offline": True})
            self.assertEqual(mocked.call_args.args[0], Path(cifar.__file__).resolve().parents[1])
            self.assertIn("OK CIFAR-10", stdout.getvalue())
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(cifar.main([]), 0)
            self.assertEqual(mocked.call_args.kwargs, {"offline": False})

        with mock.patch.object(cifar, "ensure_archive", side_effect=ValueError("boom")):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(cifar.main([]), 1)
            self.assertIn("ОШИБКА", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
