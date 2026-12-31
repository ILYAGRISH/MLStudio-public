"""Isolated tests for the CIFAR-10 Python (torchvision) setup integration.

Synthetic tests run fully offline in temporary directories.  Real-archive
coverage is enabled only with MLSTUDIO_CIFAR10_ARCHIVE pointing to a temporary
copy of the official archive.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import cifar10_python as cp
from backend import live
from tools import prepare_live_cifar10 as prep

BASE_API = "http://127.0.0.1:18765"
REAL_ARCHIVE_ENV = os.environ.get("MLSTUDIO_CIFAR10_ARCHIVE", "")
REAL_ARCHIVE = Path(REAL_ARCHIVE_ENV) if REAL_ARCHIVE_ENV else None
EXPECTED_DIRS = {
    "L06": "storage/live/L06/CIFAR10/cifar-10-batches-py",
    "L07": "storage/live/L07/CIFAR10/cifar-10-batches-py",
    "L08": "storage/live/L08/CIFAR10/cifar-10-batches-py",
    "L10": "storage/live/L10/cifar-10-batches-py",
    "L13": "storage/live/L13/content/cifar-10-batches-py",
}


def api_headers(**extra):
    return {
        "Origin": BASE_API,
        "X-MLStudio": "live",
        "Content-Type": "application/octet-stream",
        **extra,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[path.relative_to(root).as_posix()] = file_sha256(path)
    return result


class FakeResponse:
    def __init__(self, data: bytes, *, final_url: str = cp.OFFICIAL_URL,
                 headers: dict | None = None, status: int = 200):
        self.data = data
        self.pos = 0
        self.status = status
        self.final_url = final_url
        self.headers = {"Content-Length": str(len(data))} if headers is None else headers

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self.data[self.pos:]
            self.pos = len(self.data)
            return chunk
        chunk = self.data[self.pos:self.pos + size]
        self.pos += len(chunk)
        return chunk

    def geturl(self) -> str:
        return self.final_url

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FileFakeResponse:
    def __init__(self, path: Path, final_url: str):
        self.stream = path.open("rb")
        self.status = 200
        self.final_url = final_url
        self.headers = {"Content-Length": str(path.stat().st_size)}

    def read(self, size: int = -1) -> bytes:
        return self.stream.read(size)

    def geturl(self) -> str:
        return self.final_url

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()
        return False


class FakeOpener:
    def __init__(self, response_factory):
        self.response_factory = response_factory
        self.calls = []

    def __call__(self, request, timeout=None):
        self.calls.append((request, timeout))
        return self.response_factory(request)


class SyntheticBackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "root"
        self.root.mkdir()
        self.payloads = {
            name: (f"synthetic-member-{name}-" * (index + 1)).encode("utf8")
            for index, name in enumerate(prep.ORDER)
        }
        self.members = {
            name: (len(data), hashlib.sha256(data).hexdigest())
            for name, data in self.payloads.items()
        }
        self.archive = self.base / "cifar-10-python.tar.gz"
        self._write_archive(self.archive, self.payloads)
        self.archive_bytes = self.archive.read_bytes()
        self.archive_size = len(self.archive_bytes)
        self.archive_sha = hashlib.sha256(self.archive_bytes).hexdigest()
        patchers = [
            mock.patch.object(prep, "ORDER", tuple(prep.ORDER)),
            mock.patch.object(prep, "MEMBERS", self.members),
            mock.patch.object(prep, "ARCHIVE_SIZE", self.archive_size),
            mock.patch.object(prep, "ARCHIVE_SHA256", self.archive_sha),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _write_archive(self, path: Path, payloads: dict[str, bytes]) -> None:
        with tarfile.open(path, "w:gz") as tf:
            for name, data in payloads.items():
                info = tarfile.TarInfo(prep.BASE + "/" + name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))

    def _upload(self, root: Path, data: bytes, action: str = "cifar10:upload:current") -> str:
        temp = cp.create_upload_temp(root)
        temp.write_bytes(data)
        return cp.perform_upload(root, 5, action, temp)

    def _assert_installed(self, root: Path, lecture: str) -> None:
        base = root / EXPECTED_DIRS[lecture]
        files = sorted(p.name for p in base.iterdir() if p.is_file()) if base.is_dir() else []
        self.assertEqual(files, sorted(prep.ORDER))
        for name, data in self.payloads.items():
            self.assertEqual((base / name).read_bytes(), data)
        self.assertFalse((base / "readme.html").exists())

    def test_allowlist_actions_and_official_url_validation(self):
        for index in cp.LECTURE_INDEX:
            for action in cp.DOWNLOAD_ACTIONS + cp.REUSE_ACTIONS:
                self.assertTrue(cp.allowed(index, action))
                self.assertTrue(cp.upload_allowed(index, action.rsplit(":", 1)[1]))
        for index in (0, 4, 8, 10, 11, 13, 14, -1, True):
            for action in cp.DOWNLOAD_ACTIONS + cp.REUSE_ACTIONS:
                self.assertFalse(cp.allowed(index, action))
                self.assertFalse(cp.upload_allowed(index, "current"))
        for bad in (
            "", "cifar10:", "cifar10:download:", "cifar10:download:current ",
            "cifar10:download:http://evil.example/cifar-10-python.tar.gz",
            "cifar10:download:/tmp/archive", "cifar10:upload:current",
            "cifar10:reuse:all:extra", "github:cifar10", None, 5,
        ):
            self.assertFalse(cp.allowed(5, bad), bad)
        self.assertTrue(cp.allowed_download_url(cp.OFFICIAL_URL))
        self.assertTrue(cp.allowed_download_url(cp.OFFICIAL_REDIRECT_URL))
        for bad in (
            "http://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz?mirror=1",
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz#x",
            "https://evil.example/cifar-10-python.tar.gz",
            "https://user@www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
            "https://www.cs.toronto.edu:8443/~kriz/cifar-10-python.tar.gz",
            "https://www.cs.toronto.edu/~kriz/other.tar.gz",
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz/../x",
            "file:///tmp/cifar-10-python.tar.gz", "", None,
        ):
            self.assertFalse(cp.allowed_download_url(bad), bad)
        handler = cp._OfficialRedirectHandler()
        with self.assertRaises(cp.Cifar10Error):
            handler.redirect_request(None, None, 301, "moved", {}, "https://evil.example/x")

    def test_status_is_read_only_and_never_hashes_large_files(self):
        before = tree_digest(self.root)
        status = cp.status(5, self.root)
        self.assertEqual(status["cache"]["state"], "missing")
        self.assertEqual(status["archive"]["member_count"], len(prep.ORDER))
        self.assertEqual(status["archive"]["official_url"], cp.OFFICIAL_URL)
        self.assertIn("Krizhevsky", status["archive"]["citation"])
        self.assertEqual([item["state"] for item in status["lectures"]], ["missing"] * 5)
        self.assertTrue(all(isinstance(item["current"], bool) for item in status["lectures"]))
        self.assertEqual(tree_digest(self.root), before)
        self.assertFalse((self.root / "storage").exists())

        self._upload(self.root, self.archive_bytes, "cifar10:upload:all")
        before = tree_digest(self.root)
        with mock.patch.object(cp.hashlib, "sha256", side_effect=AssertionError("status hashed data")):
            status = cp.status(5, self.root)
        self.assertEqual(status["cache"]["state"], "ready")
        self.assertEqual([item["state"] for item in status["lectures"]], ["installed"] * 5)
        self.assertEqual(tree_digest(self.root), before)
        with self.assertRaises(cp.Cifar10Error):
            cp.status(4, self.root)

    def test_local_upload_all_five_reuse_without_network_and_idempotent(self):
        messages = []
        result = self._upload(self.root, self.archive_bytes, "cifar10:upload:all")
        self.assertIn("L06, L07, L08, L10, L13", result)
        self.assertIn("создано 35 файлов", result)
        for lecture in cp.ALL_LECTURES:
            self._assert_installed(self.root, lecture)
        status = cp.status(5, self.root)
        self.assertEqual(status["cache"]["state"], "ready")
        self.assertEqual([item["state"] for item in status["lectures"]], ["installed"] * 5)
        manifest = (self.root / "storage/datasets/cifar10_python/source.json").read_text(encoding="utf8")
        self.assertNotIn(str(self.root), manifest)
        self.assertIn(cp.OFFICIAL_URL, manifest)
        self.assertEqual(list(self.root.rglob("*.part")), [])
        snapshot = {
            p.relative_to(self.root).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
            for p in (self.root / "storage/live").rglob("*") if p.is_file()
        }
        with mock.patch.object(cp, "urlopen", side_effect=AssertionError("network used")):
            repeat = cp.perform(self.root, 5, "cifar10:reuse:all", progress=messages.append)
        self.assertIn("создано 0 файлов", repeat)
        self.assertIn("уже готово 35", repeat)
        self.assertEqual(snapshot, {
            p.relative_to(self.root).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
            for p in (self.root / "storage/live").rglob("*") if p.is_file()
        })
        self.assertNotIn(str(self.root), repeat)
        self.assertEqual(list(self.root.rglob("*.part")), [])

    def test_official_download_mock_transport_then_cache_reuse(self):
        messages = []
        opener = FakeOpener(lambda request: FakeResponse(
            self.archive_bytes, final_url=cp.OFFICIAL_REDIRECT_URL
        ))
        result = cp.perform(
            self.root, 5, "cifar10:download:current",
            progress=messages.append, opener=opener, timeout=7,
        )
        self.assertEqual(len(opener.calls), 1)
        request, timeout = opener.calls[0]
        self.assertEqual(timeout, 7)
        self.assertEqual(request.full_url, cp.OFFICIAL_URL)
        self.assertEqual(request.get_header("User-agent"), "MLStudio-cifar10-python/1.0")
        self.assertIn("University of Toronto", result)
        self.assertTrue(any("Скачивание архива CIFAR-10" in item for item in messages))
        self._assert_installed(self.root, "L06")
        for lecture in ("L07", "L08", "L10", "L13"):
            self.assertFalse((self.root / EXPECTED_DIRS[lecture]).exists())
        self.assertEqual(cp.status(5, self.root)["cache"]["state"], "ready")
        self.assertEqual(file_sha256(self.root.joinpath(*cp._cache_archive_rel())), self.archive_sha)

        def forbidden_opener(*args, **kwargs):
            raise AssertionError("network must not be used for verified cache")

        messages2 = []
        result2 = cp.perform(
            self.root, 5, "cifar10:download:current",
            progress=messages2.append, opener=forbidden_opener,
        )
        self.assertIn("создано 0 файлов", result2)
        self.assertIn("сеть не используется", " ".join(messages2))
        self.assertIn("повторная загрузка", result2.lower())

    def test_official_download_rejects_bad_final_url_size_and_html(self):
        bad_index = 0

        def run_bad(response):
            nonlocal bad_index
            bad_index += 1
            root = self.base / f"bad-root-{bad_index}"
            root.mkdir()
            opener = FakeOpener(lambda request: response)
            with self.assertRaises(cp.Cifar10Error) as caught:
                cp.perform(root, 5, "cifar10:download:current", opener=opener)
            self.assertEqual(list(root.rglob("*.part")), [])
            self.assertFalse((root / "storage/live").exists())
            return str(caught.exception)

        text = run_bad(FakeResponse(self.archive_bytes, final_url="https://evil.example/cifar-10-python.tar.gz"))
        self.assertIn("официального", text)
        text = run_bad(FakeResponse(self.archive_bytes, headers={"Content-Length": "1"}))
        self.assertIn("официальном сервере", text)
        text = run_bad(FakeResponse(b"<html>not an archive</html>", headers={}))
        self.assertIn("tar.gz", text)
        text = run_bad(FakeResponse(self.archive_bytes, status=503))
        self.assertIn("HTTP 503", text)
        root = self.base / "network-error"
        root.mkdir()
        opener = FakeOpener(lambda request: (_ for _ in ()).throw(TimeoutError("slow")))
        with self.assertRaises(cp.Cifar10Error) as caught:
            cp.perform(root, 5, "cifar10:download:current", opener=opener)
        self.assertIn("время", str(caught.exception))
        self.assertEqual(list(root.rglob("*.part")), [])

    def test_unverified_cache_verification_and_conflicts_never_overwrite(self):
        raw = cp._ensure_cache_raw(self.root)
        cache_archive = raw / prep.ARCHIVE_NAME
        cache_archive.write_bytes(self.archive_bytes)
        self.assertEqual(cp.status(5, self.root)["cache"]["state"], "unverified")
        with self.assertRaises(cp.Cifar10Error):
            cp.perform(self.root, 5, "cifar10:download:current")
        self.assertEqual(cache_archive.read_bytes(), self.archive_bytes)
        result = cp.perform(self.root, 5, "cifar10:reuse:current")
        self.assertIn("создано 7 файлов", result)
        self._assert_installed(self.root, "L06")
        self.assertEqual(cp.status(5, self.root)["cache"]["state"], "ready")

        # Existing valid archive is never overwritten by another upload or download.
        original_manifest = (self.root / "storage/datasets/cifar10_python/source.json").read_bytes()
        temp = cp.create_upload_temp(self.root)
        temp.write_bytes(self.archive_bytes)
        cp.perform_upload(self.root, 5, "cifar10:upload:current", temp)
        self.assertEqual((self.root / "storage/datasets/cifar10_python/source.json").read_bytes(),
                         original_manifest)
        self.assertEqual(cache_archive.read_bytes(), self.archive_bytes)

    def test_wrong_archive_tar_errors_and_foreign_conflicts_do_not_write(self):
        corrupt = self.archive_bytes[:-1] + bytes([self.archive_bytes[-1] ^ 0xFF])
        temp = cp.create_upload_temp(self.root)
        temp.write_bytes(corrupt)
        with self.assertRaises(cp.Cifar10Error) as caught:
            cp.perform_upload(self.root, 5, "cifar10:upload:current", temp)
        self.assertIn("SHA-256", str(caught.exception))
        self.assertFalse((self.root / "storage/live").exists())
        self.assertFalse((self.root / "storage/datasets/cifar10_python/source.json").exists())
        self.assertEqual(list(self.root.rglob("*.part")), [])

        extra = self.base / "extra.tar.gz"
        payloads = dict(self.payloads)
        payloads["evil.txt"] = b"not allowed"
        self._write_archive(extra, payloads)
        extra_bytes = extra.read_bytes()
        with mock.patch.object(prep, "ARCHIVE_SIZE", len(extra_bytes)), \
                mock.patch.object(prep, "ARCHIVE_SHA256", hashlib.sha256(extra_bytes).hexdigest()):
            root = self.base / "extra-root"
            root.mkdir()
            temp = cp.create_upload_temp(root)
            temp.write_bytes(extra_bytes)
            with self.assertRaises(cp.Cifar10Error) as caught:
                cp.perform_upload(root, 5, "cifar10:upload:current", temp)
            self.assertIn("неожиданный член", str(caught.exception))
            self.assertFalse((root / "storage/live").exists())
            self.assertEqual(list(root.rglob("*.part")), [])

        foreign_root = self.base / "foreign-root"
        foreign = foreign_root / EXPECTED_DIRS["L06"] / "data_batch_1"
        foreign.parent.mkdir(parents=True)
        foreign.write_bytes(b"foreign-file")
        before = tree_digest(foreign_root)
        temp = cp.create_upload_temp(foreign_root)
        temp.write_bytes(self.archive_bytes)
        with self.assertRaises(cp.Cifar10Error) as caught:
            cp.perform_upload(foreign_root, 5, "cifar10:upload:current", temp)
        self.assertIn("конфликт", str(caught.exception))
        self.assertEqual(tree_digest(foreign_root), before)
        self.assertEqual(foreign.read_bytes(), b"foreign-file")
        self.assertFalse((foreign_root / EXPECTED_DIRS["L06"] / "data_batch_2").exists())
        self.assertEqual(list(foreign_root.rglob("*.part")), [])

        outside_root = self.base / "outside-root"
        outside_root.mkdir()
        outside = self.base / "outside-user-file.part"
        outside.write_bytes(b"keep me")
        with self.assertRaises(cp.Cifar10Error) as caught:
            cp.perform_upload(outside_root, 5, "cifar10:upload:current", outside)
        self.assertTrue("вне папки" in str(caught.exception) or "недоступен" in str(caught.exception))
        self.assertEqual(outside.read_bytes(), b"keep me")

        link_root = self.base / "link-root"
        link_root.mkdir()
        temp = cp.create_upload_temp(link_root)
        temp.write_bytes(self.archive_bytes)
        fake_link = lambda path: str(path).replace("\\", "/").endswith("/CIFAR10")
        with mock.patch.object(prep, "is_link_reparse", side_effect=fake_link):
            with self.assertRaises(cp.Cifar10Error) as caught:
                cp.perform_upload(link_root, 5, "cifar10:upload:current", temp)
        self.assertIn("ссылка/reparse", str(caught.exception))
        self.assertFalse((link_root / "storage/live").exists())
        self.assertEqual(list(link_root.rglob("*.part")), [])

    def test_upload_missing_file_and_wrong_size_cleanup(self):
        root = self.base / "size-root"
        root.mkdir()
        temp = cp.create_upload_temp(root)
        temp.write_bytes(b"too small")
        with self.assertRaises(cp.Cifar10Error) as caught:
            cp.perform_upload(root, 5, "cifar10:upload:current", temp)
        self.assertIn("не совпадает", str(caught.exception))
        self.assertFalse(temp.exists())
        self.assertFalse((root / "storage/live").exists())


class SyntheticApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "root"
        self.root.mkdir()
        self.payloads = {
            name: (f"api-member-{name}-" * (index + 1)).encode("utf8")
            for index, name in enumerate(prep.ORDER)
        }
        self.members = {
            name: (len(data), hashlib.sha256(data).hexdigest())
            for name, data in self.payloads.items()
        }
        self.archive = self.base / "cifar-10-python.tar.gz"
        with tarfile.open(self.archive, "w:gz") as tf:
            for name, data in self.payloads.items():
                info = tarfile.TarInfo(prep.BASE + "/" + name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        self.archive_bytes = self.archive.read_bytes()
        patchers = [
            mock.patch.object(prep, "ORDER", tuple(prep.ORDER)),
            mock.patch.object(prep, "MEMBERS", self.members),
            mock.patch.object(prep, "ARCHIVE_SIZE", len(self.archive_bytes)),
            mock.patch.object(prep, "ARCHIVE_SHA256", hashlib.sha256(self.archive_bytes).hexdigest()),
            mock.patch.object(live, "ROOT", self.root),
            mock.patch.object(live, "ENV", self.root / ".venv-live"),
            mock.patch.object(live, "installed", return_value=False),
            mock.patch.object(live, "_setup_state", return_value={"packages": [], "files": [], "assets": []}),
            mock.patch.object(live, "_cifar10_actions", return_value=cp),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.original_job = live.setup_job
        self.addCleanup(self._restore_job)
        live.setup_job = None
        if live.lock.locked():
            try:
                live.lock.release()
            except RuntimeError:
                pass
        app = FastAPI()
        app.include_router(live.router)
        self.client = TestClient(app, base_url=BASE_API)
        self.addCleanup(self.client.close)

    def _restore_job(self):
        live.setup_job = self.original_job
        if live.lock.locked():
            try:
                live.lock.release()
            except RuntimeError:
                pass

    def wait_job(self, timeout=8):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            response = self.client.get("/api/live/5/setup")
            self.assertEqual(response.status_code, 200, response.text)
            last = response.json()["job"]
            if last and last["state"] != "running":
                return last
            time.sleep(0.02)
        self.fail(f"job did not finish: {last}")

    def test_status_and_upload_stream_success_setup_action_and_no_network(self):
        response = self.client.get("/api/live/5/cifar10-python")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["cache"]["state"], "missing")
        self.assertEqual(self.client.get("/api/live/5/cifar10-python", headers={"Host": "evil.test"}).status_code, 403)
        self.assertEqual(self.client.get("/api/live/4/cifar10-python").status_code, 404)

        for headers in ({}, {"Origin": BASE_API}, {"Origin": "http://evil.test", "X-MLStudio": "live"}):
            response = self.client.post(
                "/api/live/5/cifar10-python/upload?scope=current",
                content=self.archive_bytes, headers=headers,
            )
            self.assertEqual(response.status_code, 403, headers)
        response = self.client.post(
            "/api/live/5/cifar10-python/upload?scope=bad",
            content=self.archive_bytes, headers=api_headers(),
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/live/5/cifar10-python/upload?scope=current",
            content=b"short", headers=api_headers(),
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("не совпадает", response.json()["detail"])
        self.assertEqual(self.client.post(
            "/api/live/4/cifar10-python/upload?scope=current",
            content=self.archive_bytes, headers=api_headers(),
        ).status_code, 400)
        self.assertEqual(self.client.post(
            "/api/live/15/cifar10-python/upload?scope=current",
            content=self.archive_bytes, headers=api_headers(),
        ).status_code, 404)
        self.assertEqual(list(self.root.rglob("*.part")), [])
        self.assertFalse(live.lock.locked())

        # Concurrency guard: a busy lock returns 409 without touching files.
        live.lock.acquire()
        response = self.client.post(
            "/api/live/5/cifar10-python/upload?scope=current",
            content=self.archive_bytes, headers=api_headers(),
        )
        self.assertEqual(response.status_code, 409)
        live.lock.release()

        response = self.client.post(
            "/api/live/5/cifar10-python/upload?scope=current",
            content=self.archive_bytes, headers=api_headers(),
        )
        self.assertEqual(response.status_code, 200, response.text)
        created = response.json()
        self.assertEqual(created["job"]["state"], "running")
        self.assertTrue(created["job"]["action"].startswith("cifar10:upload:"))
        done = self.wait_job()
        self.assertEqual(done["state"], "done", done)
        self.assertIn("выбранный локальный архив", done["message"])
        self.assertFalse(live.lock.locked())
        status = self.client.get("/api/live/5/cifar10-python").json()
        self.assertEqual(status["cache"]["state"], "ready")
        self.assertEqual(status["lectures"][0]["state"], "installed")
        self.assertEqual(status["lectures"][1]["state"], "missing")
        self.assertEqual(list(self.root.rglob("*.part")), [])
        installed_before = tree_digest(self.root / "storage/live/L06")

        # Fixed reuse action installs all five without network; repeat is idempotent.
        with mock.patch.object(cp, "urlopen", side_effect=AssertionError("network used")):
            response = self.client.post(
                "/api/live/5/setup", json={"action": "cifar10:reuse:all"},
                headers={"Origin": BASE_API, "X-MLStudio": "live"},
            )
            self.assertEqual(response.status_code, 200, response.text)
            done = self.wait_job()
        self.assertEqual(done["state"], "done", done)
        status = self.client.get("/api/live/5/cifar10-python").json()
        self.assertEqual([item["state"] for item in status["lectures"]], ["installed"] * 5)
        self.assertEqual(tree_digest(self.root / "storage/live/L06"), installed_before)
        second = self.client.post(
            "/api/live/5/setup", json={"action": "cifar10:reuse:all"},
            headers={"Origin": BASE_API, "X-MLStudio": "live"},
        )
        self.assertEqual(second.status_code, 200, second.text)
        done = self.wait_job()
        self.assertEqual(done["state"], "done")
        self.assertIn("создано 0 файлов", done["message"])
        self.assertEqual(list(self.root.rglob("*.part")), [])

        # Invalid / spoofed actions are rejected before acquiring the job lock.
        for body in (
            {"action": "cifar10:download:http://evil.example/cifar-10-python.tar.gz"},
            {"action": "cifar10:reuse:current", "url": "https://evil.example/x"},
            {"action": "cifar10:upload:current"},
            {"action": "cifar10:reuse:current "},
        ):
            response = self.client.post("/api/live/5/setup", json=body,
                                        headers={"Origin": BASE_API, "X-MLStudio": "live"})
            self.assertIn(response.status_code, (400, 422), (body, response.text))
        self.assertFalse(live.lock.locked())

    def test_upload_wrong_archive_exact_size_and_oversize_cleanup(self):
        response = self.client.post(
            "/api/live/5/cifar10-python/upload?scope=current",
            content=self.archive_bytes + b"x", headers=api_headers(),
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn("превышает", response.json()["detail"])
        corrupt = self.archive_bytes[:-1] + bytes([self.archive_bytes[-1] ^ 0x5A])
        response = self.client.post(
            "/api/live/5/cifar10-python/upload?scope=current",
            content=corrupt, headers=api_headers(),
        )
        self.assertEqual(response.status_code, 200, response.text)
        failed = self.wait_job()
        self.assertEqual(failed["state"], "error", failed)
        self.assertIn("SHA-256", failed["message"])
        self.assertFalse((self.root / "storage/live").exists())
        self.assertFalse((self.root / "storage/datasets/cifar10_python/source.json").exists())
        self.assertEqual(list(self.root.rglob("*.part")), [])
        self.assertFalse(live.lock.locked())


@unittest.skipUnless(
    REAL_ARCHIVE is not None and REAL_ARCHIVE.is_file(),
    "MLSTUDIO_CIFAR10_ARCHIVE не задан — тест настоящего архива пропущен",
)
class RealArchiveBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_archive = REAL_ARCHIVE
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.copy = Path(cls.tmp.name) / "copy-cifar-10-python.tar.gz"
        shutil.copyfile(cls.source_archive, cls.copy)
        cls.archive_sha = file_sha256(cls.copy)
        cls.archive_size = cls.copy.stat().st_size

    def _verify_real_lecture(self, root: Path, lecture: str) -> None:
        base = root / EXPECTED_DIRS[lecture]
        files = sorted(p.name for p in base.iterdir() if p.is_file())
        self.assertEqual(files, sorted(prep.ORDER))
        for name, (size, sha) in prep.MEMBERS.items():
            path = base / name
            self.assertEqual(path.stat().st_size, size)
            self.assertEqual(file_sha256(path), sha)
        self.assertFalse((base / "readme.html").exists())

    def test_real_copy_upload_all_five_paths_repeat_and_official_mock_transport(self):
        self.assertEqual(self.archive_size, prep.ARCHIVE_SIZE)
        self.assertEqual(self.archive_sha, prep.ARCHIVE_SHA256)
        with tempfile.TemporaryDirectory(prefix="cifar10-real-backend-", ignore_cleanup_errors=True) as td:
            base = Path(td)
            root = base / "root"
            root.mkdir()
            temp = cp.create_upload_temp(root)
            shutil.copyfile(self.copy, temp)
            messages = []
            result = cp.perform_upload(root, 5, "cifar10:upload:all", temp, progress=messages.append)
            self.assertIn("создано 35 файлов", result)
            for lecture in cp.ALL_LECTURES:
                self._verify_real_lecture(root, lecture)
            status = cp.status(5, root)
            self.assertEqual(status["cache"]["state"], "ready")
            self.assertEqual([item["state"] for item in status["lectures"]], ["installed"] * 5)
            self.assertEqual(file_sha256(root / Path(*cp._cache_archive_rel())), prep.ARCHIVE_SHA256)
            self.assertEqual(list(root.rglob("*.part")), [])

            snapshot = {
                p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
                for p in (root / "storage/live").rglob("*") if p.is_file()
            }
            with mock.patch.object(cp, "urlopen", side_effect=AssertionError("network used")):
                repeat = cp.perform(root, 5, "cifar10:reuse:all", progress=messages.append)
            self.assertIn("создано 0 файлов", repeat)
            self.assertIn("уже готово 35", repeat)
            self.assertEqual(snapshot, {
                p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size)
                for p in (root / "storage/live").rglob("*") if p.is_file()
            })

            # Official branch: only external transport is replaced; archive is the TEMP copy.
            official_root = base / "official-root"
            official_root.mkdir()
            opener = FakeOpener(lambda request: FileFakeResponse(self.copy, cp.OFFICIAL_REDIRECT_URL))
            messages2 = []
            result2 = cp.perform(
                official_root, 7, "cifar10:download:current",
                progress=messages2.append, opener=opener, timeout=11,
            )
            self.assertEqual(len(opener.calls), 1)
            self.assertEqual(opener.calls[0][0].full_url, cp.OFFICIAL_URL)
            self.assertIn("официальный HTTPS-сайт University of Toronto", result2)
            self._verify_real_lecture(official_root, "L08")
            for lecture in ("L06", "L07", "L10", "L13"):
                self.assertFalse((official_root / EXPECTED_DIRS[lecture]).exists())
            self.assertEqual(cp.status(7, official_root)["cache"]["state"], "ready")
            self.assertEqual(list(official_root.rglob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
