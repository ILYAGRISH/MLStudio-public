"""Isolated offline tests for explicit GitHub originals of live lectures (TEMP only)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import live, live_materials

BASE = "http://127.0.0.1:18765"
HEADERS = {"Origin": BASE, "X-MLStudio": "live"}
COMMIT = "61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db"
RAW_PREFIX = f"https://raw.githubusercontent.com/EPC-MSU/EduNet-content/{COMMIT}/"
EXPECTED = {
    (4, "github:universal_approximation.mp4"): {
        "name": "universal_approximation.mp4",
        "lecture": "L05",
        "remote_path": "L05/out/universal_approximation.mp4",
        "bytes": 1414844,
        "sha256": "03039a11f83e601c8590e16337bf929a3f25c32426625b1c6959d36df7672006",
        "cells": [59],
    },
    (10, "github:cat.png"): {
        "name": "cat.png",
        "lecture": "L11",
        "remote_path": "L11/out/semantic_segmentation_1.png",
        "bytes": 348184,
        "sha256": "33bd84ea54c0384cb1a8247edf47052d37e3653251b36ec0ac819658f3297f8e",
        "cells": [100],
    },
    (14, "github:checkpoint.pth"): {
        "name": "checkpoint.pth",
        "lecture": "L15",
        "remote_path": "L15/weights/checkpoint.pth",
        "bytes": 1905,
        "sha256": "08e518df3daed8b10a2936a60c0849c3c97a604f1758f3b3067d99790d5fc282",
        "cells": [111],
    },
}
REAL_FIXTURES_ENV = "MLSTUDIO_REAL_MATERIALS_DIR"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def forbidden(*args, **kwargs):
    raise AssertionError("unexpected network access")


def snapshot(root: Path) -> dict:
    if not root.exists():
        return {}
    result = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            result[rel] = ("link", os.readlink(path))
        elif path.is_file():
            result[rel] = ("file", path.read_bytes())
        elif path.is_dir():
            result[rel] = ("dir", None)
    return result


class FakeResponse:
    def __init__(self, payload: bytes, url: str, status=200, headers=None,
                 read_error: BaseException | None = None):
        self.payload = payload
        self.url = url
        self.status = status
        self.headers = {} if headers is None else headers
        self.offset = 0
        self.closed = False
        self.read_error = read_error
        self.read_sizes = []

    def geturl(self):
        return self.url

    def read(self, size=-1):
        self.read_sizes.append(size)
        if self.read_error is not None:
            raise self.read_error
        if size is None or size < 0:
            end = len(self.payload)
        else:
            end = self.offset + size
        chunk = self.payload[self.offset:end]
        self.offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False


class FakeOpener:
    def __init__(self, response=None, error=None, callback=None):
        self.response = response
        self.error = error
        self.callback = callback
        self.calls = []

    def __call__(self, request, timeout=60):
        self.calls.append((request, timeout))
        if self.callback is not None:
            return self.callback(request, timeout)
        if self.error is not None:
            raise self.error
        if self.response is not None:
            return self.response
        raise AssertionError("unexpected network access")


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


@contextmanager
def synthetic_material(key, payload: bytes, *, clear=False):
    original = live_materials.MATERIALS_BY_ACTION[key]
    replacement = dataclasses.replace(
        original, bytes=len(payload), sha256=sha256(payload)
    )
    with patch.dict(live_materials.MATERIALS_BY_ACTION,
                    {key: replacement}, clear=clear) as mapping:
        yield mapping[key]


def make_app():
    app = FastAPI()
    app.include_router(live.router)
    return app


class BaseApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "root"
        self.root.mkdir()
        self.original_job = live.setup_job
        live.setup_job = None
        if live.lock.locked():
            try:
                live.lock.release()
            except RuntimeError:
                pass
        self.patches = [
            patch.object(live, "ROOT", self.root),
            patch.object(live, "ENV", self.root / ".venv-live"),
        ]
        for item in self.patches:
            item.start()
        self.client = TestClient(make_app(), base_url=BASE)

    def tearDown(self):
        try:
            deadline = time.time() + 5
            while live.lock.locked() and time.time() < deadline:
                time.sleep(0.01)
            if live.lock.locked():
                try:
                    live.lock.release()
                except RuntimeError:
                    pass
            self.client.close()
        finally:
            live.setup_job = self.original_job
            for item in reversed(self.patches):
                item.stop()

    def post(self, index, body, headers=None):
        return self.client.post(
            f"/api/live/{index}/setup", json=body,
            headers=HEADERS if headers is None else headers,
        )

    def wait_job(self, index=14, timeout=8):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            response = self.client.get(f"/api/live/{index}/setup")
            self.assertEqual(response.status_code, 200, response.text)
            last = response.json()["job"]
            if last and last["state"] != "running":
                return response, last
            time.sleep(0.01)
        self.fail(f"job did not finish: {last!r}")


class RegistryAndContractTests(BaseApiTests):
    def test_exact_three_registry_urls_and_allowlist(self):
        by_action = live_materials.MATERIALS_BY_ACTION
        self.assertEqual(set(by_action), set(EXPECTED))
        self.assertEqual(len(by_action), 3)
        for key, expected in EXPECTED.items():
            material = by_action[key]
            self.assertEqual(material.name, expected["name"])
            self.assertEqual(material.lecture, expected["lecture"])
            self.assertEqual(material.remote_path, expected["remote_path"])
            self.assertEqual(material.bytes, expected["bytes"])
            self.assertEqual(material.sha256, expected["sha256"])
            self.assertEqual(list(material.cells), expected["cells"])
            self.assertEqual(material.action, key[1])
            self.assertEqual(material.url, RAW_PREFIX + expected["remote_path"])
            self.assertEqual(material.destination,
                             f"storage/live/{expected['lecture']}/{expected['name']}")
            self.assertTrue(live_materials.allowed(*key))
        for index in range(15):
            for action in (
                "github:model_soup_log.zip", "github:focal_loss.py",
                "github:setup_colab.sh", "github:semantic_segmentation_1.png",
                "asset:encoder_weights.pth", "release:checkpoint.pth",
            ):
                self.assertFalse(live_materials.allowed(index, action))
        for action in ("github:encoder_weights.pth", "github:decoder_weights.pth"):
            self.assertFalse(live_materials.allowed(8, action))
        self.assertFalse(live_materials.allowed(True, "github:checkpoint.pth"))
        self.assertFalse(live_materials.allowed(8, "github:checkpoint.pth "))
        self.assertFalse(live_materials.allowed(8, None))
        self.assertFalse(live_materials.allowed("8", "github:checkpoint.pth"))
        self.assertEqual(live_materials.RELEASE, None)

    def test_url_validation_rejects_other_hosts_commits_http_and_redirect_shape(self):
        bad_urls = [
            "http://raw.githubusercontent.com/EPC-MSU/EduNet-content/"
            f"{COMMIT}/L15/weights/checkpoint.pth",
            "https://github.com/EPC-MSU/EduNet-content/blob/"
            f"{COMMIT}/L15/weights/checkpoint.pth",
            "https://raw.githubusercontent.com/other/EduNet-content/"
            f"{COMMIT}/L15/weights/checkpoint.pth",
            "https://raw.githubusercontent.com/EPC-MSU/EduNet-content/"
            "0000000000000000000000000000000000000000/L15/weights/checkpoint.pth",
            "https://user@raw.githubusercontent.com/EPC-MSU/EduNet-content/"
            f"{COMMIT}/L15/weights/checkpoint.pth",
            "https://raw.githubusercontent.com:8443/EPC-MSU/EduNet-content/"
            f"{COMMIT}/L15/weights/checkpoint.pth",
            RAW_PREFIX + "L15/weights/checkpoint.pth?raw=1",
            RAW_PREFIX + "L15/weights/checkpoint.pth#x",
            RAW_PREFIX + "L15/weights/../checkpoint.pth",
            RAW_PREFIX + "L15/weights/checkpoint.pth\n",
            RAW_PREFIX + "L15/weights/checkpoint.pth with space",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(live_materials.MaterialsError):
                    live_materials.validate_url(url)
        material = live_materials.MATERIALS_BY_ACTION[(14, "github:checkpoint.pth")]
        self.assertEqual(live_materials.validate_url(material.url, material), material.url)
        with self.assertRaises(live_materials.MaterialsError):
            live_materials.validate_url(
                RAW_PREFIX + "L05/out/universal_approximation.mp4", material)
        with self.assertRaises(live_materials.MaterialsError):
            live_materials._NoRedirectHandler().redirect_request(
                None, None, 302, "Found", {},
                "https://raw.githubusercontent.com/EPC-MSU/EduNet-content/"
                f"{COMMIT}/L15/weights/checkpoint.pth",
            )
        request = urllib.request.Request(material.url)
        fake = FakeResponse(b"payload", material.url)
        opener = Mock()
        opener.open.return_value = fake
        global_opener = urllib.request._opener
        with patch("urllib.request.build_opener", return_value=opener) as build, \
                patch("urllib.request.install_opener",
                      side_effect=AssertionError("global opener must not be changed")):
            self.assertIs(live_materials.urlopen(request, timeout=3), fake)
        self.assertIs(urllib.request._opener, global_opener)
        build.assert_called_once()
        self.assertIsInstance(build.call_args.args[0],
                              live_materials._NoRedirectHandler)
        opener.open.assert_called_once_with(request, timeout=3)

    def test_get_materials_exact_contract_all_indices_offline_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            root.mkdir()
            before = snapshot(root)
            app = make_app()
            client = TestClient(app, base_url=BASE)
            try:
                with patch.object(live, "ROOT", root), \
                        patch.object(live, "ENV", root / ".venv-live"), \
                        patch.object(live_materials, "urlopen", side_effect=forbidden), \
                        patch("urllib.request.urlopen", side_effect=forbidden):
                    for index in range(15):
                        response = client.get(f"/api/live/{index}/materials")
                        self.assertEqual(response.status_code, 200, response.text)
                        data = response.json()
                        self.assertEqual(set(data), {"github", "release"})
                        self.assertIsNone(data["release"])
                        expected_items = [
                            expected for (expected_index, _), expected
                            in EXPECTED.items() if expected_index == index
                        ]
                        self.assertEqual(len(data["github"]), len(expected_items))
                        for item, expected in zip(data["github"], expected_items):
                            self.assertEqual(set(item), {
                                "name", "bytes", "sha256", "source",
                                "status", "action",
                            })
                            self.assertEqual(item, {
                                "name": expected["name"],
                                "bytes": expected["bytes"],
                                "sha256": expected["sha256"],
                                "source": "EPC-MSU/EduNet-content",
                                "status": "missing",
                                "action": f"github:{expected['name']}",
                            })
                        if index in (4, 10, 14):
                            self.assertEqual(len(data["github"]), 1)
                        else:
                            self.assertEqual(data, {"github": [], "release": None})
                            if index in (6, 8):
                                self.assertEqual(data["github"], [])
                    self.assertEqual(
                        client.get("/api/live/4/materials",
                                   headers={"Host": "evil.test"}).status_code,
                        403,
                    )
                    for bad_index in (-1, 15, 99):
                        self.assertEqual(
                            client.get(f"/api/live/{bad_index}/materials").status_code,
                            404,
                        )
                self.assertEqual(snapshot(root), before)
            finally:
                client.close()

    def test_get_materials_broken_module_returns_empty_shape(self):
        with patch.object(live, "_materials_actions",
                          side_effect=ImportError("secret C:\\private")):
            response = self.client.get("/api/live/8/materials")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"github": [], "release": None})
        self.assertNotIn("secret", response.text)
        self.assertNotIn("ImportError", response.text)

    def test_setup_get_contract_is_unchanged(self):
        response = self.client.get("/api/live/4/setup")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {"installed", "setup", "job"})
        self.assertNotIn("materials", data)
        self.assertNotIn("github", data)
        self.assertEqual(set(data["setup"]), {"packages", "files", "assets"})
        self.assertNotIn("github", data["setup"])
        self.assertNotIn("materials", data["setup"])


class StatusAndSafetyTests(BaseApiTests):
    def test_three_status_missing_verified_conflict(self):
        items = list(live_materials.MATERIALS_BY_ACTION.items())
        payloads = {key: (f"verified-payload-{i}".encode() * 7)
                    for i, (key, _) in enumerate(items)}
        mapping = {}
        for key, _ in items:
            original = live_materials.MATERIALS_BY_ACTION[key]
            mapping[key] = dataclasses.replace(
                original, bytes=len(payloads[key]), sha256=sha256(payloads[key])
            )
        with patch.dict(live_materials.MATERIALS_BY_ACTION, mapping, clear=True):
            for i, (key, material) in enumerate(items):
                index, action = key
                root = self.root / f"case-{i}"
                root.mkdir()
                with self.subTest(key=key):
                    def status():
                        payload = live_materials.materials(index, root)
                        item = next(item for item in payload["github"]
                                    if item["action"] == action)
                        return item["status"]

                    self.assertEqual(status(), "missing")
                    dest = root / "storage/live" / material.lecture / material.name
                    dest.parent.mkdir(parents=True)
                    dest.write_bytes(payloads[key])
                    self.assertEqual(status(), "verified")
                    dest.write_bytes(b"X" * len(payloads[key]))
                    self.assertEqual(status(), "conflict")
                    dest.write_bytes(payloads[key][:-1])
                    self.assertEqual(status(), "conflict")
                    dest.unlink()
                    dest.mkdir()
                    self.assertEqual(status(), "conflict")
            root = self.root / "api-status"
            root.mkdir()
            payload = b"api-status-payload"
            key = (14, "github:checkpoint.pth")
            with synthetic_material(key, payload):
                with patch.object(live, "ROOT", root):
                    dest = root / "storage/live/L15/checkpoint.pth"
                    dest.parent.mkdir(parents=True)
                    dest.write_bytes(payload)
                    data = self.client.get("/api/live/14/materials").json()
                    self.assertEqual(data["github"][0]["status"], "verified")

    def test_existing_mismatch_is_conflict_and_never_overwritten(self):
        key = (14, "github:checkpoint.pth")
        payload = b"expected-checkpoint"
        with synthetic_material(key, payload), \
                patch.object(live_materials, "urlopen", side_effect=forbidden):
            dest = self.root / "storage/live/L15/checkpoint.pth"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(b"user-conflict")
            before = snapshot(self.root)
            mtime = dest.stat().st_mtime_ns
            status = self.client.get("/api/live/14/materials").json()
            self.assertEqual(status["github"][0]["status"], "conflict")
            response = self.post(14, {"action": "github:checkpoint.pth"})
            self.assertEqual(response.status_code, 200, response.text)
            _, failed = self.wait_job(14)
            self.assertEqual(failed["state"], "error")
            self.assertIn("не перезаписан", failed["message"])
            self.assertNotIn(str(self.root), failed["message"])
            self.assertEqual(snapshot(self.root), before)
            self.assertEqual(dest.stat().st_mtime_ns, mtime)
            self.assertFalse((self.root / "storage/live/L15/live_assets.json").exists())
            self.assertFalse(live.lock.locked())

    def test_existing_verified_file_is_idempotent_without_network(self):
        key = (14, "github:checkpoint.pth")
        payload = b"already-verified-checkpoint"
        with synthetic_material(key, payload), \
                patch.object(live_materials, "urlopen", side_effect=forbidden):
            dest = self.root / "storage/live/L15/checkpoint.pth"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(payload)
            before = snapshot(self.root)
            mtime = dest.stat().st_mtime_ns
            response = self.post(14, {"action": "github:checkpoint.pth"})
            self.assertEqual(response.status_code, 200, response.text)
            _, done = self.wait_job(14)
            self.assertEqual(done["state"], "done")
            self.assertIn("уже", done["message"].lower())
            self.assertEqual(snapshot(self.root), before)
            self.assertEqual(dest.stat().st_mtime_ns, mtime)
            self.assertFalse((self.root / "storage/live/L15/live_assets.json").exists())
            self.assertFalse(live.lock.locked())

    def test_symlink_destination_and_manifest_are_rejected(self):
        key = (14, "github:checkpoint.pth")
        payload = b"symlink-expected"
        with synthetic_material(key, payload), \
                patch.object(live_materials, "urlopen", side_effect=forbidden):
            outside = Path(self.tmp.name) / "outside.bin"
            outside.write_bytes(b"outside-untouched")
            work = self.root / "storage/live/L15"
            work.mkdir(parents=True)
            link = work / "checkpoint.pth"
            try:
                os.symlink(outside, link)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlink is not available: {exc}")
            data = self.client.get("/api/live/14/materials").json()
            self.assertEqual(data["github"][0]["status"], "conflict")
            response = self.post(14, {"action": "github:checkpoint.pth"})
            self.assertEqual(response.status_code, 200, response.text)
            _, failed = self.wait_job(14)
            self.assertEqual(failed["state"], "error")
            self.assertIn("небезопас", failed["message"].lower())
            self.assertEqual(outside.read_bytes(), b"outside-untouched")
            self.assertTrue(link.is_symlink())
            link.unlink()

            manifest = work / "live_assets.json"
            os.symlink(outside, manifest)
            response = self.post(14, {"action": "github:checkpoint.pth"})
            self.assertEqual(response.status_code, 200, response.text)
            _, failed = self.wait_job(14)
            self.assertEqual(failed["state"], "error")
            self.assertIn("источник", failed["message"].lower())
            self.assertNotIn("provenance", failed["message"].lower())
            self.assertEqual(outside.read_bytes(), b"outside-untouched")
            self.assertFalse((work / "checkpoint.pth").exists())
            self.assertTrue(manifest.is_symlink())

    def test_junction_parent_directory_is_rejected_without_outside_writes(self):
        key = (14, "github:checkpoint.pth")
        payload = b"junction-expected"
        with synthetic_material(key, payload), \
                patch.object(live_materials, "urlopen", side_effect=forbidden):
            outside = Path(self.tmp.name) / "outside-L15"
            outside.mkdir()
            live_dir = self.root / "storage/live"
            live_dir.mkdir(parents=True)
            link = live_dir / "L15"
            try:
                make_junction(link, outside)
            except OSError as exc:
                self.skipTest(f"junction is not available: {exc}")
            try:
                data = self.client.get("/api/live/14/materials").json()
                self.assertEqual(data["github"][0]["status"], "conflict")
                response = self.post(14, {"action": "github:checkpoint.pth"})
                self.assertEqual(response.status_code, 200, response.text)
                _, failed = self.wait_job(14)
                self.assertEqual(failed["state"], "error")
                self.assertIn("небезопас", failed["message"].lower())
                self.assertEqual(list(outside.iterdir()), [])
            finally:
                if os.path.lexists(link):
                    os.rmdir(link)


class DownloadTests(BaseApiTests):
    def test_post_download_source_info_shared_job_and_repeat(self):
        key = (14, "github:checkpoint.pth")
        payload = b"PK\x03\x04fake-checkpoint-payload"
        with synthetic_material(key, payload) as material:
            opener = FakeOpener(FakeResponse(payload, material.url, headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(payload)),
            }))
            with patch.object(live_materials, "urlopen", opener):
                before = self.client.get("/api/live/14/materials")
                self.assertEqual(before.status_code, 200)
                self.assertEqual(before.json()["github"][0]["status"], "missing")
                response = self.post(14, {"action": "github:checkpoint.pth"})
                self.assertEqual(response.status_code, 200, response.text)
                created = response.json()
                self.assertEqual(set(created), {"installed", "setup", "job"})
                self.assertEqual(created["job"]["index"], 14)
                self.assertEqual(created["job"]["action"], "github:checkpoint.pth")
                self.assertEqual(created["job"]["state"], "running")
                self.assertEqual(set(created["setup"]), {"packages", "files", "assets"})
                done_response, done = self.wait_job(14)
                self.assertEqual(done["state"], "done", done)
                self.assertEqual(done["message"], "Файл подготовлен.")
                self.assertNotIn("github", done_response.json()["setup"])
                self.assertFalse(live.lock.locked())
            self.assertEqual(len(opener.calls), 1)
            request, timeout = opener.calls[0]
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(request.full_url, material.url)
            self.assertEqual(timeout, live_materials.DEFAULT_TIMEOUT)
            dest = self.root / "storage/live/L15/checkpoint.pth"
            self.assertEqual(dest.read_bytes(), payload)
            manifest_path = self.root / "storage/live/L15/live_assets.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(manifest), {"lecture", "resources"})
            self.assertEqual(manifest["lecture"], "L15")
            self.assertEqual(set(manifest["resources"]), {"checkpoint.pth"})
            record = manifest["resources"]["checkpoint.pth"]
            self.assertEqual(set(record), {
                "name", "lecture", "cells", "url", "destination",
                "bytes", "sha256", "source", "downloaded",
            })
            self.assertEqual(record["name"], "checkpoint.pth")
            self.assertEqual(record["lecture"], "L15")
            self.assertEqual(record["cells"], [111])
            self.assertEqual(record["url"], material.url)
            self.assertEqual(record["destination"],
                             "storage/live/L15/checkpoint.pth")
            self.assertEqual(record["bytes"], len(payload))
            self.assertEqual(record["sha256"], sha256(payload))
            self.assertEqual(record["source"], {
                "type": "https", "url": material.url,
            })
            self.assertTrue(record["downloaded"])
            self.assertFalse(list((self.root / "storage/live/L15").glob("*.part")))
            self.assertFalse(list((self.root / "storage/live/L15").glob(".*.part")))
            after = self.client.get("/api/live/14/materials").json()
            self.assertEqual(after["github"][0]["status"], "verified")
            before_repeat = snapshot(self.root)
            dest_mtime = dest.stat().st_mtime_ns
            manifest_mtime = manifest_path.stat().st_mtime_ns
            with patch.object(live_materials, "urlopen", side_effect=forbidden):
                repeat = self.post(14, {"action": "github:checkpoint.pth"})
                self.assertEqual(repeat.status_code, 200, repeat.text)
                _, repeated = self.wait_job(14)
            self.assertEqual(repeated["state"], "done")
            self.assertIn("уже", repeated["message"].lower())
            self.assertEqual(snapshot(self.root), before_repeat)
            self.assertEqual(dest.stat().st_mtime_ns, dest_mtime)
            self.assertEqual(manifest_path.stat().st_mtime_ns, manifest_mtime)
            self.assertFalse(live.lock.locked())

    def test_download_all_three_actions_urls_and_destination_names(self):
        for i, (key, expected) in enumerate(EXPECTED.items()):
            payload = (f"payload-{i}-".encode() * (13 + i))
            index, action = key
            with self.subTest(key=key), synthetic_material(key, payload) as material, \
                    tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "root"
                root.mkdir()
                opener = FakeOpener(FakeResponse(payload, material.url, headers={
                    "Content-Length": str(len(payload)),
                }))
                with patch.object(live_materials, "urlopen", side_effect=forbidden):
                    result = live_materials.perform(root, index, action, opener=opener)
                self.assertEqual(result, "Файл подготовлен.")
                self.assertEqual(len(opener.calls), 1)
                request, timeout = opener.calls[0]
                self.assertEqual(request.full_url, material.url)
                self.assertEqual(timeout, live_materials.DEFAULT_TIMEOUT)
                self.assertTrue(material.url.startswith(RAW_PREFIX))
                self.assertEqual(material.url, RAW_PREFIX + expected["remote_path"])
                dest = root / "storage/live" / expected["lecture"] / expected["name"]
                self.assertEqual(dest.read_bytes(), payload)
                manifest = json.loads((dest.parent / "live_assets.json")
                                      .read_text(encoding="utf-8"))
                record = manifest["resources"][expected["name"]]
                self.assertEqual(record["cells"], expected["cells"])
                self.assertEqual(record["url"], material.url)
                self.assertEqual(record["destination"],
                                 f"storage/live/{expected['lecture']}/{expected['name']}")
                self.assertEqual(record["bytes"], len(payload))
                self.assertEqual(record["sha256"], sha256(payload))
                self.assertEqual(record["source"], {
                    "type": "https", "url": material.url,
                })
                status_payload = live_materials.materials(index, root)
                status_item = next(
                    item for item in status_payload["github"]
                    if item["action"] == action
                )
                self.assertEqual(status_item["status"], "verified")

    def test_download_merges_existing_live_assets_manifest(self):
        key = (14, "github:checkpoint.pth")
        payload = b"merge-payload"
        with synthetic_material(key, payload) as material:
            work = self.root / "storage/live/L15"
            work.mkdir(parents=True)
            existing = {
                "lecture": "L15",
                "resources": {
                    "other.txt": {
                        "name": "other.txt", "lecture": "L15", "cells": [1],
                        "url": "https://example.invalid/other.txt",
                        "destination": "storage/live/L15/other.txt",
                        "bytes": 3, "sha256": "0" * 64,
                        "source": {"type": "https", "url": "https://example.invalid/other.txt"},
                        "downloaded": "2026-01-01",
                    }
                },
            }
            manifest_path = work / "live_assets.json"
            manifest_path.write_text(json.dumps(existing), encoding="utf-8")
            opener = FakeOpener(FakeResponse(payload, material.url))
            live_materials.perform(self.root, 14, "github:checkpoint.pth", opener=opener)
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(saved["resources"]), {"other.txt", "checkpoint.pth"})
            self.assertEqual(saved["resources"]["other.txt"],
                             existing["resources"]["other.txt"])
            self.assertEqual(saved["resources"]["checkpoint.pth"]["sha256"],
                             sha256(payload))

    def test_manifest_entry_added_during_download_is_preserved(self):
        key = (14, "github:checkpoint.pth")
        payload = b"concurrent-manifest-payload"
        with synthetic_material(key, payload) as material:
            work = self.root / "storage/live/L15"
            manifest_path = work / "live_assets.json"
            second_record = {
                "name": "second.bin", "lecture": "L15", "cells": [2],
                "url": "https://example.invalid/second.bin",
                "destination": "storage/live/L15/second.bin",
                "bytes": 4, "sha256": "1" * 64,
                "source": {"type": "https", "url": "https://example.invalid/second.bin"},
                "downloaded": "2026-01-02",
            }

            def callback(request, timeout=60):
                self.assertTrue(work.is_dir())
                manifest_path.write_text(json.dumps({
                    "lecture": "L15",
                    "resources": {"second.bin": second_record},
                }), encoding="utf-8")
                return FakeResponse(payload, material.url)

            opener = FakeOpener(callback=callback)
            live_materials.perform(
                self.root, 14, "github:checkpoint.pth", opener=opener,
            )
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(saved["resources"]), {
                "second.bin", "checkpoint.pth",
            })
            self.assertEqual(saved["resources"]["second.bin"], second_record)
            self.assertEqual(saved["resources"]["checkpoint.pth"]["sha256"],
                             sha256(payload))
            self.assertEqual(
                (work / "checkpoint.pth").read_bytes(), payload,
            )
            self.assertEqual(list(work.glob("*.part")), [])
            self.assertEqual(list(work.glob(".*.part")), [])

    def test_busy_lock_conflict_uses_shared_queue_and_releases(self):
        key = (14, "github:checkpoint.pth")
        payload = b"busy-payload"
        with synthetic_material(key, payload) as material:
            entered = threading.Event()
            release = threading.Event()

            def slow_open(request, timeout=60):
                entered.set()
                if not release.wait(5):
                    raise AssertionError("test release timeout")
                return FakeResponse(payload, material.url)

            opener = FakeOpener(callback=slow_open)
            with patch.object(live_materials, "urlopen", opener):
                first = self.post(14, {"action": "github:checkpoint.pth"})
                self.assertEqual(first.status_code, 200, first.text)
                self.assertTrue(entered.wait(3))
                busy = self.post(14, {"action": "github:checkpoint.pth"})
                self.assertEqual(busy.status_code, 409, busy.text)
                self.assertIn("Уже выполняется", busy.text)
                running = self.client.get("/api/live/14/setup").json()
                self.assertEqual(running["job"]["id"], first.json()["job"]["id"])
                self.assertEqual(running["job"]["state"], "running")
                release.set()
                _, done = self.wait_job(14)
            self.assertEqual(done["state"], "done", done)
            self.assertEqual(
                (self.root / "storage/live/L15/checkpoint.pth").read_bytes(),
                payload,
            )
            self.assertFalse(live.lock.locked())

    def test_unexpected_perform_error_is_safe_and_releases_lock(self):
        def explode(*args, **kwargs):
            raise RuntimeError("secret C:\\private\\token=abc")

        with patch.object(live_materials, "perform", side_effect=explode):
            response = self.post(14, {"action": "github:checkpoint.pth"})
            self.assertEqual(response.status_code, 200, response.text)
            response2, failed = self.wait_job(14)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "Не удалось выполнить подготовку.")
        text = json.dumps(response2.json(), ensure_ascii=False)
        for forbidden_text in ("secret", "private", "token", "RuntimeError"):
            self.assertNotIn(forbidden_text, text)
        self.assertFalse(live.lock.locked())

    def test_missing_materials_module_is_safe(self):
        with patch.object(live, "_materials_actions",
                          side_effect=ImportError("secret C:\\private")):
            response = self.post(14, {"action": "github:checkpoint.pth"})
        self.assertEqual(response.status_code, 503, response.text)
        for forbidden_text in ("import", "secret", "private", "C:\\"):
            self.assertNotIn(forbidden_text.lower(), response.text.lower())
        self.assertIsNone(self.client.get("/api/live/14/setup").json()["job"])
        self.assertFalse(live.lock.locked())


class RequestValidationTests(BaseApiTests):
    def test_l09_weights_excluded_get_empty_and_posts_rejected(self):
        with patch.object(live_materials, "urlopen", side_effect=forbidden):
            response = self.client.get("/api/live/8/materials")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), {"github": [], "release": None})
            for action in ("github:encoder_weights.pth",
                           "github:decoder_weights.pth"):
                with self.subTest(action=action):
                    self.assertFalse(live_materials.allowed(8, action))
                    post = self.post(8, {"action": action})
                    self.assertEqual(post.status_code, 400, post.text)
            self.assertIsNone(self.client.get("/api/live/8/setup").json()["job"])
            self.assertFalse(live.lock.locked())
            self.assertNotIn("storage", snapshot(self.root))

    def test_github_allowlist_headers_extra_fields_and_index_limits(self):
        with patch.object(live_materials, "urlopen", side_effect=forbidden):
            valid_cases = [
                (4, "github:universal_approximation.mp4"),
                (10, "github:cat.png"),
                (14, "github:checkpoint.pth"),
            ]
            bad_action_cases = [
                (4, "github:encoder_weights.pth"),
                (8, "github:encoder_weights.pth"),
                (8, "github:decoder_weights.pth"),
                (8, "github:cat.png"),
                (10, "github:semantic_segmentation_1.png"),
                (6, "github:model_soup_log.zip"),
                (0, "github:universal_approximation.mp4"),
                (4, "github:focal_loss.py"),
                (14, "github:setup_colab.sh"),
                (14, "github:"),
                (14, "github:../checkpoint.pth"),
                (14, "github:checkpoint.pth/../x"),
                (14, "github:checkpoint.pth --flag"),
                (14, "github:checkpoint.pth\n"),
                (14, "github:CHECKPOINT.pth"),
                (14, "github:checkpoint.pth?x=1"),
                (14, "github:https://evil.test/checkpoint.pth"),
                (14, "release:checkpoint.pth"),
            ]
            for index, action in bad_action_cases:
                with self.subTest(index=index, action=action):
                    response = self.post(index, {"action": action})
                    self.assertEqual(response.status_code, 400, response.text)
            for index, action in valid_cases:
                for headers in (
                    {}, {"Origin": BASE},
                    {"Origin": "http://evil.test", "X-MLStudio": "live"},
                    {"Origin": BASE, "X-MLStudio": "wrong"},
                    {"Host": "evil.test", "Origin": BASE, "X-MLStudio": "live"},
                ):
                    with self.subTest(action=action, headers=headers):
                        response = self.post(index, {"action": action}, headers=headers)
                        self.assertEqual(response.status_code, 403, response.text)
            for body in (
                {"action": "github:checkpoint.pth", "url": "https://evil.test/x"},
                {"action": "github:checkpoint.pth", "path": "../x"},
                {"action": "github:checkpoint.pth", "extra": 1},
                {}, {"action": 5}, {"action": None}, {"action": ""},
            ):
                with self.subTest(body=body):
                    response = self.post(14, body)
                    self.assertIn(response.status_code, (400, 422), response.text)
            for bad_index in (-1, 15, 99):
                response = self.post(bad_index, {"action": "github:checkpoint.pth"})
                self.assertEqual(response.status_code, 404, response.text)
            self.assertIsNone(self.client.get("/api/live/14/setup").json()["job"])
            self.assertFalse(live.lock.locked())
            self.assertNotIn("storage", snapshot(self.root))


class DownloadFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.key = (14, "github:checkpoint.pth")
        self.payload = b"expected-download-payload"
        self.material = None

    def _run_case(self, name, opener, pattern):
        with synthetic_material(self.key, self.payload) as material:
            self.material = material
            root = Path(self.tmp.name) / name
            root.mkdir()
            with patch.object(live_materials, "urlopen", side_effect=forbidden):
                with self.assertRaisesRegex(live_materials.MaterialsError, pattern):
                    live_materials.perform(
                        root, 14, "github:checkpoint.pth", opener=opener,
                    )
            work = root / "storage/live/L15"
            if work.exists():
                self.assertEqual(list(work.iterdir()), [])
            self.assertFalse((work / "checkpoint.pth").exists())
            self.assertFalse((work / "live_assets.json").exists())
            self.assertEqual(list(root.rglob("*.part")), [])
            self.assertEqual(list(root.rglob("*.tmp")), [])

    def test_http_timeout_network_redirect_and_size_sha_html_failures(self):
        material = live_materials.MATERIALS_BY_ACTION[self.key]
        url = material.url
        cases = [
            ("http404", FakeOpener(error=urllib.error.HTTPError(
                url, 404, "Not Found", {}, None)), "HTTP 404"),
            ("http500", FakeOpener(error=urllib.error.HTTPError(
                url, 500, "Error", {}, None)), "HTTP 500"),
            ("status500", FakeOpener(FakeResponse(self.payload, url, status=500)),
             "HTTP 500"),
            ("redirect302", FakeOpener(FakeResponse(self.payload, url, status=302)),
             "редирект"),
            ("http302", FakeOpener(error=urllib.error.HTTPError(
                url, 302, "Found", {}, None)), "редирект"),
            ("final_url", FakeOpener(FakeResponse(
                self.payload, "https://evil.test/checkpoint.pth")),
             "редирект или подмена URL"),
            ("timeout", FakeOpener(error=TimeoutError("timed out")), "тайм-аут"),
            ("timeout_url", FakeOpener(error=urllib.error.URLError(
                socket.timeout("slow"))), "тайм-аут"),
            ("network", FakeOpener(error=urllib.error.URLError("dns failed")),
             "сетевая ошибка"),
            ("read_oserror", FakeOpener(FakeResponse(
                self.payload, url, read_error=OSError("reset"))),
             "ввода-вывода"),
            ("content_length_big", FakeOpener(FakeResponse(
                self.payload, url, headers={"Content-Length": str(len(self.payload) + 1)})),
             "лимит|размер файла"),
            ("content_length_bad", FakeOpener(FakeResponse(
                self.payload, url, headers={"Content-Length": "abc"})),
             "Content-Length"),
            ("content_length_limit", FakeOpener(FakeResponse(
                self.payload, url, headers={
                    "Content-Length": str(len(self.payload) * 100),
                })), "лимит"),
            ("short", FakeOpener(FakeResponse(self.payload[:-1], url)), "размер файла"),
            ("incomplete", FakeOpener(FakeResponse(
                self.payload[:-1], url,
                headers={"Content-Length": str(len(self.payload))})), "неполный"),
            ("long", FakeOpener(FakeResponse(self.payload + b"x", url)), "лимит"),
            ("empty", FakeOpener(FakeResponse(b"", url)), "пустой"),
            ("wrong_sha", FakeOpener(FakeResponse(
                b"X" * len(self.payload), url)), "SHA-256"),
            ("html_header", FakeOpener(FakeResponse(
                self.payload, url, headers={"Content-Type": "text/html"})), "HTML"),
            ("html_body", FakeOpener(FakeResponse(
                b"  <!DOCTYPE html><html></html>", url)), "HTML"),
        ]
        for name, opener, pattern in cases:
            with self.subTest(case=name):
                self._run_case(name, opener, pattern)

    def test_invalid_or_unsafe_existing_manifest_blocks_before_network(self):
        payload = b"manifest-payload"
        with synthetic_material(self.key, payload) as material:
            for name, content in (
                ("invalid-json", b"{broken"),
                ("wrong-format", json.dumps({"lecture": "L15", "resources": []}).encode()),
                ("wrong-lecture", json.dumps({
                    "lecture": "L05", "resources": {},
                }).encode()),
            ):
                with self.subTest(case=name):
                    root = Path(self.tmp.name) / name
                    work = root / "storage/live/L15"
                    work.mkdir(parents=True)
                    manifest = work / "live_assets.json"
                    manifest.write_bytes(content)
                    before = snapshot(root)
                    opener = FakeOpener(error=AssertionError("network must not be called"))
                    with self.assertRaises(live_materials.MaterialsError) as caught:
                        live_materials.perform(
                            root, 14, "github:checkpoint.pth", opener=opener,
                        )
                    message = str(caught.exception).lower()
                    self.assertIn("источник", message)
                    self.assertNotIn("provenance", message)
                    self.assertEqual(opener.calls, [])
                    self.assertEqual(snapshot(root), before)
                    self.assertFalse((work / "checkpoint.pth").exists())


@unittest.skipUnless(os.environ.get(REAL_FIXTURES_ENV), "real fixture archive not provided")
class RealIsolatedFilesTests(BaseApiTests):
    def test_three_real_payloads_from_isolated_archive_via_fake_opener(self):
        base = Path(os.environ[REAL_FIXTURES_ENV])
        self.assertTrue(base.is_dir(), base)
        items = list(live_materials.MATERIALS_BY_ACTION.items())
        self.assertEqual(len(items), 3)
        self.assertFalse(any(index == 8 for index, _ in
                             live_materials.MATERIALS_BY_ACTION))
        for number, (key, material) in enumerate(items):
            index, action = key
            with self.subTest(action=action):
                source = base / material.remote_path
                payload = source.read_bytes()
                self.assertEqual(len(payload), material.bytes)
                self.assertEqual(sha256(payload), material.sha256)
                root = Path(self.tmp.name) / f"real-{number}"
                root.mkdir()
                live.setup_job = None
                if live.lock.locked():
                    live.lock.release()
                opener = FakeOpener(FakeResponse(
                    payload, material.url,
                    headers={"Content-Length": str(len(payload))},
                ))
                with patch.object(live, "ROOT", root), \
                        patch.object(live, "ENV", root / ".venv-live"), \
                        patch.object(live_materials, "urlopen", opener):
                    def status():
                        response = self.client.get(f"/api/live/{index}/materials")
                        self.assertEqual(response.status_code, 200, response.text)
                        item = next(item for item in response.json()["github"]
                                    if item["action"] == action)
                        return item["status"]

                    self.assertEqual(status(), "missing")
                    response = self.post(index, {"action": action})
                    self.assertEqual(response.status_code, 200, response.text)
                    _, done = self.wait_job(index)
                    self.assertEqual(done["state"], "done", done)
                    self.assertEqual(done["message"], "Файл подготовлен.")
                    self.assertEqual(status(), "verified")
                self.assertEqual(len(opener.calls), 1)
                request, timeout = opener.calls[0]
                self.assertEqual(request.full_url, material.url)
                self.assertEqual(timeout, live_materials.DEFAULT_TIMEOUT)
                dest = root / "storage/live" / material.lecture / material.name
                self.assertEqual(dest.read_bytes(), payload)
                manifest = json.loads(
                    (dest.parent / "live_assets.json").read_text(encoding="utf-8")
                )
                record = manifest["resources"][material.name]
                self.assertEqual(record["url"], material.url)
                self.assertEqual(record["bytes"], material.bytes)
                self.assertEqual(record["sha256"], material.sha256)
                self.assertEqual(record["cells"], list(material.cells))
                self.assertEqual(record["destination"], material.destination)
                self.assertEqual(record["source"], {
                    "type": "https", "url": material.url,
                })
                self.assertFalse(live.lock.locked())


if __name__ == "__main__":
    unittest.main()
