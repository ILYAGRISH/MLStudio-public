"""Isolated API/UI-backend tests for the reading illustrations panel.

Uses synthetic trusted index/ZIP fixtures in TEMP.  The actual 15-lecture
trusted index is additionally checked against an empty TEMP cache without
network or writes.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tempfile
import threading
import time
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import course_images, reading_ui
from tools import install_reading as reading

BASE = "http://127.0.0.1:18765"
PINNED = {
    "dev-2.3": "0cbec3f64bf0fbeb9729a09273f472142fdab8b8",
    "dev-2.4": "b6ae9f653ac49600d18a2a86de96f897103ddc6f",
}
HEADERS = {"Origin": BASE, "X-MLStudio": "live"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lecture_url(lecture: str, name: str, version: str = "dev-2.3") -> str:
    return f"https://edunet.kea.su/repo/EduNet-content/{version}/{lecture}/out/{name}.png"


def png(label: str) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + label.encode("utf-8")


def expected_name(url: str) -> str:
    suffix = ".png" if url == course_images.MOMENTUM_URL else Path(urlsplit(url).path).suffix.lower()
    return hashlib.sha256(url.encode("utf-8")).hexdigest() + suffix


def temp_ui_dirs() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).iterdir() if p.name.startswith(reading_ui.TEMP_PREFIX)}


class ActualIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.cache = self.base / "cache"
        self.manifest = self.base / "sources.json"
        self.gif = self.base / "gif"
        patcher = mock.patch.multiple(
            reading, CACHE=self.cache, MANIFEST=self.manifest,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher2 = mock.patch.multiple(
            course_images, CACHE=self.cache, MANIFEST=self.manifest, GIF_DIR=self.gif,
        )
        patcher2.start()
        self.addCleanup(patcher2.stop)
        course_images._sources.cache_clear()
        self.addCleanup(course_images._sources.cache_clear)
        self.app = FastAPI()
        self.app.include_router(reading_ui.router)
        self.client = TestClient(self.app, base_url=BASE)
        self.addCleanup(self.client.close)

    def test_actual_index_check_all_15_reports_694_bindings_and_681_unique_urls_without_manifest(self):
        before = temp_ui_dirs()
        response = self.client.post("/api/course/reading/check", json={"lecture": "all"}, headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["schema"], "mlstudio.reading.check.v1")
        self.assertEqual(data["scope"], "all")
        self.assertEqual(len(data["lectures"]), 15)
        self.assertEqual(data["bindings_total"], 694)
        self.assertEqual(data["unique_urls_total"], 681)
        self.assertEqual(data["totals"]["bindings"], 694)
        self.assertEqual(data["manifest_state"], "missing")
        self.assertEqual(data["cache_state"], "missing")
        self.assertEqual(data["totals"]["verified"], 0)
        self.assertEqual(data["totals"]["conflict"], 0)
        # Even without sources.json, built-in local sources (reserve/Momentum) are reported available,
        # and the remainder is missing rather than declaring every image absent.
        self.assertGreater(data["totals"]["available"], 0)
        self.assertEqual(data["totals"]["available"], data["totals"]["local"])
        self.assertEqual(
            data["totals"]["available"] + data["totals"]["missing"],
            data["totals"]["bindings"],
        )
        self.assertEqual(sum(item["bindings"] for item in data["lectures"]), 694)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.manifest.exists())
        self.assertEqual(temp_ui_dirs(), before)

    def test_corrupt_zip_and_cache_file_are_not_verified_package(self):
        self.cache.mkdir()
        (self.cache / "L03.zip").write_bytes(b"PK\x03\x04not-a-package")
        trusted = reading._trusted_lecture_urls()
        target = self.cache / reading._expected_filename(trusted["L03"][0])
        target.write_bytes(b"PK\x03\x04this is not an image")
        response = self.client.post("/api/course/reading/check", json={"lecture": "L03"}, headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        item = data["lectures"][0]
        self.assertEqual(data["manifest_state"], "missing")
        self.assertEqual(data["totals"]["verified"], 0)
        self.assertEqual(item["verified"], 0)
        self.assertEqual(item["local"], 0)
        self.assertEqual(item["available"], 0)
        self.assertGreaterEqual(item["conflict"], 1)
        self.assertEqual(item["available"] + item["missing"] + item["conflict"], item["bindings"])
        # A minimal real image header without sources.json is only unverified local,
        # not a "verified" package.
        target.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        response = self.client.post("/api/course/reading/check", json={"lecture": "L03"}, headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        item = response.json()["lectures"][0]
        self.assertEqual(response.json()["manifest_state"], "missing")
        self.assertEqual((item["verified"], item["local"], item["conflict"]), (0, 1, 0))
        self.assertFalse(self.manifest.exists())

    def test_info_is_light_and_does_not_scan_trusted_notebooks(self):
        with mock.patch.object(reading, "_trusted_lecture_urls", side_effect=AssertionError("mass scan")):
            response = self.client.get("/api/course/reading/info")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["packages_count"], 15)
        self.assertEqual(data["index_bindings"], 694)
        self.assertFalse(data["archives_included"])
        self.assertFalse(data["network_downloads"])
        self.assertNotIn(str(self.base), json.dumps(data))


class SyntheticReadingUiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.cache = self.repo / "storage" / "course" / "images"
        self.manifest = self.repo / "storage" / "course" / "sources.json"
        self.index_path = self.repo / "tools" / "reading_packages.json"
        self.index_path.parent.mkdir(parents=True)
        self.github_index = self.repo / "tools" / "course_github.json"
        self.bundle = self.repo / "course-reserve" / "notebooks" / "msu-ai-course-bundled.zip"
        self.packages = self.base / "packages"
        self.packages.mkdir()
        self.logo_url = "https://edunet.kea.su/repo/EduNet-content/dev-2.3/msu_ai.png"
        self.lecture_urls: dict[str, list[str]] = {lecture: [] for lecture in reading.LECTURES}
        self.index_data = {"schema": 1, "lectures": {}}
        for lecture in reading.LECTURES:
            if lecture == "L01":
                self.lecture_urls[lecture] = [
                    lecture_url("L01", "first"), lecture_url("L01", "second"),
                ]
            else:
                self.lecture_urls[lecture] = [self.logo_url]
            if lecture not in ("L01", "L02"):
                raw = b"placeholder-" + lecture.encode()
                self.index_data["lectures"][lecture] = {
                    "bytes": len(raw), "sha256": digest(raw), "images": 1,
                }
        self.bundle.parent.mkdir(parents=True, exist_ok=True)
        patcher = mock.patch.multiple(
            reading, ROOT=self.repo, CACHE=self.cache, MANIFEST=self.manifest,
            INDEX=self.index_path, BUNDLE=self.bundle, GITHUB_INDEX=self.github_index,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher2 = mock.patch.multiple(
            course_images, CACHE=self.cache, MANIFEST=self.manifest,
            GIF_DIR=self.base / "gif",
        )
        patcher2.start()
        self.addCleanup(patcher2.stop)
        course_images._sources.cache_clear()
        self.addCleanup(course_images._sources.cache_clear)
        self.app = FastAPI()
        self.app.include_router(reading_ui.router)
        self.client = TestClient(self.app, base_url=BASE)
        self.addCleanup(self.client.close)
        self.l01_raw = self.add_package("L01", [
            (self.lecture_urls["L01"][0], png("l01-a")),
            (self.lecture_urls["L01"][1], png("l01-b")),
        ])
        self.l02_raw = self.add_package("L02", [
            (self.logo_url, png("logo")),
        ])
        self.write_trusted_bundle()

    def write_trusted_bundle(self):
        entries = []
        with zipfile.ZipFile(self.bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for number, lecture in enumerate(reading.LECTURES, 1):
                filename = f"{lecture}_Synthetic.ipynb"
                cells = [
                    {"cell_type": "markdown", "metadata": {}, "source": [f'<img src="{url}">\n']}
                    for url in dict.fromkeys(self.lecture_urls[lecture])
                ] or [{"cell_type": "markdown", "metadata": {}, "source": ["# Synthetic\n"]}]
                raw = json.dumps({
                    "cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
                }, ensure_ascii=False, indent=1).encode("utf-8")
                zf.writestr(filename, raw)
                branch = "dev-2.3" if number <= 8 else "dev-2.4"
                commit = PINNED[branch]
                entries.append({
                    "file": filename, "branch": branch, "commit": commit,
                    "url": f"https://raw.githubusercontent.com/msu-ai-course/msu-ai-lectures/{commit}/out/{filename}",
                    "original_sha256": digest(raw), "original_bytes": len(raw),
                    "final_sha256": digest(raw), "final_bytes": len(raw),
                    "cells": len(cells),
                })
        self.github_index.write_text(json.dumps({
            "schema": 1, "repository": "msu-ai-course/msu-ai-lectures",
            "source_dir": "out", "files": entries,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.index_path.write_text(json.dumps(self.index_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def add_package(self, lecture: str, items: list) -> bytes:
        sources = {}
        data = {}
        for url, blob in items:
            filename = expected_name(url)
            entry = {
                "file": filename, "sha256": digest(blob), "bytes": len(blob),
                "adapted": False, "cells": [1], "occurrences": 1,
                "page": 5, "reference": "https://example.org/ref",
                "source": f"source-{lecture}", "local_file": f"{lecture}/{filename}",
            }
            sources[url] = entry
            data[f"{lecture}/{filename}"] = blob
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr(f"{lecture}/illustrations.sources.json",
                            json.dumps(sources, ensure_ascii=False, indent=2).encode("utf-8"))
                for name, blob in data.items():
                    zf.writestr(name, blob)
        raw = buffer.getvalue()
        (self.packages / f"{lecture}.zip").write_bytes(raw)
        self.index_data["lectures"][lecture] = {
            "bytes": len(raw), "sha256": digest(raw), "images": len(sources),
        }
        return raw

    def upload(self, endpoint: str, files: list[bytes], *, headers=None, sizes=None):
        body = b"".join(files)
        h = {**HEADERS, "Content-Type": "application/octet-stream",
             "X-Reading-Sizes": json.dumps(sizes if sizes is not None else [len(f) for f in files])}
        if headers:
            h.update(headers)
        return self.client.post(endpoint, content=body, headers=h)

    def test_api_preview_install_repeat_conflict_and_temp_cleanup(self):
        before = temp_ui_dirs()
        # Preview does not write storage and matches archives by hash, regardless of names/order.
        response = self.upload("/api/course/reading/preview", [self.l02_raw, self.l01_raw])
        self.assertEqual(response.status_code, 200, response.text)
        preview = response.json()
        self.assertEqual(preview["schema"], "mlstudio.reading.preview.v1")
        self.assertEqual(preview["lectures"], ["L01", "L02"])
        self.assertEqual(preview["bindings"], 3)
        self.assertEqual(preview["new_images"], 3)
        self.assertEqual(preview["reused_images"], 0)
        self.assertEqual(preview["manifest_changed"], True)
        self.assertGreater(preview["new_bytes"], 0)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.manifest.exists())
        self.assertEqual(temp_ui_dirs(), before)

        # Confirm performs strict revalidation and installs only verified files.
        response = self.upload("/api/course/reading/install", [self.l02_raw, self.l01_raw])
        self.assertEqual(response.status_code, 200, response.text)
        installed = response.json()
        self.assertEqual(installed["created_images"], 3)
        self.assertEqual(installed["reused_images"], 0)
        self.assertTrue(installed["manifest_changed"])
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()), sorted({expected_name(u) for u in [
            self.lecture_urls["L01"][0], self.lecture_urls["L01"][1], self.logo_url,
        ]}))
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(set(saved), {self.lecture_urls["L01"][0], self.lecture_urls["L01"][1], self.logo_url})
        self.assertEqual(list(self.cache.rglob("*.zip")), [])
        self.assertEqual(temp_ui_dirs(), before)
        # Reading integration resolves installed images from cache.
        resolved = course_images.resolve(self.lecture_urls["L01"][0], "L01")
        self.assertEqual(resolved["kind"], "cache")
        self.assertTrue(Path(resolved["file"]).is_file())

        # Explicit check reports verified/local/missing/conflict for selected lecture and all 15.
        check = self.client.post("/api/course/reading/check", json={"lecture": "L01"}, headers=HEADERS)
        self.assertEqual(check.status_code, 200, check.text)
        data = check.json()
        self.assertEqual(data["lectures"][0]["lecture"], "L01")
        self.assertEqual(data["lectures"][0]["bindings"], 2)
        self.assertEqual((data["lectures"][0]["verified"], data["lectures"][0]["missing"]), (2, 0))
        self.assertEqual(data["bindings_total"], 16)  # synthetic index
        self.assertEqual(data["unique_urls_total"], 3)
        all_check = self.client.post("/api/course/reading/check", json={"lecture": "all"}, headers=HEADERS)
        self.assertEqual(all_check.status_code, 200, all_check.text)
        self.assertEqual(len(all_check.json()["lectures"]), 15)

        # Repeat preview/install is idempotent and does not overwrite anything.
        before_bytes = {p.name: p.read_bytes() for p in self.cache.iterdir()}
        manifest_before = self.manifest.read_bytes()
        repeat_preview = self.upload("/api/course/reading/preview", [self.l01_raw])
        self.assertEqual(repeat_preview.status_code, 200, repeat_preview.text)
        self.assertEqual(repeat_preview.json()["new_images"], 0)
        self.assertEqual(repeat_preview.json()["reused_images"], 2)
        self.assertFalse(repeat_preview.json()["manifest_changed"])
        repeat = self.upload("/api/course/reading/install", [self.l01_raw])
        self.assertEqual(repeat.status_code, 200, repeat.text)
        self.assertEqual(repeat.json()["created_images"], 0)
        self.assertEqual(repeat.json()["reused_images"], 2)
        self.assertEqual(manifest_before, self.manifest.read_bytes())
        self.assertEqual(before_bytes, {p.name: p.read_bytes() for p in self.cache.iterdir()})
        self.assertEqual(temp_ui_dirs(), before)

        # Local cache file without manifest is counted as available local, not as all-missing.
        manifest_backup = self.manifest.read_bytes()
        self.manifest.unlink()
        local_check = self.client.post("/api/course/reading/check", json={"lecture": "L01"}, headers=HEADERS)
        self.assertEqual(local_check.status_code, 200, local_check.text)
        item = local_check.json()["lectures"][0]
        self.assertEqual(local_check.json()["manifest_state"], "missing")
        self.assertEqual((item["verified"], item["local"], item["available"], item["missing"]), (0, 2, 2, 0))
        self.manifest.write_bytes(manifest_backup)

        # Wrong hash/size, extra bytes and header limit failures are rejected without writes/temp leftovers.
        corrupt = self.l01_raw[:-1] + bytes([self.l01_raw[-1] ^ 0xFF])
        response = self.upload("/api/course/reading/preview", [corrupt])
        self.assertEqual(response.status_code, 400)
        self.assertIn("не совпадает с доверенным индексом", response.json()["detail"])
        self.assertEqual(temp_ui_dirs(), before)
        response = self.upload("/api/course/reading/preview", [self.l01_raw], sizes=[len(self.l01_raw) + 100])
        self.assertEqual(response.status_code, 413)
        self.assertEqual(temp_ui_dirs(), before)
        response = self.upload("/api/course/reading/preview", [self.l02_raw, self.l02_raw])
        self.assertEqual(response.status_code, 400)
        self.assertIn("выбрана дважды", response.json()["detail"])
        self.assertEqual(temp_ui_dirs(), before)
        response = self.upload("/api/course/reading/preview", [self.l01_raw], sizes=[len(self.l01_raw) + 1])
        self.assertEqual(response.status_code, 413)
        self.assertEqual(temp_ui_dirs(), before)
        response = self.upload("/api/course/reading/preview", [self.l01_raw], sizes=[len(self.l01_raw)] * 16)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(temp_ui_dirs(), before)

        # Conflict with existing differing cache file: CLI conflict is reported, file untouched.
        conflict_name = expected_name(self.lecture_urls["L01"][1])
        conflict_path = self.cache / conflict_name
        conflict_path.write_bytes(b"user-own-file")
        # Remove L01 manifest entry only so preview sees a conflicting cache file without manifest entry.
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        del saved[self.lecture_urls["L01"][1]]
        self.manifest.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        response = self.upload("/api/course/reading/preview", [self.l01_raw])
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Конфликт", response.json()["detail"])
        self.assertEqual(conflict_path.read_bytes(), b"user-own-file")
        self.assertEqual(temp_ui_dirs(), before)

        # Auth, malformed request, lock and timeout paths are bounded and release the lock.
        self.assertEqual(self.client.post("/api/course/reading/check", json={"lecture": "L01"}).status_code, 403)
        self.assertEqual(self.client.post("/api/course/reading/check", json={"lecture": "L16"}, headers=HEADERS).status_code, 400)
        self.assertEqual(self.client.post("/api/course/reading/check", json={"lecture": "L01", "x": 1}, headers=HEADERS).status_code, 422)
        self.assertEqual(self.client.post("/api/course/reading/preview", content=b"x", headers=HEADERS).status_code, 400)
        if not reading_ui.LOCK.acquire(False):
            self.fail("lock unexpectedly held")
        try:
            busy = self.upload("/api/course/reading/preview", [self.l01_raw])
            self.assertEqual(busy.status_code, 409)
            busy_check = self.client.post("/api/course/reading/check", json={"lecture": "L01"}, headers=HEADERS)
            self.assertEqual(busy_check.status_code, 409)
        finally:
            reading_ui.LOCK.release()
        with mock.patch.object(reading_ui, "READING_TIMEOUT", 0.01), \
                mock.patch.object(reading_ui, "_check_payload", side_effect=lambda lecture: time.sleep(0.15) or {}):
            timeout = self.client.post("/api/course/reading/check", json={"lecture": "L01"}, headers=HEADERS)
        self.assertEqual(timeout.status_code, 504)
        # Deferred worker cleanup keeps the lock until the disk thread actually ends.
        deadline = time.monotonic() + 1.0
        while reading_ui.LOCK.locked() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(reading_ui.LOCK.locked())
        self.assertEqual(temp_ui_dirs(), before)

        # Timeout during upload processing also defers TEMP cleanup and LOCK release safely.
        # Use an async ASGI client so the event loop stays alive to observe the deferred cleanup.
        release = threading.Event()
        started = threading.Event()
        real_preview = reading.preview_package_paths

        def slow_preview(paths):
            started.set()
            release.wait(2)
            return real_preview(paths)

        async def timed_upload():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url=BASE) as client:
                raw = self.l01_raw
                headers = {
                    **HEADERS, "Content-Type": "application/octet-stream",
                    "X-Reading-Sizes": json.dumps([len(raw)]),
                }
                with mock.patch.object(reading, "preview_package_paths", side_effect=slow_preview), \
                        mock.patch.object(reading_ui, "READING_TIMEOUT", 0.05):
                    response = await client.post(
                        "/api/course/reading/preview", content=raw, headers=headers
                    )
                self.assertEqual(response.status_code, 504)
                self.assertTrue(started.is_set())
                self.assertTrue(reading_ui.LOCK.locked())
                # While the timed-out worker owns TEMP and LOCK, a new operation is rejected.
                busy = await client.post(
                    "/api/course/reading/check", json={"lecture": "L01"}, headers=HEADERS
                )
                self.assertEqual(busy.status_code, 409)
                release.set()
                deadline = time.monotonic() + 1.5
                while reading_ui.LOCK.locked() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                self.assertFalse(reading_ui.LOCK.locked())

        asyncio.run(timed_upload())
        self.assertEqual(temp_ui_dirs(), before)


if __name__ == "__main__":
    unittest.main()
