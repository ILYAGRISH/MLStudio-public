"""Isolated read-only tests for dataset availability reported by live_setup."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend import live_setup
from tools import download_airline, download_coco11, download_mnist


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


class DatasetSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "root"

    def file(self, relative: str, data: bytes = b"data") -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def sparse(self, relative: str, size: int) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(size)
        return path

    def write_json(self, relative: str, payload: object) -> Path:
        return self.file(relative, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def test_mnist_only_for_l05_l07_l12_with_all_four_exact_sizes(self):
        raw = self.root / "storage" / "datasets" / "mnist" / "raw"
        raw.mkdir(parents=True)
        for spec in download_mnist.FILES:
            with (raw / spec["name"]).open("wb") as handle:
                handle.truncate(spec["bytes"])
        self.assertEqual(live_setup.available_files(4, root=self.root), ["MNIST"])
        self.assertEqual(live_setup.available_files(6, root=self.root), ["MNIST"])
        self.assertEqual(live_setup.available_files(11, root=self.root), ["MNIST"])
        for index in range(15):
            if index not in (4, 6, 11):
                self.assertNotIn("MNIST", live_setup.available_files(index, root=self.root))

    def test_mnist_incomplete_wrong_size_empty_or_link_is_not_available(self):
        raw = self.root / "storage" / "datasets" / "mnist" / "raw"
        raw.mkdir(parents=True)
        specs = list(download_mnist.FILES)
        for spec in specs:
            with (raw / spec["name"]).open("wb") as handle:
                handle.truncate(spec["bytes"])
        missing = raw / specs[0]["name"]
        missing.unlink()
        self.assertEqual(live_setup.available_files(4, root=self.root), [])
        with missing.open("wb") as handle:
            handle.truncate(specs[0]["bytes"] - 1)
        self.assertEqual(live_setup.available_files(4, root=self.root), [])

        # A directory junction on the way to raw files is never followed.
        linked_root = Path(self.tmp.name) / "linked-mnist"
        outside = Path(self.tmp.name) / "outside-mnist"
        (outside / "raw").mkdir(parents=True)
        for spec in specs:
            with (outside / "raw" / spec["name"]).open("wb") as handle:
                handle.truncate(spec["bytes"])
        (linked_root / "storage" / "datasets").mkdir(parents=True)
        link = linked_root / "storage" / "datasets" / "mnist"
        try:
            make_junction(link, outside)
        except OSError:
            pass
        else:
            try:
                self.assertEqual(live_setup.available_files(4, root=linked_root), [])
            finally:
                if os.path.lexists(link):
                    os.rmdir(link)

    def test_california_housing_exact_nonempty_file_only_l03(self):
        self.file("storage/datasets/california_housing/raw/cal_housing_py3.pkz", b"zip")
        self.assertEqual(live_setup.available_files(2, root=self.root),
                         ["cal_housing_py3.pkz"])
        for index in range(15):
            if index != 2:
                self.assertNotIn("cal_housing_py3.pkz",
                                 live_setup.available_files(index, root=self.root))
        self.file("storage/datasets/california_housing/raw/cal_housing_py3.pkz", b"")
        self.assertEqual(live_setup.available_files(2, root=self.root), [])
        (self.root / "storage/datasets/california_housing/raw/cal_housing_py3.pkz").unlink()
        self.file("storage/datasets/california_housing/raw/cal_housing_py4.pkz", b"zip")
        self.assertEqual(live_setup.available_files(2, root=self.root), [])

    def test_california_housing_link_is_not_available(self):
        outside = Path(self.tmp.name) / "outside-california"
        (outside / "raw").mkdir(parents=True)
        (outside / "raw" / "cal_housing_py3.pkz").write_bytes(b"zip")
        base = (self.root / "storage" / "datasets")
        base.mkdir(parents=True)
        link = base / "california_housing"
        try:
            make_junction(link, outside)
        except OSError:
            self.skipTest("junction/symlink is not available")
        try:
            self.assertEqual(live_setup.available_files(2, root=self.root), [])
        finally:
            if os.path.lexists(link):
                os.rmdir(link)

    def test_airline_requires_valid_manifest_and_exact_small_file(self):
        payload = b"Month,Passengers\n1949-01,112\n" + b"#" * 40
        digest = sha(payload)
        with mock.patch.multiple(download_airline, SHA256=digest, BYTES=len(payload)):
            raw = self.file("storage/datasets/airline/raw/airline-passengers.csv", payload)
            manifest = download_airline._manifest("2026-12-29")
            self.write_json("storage/datasets/airline/source.json", manifest)
            self.assertEqual(live_setup.available_files(8, root=self.root),
                             ["airline-passengers.csv"])
            self.assertEqual(live_setup.lecture_setup(8, root=self.root)["files"],
                             ["airline-passengers.csv"])
            for index in range(15):
                if index != 8:
                    self.assertNotIn("airline-passengers.csv",
                                     live_setup.available_files(index, root=self.root))

            # Minimal manifest with confirmed URL, size and SHA is also enough.
            self.write_json("storage/datasets/airline/source.json", {
                "url": download_airline.MIRROR_URL,
                "sha256": digest,
                "source_bytes": len(payload),
            })
            self.assertEqual(live_setup.available_files(8, root=self.root),
                             ["airline-passengers.csv"])

            # No manifest: raw data alone is not reported (other agent's test).
            (self.root / "storage/datasets/airline/source.json").unlink()
            self.assertEqual(live_setup.available_files(8, root=self.root), [])

            self.write_json("storage/datasets/airline/source.json", manifest)
            raw.write_bytes(payload[:-1] + b"X")
            self.assertEqual(live_setup.available_files(8, root=self.root), [])
            raw.write_bytes(payload + b"X")
            self.assertEqual(live_setup.available_files(8, root=self.root), [])
            raw.unlink()
            self.assertEqual(live_setup.available_files(8, root=self.root), [])

    def test_airline_rejects_bad_manifest_fields_corruption_and_links(self):
        payload = b"airline-fixture-payload"
        digest = sha(payload)
        with mock.patch.multiple(download_airline, SHA256=digest, BYTES=len(payload)):
            self.file("storage/datasets/airline/raw/airline-passengers.csv", payload)
            base_manifest = download_airline._manifest("2026-12-29")
            bad_variants = [
                base_manifest | {"url": "https://evil.example/airline.csv"},
                base_manifest | {"lecture_url": "https://evil.example/lecture.csv"},
                base_manifest | {"sha256": "0" * 64},
                base_manifest | {"source_bytes": len(payload) + 1},
                base_manifest | {"files": []},
                base_manifest | {"files": [base_manifest["files"][0] | {"bytes": 1}]},
                base_manifest | {"files": [base_manifest["files"][0] | {"sha256": "0" * 64}]},
                base_manifest | {"files": [base_manifest["files"][0]
                                           | {"url": "https://evil.example/file.csv"}]},
                base_manifest | {"raw": "raw/other.csv"},
            ]
            for index, manifest in enumerate(bad_variants):
                with self.subTest(index=index):
                    self.write_json("storage/datasets/airline/source.json", manifest)
                    self.assertEqual(live_setup.available_files(8, root=self.root), [])

            manifest_path = self.root / "storage/datasets/airline/source.json"
            manifest_path.write_text("{broken", encoding="utf-8")
            self.assertEqual(live_setup.available_files(8, root=self.root), [])

            outside = Path(self.tmp.name) / "outside-airline.json"
            outside.write_text(json.dumps(base_manifest), encoding="utf-8")
            try:
                os.symlink(outside, manifest_path)
            except OSError:
                pass
            else:
                self.assertEqual(live_setup.available_files(8, root=self.root), [])

    def _coco_patches(self, photo_payload: bytes, annotation_payload: bytes):
        meta = {
            "name": "raw/000000435206.jpg",
            "bytes": len(photo_payload),
            "sha256": sha(photo_payload),
        }
        return mock.patch.multiple(
            download_coco11,
            PHOTO_FILES={435206: meta},
            JSON_SIZE=len(annotation_payload),
            JSON_SHA256=sha(annotation_payload),
        ), meta

    def _write_coco_fixture(self, photo_payload: bytes, annotation_payload: bytes,
                            manifest_override: dict | None = None):
        self.file("storage/datasets/coco11/raw/000000435206.jpg", photo_payload)
        self.file("storage/datasets/coco11/raw/instances_val2017.json", annotation_payload)
        manifest = {
            "downloaded": "2026-12-29",
            "url": download_coco11.ANNOTATION_ZIP_URL,
            "files": [
                download_coco11._photo_entry(435206),
                download_coco11._annotation_entry(),
            ],
        }
        if manifest_override:
            manifest = manifest | manifest_override
        self.write_json("storage/datasets/coco11/source.json", manifest)

    def test_coco_photo_and_annotation_only_for_l11(self):
        photo = b"fake-small-jpeg"
        annotation = b'{"images": []}'
        patcher, _ = self._coco_patches(photo, annotation)
        with patcher:
            self._write_coco_fixture(photo, annotation)
            expected = ["000000435206.jpg", "annotations/instances_val2017.json"]
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             sorted(expected))
            self.assertEqual(live_setup.lecture_setup(10, root=self.root)["files"],
                             sorted(expected))
            for index in range(15):
                if index != 10:
                    files = live_setup.available_files(index, root=self.root)
                    self.assertNotIn("000000435206.jpg", files)
                    self.assertNotIn("annotations/instances_val2017.json", files)

            # Only the requested photo is reported from raw, not another sample.
            self.file("storage/datasets/coco11/raw/000000060855.jpg", photo)
            manifest = json.loads(
                (self.root / "storage/datasets/coco11/source.json").read_text(encoding="utf-8")
            )
            manifest["files"].append({
                "name": "raw/000000060855.jpg",
                "bytes": len(photo),
                "sha256": sha(photo),
                "url": download_coco11._photo_url(60855),
            })
            self.write_json("storage/datasets/coco11/source.json", manifest)
            files = live_setup.available_files(10, root=self.root)
            self.assertIn("000000435206.jpg", files)
            self.assertNotIn("000000060855.jpg", files)

    def test_coco_missing_or_bad_manifest_and_corrupt_files(self):
        photo = b"fake-small-jpeg"
        annotation = b'{"images": []}'
        patcher, _ = self._coco_patches(photo, annotation)
        with patcher:
            self._write_coco_fixture(photo, annotation)
            manifest_path = self.root / "storage/datasets/coco11/source.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            manifest_path.unlink()
            self.assertEqual(live_setup.available_files(10, root=self.root), [])

            # Corrupt photo bytes (same length) hides the photo, not annotation.
            self._write_coco_fixture(b"X" * len(photo), annotation)
            self.file("storage/datasets/coco11/raw/instances_val2017.json", annotation)
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             ["annotations/instances_val2017.json"])

            # Truncated annotation hides annotation, photo remains available.
            self._write_coco_fixture(photo, annotation)
            self.file("storage/datasets/coco11/raw/instances_val2017.json",
                      annotation[:-1])
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             ["000000435206.jpg"])

            # Wrong source entries and URLs hide the affected file.
            bad_manifest = json.loads(json.dumps(manifest))
            bad_manifest["files"][0]["url"] = "https://evil.example/photo.jpg"
            self._write_coco_fixture(photo, annotation, bad_manifest)
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             ["annotations/instances_val2017.json"])
            bad_manifest = json.loads(json.dumps(manifest))
            bad_manifest["files"][1]["url"] = "https://evil.example/annotations.zip"
            self._write_coco_fixture(photo, annotation, bad_manifest)
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             ["000000435206.jpg"])
            bad_manifest = json.loads(json.dumps(manifest))
            bad_manifest["files"][0]["sha256"] = "0" * 64
            self._write_coco_fixture(photo, annotation, bad_manifest)
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             ["annotations/instances_val2017.json"])
            bad_manifest = json.loads(json.dumps(manifest))
            bad_manifest["url"] = "https://evil.example/source.zip"
            self._write_coco_fixture(photo, annotation, bad_manifest)
            self.assertEqual(live_setup.available_files(10, root=self.root), [])

    def test_coco_large_annotation_not_hashed_and_large_photo_rejected(self):
        photo = b"fake-small-jpeg"
        annotation_size = 3 * 1024 * 1024
        annotation = b'{"images": []}'
        patcher, _ = self._coco_patches(photo, annotation)
        with patcher, mock.patch.multiple(
            download_coco11,
            JSON_SIZE=annotation_size,
            JSON_SHA256="b" * 64,
            PHOTO_FILES={
                435206: {
                    "name": "raw/000000435206.jpg",
                    "bytes": live_setup._MAX_HASH_BYTES + 1,
                    "sha256": "a" * 64,
                }
            },
        ):
            self.sparse("storage/datasets/coco11/raw/instances_val2017.json",
                        annotation_size)
            self.sparse("storage/datasets/coco11/raw/000000435206.jpg",
                        live_setup._MAX_HASH_BYTES + 1)
            manifest = {
                "downloaded": "2026-12-29",
                "url": download_coco11.ANNOTATION_ZIP_URL,
                "files": [
                    download_coco11._photo_entry(435206),
                    download_coco11._annotation_entry(),
                ],
            }
            self.write_json("storage/datasets/coco11/source.json", manifest)
            # Annotation is accepted without reading its huge body; the huge
            # photo is rejected by the size cap before hashing.
            self.assertEqual(live_setup.available_files(10, root=self.root),
                             ["annotations/instances_val2017.json"])

    def test_coco_raw_links_are_not_followed(self):
        photo = b"fake-small-jpeg"
        annotation = b'{"images": []}'
        patcher, _ = self._coco_patches(photo, annotation)
        outside = Path(self.tmp.name) / "outside-coco"
        (outside / "raw").mkdir(parents=True)
        (outside / "raw" / "000000435206.jpg").write_bytes(photo)
        (outside / "raw" / "instances_val2017.json").write_bytes(annotation)
        with patcher:
            self.write_json("storage/datasets/coco11/source.json", {
                "downloaded": "2026-12-29",
                "url": download_coco11.ANNOTATION_ZIP_URL,
                "files": [
                    download_coco11._photo_entry(435206),
                    download_coco11._annotation_entry(),
                ],
            })
            dataset = self.root / "storage/datasets/coco11"
            dataset.mkdir(parents=True, exist_ok=True)
            link = dataset / "raw"
            try:
                make_junction(link, outside / "raw")
            except OSError:
                self.skipTest("junction/symlink is not available")
            try:
                self.assertEqual(live_setup.available_files(10, root=self.root), [])
            finally:
                if os.path.lexists(link):
                    os.rmdir(link)


if __name__ == "__main__":
    unittest.main()
