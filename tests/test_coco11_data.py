import hashlib
import json
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from tools import download_coco11 as coco


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _raw_deflate(payload):
    compressor = zlib.compressobj(wbits=-15)
    return compressor.compress(payload) + compressor.flush()


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        if size is None or size < 0:
            return self.payload
        return self.payload[:size]


class Coco11DataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.root = self.base / "coco11"
        self.weights = self.base / "weights" / coco.WEIGHTS.name

    def _configure_fakes(self):
        self.photos = {
            sample: {
                "name": f"raw/{sample:012d}.jpg",
                "bytes": len(b"jpeg:" + str(sample).encode()),
                "sha256": _sha(b"jpeg:" + str(sample).encode()),
            }
            for sample in coco.SAMPLES
        }
        self.annotation = {
            "info": {"description": "fake COCO"},
            "licenses": [
                {
                    "id": 1,
                    "name": "Attribution-NonCommercial-ShareAlike License",
                    "url": "http://creativecommons.org/licenses/by-nc-sa/2.0/",
                },
                {
                    "id": 2,
                    "name": "Attribution-NonCommercial License",
                    "url": "http://creativecommons.org/licenses/by-nc/2.0/",
                },
            ],
            "images": [
                {
                    "id": sample,
                    "file_name": f"{sample:012d}.jpg",
                    "width": 640,
                    "height": 480,
                    "license": 1 if sample == 60855 else 2,
                }
                for sample in coco.SAMPLES
            ],
            "annotations": [
                {"id": index, "image_id": sample}
                for index, sample in enumerate(coco.SAMPLES, 1)
            ],
            "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
        }
        self.json_payload = (
            json.dumps(self.annotation, ensure_ascii=False) + "\n"
        ).encode("utf8")
        self.compressed = _raw_deflate(self.json_payload)
        self.weights_payload = b"fake-weights"
        self.start = 1000
        self.end = self.start + len(self.compressed) - 1
        patcher = mock.patch.multiple(
            coco,
            PHOTO_FILES=self.photos,
            JSON_SIZE=len(self.json_payload),
            JSON_SHA256=_sha(self.json_payload),
            RANGE_START=self.start,
            RANGE_END=self.end,
            WEIGHTS_SIZE=len(self.weights_payload),
            WEIGHTS_SHA256=_sha(self.weights_payload),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _network(self, *, range_payload=None, fallback_payload=None,
                 archive_error=None):
        calls = []
        range_payload = self.compressed if range_payload is None else range_payload
        fallback_payload = (
            self.json_payload if fallback_payload is None else fallback_payload
        )

        def opener(request, timeout=60):
            url = request.full_url
            calls.append((url, request.get_header("Range")))
            if url == coco.ANNOTATION_ZIP_URL:
                if archive_error is not None:
                    raise archive_error
                self.assertEqual(
                    request.get_header("Range"),
                    f"bytes={self.start}-{self.end}",
                )
                return FakeResponse(range_payload)
            if url == coco.ANNOTATION_FALLBACK_URL:
                return FakeResponse(fallback_payload)
            if url == coco.WEIGHTS_URL:
                return FakeResponse(self.weights_payload)
            if url.startswith(coco.PHOTO_BASE_URL):
                sample = int(Path(url).stem)
                return FakeResponse(b"jpeg:" + str(sample).encode())
            raise AssertionError(f"unexpected URL {url}")

        return calls, opener

    def _seed_local_files(self):
        raw = self.root / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        for meta in self.photos.values():
            (self.root / meta["name"]).write_bytes(
                b"jpeg:" + str(int(Path(meta["name"]).stem)).encode()
            )
        (self.root / coco.JSON_NAME).write_bytes(self.json_payload)
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights.write_bytes(self.weights_payload)

    @mock.patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network access"))
    def test_missing_offline_or_bad_local_copy_never_triggers_fetch(self, _):
        with self.assertRaises(ValueError):
            coco.ensure_dataset(self.root, offline=True, weights_path=self.weights)
        target = self.root / coco.PHOTO_FILES[448263]["name"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            coco.ensure_dataset(self.root, weights_path=self.weights)
        self.assertEqual(target.read_bytes(), b"bad")
        self.assertFalse((self.root / "source.json").exists())
        self.assertFalse(self.weights.exists())

    @mock.patch("urllib.request.urlopen")
    def test_incomplete_download_is_not_published(self, opener):
        opener.return_value = FakeResponse(b"PK")
        with self.assertRaises(ValueError):
            coco.ensure_dataset(self.root, weights_path=self.weights)
        self.assertEqual(opener.call_count, 1)
        self.assertFalse((self.root / coco.PHOTO_FILES[448263]["name"]).exists())
        self.assertFalse((self.root / "source.json").exists())
        self.assertFalse(self.weights.exists())

    def test_range_download_manifest_roundtrip_reuse_and_offline(self):
        self._configure_fakes()
        calls, opener = self._network()
        with mock.patch("urllib.request.urlopen", side_effect=opener):
            manifest = coco.ensure_dataset(self.root, weights_path=self.weights)

        self.assertEqual(
            [url for url, _ in calls].count(coco.ANNOTATION_ZIP_URL), 1
        )
        self.assertEqual(
            (self.root / coco.JSON_NAME).read_bytes(), self.json_payload
        )
        self.assertEqual(self.weights.read_bytes(), self.weights_payload)
        for sample, meta in self.photos.items():
            self.assertEqual(
                (self.root / meta["name"]).read_bytes(),
                b"jpeg:" + str(sample).encode(),
            )
            self.assertTrue(
                any(url == coco._photo_url(sample) for url, _ in calls)
            )

        source = self.root / "source.json"
        saved = json.loads(source.read_text(encoding="utf8"))
        self.assertEqual(saved, manifest)
        self.assertEqual(saved["title"], coco.TITLE)
        self.assertEqual(saved["source"], coco.SOURCE)
        self.assertEqual(saved["homepage"], coco.HOMEPAGE)
        self.assertEqual(saved["downloaded"], manifest["downloaded"])
        self.assertEqual(saved["samples"], list(coco.SAMPLES))
        self.assertEqual(saved["licenses"], self.annotation["licenses"])
        self.assertEqual(
            [item["name"] for item in saved["files"]],
            [self.photos[sample]["name"] for sample in coco.SAMPLES]
            + [coco.JSON_NAME],
        )
        annotation_entry = saved["files"][-1]
        self.assertEqual(annotation_entry["sha256"], _sha(self.json_payload))
        self.assertEqual(annotation_entry["bytes"], len(self.json_payload))
        self.assertEqual(annotation_entry["url"], coco.ANNOTATION_ZIP_URL)
        self.assertEqual(
            annotation_entry["fallback_url"], coco.ANNOTATION_FALLBACK_URL
        )
        self.assertEqual(
            annotation_entry["archive_range"],
            f"bytes={self.start}-{self.end}",
        )
        photo_entry = saved["files"][0]
        self.assertEqual(photo_entry["license"]["id"], 2)
        self.assertEqual(
            photo_entry["license"]["url"],
            self.annotation["licenses"][1]["url"],
        )
        self.assertNotIn(
            "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
            [item["name"] for item in saved["files"]],
        )
        self.assertEqual(saved["weights"]["sha256"], _sha(self.weights_payload))
        self.assertEqual(
            saved["weights"]["bytes"], len(self.weights_payload)
        )
        self.assertEqual(saved["weights"]["url"], coco.WEIGHTS_URL)
        self.assertEqual(
            saved["weights"]["path"],
            "storage/weights/" + coco.WEIGHTS.name,
        )

        text_before = source.read_text(encoding="utf8")
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("unexpected network access"),
        ):
            coco.ensure_dataset(self.root, offline=True, weights_path=self.weights)
            coco.ensure_dataset(
                self.root, offline=True, photos_only=True,
                weights_path=self.weights,
            )
            reused = coco.ensure_dataset(self.root, weights_path=self.weights)
        self.assertEqual(reused, saved)
        self.assertEqual(source.read_text(encoding="utf8"), text_before)

        payload = json.loads(text_before)
        payload["weights"]["sha256"] = "0" * 64
        source.write_text(json.dumps(payload), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "source.json"):
            coco.ensure_dataset(self.root, offline=True, weights_path=self.weights)

    def test_huggingface_fallback_requires_matching_sha(self):
        self._configure_fakes()
        self._seed_local_files()
        (self.root / coco.JSON_NAME).unlink()
        calls, opener = self._network(archive_error=OSError("range blocked"))
        with mock.patch("urllib.request.urlopen", side_effect=opener):
            manifest = coco.ensure_dataset(self.root, weights_path=self.weights)
        self.assertEqual(
            [url for url, _ in calls],
            [coco.ANNOTATION_ZIP_URL, coco.ANNOTATION_FALLBACK_URL],
        )
        self.assertEqual(
            (self.root / coco.JSON_NAME).read_bytes(), self.json_payload
        )
        self.assertEqual(manifest["files"][-1]["sha256"], _sha(self.json_payload))

        target = self.root / coco.JSON_NAME
        target.unlink()
        (self.root / "source.json").unlink()
        calls, opener = self._network(
            archive_error=OSError("range blocked"),
            fallback_payload=b"wrong",
        )
        with mock.patch("urllib.request.urlopen", side_effect=opener):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                coco.ensure_dataset(self.root, weights_path=self.weights)
        self.assertEqual(
            [url for url, _ in calls],
            [coco.ANNOTATION_ZIP_URL, coco.ANNOTATION_FALLBACK_URL],
        )
        self.assertFalse(target.exists())
        self.assertFalse((self.root / "source.json").exists())

    def test_photos_only_skips_annotation_and_weights(self):
        self._configure_fakes()
        calls, opener = self._network()
        with mock.patch("urllib.request.urlopen", side_effect=opener):
            manifest = coco.ensure_dataset(
                self.root, photos_only=True, weights_path=self.weights
            )
        self.assertEqual(
            sorted(url for url, _ in calls),
            sorted(coco._photo_url(sample) for sample in coco.SAMPLES),
        )
        for meta in self.photos.values():
            self.assertTrue((self.root / meta["name"]).is_file())
        self.assertFalse((self.root / coco.JSON_NAME).exists())
        self.assertFalse(self.weights.exists())
        saved = json.loads(
            (self.root / "source.json").read_text(encoding="utf8")
        )
        self.assertEqual(saved, manifest)
        self.assertEqual(
            [item["name"] for item in saved["files"]],
            [self.photos[sample]["name"] for sample in coco.SAMPLES],
        )
        self.assertNotIn("weights", saved)
        self.assertNotIn("licenses", saved)
        self.assertEqual(saved["homepage"], coco.HOMEPAGE)

        text_before = (self.root / "source.json").read_text(encoding="utf8")
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("unexpected network access"),
        ):
            coco.ensure_dataset(
                self.root, offline=True, photos_only=True,
                weights_path=self.weights,
            )
            coco.ensure_dataset(
                self.root, photos_only=True, weights_path=self.weights
            )
            with self.assertRaises(ValueError):
                coco.ensure_dataset(
                    self.root, offline=True, weights_path=self.weights
                )
        self.assertEqual(
            (self.root / "source.json").read_text(encoding="utf8"),
            text_before,
        )

    @unittest.skipUnless(
        (coco.DATASET_DIR / coco.JSON_NAME).is_file()
        and all(
            (coco.DATASET_DIR / meta["name"]).is_file()
            for meta in coco.PHOTO_FILES.values()
        )
        and coco.WEIGHTS.is_file()
        and (coco.DATASET_DIR / "source.json").is_file(),
        "COCO11 ещё не подготовлен",
    )
    @mock.patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network access"))
    def test_real_local_dataset_offline_integrity(self, _):
        tracked = [
            coco.DATASET_DIR / coco.JSON_NAME,
            coco.WEIGHTS,
            coco.DATASET_DIR / "source.json",
            *(coco.DATASET_DIR / meta["name"] for meta in coco.PHOTO_FILES.values()),
        ]
        before = {
            path: (path.stat().st_size, path.stat().st_mtime_ns)
            for path in tracked
        }
        manifest = coco.ensure_dataset(coco.DATASET_DIR, offline=True)
        coco.ensure_dataset(coco.DATASET_DIR, offline=True, photos_only=True)
        after = {
            path: (path.stat().st_size, path.stat().st_mtime_ns)
            for path in tracked
        }
        self.assertEqual(before, after)

        annotation = json.loads(
            (coco.DATASET_DIR / coco.JSON_NAME).read_text(encoding="utf8")
        )
        self.assertEqual(manifest["title"], coco.TITLE)
        self.assertEqual(manifest["source"], coco.SOURCE)
        self.assertEqual(manifest["homepage"], coco.HOMEPAGE)
        self.assertEqual(manifest["licenses"], annotation["licenses"])
        self.assertEqual(manifest["samples"], list(coco.SAMPLES))
        names = [item["name"] for item in manifest["files"]]
        self.assertEqual(
            names,
            [coco.PHOTO_FILES[s]["name"] for s in coco.SAMPLES]
            + [coco.JSON_NAME],
        )
        for item in manifest["files"]:
            self.assertTrue((coco.DATASET_DIR / item["name"]).is_file())
            self.assertEqual(
                (coco.DATASET_DIR / item["name"]).stat().st_size, item["bytes"]
            )
            if item["name"] != coco.JSON_NAME:
                self.assertTrue(item["url"].startswith(coco.PHOTO_BASE_URL))
                self.assertIn("license", item)
                self.assertTrue(item["license"]["url"])
        self.assertEqual(
            manifest["files"][-1]["sha256"],
            "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
        )
        self.assertEqual(manifest["weights"]["sha256"], coco.WEIGHTS_SHA256)
        self.assertEqual(manifest["weights"]["bytes"], coco.WEIGHTS_SIZE)
        self.assertEqual(manifest["weights"]["url"], coco.WEIGHTS_URL)
        self.assertNotIn(
            coco.WEIGHTS.name, [item["name"] for item in manifest["files"]]
        )
