import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import course_images

ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = ROOT.parent / "MSU"
RESERVE = ROOT / "course-reserve" / "examples"
MANIFEST = RESERVE / "manifest.json"
URLS = {
    "L02": "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L02/out/learning_rate_optimal_value.png",
    "L06": "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L06/out/lenet_architecture.png",
    "L11": "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/semantic_mask2.png",
}
FILES = {
    "L02": "L02/learning_rate_optimal_value.png",
    "L06": "L06/lenet_architecture.png",
    "L11": "L11/semantic_mask2.png",
}
HASHES = {
    "L02": "567162cf19dd3d87e4e4f7b96a5d2556e03d8fd3b4daddac41acfd9244fd93ac",
    "L06": "85b1ce60ee98039a22bef6e21ce7b07c461305ebff5c9602ad3761d4f08437f8",
    "L11": "61306ccc6c04a37209a5584343cdfc4d03800fe269e3efa97bf11d2f79d03b59",
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

try:
    from fastapi.testclient import TestClient
    from backend import app as studio
except Exception:  # pragma: no cover - fastapi is optional for unit tests
    TestClient = None
    studio = None


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root):
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): (None if path.is_dir() else path.read_bytes())
        for path in sorted(root.rglob("*"))
    }


class DistributedReserveTests(unittest.TestCase):
    def test_manifest_and_files_match_pinned_constants(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
        entries = {
            entry["path"]: entry for entry in manifest["files"]
            if entry.get("format") == "file" and entry.get("path", "").endswith(".png")
        }
        self.assertEqual(set(course_images.RESERVE_IMAGES), set(URLS.values()))
        for lecture, url in URLS.items():
            relative, digest = course_images.RESERVE_IMAGES[url]
            self.assertEqual(relative, FILES[lecture])
            self.assertEqual(digest, HASHES[lecture])
            entry = entries[f"course-reserve/examples/{relative}"]
            self.assertEqual(entry["name"], Path(relative).name)
            self.assertEqual(entry["lecture"], lecture)
            if entry.get("project_url"):
                self.assertEqual(entry["project_url"], url)
            self.assertEqual(entry["sha256"], digest)
            path = RESERVE / relative
            blob = path.read_bytes()
            self.assertTrue(blob.startswith(PNG_SIGNATURE))
            self.assertEqual(len(blob), entry["bytes"])
            self.assertEqual(sha256(blob), digest)

    def test_original_notebooks_reference_exact_whitelisted_urls(self):
        notebooks = {
            "L02": "L02_Linear_models.ipynb",
            "L06": "L06_CNN.ipynb",
            "L11": "L11_Segmentation_Detection.ipynb",
        }
        for lecture, filename in notebooks.items():
            path = ORIGINALS / filename
            if not path.is_file():
                continue
            document = json.loads(path.read_text(encoding="utf8"))
            text = "\n".join("".join(cell.get("source", [])) for cell in document["cells"])
            found = set(course_images.IMAGE.findall(text))
            self.assertIn(URLS[lecture], found)
            for other_lecture, url in URLS.items():
                if other_lecture != lecture:
                    self.assertNotIn(url, found)


class ReserveFallbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "storage" / "course" / "images"
        self.cache.mkdir(parents=True)
        self.gif = self.root / "MSU" / "GIF"
        self.gif.mkdir(parents=True)
        self.reserve = self.root / "course-reserve" / "examples"
        for relative in FILES.values():
            target = self.reserve / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(RESERVE / relative, target)
        self.manifest = self.root / "storage" / "course" / "sources.json"
        self.manifest.write_text("{}", encoding="utf8")
        patcher = patch.multiple(
            course_images, CACHE=self.cache, GIF_DIR=self.gif, RESERVE=self.reserve, MANIFEST=self.manifest
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        course_images._sources.cache_clear()
        self.addCleanup(course_images._sources.cache_clear)
        if TestClient is not None:
            self.client = TestClient(studio.app)

    @patch.object(course_images, "urlopen", side_effect=AssertionError("unexpected network access"))
    def test_fallback_uses_only_exact_urls_is_read_only_and_keeps_source_links(self, _network):
        before = snapshot(self.root)
        for lecture, url in URLS.items():
            resolved = course_images.resolve(url, lecture, {})
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved["kind"], "reserve")
            self.assertEqual(resolved["format"], "PNG")
            self.assertEqual(resolved["file"], self.reserve / FILES[lecture])
            self.assertEqual(
                resolved["src"],
                f"/api/illustrations/reserve/{Path(FILES[lecture]).name}?v={HASHES[lecture][:16]}",
            )
            self.assertNotIn(str(self.root), resolved["src"])
            html = f'<img src ="{url}" width="600" alt="{lecture}">'
            links = {}
            localized = course_images.localize(html, lecture, links)
            self.assertIn(resolved["src"], localized)
            self.assertNotIn(url, localized)
            self.assertIn('width="600"', localized)
            self.assertIn(f'alt="{lecture}"', localized)
            self.assertEqual(links, {resolved["src"]: {"href": url, "page": None, "adapted": False}})
        self.assertEqual(snapshot(self.root), before)

    def test_foreign_urls_and_other_lecture_paths_are_not_resolved(self):
        foreign = [
            URLS["L02"].replace("dev-2.3/L02", "dev-2.4/L02"),
            URLS["L06"].replace("dev-2.3/L06", "dev-2.3/L02"),
            URLS["L11"].replace("dev-2.4/L11", "dev-2.3/L11"),
            URLS["L11"].replace("https://", "http://"),
            URLS["L06"] + "?download=1",
            URLS["L06"].replace("edunet.kea.su/repo", "example.org/repo"),
            "https://raw.githubusercontent.com/EPC-MSU/EduNet-content/"
            "61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db/L06/out/lenet_architecture.png",
            "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L02/out/../L06/out/lenet_architecture.png",
            "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L02/out/other.png",
        ]
        for url in foreign:
            self.assertIsNone(course_images.resolve(url, "L06", {}))
            html = f'<img src="{url}">'
            links = {}
            self.assertEqual(course_images.localize(html, "L06", links), html)
            self.assertEqual(links, {})

    def test_cache_and_override_have_priority_over_reserve(self):
        cached = self.cache / course_images.filename(URLS["L02"])
        cached.write_bytes((self.reserve / FILES["L11"]).read_bytes())
        resolved = course_images.resolve(URLS["L02"], "L02", {})
        self.assertEqual(resolved["kind"], "cache")
        self.assertEqual(resolved["file"], cached)
        self.assertEqual(resolved["src"], f"/api/illustrations/{cached.name}?v={cached.stat().st_mtime_ns}")
        self.assertNotIn("reserve", resolved["src"])

        override = self.gif / "L02" / "learning_rate_optimal_value.gif"
        override.parent.mkdir(parents=True)
        override.write_bytes(b"GIF89a" + b"\0" * 10)
        resolved = course_images.resolve(URLS["L02"], "L02", {})
        self.assertEqual(resolved["kind"], "override")
        self.assertEqual(resolved["file"], override)
        self.assertEqual(
            resolved["src"],
            f"/api/animations/L02/learning_rate_optimal_value.gif?v={override.stat().st_mtime_ns}",
        )

    def test_corrupt_missing_or_unlisted_reserve_file_is_ignored_and_refused(self):
        target = self.reserve / FILES["L06"]
        target.write_bytes((self.reserve / FILES["L11"]).read_bytes())
        self.assertIsNone(course_images.resolve(URLS["L06"], "L06", {}))
        html = f'<img src="{URLS["L06"]}">'
        self.assertEqual(course_images.localize(html, "L06", {}), html)
        secret = self.reserve / "secret.png"
        secret.write_bytes((self.reserve / FILES["L11"]).read_bytes())
        if TestClient is not None:
            self.assertEqual(self.client.get("/api/illustrations/reserve/lenet_architecture.png").status_code, 404)
            self.assertEqual(self.client.get("/api/illustrations/reserve/secret.png").status_code, 404)
            self.assertEqual(
                self.client.get("/api/illustrations/reserve/L06/lenet_architecture.png").status_code, 404
            )
            self.assertEqual(
                self.client.get("/api/illustrations/..%2Fcourse-reserve%2Fexamples%2FL11%2Fsemantic_mask2.png").status_code,
                404,
            )
        target.unlink()
        self.assertIsNone(course_images.resolve(URLS["L06"], "L06", {}))
        if TestClient is not None:
            self.assertEqual(self.client.get("/api/illustrations/reserve/lenet_architecture.png").status_code, 404)

    @unittest.skipIf(TestClient is None, "requires FastAPI")
    def test_endpoint_serves_verified_png_and_refuses_arbitrary_files(self):
        for lecture, url in URLS.items():
            resolved = course_images.resolve(url, lecture, {})
            response = self.client.get(resolved["src"])
            expected = (RESERVE / FILES[lecture]).read_bytes()
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/png")
            self.assertEqual(response.content, expected)
            self.assertTrue(response.content.startswith(PNG_SIGNATURE))
            self.assertEqual(sha256(response.content), HASHES[lecture])
        self.assertEqual(self.client.get("/api/illustrations/learning_rate_optimal_value.png").status_code, 404)
        self.assertEqual(self.client.get("/api/illustrations/reserve/unknown.png").status_code, 404)
        self.assertEqual(self.client.get("/api/illustrations/reserve/..%2F..%2Fsecret.png").status_code, 404)


if __name__ == "__main__":
    unittest.main()
