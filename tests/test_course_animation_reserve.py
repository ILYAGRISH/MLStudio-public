"""Regression tests for the lightweight offline animation reserve and L07 Momentum."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from backend import course_images, material_images

ROOT = Path(__file__).resolve().parents[1]
ANIMATIONS = ROOT / "course-reserve" / "animations"
MANIFEST = ANIMATIONS / "manifest.json"
EXAMPLES_MANIFEST = ROOT / "course-reserve" / "examples" / "manifest.json"
EXPECTED_EXAMPLE_NAMES = {
    "wine_quality.zip", "learning_rate_optimal_value.png", "lenet_architecture.png",
    "2layer-mlstudio.pt", "2layer-mlstudio.json", "semantic_mask2.png",
}
MOMENTUM_URL = (
    "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.3/L07/"
    "problem_of_big_momentum_value.gif"
)
EXPECTED = [
    ("L09", "character_by_character_generation_example.gif",
     "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L09/character_by_character_generation_example.gif",
     "72a08650a4365fdb319a76a578c24834b684531afb124a049df1cd5cc299f092", 150418, 7, (760, 430)),
    ("L11", "interpolation_1d.gif",
     "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/interpolation_1d.gif",
     "c65f5d47dc06b02f6b131b842986d8e0c26ef9b0dbef531cf1550f51b394c706", 141737, 64, (1080, 278)),
    ("L11", "interpolation_2d.gif",
     "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/interpolation_2d.gif",
     "351d9c21f842705a61e424e01423a1da6163ff2cbfd5079d07f10bbdc8f2a058", 164309, 64, (800, 400)),
    ("L11", "bicubic.gif",
     "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/bicubic.gif",
     "296f85cdb6507c829176220f77bd7dce375837166806d02caa3366bde873cb76", 190809, 64, (800, 620)),
    ("L11", "naive_way_object_detection_multiple_object.gif",
     "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/naive_way_object_detection_multiple_object.gif",
     "a13d28c30b87f49c696671aff3a03ab3310708117fe5e411ffa412401de9229e", 191194, 45, (900, 390)),
    ("L12", "sigma_decreasing_progress.gif",
     "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L12/out/sigma_decreasing_progress.gif",
     "2317d5f7a7372335004668eb8d474e65157a24fa3277751b9a5e9fc2c2980de8", 211984, 60, (610, 590)),
    ("L13", "gan_training_process.gif",
     "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L13/gan_training_process.gif",
     "b7c2cfad83a68370dd072113f5e9813d0f632bc2f6cd3c821bf89e1b076b67a8", 673401, 100, (1000, 560)),
]
URLS = {name: url for _, name, url, *_ in EXPECTED}
BY_URL = {url: (lecture, name, sha, size, frames, dims) for lecture, name, url, sha, size, frames, dims in EXPECTED}

try:
    from fastapi.testclient import TestClient
    from backend import app as studio
except Exception:  # pragma: no cover
    TestClient = None
    studio = None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot(root: Path):
    if not root.exists():
        return {}
    return {
        p.relative_to(root).as_posix(): (None if p.is_dir() else p.read_bytes())
        for p in sorted(root.rglob("*"))
    }


class AnimationReserveManifestTests(unittest.TestCase):
    def test_old_examples_manifest_is_unchanged_and_new_reserve_is_separate(self):
        old = json.loads(EXAMPLES_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(len(old["files"]), 6)
        self.assertEqual({row["name"] for row in old["files"]}, EXPECTED_EXAMPLE_NAMES)
        self.assertEqual(len(course_images.RESERVE_IMAGES), 3)
        self.assertTrue((ANIMATIONS / "manifest.json").is_file())
        names = sorted(p.name for p in ANIMATIONS.iterdir())
        self.assertEqual(names, sorted({"manifest.json", "L09", "L11", "L12", "L13"}))
        for lecture, name, *_ in EXPECTED:
            self.assertTrue((ANIMATIONS / lecture / name).is_file())

    def test_manifest_matches_files_hashes_frames_and_whitelist(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "mlstudio.course-reserve.animations.v1")
        self.assertEqual(manifest["summary"]["animations_total"], 8)
        self.assertEqual(manifest["summary"]["gif_files"], 7)
        self.assertEqual(manifest["summary"]["interactive"], 1)
        self.assertLess(manifest["summary"]["total_gif_bytes"], 2 * 1024 * 1024)
        rows = manifest["files"]
        self.assertEqual(len(rows), 7)
        self.assertEqual(set(course_images.RESERVE_ANIMATIONS), {url for _, _, url, *_ in EXPECTED})
        self.assertEqual(len(course_images.RESERVE_ANIMATIONS), 7)
        for row in rows:
            lecture, name, url, digest, size, frames, dims = next(
                item for item in EXPECTED if item[1] == row["name"]
            )
            self.assertEqual(row["lecture"], lecture)
            self.assertEqual(row["url"], url)
            self.assertEqual(row["path"], f"course-reserve/animations/{lecture}/{name}")
            self.assertEqual(row["sha256"], digest)
            self.assertEqual(row["bytes"], size)
            self.assertEqual(row["frames"], frames)
            self.assertEqual((row["width"], row["height"]), dims)
            self.assertTrue(row["adapted"])
            self.assertTrue(row["not_author_original"])
            self.assertEqual(row["rights_basis"], "own_generated_no_third_party_pixels")
            self.assertTrue(row["attribution"])
            path = ANIMATIONS / lecture / name
            blob = path.read_bytes()
            self.assertEqual(sha256(blob), digest)
            self.assertEqual(len(blob), size)
            with Image.open(io.BytesIO(blob)) as image:
                self.assertEqual(image.format, "GIF")
                self.assertEqual(image.size, dims)
                self.assertEqual(image.n_frames, frames)
                self.assertGreater(image.n_frames, 1)
            rel, constant_sha, constant_size, constant_lecture, meta = course_images.RESERVE_ANIMATIONS[url]
            self.assertEqual((rel, constant_sha, constant_size, constant_lecture),
                             (f"{lecture}/{name}", digest, size, lecture))
            self.assertTrue(meta["adapted"])
            self.assertTrue(meta["source"].startswith("ML Studio"))
        interactive = manifest["interactive"]
        self.assertEqual(interactive["url"], MOMENTUM_URL)
        self.assertEqual(interactive["component"], "frontend/src/Momentum.tsx")
        self.assertEqual(interactive["reference"], "https://distill.pub/2017/momentum/")
        self.assertIsNone(interactive["file"])
        self.assertEqual(interactive["bytes"], 0)
        self.assertIsNone(interactive["sha256"])
        self.assertIn("karpathy", rows[0]["reference"].lower())
        self.assertIn("самостоятельная", rows[0]["attribution"])
        self.assertIn("собственная", rows[0]["attribution"].lower())


class AnimationReserveFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mlstudio-anim-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / "storage" / "course" / "images"
        self.cache.mkdir(parents=True)
        self.gif = self.root / "MSU" / "GIF"
        self.gif.mkdir(parents=True)
        self.manifest = self.root / "storage" / "course" / "sources.json"
        self.reserve = self.root / "course-reserve" / "examples"
        self.reserve.mkdir(parents=True)
        patcher = patch.multiple(
            course_images,
            CACHE=self.cache,
            GIF_DIR=self.gif,
            RESERVE=self.reserve,
            MANIFEST=self.manifest,
            ANIMATIONS=ANIMATIONS,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        course_images._sources.cache_clear()
        self.addCleanup(course_images._sources.cache_clear)
        self.client = TestClient(studio.app) if TestClient is not None else None

    def test_all_seven_resolve_localize_http_frames_and_registry(self):
        before = snapshot(self.root)
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected_frames = {row["name"]: row["frames"] for row in manifest["files"]}
        for lecture, name, url, digest, size, frames, dims in EXPECTED:
            resolved = course_images.resolve(url, lecture, {})
            self.assertIsNotNone(resolved, (lecture, name))
            self.assertEqual(resolved["kind"], "reserve_animation")
            self.assertEqual(resolved["format"], "GIF")
            self.assertEqual(resolved["file"], ANIMATIONS / lecture / name)
            self.assertTrue(resolved["info"]["adapted"])
            self.assertEqual(resolved["src"], f"/api/animations/reserve/{lecture}/{name}?v={digest[:16]}")
            self.assertNotIn(str(self.root), resolved["src"])
            html = f'<img src ="{url}" width="600" alt="{lecture}">'
            links = {}
            localized = course_images.localize(html, lecture, links)
            self.assertIn(resolved["src"], localized)
            self.assertNotIn(url, localized)
            self.assertIn('width="600"', localized)
            self.assertIn(f'alt="{lecture}"', localized)
            self.assertEqual(links[resolved["src"]]["page"], None)
            self.assertTrue(links[resolved["src"]]["adapted"])
            self.assertTrue(links[resolved["src"]]["href"].startswith(("https://", "http://")))
            # gallery / material_images registry
            idx = {"L09": 8, "L11": 10, "L12": 11, "L13": 12}[lecture]
            rec = material_images.record(url, [{"lecture": idx, "chapter": 0, "href": "#course/0/0/1"}])
            self.assertTrue(rec["local"])
            self.assertEqual(rec["format"], "GIF")
            self.assertTrue(rec["adapted"])
            self.assertIn("Собственная анимация ML Studio", rec["note"])
            self.assertIn("не авторский", rec["note"])
            self.assertTrue(any(link["href"].startswith(("https://", "http://")) for link in rec["links"]))
            if self.client is not None:
                response = self.client.get(resolved["src"])
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], "image/gif")
                self.assertEqual(sha256(response.content), digest)
                self.assertEqual(len(response.content), size)
                with Image.open(io.BytesIO(response.content)) as image:
                    self.assertEqual(image.format, "GIF")
                    self.assertEqual(image.size, dims)
                    self.assertEqual(image.n_frames, frames)
                    self.assertEqual(image.n_frames, expected_frames[name])
                    self.assertGreater(image.n_frames, 1)
        self.assertEqual(snapshot(self.root), before)

    def test_momentum_uses_existing_component_without_cache_png_or_404(self):
        resolved = course_images.resolve(MOMENTUM_URL, "L07", {})
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["kind"], "momentum")
        self.assertEqual(resolved["format"], "Интерактив")
        self.assertIsNone(resolved["file"])
        self.assertEqual(resolved["src"], "/api/momentum?demo=momentum")
        self.assertTrue(resolved["src"].endswith("?demo=momentum"))
        self.assertEqual(resolved["info"]["reference"], "https://distill.pub/2017/momentum/")
        self.assertTrue(resolved["info"]["adapted"])
        html = f'<img src="{MOMENTUM_URL}" width="700" alt="Momentum">'
        links = {}
        localized = course_images.localize(html, "L07", links)
        self.assertNotIn(MOMENTUM_URL, localized)
        self.assertIn(resolved["src"], localized)
        self.assertEqual(links[resolved["src"]], {
            "href": "https://distill.pub/2017/momentum/",
            "page": None,
            "adapted": True,
        })
        rec = material_images.record(MOMENTUM_URL, [{"lecture": 6, "chapter": 0, "href": "#course/0/0/1"}])
        self.assertTrue(rec["local"])
        self.assertEqual(rec["format"], "Интерактив")
        self.assertTrue(rec["adapted"])
        self.assertIn("Интерактивная демонстрация ML Studio", rec["note"])
        self.assertTrue(any(link["href"] == "https://distill.pub/2017/momentum/" for link in rec["links"]))
        if self.client is not None:
            response = self.client.get(resolved["src"])
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/svg+xml")
            self.assertIn(b"<svg", response.content)
            self.assertNotEqual(response.status_code, 404)

    def test_momentum_cache_png_keeps_existing_behavior_and_override_wins(self):
        name = course_images.filename(MOMENTUM_URL)
        png = self.cache / (Path(name).stem + ".png")
        png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"cache-png")
        resolved = course_images.resolve(MOMENTUM_URL, "L07", {})
        self.assertEqual(resolved["kind"], "momentum")
        self.assertEqual(resolved["file"], png)
        self.assertEqual(resolved["src"], f"/api/illustrations/{png.name}?demo=momentum")
        override = self.gif / "L07" / Path(MOMENTUM_URL).name
        override.parent.mkdir(parents=True, exist_ok=True)
        override.write_bytes(b"GIF89a" + b"override")
        resolved = course_images.resolve(MOMENTUM_URL, "L07", {})
        self.assertEqual(resolved["kind"], "override")
        self.assertEqual(resolved["file"], override)
        self.assertIn("/api/animations/L07/", resolved["src"])

    def test_priority_override_then_cache_then_reserve_animation(self):
        lecture, name, url, *_ = EXPECTED[0]
        self.assertEqual(course_images.resolve(url, lecture, {})["kind"], "reserve_animation")
        cached = self.cache / course_images.filename(url)
        cached.write_bytes((ANIMATIONS / lecture / name).read_bytes())
        resolved = course_images.resolve(url, lecture, {})
        self.assertEqual(resolved["kind"], "cache")
        self.assertEqual(resolved["file"], cached)
        self.assertNotIn("/reserve/", resolved["src"])
        override = self.gif / lecture / name
        override.parent.mkdir(parents=True, exist_ok=True)
        override.write_bytes(b"GIF89a" + b"user")
        resolved = course_images.resolve(url, lecture, {})
        self.assertEqual(resolved["kind"], "override")
        self.assertEqual(resolved["file"], override)
        self.assertIn("/api/animations/L09/character_by_character_generation_example.gif", resolved["src"])

    def test_corrupt_missing_or_unlisted_animation_is_refused_and_paths_are_strict(self):
        with tempfile.TemporaryDirectory(prefix="mlstudio-anim-corrupt-") as td:
            copy_dir = Path(td) / "animations"
            shutil.copytree(ANIMATIONS, copy_dir)
            with patch.object(course_images, "ANIMATIONS", copy_dir):
                lecture, name, url, *_ = EXPECTED[1]
                target = copy_dir / lecture / name
                target.write_bytes(b"GIF89a" + b"corrupt")
                self.assertIsNone(course_images.resolve(url, lecture, {}))
                self.assertIsNone(course_images.reserve_animation_bytes(lecture, name))
                if self.client is not None:
                    self.assertEqual(self.client.get(f"/api/animations/reserve/{lecture}/{name}").status_code, 404)
                target.unlink()
                self.assertIsNone(course_images.resolve(url, lecture, {}))
                self.assertIsNone(course_images.reserve_animation_bytes(lecture, name))
                secret = copy_dir / lecture / "secret.gif"
                secret.write_bytes((ANIMATIONS / EXPECTED[0][0] / EXPECTED[0][1]).read_bytes())
                self.assertIsNone(course_images.reserve_animation_bytes(lecture, "secret.gif"))
                self.assertIsNone(course_images.resolve(URLS[EXPECTED[0][1]].replace("L09/character_by_character_generation_example", "L09/secret"), lecture, {}))
        self.assertIsNone(course_images.reserve_animation_bytes("L11", "../L09/character_by_character_generation_example.gif"))
        self.assertIsNone(course_images.reserve_animation_bytes("L11", "interpolation_1d.gif/extra"))
        if self.client is not None:
            for path in [
                "/api/animations/reserve/L02/interpolation_1d.gif",
                "/api/animations/reserve/L11/unknown.gif",
                "/api/animations/reserve/L11/%2E%2E%2FL09%2Fcharacter_by_character_generation_example.gif",
                "/api/animations/reserve/L11/interpolation_1d.gif/extra",
                "/api/animations/reserve/..%2F..%2Fsecret.gif",
                "/api/illustrations/reserve/secret.png",
            ]:
                self.assertEqual(self.client.get(path).status_code, 404, path)
            self.assertEqual(self.client.get("/api/momentum?demo=momentum").status_code, 200)


if __name__ == "__main__":
    unittest.main()
