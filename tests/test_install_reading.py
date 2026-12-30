"""Офлайн-тесты установщика готовых ZIP для чтения (только синтетика в TEMP)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import course_images
from tools import install_reading as reading

MOMENTUM_URL = (
    "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.3/L07/"
    "problem_of_big_momentum_value.gif"
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expected_name(url: str) -> str:
    suffix = ".png" if url == MOMENTUM_URL else Path(urlsplit(url).path).suffix.lower()
    return hashlib.sha256(url.encode("utf-8")).hexdigest() + suffix


def lecture_url(lecture: str, name: str, extension: str = "png", version: str = "dev-2.3") -> str:
    return (
        f"https://edunet.kea.su/repo/EduNet-content/{version}/{lecture}/out/"
        f"{name}.{extension}"
    )


def image_bytes(extension: str, label: str) -> bytes:
    heads = {
        "png": b"\x89PNG\r\n\x1a\n",
        "jpg": b"\xff\xd8\xff",
        "jpeg": b"\xff\xd8\xff",
        "gif": b"GIF89a",
        "webp": b"RIFF\x00\x00\x00\x00WEBP",
    }
    return heads[extension] + label.encode("utf-8")


def make_entry(url: str, lecture: str, blob: bytes, **overrides) -> dict:
    defaults = {
        "file": expected_name(url),
        "sha256": digest(blob),
        "bytes": len(blob),
        "adapted": False,
        "cells": [1],
        "occurrences": 1,
        "page": 5,
        "reference": "https://example.org/reference",
        "source": f"source-{lecture}",
    }
    defaults["local_file"] = f"{lecture}/{defaults['file']}"
    omit = set(overrides.pop("omit", ()))
    defaults.update(overrides)
    return {key: value for key, value in defaults.items() if key not in omit}


def snapshot(root: Path):
    if not root.exists():
        return {}
    result = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            result[relative] = ("dir",)
        else:
            st = path.lstat()
            result[relative] = ("file", path.read_bytes(), st.st_mtime_ns)
    return result


PINNED = {
    "dev-2.3": "0cbec3f64bf0fbeb9729a09273f472142fdab8b8",
    "dev-2.4": "b6ae9f653ac49600d18a2a86de96f897103ddc6f",
}


def make_junction(link: Path, target: Path) -> None:
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, timeout=15,
        )
        if result.returncode != 0:
            output = (result.stderr or result.stdout or b"mklink /J failed")
            raise OSError(output.decode(errors="replace"))
    else:
        os.symlink(target, link, target_is_directory=True)


class InstallReadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mlstudio-reading-", dir=tempfile.gettempdir())
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.cache = self.repo / "storage" / "course" / "images"
        self.manifest = self.repo / "storage" / "course" / "sources.json"
        self.index_path = self.repo / "tools" / "reading_packages.json"
        self.index_path.parent.mkdir()
        self.github_index = self.repo / "tools" / "course_github.json"
        self.bundle = self.repo / "course-reserve" / "notebooks" / "msu-ai-course-bundled.zip"
        self.packages = self.base / "packages"
        self.packages.mkdir()
        self.index_data = {"schema": 1, "lectures": {}}
        self.notebook_urls = {lecture: [] for lecture in reading.LECTURES}
        patcher = mock.patch.multiple(
            reading, ROOT=self.repo, CACHE=self.cache, MANIFEST=self.manifest, INDEX=self.index_path,
            BUNDLE=self.bundle, GITHUB_INDEX=self.github_index,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write_trusted_bundle()

    def write_index(self):
        self.index_path.write_text(
            json.dumps(self.index_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def write_trusted_bundle(self):
        """Синтетический доверенный ZIP ноутбуков и course_github.json в TEMP."""
        entries = []
        self.bundle.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for number, lecture in enumerate(reading.LECTURES, 1):
                filename = f"{lecture}_Synthetic.ipynb"
                urls = list(dict.fromkeys(self.notebook_urls[lecture]))
                cells = [
                    {"cell_type": "markdown", "metadata": {}, "source": [f'<img src="{url}">\n']}
                    for url in urls
                ] or [{"cell_type": "markdown", "metadata": {}, "source": ["# Synthetic\n"]}]
                notebook = {
                    "cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
                }
                raw = json.dumps(notebook, ensure_ascii=False, indent=1).encode("utf-8")
                zf.writestr(filename, raw)
                branch = "dev-2.3" if number <= 8 else "dev-2.4"
                commit = PINNED[branch]
                entries.append({
                    "file": filename,
                    "branch": branch,
                    "commit": commit,
                    "url": f"https://raw.githubusercontent.com/msu-ai-course/msu-ai-lectures/{commit}/out/{filename}",
                    "original_sha256": digest(raw),
                    "original_bytes": len(raw),
                    "final_sha256": digest(raw),
                    "final_bytes": len(raw),
                    "cells": len(cells),
                })
        self.github_index.write_text(json.dumps({
            "schema": 1,
            "repository": "msu-ai-course/msu-ai-lectures",
            "source_dir": "out",
            "files": entries,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def run_cli(self, *args: str):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = reading.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def add_package(
        self, lecture: str, items: list, *, transform_sources=None, members_override=None,
        extra_members=None, append_members=None, skip=(), compression=zipfile.ZIP_STORED,
        images_override=None, spec_update=None, write_index=True,
    ) -> bytes:
        sources = {}
        blobs = {}
        for item in items:
            url, blob, *rest = item
            entry = make_entry(url, lecture, blob, **(rest[0] if rest else {}))
            sources[url] = entry
            blobs[entry["file"]] = blob
        manifest_value = sources
        if transform_sources is not None:
            manifest_value = transform_sources(sources)
        if isinstance(manifest_value, bytes):
            manifest_bytes = manifest_value
        else:
            manifest_bytes = json.dumps(manifest_value, ensure_ascii=False, indent=2).encode("utf-8")
        members = {f"{lecture}/{filename}": blob for filename, blob in blobs.items()}
        if members_override is not None:
            members.update(members_override)
        for name in skip:
            members.pop(name, None)
        if extra_members:
            members.update(extra_members)
        buffer = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(buffer, "w", compression=compression) as zf:
                zf.writestr(f"{lecture}/illustrations.sources.json", manifest_bytes)
                for name, blob in members.items():
                    zf.writestr(name, blob)
                for name, blob in append_members or []:
                    zf.writestr(name, blob)
        raw = buffer.getvalue()
        (self.packages / f"{lecture}.zip").write_bytes(raw)
        spec = {
            "bytes": len(raw),
            "sha256": digest(raw),
            "images": len(sources) if images_override is None else images_override,
        }
        if spec_update:
            spec.update(spec_update)
        self.index_data["lectures"][lecture] = spec
        if write_index:
            self.write_index()
        for url in sources:
            if url not in self.notebook_urls[lecture]:
                self.notebook_urls[lecture].append(url)
        self.write_trusted_bundle()
        return raw

    def simple_package(self, lecture: str, count: int = 1, *, version: str = "dev-2.3"):
        items = []
        for index in range(count):
            url = lecture_url(lecture, f"picture_{index}", version=version)
            items.append((url, image_bytes("png", f"{lecture}-{index}")))
        return [url for url, _, *_ in items], self.add_package(lecture, items)

    def clear_work(self):
        shutil.rmtree(self.packages, ignore_errors=True)
        self.packages.mkdir()
        shutil.rmtree(self.repo / "storage", ignore_errors=True)
        self.index_data = {"schema": 1, "lectures": {}}
        self.notebook_urls = {lecture: [] for lecture in reading.LECTURES}
        self.write_index()
        self.write_trusted_bundle()

    def test_preview_checks_all_zips_without_writes_or_network(self):
        self.simple_package("L01")
        self.simple_package("L02")
        before = snapshot(self.base)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            code, out, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "L02"
            )
        self.assertEqual(code, 0, err)
        self.assertIn("файлы не изменены", out)
        self.assertIn("--install", out)
        self.assertFalse((self.repo / "storage").exists())
        self.assertEqual(snapshot(self.base), before)

    def test_install_happy_path_provenance_and_course_images(self):
        png = image_bytes("png", "png")
        jpg = image_bytes("jpg", "jpg")
        jpeg = image_bytes("jpeg", "jpeg")
        webp = image_bytes("webp", "webp")
        gif = image_bytes("gif", "gif")
        momentum = image_bytes("png", "momentum")
        l01_urls = [lecture_url("L01", name, ext) for name, ext in (
            ("a", "png"), ("b", "jpg"), ("c", "jpeg"), ("d", "webp"), ("e", "gif"),
        )]
        items = [
            (l01_urls[0], png, {"page": 7, "reference": "https://example.org/l01", "adapted": True}),
            (l01_urls[1], jpg), (l01_urls[2], jpeg), (l01_urls[3], webp), (l01_urls[4], gif),
        ]
        self.add_package("L01", items)
        self.add_package("L07", [(MOMENTUM_URL, momentum, {
            "cells": [310], "page": 71, "reference": "https://distill.pub/2017/momentum/",
            "source": "L7 PDF", "resolution_kind": "momentum",
        })])
        with mock.patch.object(zipfile.ZipFile, "extractall", side_effect=AssertionError("extractall")):
            with mock.patch.object(zipfile.ZipFile, "extract", side_effect=AssertionError("extract")):
                code, out, err = self.run_cli(
                    "--from-dir", str(self.packages), "--lectures", "L01", "L07", "--install"
                )
        self.assertEqual(code, 0, err)
        self.assertIn("sources.json: обновлён", out)
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(set(saved), set(l01_urls) | {MOMENTUM_URL})
        self.assertEqual(saved[l01_urls[0]]["page"], 7)
        self.assertEqual(saved[l01_urls[0]]["reference"], "https://example.org/l01")
        self.assertTrue(saved[l01_urls[0]]["adapted"])
        for url, blob in zip(l01_urls, [png, jpg, jpeg, webp, gif]):
            filename = expected_name(url)
            self.assertEqual((self.cache / filename).read_bytes(), blob)
            self.assertEqual(saved[url]["sha256"], digest(blob))
            self.assertEqual(saved[url]["file"], filename)
        momentum_name = expected_name(MOMENTUM_URL)
        self.assertTrue(momentum_name.endswith(".png"))
        self.assertEqual((self.cache / momentum_name).read_bytes(), momentum)
        self.assertFalse((self.cache / (Path(momentum_name).stem + ".gif")).exists())

        # Совместимость с backend.course_images.resolve/localize.
        with mock.patch.multiple(
            course_images, CACHE=self.cache, MANIFEST=self.manifest,
            GIF_DIR=self.base / "no-gif", RESERVE=self.base / "no-reserve",
        ):
            course_images._sources.cache_clear()
            self.addCleanup(course_images._sources.cache_clear)
            resolved = course_images.resolve(l01_urls[0], "L01")
            self.assertEqual(resolved["kind"], "cache")
            self.assertEqual(resolved["file"], self.cache / expected_name(l01_urls[0]))
            self.assertEqual(resolved["info"]["page"], 7)
            self.assertTrue(resolved["info"]["adapted"])
            html = f'<img src="{l01_urls[0]}" width="600">'
            links = {}
            localized = course_images.localize(html, "L01", links)
            self.assertNotIn(l01_urls[0], localized)
            self.assertIn(resolved["src"], localized)
            self.assertEqual(
                links[resolved["src"]],
                {"href": "https://example.org/l01", "page": 7, "adapted": True},
            )
            mom = course_images.resolve(MOMENTUM_URL, "L07")
            self.assertEqual(mom["kind"], "momentum")
            self.assertEqual(mom["format"], "Интерактив")
            self.assertEqual(mom["info"]["reference"], "https://distill.pub/2017/momentum/")

    def test_duplicate_logos_keep_common_fields_and_repeat_is_idempotent(self):
        logo_url = "https://edunet.kea.su/repo/EduNet-content/dev-2.3/msu_ai.png"
        logo = image_bytes("png", "logo")
        l01_png = image_bytes("png", "l01")
        l02_png = image_bytes("png", "l02")
        self.add_package("L01", [
            (logo_url, logo, {"cells": [0], "occurrences": 1, "source": "L1 PDF",
                              "xref": 1, "user_note": "keep-L01"}),
            (lecture_url("L01", "only"), l01_png),
        ])
        self.add_package("L02", [
            (logo_url, logo, {"cells": [0], "occurrences": 1, "source": "L2 PDF",
                              "xref": 119, "user_note": "other-L02"}),
            (lecture_url("L02", "only"), l02_png),
        ])
        code, out, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "L02", "--install"
        )
        self.assertEqual(code, 0, err)
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(len(saved), 3)
        merged = saved[logo_url]
        for key in ("cells", "occurrences", "local_file"):
            self.assertNotIn(key, merged)
        # Пользовательские сведения уже сохранённой записи не заменяются.
        self.assertEqual(merged["source"], "L1 PDF")
        self.assertEqual(merged["xref"], 1)
        self.assertEqual(merged["user_note"], "keep-L01")
        self.assertEqual(merged["file"], expected_name(logo_url))
        self.assertEqual(merged["sha256"], digest(logo))
        self.assertEqual(merged["bytes"], len(logo))
        self.assertEqual(merged["page"], 5)
        self.assertEqual(merged["reference"], "https://example.org/reference")
        self.assertFalse(merged["adapted"])
        code, _, err = self.run_cli("--check", "--lectures", "L01", "L02")
        self.assertEqual(code, 0, err)
        self.assertEqual(
            [p.name for p in self.cache.iterdir() if p.name == expected_name(logo_url)],
            [expected_name(logo_url)],
        )

        before = snapshot(self.repo)
        code, out, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "L02", "--install"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("без изменений", out)
        self.assertEqual(snapshot(self.repo), before)
        self.assertFalse(list(self.repo.rglob(".reading-*")))

    def test_existing_image_reused_and_existing_source_not_replaced(self):
        url = lecture_url("L01", "existing")
        blob = image_bytes("png", "existing")
        self.cache.mkdir(parents=True)
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        image_path = self.cache / expected_name(url)
        image_path.write_bytes(blob)
        existed = {url: {
            "file": expected_name(url),
            "sha256": digest(blob),
            "source": "уже сохранённый источник",
            "custom": 42,
        }}
        self.manifest.write_text(json.dumps(existed, ensure_ascii=False, indent=2), encoding="utf-8")
        self.add_package("L01", [(url, blob, {"page": 9, "adapted": True, "source": "новый PDF"})])
        old_mtime = image_path.stat().st_mtime_ns
        code, out, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "--install"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(image_path.stat().st_mtime_ns, old_mtime)
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        entry = saved[url]
        self.assertEqual(entry["source"], "уже сохранённый источник")
        self.assertEqual(entry["custom"], 42)
        self.assertEqual(entry["page"], 9)
        self.assertTrue(entry["adapted"])
        self.assertNotIn("local_file", entry)
        self.assertNotIn("cells", entry)

    def test_conflict_with_existing_image_writes_nothing(self):
        url = lecture_url("L01", "conflict")
        blob = image_bytes("png", "new")
        self.cache.mkdir(parents=True)
        (self.cache / expected_name(url)).write_bytes(b"other bytes")
        before = snapshot(self.base)
        self.add_package("L01", [(url, blob)])
        before = snapshot(self.base)
        code, out, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "--install"
        )
        self.assertEqual(code, 2)
        self.assertIn("Конфликт", err)
        self.assertEqual(snapshot(self.base), before)
        self.assertFalse(self.manifest.exists())

    def test_conflict_with_saved_sources_and_invalid_sources_not_overwritten(self):
        url = lecture_url("L01", "manifest-conflict")
        blob = image_bytes("png", "manifest")
        self.add_package("L01", [(url, blob)])
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text(json.dumps({url: {
            "file": expected_name(url), "sha256": "0" * 64, "bytes": len(blob),
        }}), encoding="utf-8")
        before = snapshot(self.repo)
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "--install"
        )
        self.assertEqual(code, 2)
        self.assertIn("Конфликт", err)
        self.assertEqual(snapshot(self.repo), before)
        for bad in (b"{not json", b"[]", b'{"x": 1}'):
            self.clear_work()
            self.add_package("L01", [(url, blob)])
            self.manifest.parent.mkdir(parents=True, exist_ok=True)
            self.manifest.write_bytes(bad)
            before = snapshot(self.repo)
            code, _, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
            self.assertEqual(code, 2)
            self.assertIn("не будет изменён", err)
            self.assertEqual(snapshot(self.repo), before)

    def test_all_selected_packages_verified_before_any_write(self):
        self.add_package("L01", [
            (lecture_url("L01", "ok"), image_bytes("png", "ok")),
        ])
        l02_url = lecture_url("L02", "bad")
        blob = image_bytes("png", "good")
        self.add_package("L02", [(l02_url, blob)], members_override={
            f"L02/{expected_name(l02_url)}": b"tampered",
        })
        before = snapshot(self.base)
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "L02", "--install"
        )
        self.assertEqual(code, 2)
        self.assertIn("SHA-256", err)
        self.assertEqual(snapshot(self.base), before)
        self.assertFalse((self.repo / "storage").exists())

    def test_package_sha_size_members_and_index_image_count_are_strict(self):
        url = lecture_url("L01", "one")
        blob = image_bytes("png", "one")

        def case(setup):
            self.clear_work()
            setup()
            before = snapshot(self.base)
            code, _, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
            self.assertEqual(code, 2, err)
            self.assertEqual(snapshot(self.base), before)
            self.assertFalse((self.repo / "storage").exists())

        def bad_zip_sha():
            self.add_package("L01", [(url, blob)], spec_update={"sha256": "0" * 64})
        case(bad_zip_sha)

        def bad_zip_size():
            self.add_package("L01", [(url, blob)], spec_update={"bytes": 1})
        case(bad_zip_size)

        def bad_images_count():
            self.add_package("L01", [(url, blob)], images_override=2)
        case(bad_images_count)

        def missing_member():
            self.add_package("L01", [(url, blob)], skip={f"L01/{expected_name(url)}"})
        case(missing_member)

        def extra_member():
            self.add_package("L01", [(url, blob)], extra_members={"L01/extra.png": b"x"})
        case(extra_member)

        def traversal_member():
            self.add_package("L01", [(url, blob)], extra_members={"L01/../evil.txt": b"x"})
        case(traversal_member)

        def deflated_zip():
            self.add_package("L01", [(url, blob)], compression=zipfile.ZIP_DEFLATED)
        case(deflated_zip)

        def duplicate_member():
            self.add_package("L01", [(url, blob)], append_members=[(f"L01/{expected_name(url)}", blob)])
        case(duplicate_member)

        def directory_member():
            self.add_package("L01", [(url, blob)], extra_members={"L01/dir/": b""})
        case(directory_member)

    def test_package_provenance_url_format_and_momentum_name_are_strict(self):
        blob = image_bytes("png", "x")
        valid_url = lecture_url("L01", "ok")

        def reject(items, **kwargs):
            self.clear_work()
            self.add_package("L01", items, **kwargs)
            before = snapshot(self.base)
            code, _, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
            self.assertEqual(code, 2, err)
            self.assertEqual(snapshot(self.base), before)
            self.assertFalse((self.repo / "storage").exists())

        reject([("http://edunet.kea.su/repo/EduNet-content/dev-2.3/L01/out/x.png", blob)])
        reject([("https://example.org/x.png", blob)])
        reject([(valid_url + "?download=1", blob)])
        reject([("https://edunet.kea.su/repo/EduNet-content/dev-2.3/L01/out/../x.png", blob)])
        reject([(valid_url, blob, {"local_file": f"L02/{expected_name(valid_url)}"})])
        reject([(valid_url, blob, {"adapted": "yes"})])
        reject([(valid_url, blob, {"file": "x.png"})])
        reject([(valid_url, blob, {"bytes": len(blob) + 1})])
        reject([(valid_url, blob, {"omit": ("adapted",)})])
        reject([(MOMENTUM_URL, blob, {
            "file": hashlib.sha256(MOMENTUM_URL.encode()).hexdigest() + ".gif",
        })])

    def test_course_images_format_allows_double_slash_in_edunet_path(self):
        url = "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L09/out//vectorization_example.png"
        blob = image_bytes("png", "double-slash")
        self.add_package("L09", [(url, blob)])
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L09", "--install"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual((self.cache / expected_name(url)).read_bytes(), blob)
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(saved[url]["file"], expected_name(url))

    def test_missing_or_invalid_index_and_argument_errors(self):
        self.simple_package("L01")
        self.index_path.unlink()
        before = snapshot(self.base)
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "--install"
        )
        self.assertEqual(code, 2)
        self.assertIn("индекс", err.lower())
        self.assertEqual(snapshot(self.base), before)

        bad_indexes = [
            {"schema": 2, "lectures": {}},
            {"schema": 1, "lectures": {}},
            {"schema": 1, "lectures": {"L16": {"bytes": 1, "sha256": "0" * 64, "images": 1}}},
            {"schema": 1, "lectures": {"L01": {"bytes": 0, "sha256": "0" * 64, "images": 1}}},
            {"schema": 1, "lectures": {"L01": {"bytes": 1, "sha256": "abc", "images": 1}}},
        ]
        for bad in bad_indexes:
            self.index_path.write_text(json.dumps(bad), encoding="utf-8")
            before = snapshot(self.base)
            code, _, _ = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
            self.assertEqual(code, 2, bad)
            self.assertEqual(snapshot(self.base), before)

        self.clear_work()
        self.add_package("L01", [
            (lecture_url("L01", "one"), image_bytes("png", "one")),
        ])
        for args in (
            ("--from-dir", str(self.packages)),
            ("--from-dir", str(self.packages), "--lectures", "L16"),
            ("--from-dir", str(self.packages), "--lectures", "L01", "--all"),
            ("--from-dir", str(self.packages), "--lectures", "L01", "--check"),
            ("--from-dir", str(self.packages), "--lectures", "L01", "--install", "--check"),
            ("--check", "--install"),
            ("--all",),
        ):
            code, _, _ = self.run_cli(*args)
            self.assertEqual(code, 2, args)
        self.assertFalse((self.repo / "storage").exists())

        # --all требует все L01–L15 в индексе.
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--all", "--install"
        )
        self.assertEqual(code, 2)
        self.assertIn("отсутствуют", err)

    def test_rollback_keeps_foreign_replaced_file_and_removes_own(self):
        urls = [lecture_url("L01", name) for name in ("one", "two")]
        self.add_package("L01", [
            (urls[0], image_bytes("png", "one")),
            (urls[1], image_bytes("jpg", "two")),
        ])
        existing_url = "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L09/out/x.png"
        existing = {existing_url: {
            "file": expected_name(existing_url),
            "sha256": "1" * 64,
            "source": "existing",
        }}
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text(json.dumps(existing), encoding="utf-8")
        before_manifest = self.manifest.read_bytes()
        foreign_path = self.cache / expected_name(urls[0])
        own_path = self.cache / expected_name(urls[1])

        def fail_manifest(*_args):
            foreign_path.write_bytes(b"foreign replacement")
            raise OSError("disk full")

        with mock.patch.object(reading, "_atomic_write_manifest", side_effect=fail_manifest):
            code, _, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
        self.assertEqual(code, 2)
        self.assertIn("откатаны", err)
        self.assertEqual(self.manifest.read_bytes(), before_manifest)
        self.assertEqual(foreign_path.read_bytes(), b"foreign replacement")
        self.assertFalse(own_path.exists())
        self.assertFalse(list(self.repo.rglob(".reading-*")))

    def test_check_mode_detects_state_and_never_repairs(self):
        urls, _ = self.simple_package("L01", count=2)
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "--install"
        )
        self.assertEqual(code, 0, err)
        code, out, err = self.run_cli("--check", "--lectures", "L01")
        self.assertEqual(code, 0, err)
        self.assertIn("2", out)
        code, out, err = self.run_cli("--check")
        self.assertEqual(code, 0, err)
        self.assertIn("полнота лекций не проверялась", out)

        image = self.cache / expected_name(urls[0])
        original = image.read_bytes()
        image.write_bytes(b"corrupted")
        code, _, err = self.run_cli("--check", "--lectures", "L01")
        self.assertEqual(code, 2)
        self.assertEqual(image.read_bytes(), b"corrupted")
        image.write_bytes(original)
        image.unlink()
        code, _, err = self.run_cli("--check")
        self.assertEqual(code, 2)
        self.assertFalse(image.exists())

        image.write_bytes(original)
        self.manifest.write_text("{broken", encoding="utf-8")
        before = snapshot(self.repo)
        code, _, err = self.run_cli("--check")
        self.assertEqual(code, 2)
        self.assertEqual(snapshot(self.repo), before)
        self.assertEqual(self.manifest.read_text(encoding="utf-8"), "{broken")

    def test_check_selected_exact_records_and_isolated_other_lecture(self):
        common = [lecture_url("L01", f"common_{index}") for index in range(4)]
        unique1 = lecture_url("L01", "unique_one")
        unique2 = lecture_url("L02", "unique_two")
        l01_items = [(url, image_bytes("png", f"common-{index}"), {"cells": [0]})
                     for index, url in enumerate(common)]
        l01_items.append((unique1, image_bytes("png", "unique-one")))
        l02_items = [(url, image_bytes("png", f"common-{index}"),
                      {"cells": [1], "occurrences": 2})
                     for index, url in enumerate(common)]
        l02_items.append((unique2, image_bytes("png", "unique-two")))
        self.add_package("L01", l01_items)
        self.add_package("L02", l02_items)
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "L02", "--install"
        )
        self.assertEqual(code, 0, err)
        saved = json.loads(self.manifest.read_text(encoding="utf-8"))
        for url in common:
            self.assertNotIn("local_file", saved[url])
        self.assertEqual(self.run_cli("--check", "--lectures", "L01", "L02")[0], 0)

        # Пропала одна запись при множестве общих записей.
        reduced = dict(saved)
        del reduced[common[1]]
        self.manifest.write_text(json.dumps(reduced, ensure_ascii=False), encoding="utf-8")
        code, _, err = self.run_cli("--check", "--lectures", "L01")
        self.assertEqual(code, 2)
        self.assertIn(common[1], err)
        self.assertEqual(self.run_cli("--check", "--lectures", "L02")[0], 2)
        self.manifest.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")

        # Посторонняя запись без local_file и без файла не помогает и не мешает L01.
        ghost = lecture_url("L03", "ghost")
        polluted = dict(saved)
        polluted[ghost] = {
            "file": expected_name(ghost), "sha256": "a" * 64, "bytes": 7,
        }
        self.manifest.write_text(json.dumps(polluted, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(self.run_cli("--check", "--lectures", "L01")[0], 0)
        self.assertEqual(self.run_cli("--check")[0], 2)

        # Пропажа файла в L02 не ломает точную проверку L01.
        (self.cache / expected_name(unique2)).unlink()
        self.assertEqual(self.run_cli("--check", "--lectures", "L01")[0], 0)
        code, _, err = self.run_cli("--check", "--lectures", "L02")
        self.assertEqual(code, 2)
        self.assertIn("L02", err)

        # Сверка images доверенного индекса с числом URL из ноутбука.
        self.index_data["lectures"]["L01"]["images"] += 1
        self.write_index()
        code, _, err = self.run_cli("--check", "--lectures", "L01")
        self.assertEqual(code, 2)
        self.assertIn("images", err)

    def test_from_dir_junction_and_oserror_are_clean_errors(self):
        self.simple_package("L01")
        link = self.base / "linked-packages"
        try:
            make_junction(link, self.packages)
        except (OSError, subprocess.SubprocessError) as exc:
            self.skipTest(f"junction/symlink недоступен: {exc}")
        before = snapshot(self.repo)
        try:
            code, _, err = self.run_cli(
                "--from-dir", str(link), "--lectures", "L01", "--install"
            )
            self.assertEqual(code, 2)
            self.assertIn("junction", err.lower())
            self.assertEqual(snapshot(self.repo), before)
        finally:
            try:
                link.rmdir()
            except OSError:
                pass
        with mock.patch.object(reading, "_check_installed", side_effect=OSError("disk failure")):
            code, out, err = self.run_cli("--check")
        self.assertEqual(code, 2)
        self.assertIn("Ошибка:", err)
        self.assertIn("disk failure", err)
        self.assertNotIn("Traceback", err)
        self.assertNotIn("Traceback", out)

    def test_package_size_checked_before_any_zip_read(self):
        self.add_package("L01", [
            (lecture_url("L01", "guarded"), image_bytes("png", "guarded")),
        ])
        self.index_data["lectures"]["L01"]["bytes"] -= 1
        self.write_index()
        before = snapshot(self.base)
        real_open = Path.open

        def guarded(path, *args, **kwargs):
            if path == self.packages / "L01.zip":
                raise AssertionError("ZIP открыт до проверки размера")
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", guarded):
            code, _, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
        self.assertEqual(code, 2)
        self.assertIn("размер", err.lower())
        self.assertEqual(snapshot(self.base), before)

    def test_abbreviated_install_flag_rejected_before_data_access(self):
        before = snapshot(self.base)
        for flag in ("--i", "--ins"):
            with self.subTest(flag=flag):
                stderr = io.StringIO()
                with mock.patch.object(reading, "_run", side_effect=AssertionError("data access")), \
                     mock.patch.object(reading, "_load_index", side_effect=AssertionError("data access")), \
                     mock.patch.object(reading, "_check_installed", side_effect=AssertionError("data access")), \
                     contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        reading.main([flag])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(flag, stderr.getvalue())
        self.assertEqual(snapshot(self.base), before)

    def test_reparse_junction_target_is_rejected_without_outside_writes(self):
        outside = self.base / "outside"
        outside.mkdir()
        link = self.repo / "storage"
        try:
            make_junction(link, outside)
        except (OSError, subprocess.SubprocessError) as exc:
            self.skipTest(f"junction/symlink недоступен: {exc}")
        self.simple_package("L01")
        before_outside = snapshot(outside)
        try:
            code, _, err = self.run_cli(
                "--from-dir", str(self.packages), "--lectures", "L01", "--install"
            )
            self.assertEqual(code, 2)
            self.assertIn("junction", err.lower())
            self.assertEqual(snapshot(outside), before_outside)
            self.assertFalse((self.repo / "storage" / "course").exists())
        finally:
            try:
                link.rmdir()
            except OSError:
                pass

    def test_check_package_zip_reparse_is_rejected(self):
        self.simple_package("L01")
        zip_path = self.packages / "L01.zip"
        real_zip = self.packages / "real.zip"
        zip_path.rename(real_zip)
        try:
            os.symlink(real_zip, zip_path)
        except OSError as exc:
            self.skipTest(f"символическая ссылка недоступна: {exc}")
        code, _, err = self.run_cli(
            "--from-dir", str(self.packages), "--lectures", "L01", "--install"
        )
        self.assertEqual(code, 2)
        self.assertIn("ссылк", err.lower())
        self.assertFalse((self.repo / "storage").exists())


if __name__ == "__main__":
    unittest.main()
