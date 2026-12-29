import dataclasses
import hashlib
import io
import json
import os
import shlex
import socket
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

from tools import live_assets

ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = ROOT.parent / "MSU"


def forbidden(*args, **kwargs):
    raise AssertionError("unexpected network access")


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class FakeResponse:
    def __init__(self, payload: bytes, url: str, status: int = 200, headers=None):
        self.payload = payload
        self.url = url
        self.status = status
        self.headers = {} if headers is None else headers
        self.offset = 0
        self.closed = False

    def geturl(self):
        return self.url

    def read(self, size=-1):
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
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def __call__(self, request, timeout=60):
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        if self.response is not None:
            return self.response
        return FakeResponse(b"unexpected", request.full_url)


def snapshot(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            result[path.relative_to(root).as_posix()] = path.read_bytes()
    return result


def parse_original_commands():
    """Read-only разбор активных !wget и git clone из ../MSU/L*.ipynb."""
    expected = {}
    if not ORIGINALS.is_dir():
        return expected
    for path in sorted(ORIGINALS.glob("L*.ipynb")):
        stem = path.stem.split("_", 1)[0]
        if not stem.startswith("L") or not stem[1:].isdigit():
            continue
        number = int(stem[1:])
        if not 4 <= number <= 15:
            continue
        lecture = f"L{number:02d}"
        notebook = json.loads(path.read_text(encoding="utf8"))
        for index, cell in enumerate(notebook.get("cells", [])):
            for raw in "".join(cell.get("source", [])).splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if not (line.startswith("!wget") or line.startswith("!git ")):
                    continue
                tokens = shlex.split(line[1:])
                if tokens[0] == "wget":
                    url = None
                    dest = None
                    i = 1
                    while i < len(tokens):
                        token = tokens[i]
                        if token == "-O":
                            if i + 1 < len(tokens):
                                dest = tokens[i + 1]
                                i += 2
                                continue
                        elif token.startswith("-O"):
                            value = token[2:]
                            if value:
                                dest = value
                                i += 1
                                continue
                        elif token.startswith("-"):
                            i += 1
                            continue
                        elif token == "|":
                            break
                        elif url is None:
                            url = token
                        i += 1
                    if url is not None and url.startswith("$"):
                        url = None
                    name = dest if dest and dest != "-" else (
                        Path(urlsplit(url).path).name if url else None)
                    if not name:
                        continue
                    reason = None
                    if dest == "-" or name.endswith(".sh"):
                        reason = "script"
                    elif name.endswith(".py"):
                        reason = "program"
                    elif name.endswith(".html"):
                        reason = "html"
                    elif url is None:
                        reason = "dynamic"
                    entry = expected.setdefault(lecture, {}).setdefault(
                        name, {"cells": set(), "url": url, "reason": reason})
                    entry["cells"].add(index)
                elif tokens[0] == "git" and len(tokens) > 1 and tokens[1] == "clone":
                    repo = next((t for t in reversed(tokens) if "://" in t), None)
                    if not repo:
                        continue
                    name = Path(urlsplit(repo).path).name
                    if name.endswith(".git"):
                        name = name[:-4]
                    entry = expected.setdefault(lecture, {}).setdefault(
                        name, {"cells": set(), "url": None, "reason": "git"})
                    entry["cells"].add(index)
    return expected


class CatalogTests(unittest.TestCase):
    def test_catalog_matches_real_original_notebooks_read_only(self):
        expected = parse_original_commands()
        if not expected:
            self.skipTest("исходные ноутбуки ../MSU недоступны")
        before = {path.name: path.stat().st_mtime_ns for path in ORIGINALS.glob("L*.ipynb")}
        with mock.patch("urllib.request.urlopen", side_effect=forbidden):
            for lecture, entries in expected.items():
                with self.subTest(lecture=lecture):
                    self.assertEqual(set(live_assets.CATALOG[lecture]), set(entries))
                    for name, entry in entries.items():
                        item = live_assets.CATALOG[lecture][name]
                        self.assertEqual(set(item.cells), entry["cells"])
                        self.assertEqual(item.url, entry["url"])
                        self.assertEqual(item.manual, entry["reason"])
                        if item.manual is None:
                            self.assertEqual(live_assets.validate_url(item.url), item.url)
                            self.assertFalse(item.name.endswith((".py", ".sh", ".html")))
                        elif item.url is not None:
                            self.assertEqual(live_assets.validate_url(item.url), item.url)
        after = {path.name: path.stat().st_mtime_ns for path in ORIGINALS.glob("L*.ipynb")}
        self.assertEqual(before, after)

    def test_whitelist_validation(self):
        for bad in (
            "http://edunet.kea.su/repo/EduNet-web_dependencies/datasets/bbc.zip",
            "https://evil.example/repo/EduNet-web_dependencies/datasets/bbc.zip",
            "https://user@edunet.kea.su/repo/EduNet-web_dependencies/datasets/bbc.zip",
            "https://edunet.kea.su:8443/repo/EduNet-web_dependencies/datasets/bbc.zip",
            "https://edunet.kea.su/other/file.txt",
            "https://edunet.kea.su/repo/EduNet-web_dependencies/a b",
            "https://edunet.kea.su/repo/EduNet-web_dependencies/a\nb",
        ):
            with self.subTest(url=bad):
                with self.assertRaises(live_assets.AssetError):
                    live_assets.validate_url(bad)

    def test_manual_resources_never_fetch_or_execute(self):
        expected = {
            ("L04", "tSNE.html"): "html",
            ("L05", "focal_loss.py"): "program",
            ("L06", "test.jpg"): "dynamic",
            ("L09", "s2s.py"): "program",
            ("L10", "s2s.py"): "program",
            ("L12", "test.jpg"): "dynamic",
            ("L13", "gan-vae-pretrained-pytorch"): "git",
            ("L15", "setup_colab.sh"): "script",
            ("L15", "mdp.py"): "program",
        }
        manual = {
            (lecture, name): item.manual
            for lecture, items in live_assets.CATALOG.items()
            for name, item in items.items() if item.manual is not None
        }
        self.assertEqual(manual, expected)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            with mock.patch("urllib.request.urlopen", side_effect=forbidden):
                for (lecture, name), reason in expected.items():
                    with self.subTest(name=name):
                        with self.assertRaises(live_assets.AssetError) as caught:
                            live_assets.fetch(lecture, name, root=root)
                        hint = str(caught.exception)
                        if reason in {"program", "script", "git"}:
                            self.assertIn("вручную", hint)
                        if reason == "html":
                            self.assertIn("HTML", hint)
                        if reason == "dynamic":
                            self.assertIn("$URL", hint)
            self.assertFalse(root.exists())

    def test_unknown_or_traversal_name_and_bad_lecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            with self.assertRaises(live_assets.AssetError):
                live_assets.fetch("L05", "../evil", root=root)
            with self.assertRaises(live_assets.AssetError):
                live_assets.fetch("L05", "nope.bin", root=root)
            with self.assertRaises(live_assets.AssetError):
                live_assets.inventory("L99", root=root)
            self.assertFalse(root.exists())


class InventoryTests(unittest.TestCase):
    def test_inventory_is_offline_read_only_and_counts_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            before = snapshot(root)
            with mock.patch("urllib.request.urlopen", side_effect=forbidden):
                rows = live_assets.inventory("L05", root=root)
            self.assertEqual(snapshot(root), before)
            self.assertFalse(root.exists())
            by_name = {row["name"]: row for row in rows}
            self.assertEqual(by_name["lc_mnist_weights.txt"]["status"], "missing")
            self.assertEqual(by_name["lc_mnist_weights.txt"]["cells"], [15])
            self.assertEqual(by_name["lc_mnist_weights.txt"]["destination"],
                             "storage/live/L05/lc_mnist_weights.txt")
            self.assertEqual(by_name["lc_mnist_weights.txt"]["url"],
                             "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.3/L05/lc_mnist_weights.txt")
            self.assertEqual(by_name["focal_loss.py"]["status"], "manual")

    def test_inventory_reports_present_reuse_and_unchanged_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            work = root / "storage/live/L10"
            work.mkdir(parents=True)
            (work / "eng_rus_vocab.txt").write_bytes(b"already here")
            bbc_payload = b"PK\x03\x04fake-bbc"
            raw = root / "storage/datasets/bbc/raw/bbc-fulltext.zip"
            raw.parent.mkdir(parents=True)
            raw.write_bytes(bbc_payload)
            manifest = {
                "lecture_url": live_assets.CATALOG["L10"]["bbc.zip"].url,
                "url": "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip",
                "sha256": sha256(bbc_payload),
                "raw": "raw/bbc-fulltext.zip",
            }
            (root / "storage/datasets/bbc/source.json").write_text(
                json.dumps(manifest), encoding="utf8")
            before = snapshot(root)
            with mock.patch("urllib.request.urlopen", side_effect=forbidden):
                rows = live_assets.inventory("L10", root=root)
            self.assertEqual(snapshot(root), before)
            by_name = {row["name"]: row for row in rows}
            self.assertEqual(by_name["eng_rus_vocab.txt"]["status"], "present")
            self.assertEqual(by_name["eng_rus_vocab.txt"]["sha256"], sha256(b"already here"))
            self.assertEqual(by_name["bbc.zip"]["status"], "reuse")
            self.assertEqual(by_name["bbc.zip"]["reuse"],
                             "storage/datasets/bbc/raw/bbc-fulltext.zip")
            self.assertEqual(by_name["bbc.zip"]["sha256"], sha256(bbc_payload))
            self.assertEqual(by_name["bbc.zip"]["source"]["origin_url"],
                             "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip")
            self.assertEqual(by_name["logs.zip"]["status"], "missing")

    def test_cli_inventory_no_network_no_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            out = io.StringIO()
            with mock.patch.object(live_assets, "ROOT", root), \
                    mock.patch("urllib.request.urlopen", side_effect=forbidden), \
                    redirect_stdout(out):
                code = live_assets.main(["L05"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("cell=15", text)
            self.assertIn("storage/live/L05/lc_mnist_weights.txt", text)
            self.assertIn("--fetch lc_mnist_weights.txt", text)
            self.assertIn("https://edunet.kea.su/", text)
            self.assertFalse(root.exists())


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        patcher = mock.patch("urllib.request.urlopen", side_effect=forbidden)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_fetch_only_explicit_resource_atomic_and_manifest_hashes(self):
        item = live_assets.CATALOG["L05"]["lc_mnist_weights.txt"]
        payload = b"pretend-weights-data\n"
        opener = FakeOpener(FakeResponse(payload, item.url, headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(payload)),
        }))
        result = live_assets.fetch("L05", "lc_mnist_weights.txt",
                                   root=self.root, opener=opener)
        self.assertEqual(result["status"], "downloaded")
        self.assertEqual(len(opener.calls), 1)
        request, timeout = opener.calls[0]
        self.assertEqual(request.full_url, item.url)
        self.assertEqual(timeout, live_assets.DEFAULT_TIMEOUT)
        work = self.root / "storage/live/L05"
        dest = work / "lc_mnist_weights.txt"
        self.assertEqual(dest.read_bytes(), payload)
        self.assertEqual({p.name for p in work.iterdir()},
                         {"lc_mnist_weights.txt", "live_assets.json"})
        manifest = json.loads((work / "live_assets.json").read_text(encoding="utf8"))
        record = manifest["resources"]["lc_mnist_weights.txt"]
        self.assertEqual(record["lecture"], "L05")
        self.assertEqual(record["cells"], [15])
        self.assertEqual(record["url"], item.url)
        self.assertEqual(record["bytes"], len(payload))
        self.assertEqual(record["sha256"], sha256(payload))
        self.assertEqual(record["destination"],
                         "storage/live/L05/lc_mnist_weights.txt")
        self.assertEqual(record["source"], {"type": "https", "url": item.url})
        self.assertFalse(list(work.glob("*.part")))
        self.assertFalse(list(work.glob(".*.part")))

        before = snapshot(self.root)
        opener2 = FakeOpener(error=AssertionError("network must not be used"))
        again = live_assets.fetch("L05", "lc_mnist_weights.txt",
                                  root=self.root, opener=opener2)
        self.assertEqual(again["status"], "exists")
        self.assertEqual(opener2.calls, [])
        self.assertEqual(snapshot(self.root), before)

    def test_cli_fetch_uses_default_urlopen_path(self):
        item = live_assets.CATALOG["L05"]["lc_mnist_weights.txt"]
        payload = b"from fake urlopen"
        calls = []

        def fake_urlopen(request, timeout=60):
            calls.append((request.full_url, timeout))
            return FakeResponse(payload, request.full_url)

        out = io.StringIO()
        with mock.patch.object(live_assets, "ROOT", self.root), \
                mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                redirect_stdout(out):
            code = live_assets.main(["L05", "--fetch", "lc_mnist_weights.txt"])
        self.assertEqual(code, 0)
        self.assertEqual(calls, [(item.url, live_assets.DEFAULT_TIMEOUT)])
        self.assertEqual(
            (self.root / "storage/live/L05/lc_mnist_weights.txt").read_bytes(), payload)
        self.assertIn("OK", out.getvalue())
        self.assertFalse((self.root / "storage/live/L05/lc_cifar10_weights.txt").exists())

    def test_reuse_bbc_from_datasets_without_network(self):
        payload = b"PK\x03\x04fake-bbc-archive"
        dataset = self.root / "storage/datasets/bbc"
        raw = dataset / "raw/bbc-fulltext.zip"
        raw.parent.mkdir(parents=True)
        raw.write_bytes(payload)
        manifest = {
            "title": "BBC",
            "lecture": 9,
            "lecture_url": live_assets.CATALOG["L10"]["bbc.zip"].url,
            "url": "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip",
            "sha256": sha256(payload),
            "raw": "raw/bbc-fulltext.zip",
        }
        (dataset / "source.json").write_text(json.dumps(manifest), encoding="utf8")
        opener = FakeOpener(error=AssertionError("network must not be used"))
        result = live_assets.fetch("L10", "bbc.zip", root=self.root, opener=opener)
        self.assertEqual(result["status"], "reused")
        self.assertEqual(opener.calls, [])
        dest = self.root / "storage/live/L10/bbc.zip"
        self.assertEqual(dest.read_bytes(), payload)
        saved = json.loads((self.root / "storage/live/L10/live_assets.json")
                           .read_text(encoding="utf8"))
        record = saved["resources"]["bbc.zip"]
        self.assertEqual(record["cells"], [219])
        self.assertEqual(record["source"]["type"], "dataset")
        self.assertEqual(record["source"]["dataset"], "bbc")
        self.assertEqual(record["source"]["path"],
                         "storage/datasets/bbc/raw/bbc-fulltext.zip")
        self.assertEqual(record["source"]["origin_url"],
                         "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip")
        self.assertEqual(record["source"]["lecture_url"],
                         live_assets.CATALOG["L10"]["bbc.zip"].url)
        self.assertEqual(record["sha256"], sha256(payload))

    def test_reuse_coco_photo_preserves_origin_url(self):
        payload = b"\xff\xd8\xff\xe0fake-jpeg"
        dataset = self.root / "storage/datasets/coco11"
        raw = dataset / "raw/000000448263.jpg"
        raw.parent.mkdir(parents=True)
        raw.write_bytes(payload)
        manifest = {
            "url": "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
            "files": [{
                "name": "raw/000000448263.jpg",
                "bytes": len(payload),
                "sha256": sha256(payload),
                "url": "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000448263.jpg",
            }],
        }
        (dataset / "source.json").write_text(json.dumps(manifest), encoding="utf8")
        opener = FakeOpener(error=AssertionError("network must not be used"))
        result = live_assets.fetch("L11", "000000448263.jpg",
                                   root=self.root, opener=opener)
        self.assertEqual(result["status"], "reused")
        self.assertEqual(opener.calls, [])
        saved = json.loads((self.root / "storage/live/L11/live_assets.json")
                           .read_text(encoding="utf8"))
        source = saved["resources"]["000000448263.jpg"]["source"]
        self.assertEqual(source["origin_url"],
                         "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000448263.jpg")
        self.assertEqual(saved["resources"]["000000448263.jpg"]["cells"],
                         [369, 453, 489, 517])

    def test_bad_format_or_metadata_dataset_falls_back_to_fetch(self):
        fresh = b"PK\x03\x04fresh-archive"
        item = live_assets.CATALOG["L10"]["bbc.zip"]
        cases = [
            (b"not a zip, html maybe", "http://example.org/bbc.zip",
             live_assets.CATALOG["L10"]["bbc.zip"].url),
            (b"PK\x03\x04fake", "http://example.org/bbc.zip",
             "https://edunet.kea.su/wrong"),
            (b"PK\x03\x04fake", "http://example.org/bbc.zip", None),
        ]
        for raw_payload, origin, lecture_url in cases:
            with self.subTest(raw=raw_payload, lecture_url=lecture_url):
                root = Path(tempfile.mkdtemp(dir=self.tmp.name))
                dataset = root / "storage/datasets/bbc"
                raw = dataset / "raw/bbc-fulltext.zip"
                raw.parent.mkdir(parents=True)
                raw.write_bytes(raw_payload)
                manifest = {"url": origin, "sha256": sha256(raw_payload)}
                if lecture_url is not None:
                    manifest["lecture_url"] = lecture_url
                (dataset / "source.json").write_text(json.dumps(manifest), encoding="utf8")
                opener = FakeOpener(FakeResponse(fresh, item.url))
                result = live_assets.fetch("L10", "bbc.zip", root=root, opener=opener)
                self.assertEqual(result["status"], "downloaded")
                self.assertEqual(len(opener.calls), 1)
                self.assertEqual((root / "storage/live/L10/bbc.zip").read_bytes(), fresh)

    def test_existing_user_file_is_not_overwritten(self):
        work = self.root / "storage/live/L05"
        work.mkdir(parents=True)
        dest = work / "lc_mnist_weights.txt"
        dest.write_bytes(b"user copy")
        before = snapshot(self.root)
        opener = FakeOpener(error=AssertionError("network must not be used"))
        result = live_assets.fetch("L05", "lc_mnist_weights.txt",
                                   root=self.root, opener=opener)
        self.assertEqual(result["status"], "exists")
        self.assertEqual(opener.calls, [])
        self.assertEqual(dest.read_bytes(), b"user copy")
        self.assertEqual(snapshot(self.root), before)
        self.assertFalse((work / "live_assets.json").exists())

    def test_directory_destination_is_rejected(self):
        dest = self.root / "storage/live/L05/lc_mnist_weights.txt"
        dest.mkdir(parents=True)
        opener = FakeOpener(error=AssertionError("network must not be used"))
        with self.assertRaisesRegex(live_assets.AssetError, "не является файлом"):
            live_assets.fetch("L05", "lc_mnist_weights.txt",
                              root=self.root, opener=opener)
        self.assertEqual(opener.calls, [])

    def test_symlink_destination_is_not_written(self):
        work = self.root / "storage/live/L06"
        work.mkdir(parents=True)
        outside = Path(self.tmp.name) / "outside.bin"
        outside.write_bytes(b"outside")
        link = work / "cat.jpg"
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlink is not available: {exc}")
        opener = FakeOpener(FakeResponse(b"jpeg", live_assets.CATALOG["L06"]["cat.jpg"].url))
        with self.assertRaisesRegex(live_assets.AssetError, "ссылк"):
            live_assets.fetch("L06", "cat.jpg", root=self.root, opener=opener)
        self.assertEqual(opener.calls, [])
        self.assertEqual(outside.read_bytes(), b"outside")
        self.assertTrue(link.is_symlink())
        self.assertEqual([p.name for p in work.iterdir()], ["cat.jpg"])
        rows = live_assets.inventory("L06", root=self.root)
        row = next(r for r in rows if r["name"] == "cat.jpg")
        self.assertEqual(row["status"], "unsafe")


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        patcher = mock.patch("urllib.request.urlopen", side_effect=forbidden)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_clean_failure(self, lecture, name, opener, pattern):
        with self.assertRaisesRegex(live_assets.AssetError, pattern):
            live_assets.fetch(lecture, name, root=self.root, opener=opener)
        work = self.root / "storage/live" / lecture
        if work.exists():
            self.assertEqual(list(work.iterdir()), [])
        self.assertFalse((work / name).exists())

    def test_http_4xx_and_5xx_leave_no_files(self):
        item = live_assets.CATALOG["L05"]["lc_mnist_weights.txt"]
        error404 = urllib.error.HTTPError(item.url, 404, "Not Found", {}, None)
        self.assert_clean_failure("L05", "lc_mnist_weights.txt",
                                  FakeOpener(error=error404), "404")
        self.assert_clean_failure(
            "L05", "lc_mnist_weights.txt",
            FakeOpener(FakeResponse(b"oops", item.url, status=500)), "HTTP 500")

    def test_timeout_leaves_no_files(self):
        self.assert_clean_failure(
            "L05", "lc_mnist_weights.txt",
            FakeOpener(error=TimeoutError("timed out")), "тайм-аут")
        self.assert_clean_failure(
            "L05", "lc_mnist_weights.txt",
            FakeOpener(error=urllib.error.URLError(socket.timeout("slow"))), "тайм-аут")

    def test_size_limit_and_truncated_response_leave_no_files(self):
        res = live_assets.CATALOG["L05"]["lc_mnist_weights.txt"]
        limited = dataclasses.replace(res, limit=8)
        with mock.patch.dict(live_assets.CATALOG["L05"], {res.name: limited}):
            self.assert_clean_failure(
                "L05", res.name,
                FakeOpener(FakeResponse(b"123456789", res.url, headers={})), "лимит")
            self.assert_clean_failure(
                "L05", res.name,
                FakeOpener(FakeResponse(b"123456789", res.url,
                                        headers={"Content-Length": "9"})), "лимит")
        self.assert_clean_failure(
            "L05", res.name,
            FakeOpener(FakeResponse(b"short", res.url,
                                    headers={"Content-Length": "100"})), "неполный")
        self.assert_clean_failure(
            "L05", res.name,
            FakeOpener(FakeResponse(b"", res.url)), "пустой")

    def test_html_page_disguised_as_data_is_rejected(self):
        res = live_assets.CATALOG["L06"]["cat.jpg"]
        self.assert_clean_failure(
            "L06", "cat.jpg",
            FakeOpener(FakeResponse(b"not really an image", res.url,
                                    headers={"Content-Type": "text/html; charset=utf-8"})),
            "HTML")
        self.assert_clean_failure(
            "L06", "cat.jpg",
            FakeOpener(FakeResponse(b"  <!DOCTYPE html><html><body>error</body></html>", res.url,
                                    headers={"Content-Type": "application/octet-stream"})),
            "HTML")

    def test_cross_host_redirect_is_blocked(self):
        url = live_assets.CATALOG["L06"]["cat.jpg"].url
        handler = live_assets.SafeRedirectHandler()
        request = urllib.request.Request(url)
        with self.assertRaisesRegex(live_assets.AssetError, "другой хост"):
            handler.redirect_request(request, None, 302, "Found", {},
                                     "https://evil.example/cat.jpg")
        self.assert_clean_failure(
            "L06", "cat.jpg",
            FakeOpener(FakeResponse(b"\xff\xd8\xffdata", "https://evil.example/cat.jpg")),
            "whitelist|хост")


if __name__ == "__main__":
    unittest.main()
