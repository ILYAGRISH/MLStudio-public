import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import course_images, material_images

URL = "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L01/out/{}"
A, B, C = URL.format("alpha.png"), URL.format("beta.jpg"), URL.format("gamma.gif")
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lK3Q6wAAAABJRU5ErkJggg==")
def img(url, alt):
    return f'<img src="{url}" alt="{alt}">'


class ImageRecordsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cache = root / "images"
        cache.mkdir()
        (cache / course_images.filename(A)).write_bytes(PNG)
        manifest = root / "sources.json"
        manifest.write_text(json.dumps({
            A: {"file": course_images.filename(A), "source": "https://example.org/source-a",
                "reference": "https://example.org/ref-a", "page": 7, "adapted": True},
            B: {"file": course_images.filename(B), "source": "https://example.org/source-b",
                "reference": "javascript:alert(1)", "page": 2},
        }), encoding="utf8")
        patcher = patch.multiple(course_images, CACHE=cache, GIF_DIR=root / "GIF", MANIFEST=manifest)
        patcher.start()
        self.addCleanup(patcher.stop)
        course_images._sources.cache_clear()
        self.addCleanup(course_images._sources.cache_clear)
        md = lambda text: {"cell_type": "markdown", "source": [text]}
        cells = [
            md("# Demo"), md("Subtitle"), md("# First"),
            {"cell_type": "code", "source": ["plot()"], "outputs": [{"data": {"image/png": ["AAAA"]}}]},
            md(img(A, "Alpha") + " " + img(B, "Beta")), md(img(A, "Alpha again")),
            md("# Second"), md(img(C, "Gamma")),
        ]
        lectures = [{"title": "Demo", "code": 1, "chapters": [
            {"title": "First", "start": 2, "images": 4},
            {"title": "Second", "start": 6, "images": 1},
        ]}]
        self.records = material_images.image_records(lectures, lambda i: cells)

    def at(self, href):
        for record in self.records:
            if any(item["href"] == href for item in record["locations"]):
                return record
        self.fail(f"no record at {href}")

    def test_unique_urls_locations_and_numbering(self):
        self.assertEqual(len(self.records), 3)
        self.assertEqual(self.at("#course/0/0/2")["locations"], [
            {"lecture": 0, "chapter": 0, "href": "#course/0/0/2"},
            {"lecture": 0, "chapter": 0, "href": "#course/0/0/4"},
        ])
        self.assertEqual(self.at("#course/0/0/3")["locations"],
                         [{"lecture": 0, "chapter": 0, "href": "#course/0/0/3"}])
        self.assertEqual(self.at("#course/0/1/1")["locations"],
                         [{"lecture": 0, "chapter": 1, "href": "#course/0/1/1"}])

    def test_local_missing_file_format_note_and_adapted(self):
        local, missing, third = self.at("#course/0/0/2"), self.at("#course/0/0/3"), self.at("#course/0/1/1")
        for record in self.records:
            self.assertEqual(record["kind"], "image")
            self.assertIsInstance(record["title"], str)
            self.assertTrue(record["title"].strip())
            self.assertIsInstance(record["note"], str)
            self.assertIsInstance(record["local"], bool)
            self.assertIsInstance(record["adapted"], bool)
            self.assertTrue(record["format"])
        self.assertTrue(local["local"])
        self.assertEqual(local["format"].lower().lstrip("."), "png")
        self.assertTrue(local["adapted"])
        self.assertFalse(missing["local"])
        self.assertIn(missing["format"].lower().lstrip("."), ("jpg", "jpeg"))
        self.assertFalse(missing["adapted"])
        self.assertFalse(third["local"])

    def test_links_keep_reference_and_source_without_javascript(self):
        for record in self.records:
            for link in record["links"]:
                self.assertIsInstance(link["label"], str)
                self.assertIsInstance(link["href"], str)
                self.assertFalse(link["href"].strip().lower().startswith("javascript:"))
        links = {link["href"] for link in self.at("#course/0/0/2")["links"]}
        self.assertTrue({"https://example.org/ref-a", "https://example.org/source-a"} <= links)
        links = {link["href"] for link in self.at("#course/0/0/3")["links"]}
        self.assertIn("https://example.org/source-b", links)
        self.assertNotIn("javascript:alert(1)", links)


if __name__ == "__main__":
    unittest.main()
