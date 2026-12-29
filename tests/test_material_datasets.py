import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

from backend import l04_data
from backend.material_datasets import dataset_records

HEX = "a" * 64
TITLES = {"Три облака", "Две луны · L04", "Кольца", "Два облака и выбросы",
          "Wine · дисбаланс", "Рукописные цифры", "Качество вина",
          "Сегменты клиентов", "Титаник", "Авиапассажиры · AirPassengers"}
MNIST_FILES = (
    "raw/train-images-idx3-ubyte.gz",
    "raw/train-labels-idx1-ubyte.gz",
    "raw/t10k-images-idx3-ubyte.gz",
    "raw/t10k-labels-idx1-ubyte.gz",
)


class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = ("blobs", "moons04", "circles", "outliers", "wine_skew", "digits",
                    "wine_quality", "customers", "titanic", "airline")
        if not all((l04_data.DATA / key / "source.json").is_file() for key in required):
            raise unittest.SkipTest("Full L04 download is not installed")
        cls.records = [row for row in dataset_records(l04_data.DATA) if row["title"] in TITLES]

    def test_current_catalogue_has_ten_datasets(self):
        self.assertEqual(len(self.records), 10)
        self.assertEqual({r["title"] for r in self.records}, TITLES)
        self.assertTrue(all(r["local"] for r in self.records))

    def test_contract_fields_and_safe_links(self):
        for record in self.records:
            with self.subTest(title=record["title"]):
                self.assertEqual(record["kind"], "dataset")
                self.assertIsInstance(record["title"], str)
                self.assertTrue(record["title"].strip())
                self.assertIsInstance(record["local"], bool)
                self.assertIsInstance(record["format"], str)
                self.assertIsInstance(record["note"], str)
                self.assertFalse(record["adapted"])
                for location in record["locations"]:
                    self.assertEqual(set(location), {"lecture", "chapter", "href"})
                    self.assertIn(location["lecture"], (None, 3, 8))
                    self.assertIn(location["chapter"], (None, 0, 1, 2, 5, 6))
                    self.assertTrue(location["href"].startswith(("#lab/l04/", "#practice/", "#lab/l09/")))
                for link in record["links"]:
                    self.assertEqual(set(link), {"label", "href"})
                    self.assertTrue(link["label"])
                    self.assertIn(urlparse(link["href"]).scheme, ("http", "https"))
                for item in record["files"]:
                    self.assertEqual(set(item), {"name", "sha256", "present"})
                    self.assertFalse(Path(item["name"]).is_absolute())
                    self.assertNotIn("..", Path(item["name"]).parts)
                    self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
                    self.assertIsInstance(item["present"], bool)

    def test_known_examples_and_archive_status(self):
        by_title = {r["title"]: r for r in self.records}
        wine = by_title["Качество вина"]
        self.assertTrue(wine["local"])
        self.assertEqual(wine["format"], "CSV → Parquet")
        self.assertIn("6 497 × 13", wine["note"])
        self.assertIn("архив в raw", wine["note"])
        self.assertTrue(any("archive.ics.uci.edu" in l["href"] for l in wine["links"]))
        self.assertTrue(all(f["present"] for f in wine["files"]))
        self.assertEqual({f["name"] for f in wine["files"]},
                         {"processed/table.parquet", "raw/wine_quality.zip"})
        titanic = by_title["Титаник"]
        self.assertTrue(titanic["local"])
        self.assertEqual(titanic["format"], "CSV")
        self.assertEqual(titanic["locations"],
                         [{"lecture": 3, "chapter": None, "href": "#practice/titanic"}])
        self.assertTrue(titanic["files"][0]["present"])
        airline = by_title["Авиапассажиры · AirPassengers"]
        self.assertTrue(airline["local"])
        self.assertEqual(airline["format"], "CSV")
        self.assertIn("144 × 2", airline["note"])
        self.assertIn("тыс.", airline["note"])
        self.assertEqual(airline["locations"],
                         [{"lecture": 8, "chapter": 2, "href": "#lab/l09/forecast"}])
        self.assertEqual(airline["files"], [{
            "name": "raw/airline-passengers.csv",
            "sha256": "8cb51be753a718d9be5d76d7e238cc224792754676adc21faa59e954b0201621",
            "present": True,
        }])
        hrefs = [link["href"] for link in airline["links"]]
        self.assertIn("https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/"
                      "airline-passengers.csv", hrefs)
        self.assertIn("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
                      "airline-passengers.csv", hrefs)


class TempCatalogueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, relative, text=""):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
        return path

    def manifest(self, key, **values):
        self.write(f"{key}/source.json", json.dumps(values, ensure_ascii=False))

    def mnist_manifest(self):
        entries = [
            {"name": name, "url": f"https://example.org/{name.rsplit('/', 1)[-1]}",
             "sha256": f"{index + 1:064x}", "bytes": 1000 + index}
            for index, name in enumerate(MNIST_FILES)
        ]
        self.manifest("mnist", title="MNIST", lecture="L05",
                      url="https://example.org/mnist/", rows=70000, columns=785,
                      files=entries)
        return entries

    def test_mnist_complete_set_is_local_with_l05_route(self):
        entries = self.mnist_manifest()
        for name in MNIST_FILES:
            self.write(f"mnist/{name}", "fake-gzip")
        records = dataset_records(self.root)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["title"], "MNIST")
        self.assertTrue(record["local"])
        self.assertEqual(record["format"], "IDX · GZip")
        self.assertEqual(record["locations"],
                         [{"lecture": 4, "chapter": 3, "href": "#lab/l05"},
                          {"lecture": 5, "chapter": 1, "href": "#lab/l06"},
                          {"lecture": 5, "chapter": 2, "href": "#lab/l06/cnn"},
                          {"lecture": 6, "chapter": 8, "href": "#lab/l07/training"},
                          {"lecture": 7, "chapter": 8, "href": "#lab/l08/training"},
                          {"lecture": 11, "chapter": 2, "href": "#lab/l12/ae"},
                          {"lecture": 11, "chapter": 3, "href": "#lab/l12/vae"},
                          {"lecture": 11, "chapter": 4, "href": "#lab/l12/cvae"}])
        self.assertIn("70 000 × 785", record["note"])
        self.assertIn("60 000 обучающих и 10 000 тестовых цифр 28×28", record["note"])
        self.assertEqual(record["files"],
                         [{"name": entry["name"], "sha256": entry["sha256"], "present": True}
                          for entry in entries])
        hrefs = [link["href"] for link in record["links"]]
        expected = {"https://example.org/mnist/"} | {entry["url"] for entry in entries}
        self.assertEqual(len(hrefs), 5)
        self.assertEqual(set(hrefs), expected)
        self.assertTrue(all(urlparse(href).scheme in ("http", "https") for href in hrefs))
        self.assertIn("не проверялась", record["note"])
        self.assertNotEqual(record["files"][0]["sha256"],
                            hashlib.sha256(b"fake-gzip").hexdigest())

    def test_mnist_incomplete_set_has_no_local_flag_or_l05_route(self):
        entries = self.mnist_manifest()
        for name in (MNIST_FILES[0], MNIST_FILES[3]):
            self.write(f"mnist/{name}", "fake-gzip")
        self.write("mnist/raw/train-images-idx3-ubyte.gz.part", "not registered")
        record = dataset_records(self.root)[0]
        self.assertEqual(record["title"], "MNIST")
        self.assertFalse(record["local"])
        self.assertEqual(record["format"], "IDX · GZip")
        self.assertEqual(record["locations"], [])
        self.assertIn("2 из 4", record["note"])
        self.assertEqual(
            record["files"],
            [{"name": entry["name"], "sha256": entry["sha256"],
              "present": index in (0, 3)} for index, entry in enumerate(entries)])
        self.assertEqual(len(record["links"]), 5)

    def test_known_dataset_without_parquet_has_no_route(self):
        self.manifest("blobs", lecture="L04", source="backend/l04_data.py",
                      rows=600, columns=3, processed_sha256=HEX)
        records = dataset_records(self.root)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["title"], "Три облака")
        self.assertFalse(record["local"])
        self.assertEqual(record["format"], "Parquet")
        self.assertEqual(record["locations"], [])
        self.assertIn("локальной таблицы нет", record["note"])
        self.assertEqual(record["files"],
                         [{"name": "processed/table.parquet", "sha256": HEX, "present": False}])

    def test_future_manifest_broken_manifest_and_service_folder(self):
        self.manifest("future", title="Новый набор", url="https://example.org/data.csv",
                      rows=12, columns=4, sha256="b" * 64)
        self.write("future/raw/data.csv", "x,y\n1,2\n")
        self.write("broken/source.json", "{not json")
        self.write("broken/processed/table.parquet", "placeholder")
        self.write("service/raw/part.csv", "secret")

        records = {r["title"]: r for r in dataset_records(self.root)}
        future = records["Новый набор"]
        self.assertFalse(future["local"])
        self.assertEqual(future["format"], "CSV")
        self.assertEqual(future["locations"], [])
        self.assertEqual(future["links"], [{"label": "Источник загрузки",
                                            "href": "https://example.org/data.csv"}])
        self.assertEqual(future["files"], [{"name": "raw/data.csv", "sha256": "b" * 64,
                                            "present": True}])
        broken = records["Broken"]
        self.assertTrue(broken["local"])
        self.assertIn("повреждён", broken["note"])
        self.assertEqual(broken["locations"], [])
        self.assertNotIn("Service", records)

    def test_missing_manifest_is_safe_and_known_route_stays(self):
        self.write("digits/processed/table.parquet", "placeholder")
        records = dataset_records(self.root)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertTrue(record["local"])
        self.assertIn("манифест отсутствует", record["note"])
        self.assertEqual(record["links"], [])
        self.assertEqual(record["files"], [])
        self.assertIn("#lab/l04/pca/digits", [x["href"] for x in record["locations"]])

    def test_path_traversal_and_bad_urls_are_ignored(self):
        outside = self.write("outside.csv", "secret")
        self.manifest("evil", title="Evil", raw="../outside.csv", sha256=HEX,
                      url="javascript:alert(1)", publication="file:///etc/passwd")
        records = dataset_records(self.root)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["links"], [])
        self.assertEqual(records[0]["files"], [])
        self.assertEqual(dataset_records(outside), [])

    def test_registered_hash_is_reported_not_verified(self):
        self.write("blobs/processed/table.parquet", "not a real parquet")
        self.manifest("blobs", lecture="L04", processed_sha256="0" * 64)
        record = dataset_records(self.root)[0]
        self.assertTrue(record["files"][0]["present"])
        self.assertEqual(record["files"][0]["sha256"], "0" * 64)
        actual = hashlib.sha256(b"not a real parquet").hexdigest()
        self.assertNotEqual(record["files"][0]["sha256"], actual)
        self.assertIn("не проверялась", record["note"])

    def test_titanic_without_raw_has_no_broken_practice_link(self):
        self.manifest("titanic", lecture="L04", url="https://example.org/titanic.csv",
                      sha256=HEX)
        record = dataset_records(self.root)[0]
        self.assertFalse(record["local"])
        self.assertEqual(record["format"], "CSV")
        self.assertEqual(record["locations"], [])
        self.assertEqual(record["files"],
                         [{"name": "raw/titanic.csv", "sha256": HEX, "present": False}])

    def test_airline_from_scratch_manifest_is_catalogued_for_l09(self):
        self.manifest("airline", title="Авиапассажиры · AirPassengers", lecture=8,
                      rows=144, columns=2, sha256=HEX,
                      url="https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv",
                      lecture_url="https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/airline-passengers.csv",
                      raw="raw/airline-passengers.csv")
        self.write("airline/raw/airline-passengers.csv", '"Month","Passengers"\n"1949-01",112\n')
        record = dataset_records(self.root)[0]
        self.assertEqual(record["title"], "Авиапассажиры · AirPassengers")
        self.assertTrue(record["local"])
        self.assertEqual(record["format"], "CSV")
        self.assertIn("144 × 2", record["note"])
        self.assertIn("тыс.", record["note"])
        self.assertEqual(record["locations"],
                         [{"lecture": 8, "chapter": 2, "href": "#lab/l09/forecast"}])
        self.assertEqual(record["files"],
                         [{"name": "raw/airline-passengers.csv", "sha256": HEX, "present": True}])
        self.assertEqual({link["href"] for link in record["links"]}, {
            "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv",
            "https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/airline-passengers.csv",
        })

    def test_airline_without_raw_has_no_route(self):
        self.manifest("airline", lecture="L09", sha256=HEX)
        record = dataset_records(self.root)[0]
        self.assertFalse(record["local"])
        self.assertEqual(record["format"], "CSV")
        self.assertEqual(record["locations"], [])
        self.assertEqual(record["files"], [{
            "name": "raw/airline-passengers.csv", "sha256": HEX, "present": False}])
        self.assertIn("нет raw/airline-passengers.csv", record["note"])

    def test_airline_manifest_without_lecture_still_routes_from_scratch(self):
        self.manifest("airline", sha256=HEX, raw="raw/airline-passengers.csv")
        self.write("airline/raw/airline-passengers.csv", "data")
        record = dataset_records(self.root)[0]
        self.assertEqual(record["locations"],
                         [{"lecture": 8, "chapter": 2, "href": "#lab/l09/forecast"}])

    def test_symlink_escape_is_not_read(self):
        outside = self.root.parent / (self.root.name + "-outside")
        outside.mkdir()
        self.addCleanup(lambda: shutil.rmtree(outside, ignore_errors=True))
        (outside / "source.json").write_text('{"title": "Снаружи"}', encoding="utf8")
        try:
            os.symlink(outside, self.root / "linked", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")
        self.assertEqual(dataset_records(self.root), [])


if __name__ == "__main__":
    unittest.main()
