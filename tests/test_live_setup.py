"""Isolated tests for read-only live lecture component detection."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import live, live_l02, live_l03, live_setup

BASE = "http://127.0.0.1:18765"
ROOT = Path(__file__).resolve().parents[1]


class FakeCourse:
    def lecture_cells(self, index):
        return {
            "codes": {1: f"print({index})"},
            "notes": {1: "note"},
            "explanations": {1: [{"start": 0, "end": 0, "summary": "s", "details": {}}]},
        }


class LiveSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "root"
        self.env = self.root / ".venv-live"
        self.site = self.env / "Lib" / "site-packages"
        self.site.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def dist(self, directory, name, version="9.9.9", metadata=None):
        path = self.site / directory
        path.mkdir(parents=True, exist_ok=True)
        if metadata is None:
            metadata = (
                "Metadata-Version: 2.1\n"
                f"Name: {name}\n"
                f"Version: {version}\n"
                "Summary: private test package\n"
            )
        (path / "METADATA").write_text(metadata, encoding="utf-8")

    def file(self, relative, content=b"data"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def test_packages_whitelist_canonical_and_no_leaks(self):
        self.dist("Torch-2.16.0.dist-info", "Torch", "2.16.0")
        self.dist("Torchvision-0.29.2.dist-info", "torchvision", "0.29.2")
        self.dist("Scikit_Image-0.26.0.dist-info", "Scikit_Image", "0.26.0")
        self.dist("Scikit_Learn-1.6.1.dist-info", "scikit_learn", "1.6.1")
        self.dist("Pillow-11.3.0.dist-info", "Pillow", "11.3.0")
        self.dist("XGBoost-3.4.1.dist-info", "xgboost", "3.4.1")
        self.dist("Secret_Pkg-1.0.dist-info", "Secret_Pkg", "1.0")
        # METADATA as a directory is ignored without failing the scan.
        broken = self.site / "Broken-1.0.dist-info" / "METADATA"
        broken.mkdir(parents=True)
        self.dist("NoName-1.0.dist-info", "x", metadata="Metadata-Version: 2.1\n\n")

        result = live_setup.lecture_setup(5, root=self.root, env=self.env)
        self.assertEqual(
            result["packages"],
            ["pillow", "scikit-image", "scikit-learn", "torch", "torchvision", "xgboost"],
        )
        text = json.dumps(result, ensure_ascii=False)
        self.assertNotIn("2.16.0", text)
        self.assertNotIn("secret", text.lower())
        self.assertNotIn(str(self.root), text)
        self.assertNotIn("broken", text)

    def test_packages_refresh_after_install_and_read_errors(self):
        self.dist("Torch-2.16.0.dist-info", "torch", "2.16.0")
        self.assertEqual(live_setup.lecture_setup(5, root=self.root, env=self.env)["packages"],
                         ["torch"])
        self.dist("Scikit_Image-0.26.0.dist-info", "scikit-image", "0.26.0")
        self.assertEqual(live_setup.lecture_setup(5, root=self.root, env=self.env)["packages"],
                         ["scikit-image", "torch"])
        # A missing site-packages directory and an unreadable one do not break.
        missing_env = self.root / ".venv-live-missing"
        self.assertEqual(
            live_setup.lecture_setup(5, root=self.root, env=missing_env)["packages"], []
        )
        with patch.object(live_setup.os, "scandir", side_effect=PermissionError("denied")):
            self.assertEqual(live_setup.installed_packages(env=self.env, root=ROOT), [])

    def test_l06_required_packages_and_files_only_known_nonempty(self):
        self.dist("Torch-2.16.0.dist-info", "torch", "2.16.0")
        self.dist("Torchvision-0.29.2.dist-info", "torchvision", "0.29.2")
        self.dist("Scikit_Image-0.26.0.dist-info", "scikit-image", "0.26.0")
        self.file("storage/live/L06/2layer.pt", b"weights")
        self.file("storage/live/L06/digit.png", b"png")
        self.file("storage/live/L06/cat.jpg", b"")  # empty is not available
        self.file("storage/live/L06/secret.txt", b"private")
        result = live_setup.lecture_setup(5, root=self.root, env=self.env)
        self.assertEqual(result["packages"], ["scikit-image", "torch", "torchvision"])
        self.assertEqual(result["files"], ["2layer.pt", "digit.png"])
        text = json.dumps(result, ensure_ascii=False)
        self.assertNotIn("secret", text)
        self.assertNotIn("private", text)
        self.assertNotIn(str(self.root), text)

    def test_files_refresh_and_unknown_or_zero_files_hidden(self):
        self.file("storage/live/L06/2layer.pt", b"weights")
        self.file("storage/live/L06/unknown.bin", b"x")
        self.assertEqual(live_setup.lecture_setup(5, root=self.root, env=self.env)["files"],
                         ["2layer.pt"])
        self.file("storage/live/L06/digit.png", b"png")
        self.assertEqual(live_setup.lecture_setup(5, root=self.root, env=self.env)["files"],
                         ["2layer.pt", "digit.png"])
        (self.root / "storage/live/L06/2layer.pt").unlink()
        self.assertEqual(live_setup.lecture_setup(5, root=self.root, env=self.env)["files"],
                         ["digit.png"])

    def test_extra_expected_files_and_standard_dataset_fallback(self):
        self.file("storage/datasets/anscombe/raw/anscombe.csv", b"a,b")
        self.file("storage/datasets/heart/raw/heart.csv", b"a,b")
        self.file("storage/datasets/airline/raw/airline-passengers.csv", b"a,b")
        self.file("storage/datasets/airline/raw/not-a-known-file.csv", b"no")
        self.file("storage/live/L14/boston_dataset.csv", b"a,b")
        self.assertEqual(live_setup.lecture_setup(1, root=self.root, env=self.env)["files"],
                         ["anscombe.csv"])
        self.assertEqual(live_setup.lecture_setup(2, root=self.root, env=self.env)["files"],
                         ["heart.csv"])
        # L09 goes through _verified_raw (manifest + SHA-256), so raw alone is
        # not reported; the prepared working file is.
        self.assertEqual(live_setup.lecture_setup(8, root=self.root, env=self.env)["files"], [])
        self.file("storage/live/L09/airline-passengers.csv", b"a,b")
        self.assertEqual(live_setup.lecture_setup(8, root=self.root, env=self.env)["files"],
                         ["airline-passengers.csv"])
        self.assertEqual(live_setup.lecture_setup(13, root=self.root, env=self.env)["files"],
                         ["boston_dataset.csv"])
        # An existing empty live file is not silently replaced by the raw source.
        self.file("storage/live/L02/anscombe.csv", b"")
        self.assertEqual(live_setup.lecture_setup(1, root=self.root, env=self.env)["files"], [])
        self.file("storage/live/L02/anscombe.csv", b"direct")
        self.assertEqual(live_setup.lecture_setup(1, root=self.root, env=self.env)["files"],
                         ["anscombe.csv"])

    def test_catalog_resources_and_excluded_destination(self):
        self.file("storage/live/L04/tSNE.html", b"<html>")
        self.file("storage/live/L04/random_features.csv", b"a,b")
        self.file("storage/live/L04/other.csv", b"x")
        self.assertEqual(live_setup.lecture_setup(3, root=self.root, env=self.env)["files"],
                         ["random_features.csv", "tSNE.html"])
        self.file("storage/live/L15/mdp.py", b"x = 1")
        self.file("storage/live/L15/setup_colab.sh", b"#!/bin/sh")
        self.file("storage/live/L15/checkpoint.pth", b"weights")
        self.assertEqual(live_setup.lecture_setup(14, root=self.root, env=self.env)["files"],
                         ["checkpoint.pth", "mdp.py"])

    def test_endpoint_always_returns_setup_without_directories(self):
        fresh = Path(self.tmp.name) / "fresh"
        env = fresh / ".venv-live"
        (env / "Scripts").mkdir(parents=True)
        (env / "Scripts/python.exe").write_bytes(b"")
        assert not (fresh / "storage").exists()
        assert not (env / "Lib" / "site-packages").exists()
        app = FastAPI()
        app.include_router(live.router)
        client = TestClient(app, base_url=BASE)
        try:
            with patch.object(live, "ROOT", fresh), \
                    patch.object(live, "ENV", env), \
                    patch.object(live, "live_course", FakeCourse()):
                response = client.get("/api/live/0/cells")
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(data["setup"], {"packages": [], "files": [], "assets": []})
                self.assertEqual(data["codes"], {"1": "print(0)"})
                self.assertFalse(data["installed"])
                self.assertEqual(data["installer"], "install-live-roll.bat")
        finally:
            client.close()

    def test_endpoint_adds_setup_without_breaking_existing_fields(self):
        self.dist("Torch-2.16.0.dist-info", "torch", "2.16.0")
        self.file("storage/live/L06/2layer.pt", b"weights-sentinel")
        self.file("storage/live/L06/digit.png", b"png-sentinel")
        self.file("storage/live/L06/secret.txt", b"secret-sentinel")
        l06_status = {
            "reserve_available": True,
            "reserve_ready": False,
            "reserve_accuracy": 0.9,
            "trained_file": None,
            "trained_accuracy": None,
            "dataset_ready": True,
        }
        weights = SimpleNamespace(status=lambda root: dict(l06_status))
        app = FastAPI()
        app.include_router(live.router)
        client = TestClient(app, base_url=BASE)
        try:
            with patch.object(live, "ROOT", self.root), \
                    patch.object(live, "ENV", self.env), \
                    patch.object(live, "live_course", FakeCourse()), \
                    patch.object(live, "_weights_actions", return_value=weights), \
                    patch.object(live_l02, "sources", return_value={1: "print(1)"}), \
                    patch.object(live_l03, "sources", return_value={1: "print(2)"}):
                response = client.get("/api/live/5/cells")
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(data["codes"], {"1": "print(5)"})
                self.assertEqual(data["notes"], {"1": "note"})
                self.assertEqual(data["explanations"],
                                 {"1": [{"start": 0, "end": 0, "summary": "s", "details": {}}]})
                self.assertFalse(data["installed"])
                self.assertEqual(data["installer"], "install-live-roll.bat")
                self.assertEqual(data["setup"], {
                    "packages": ["torch"],
                    "files": ["2layer.pt", "digit.png"],
                    "assets": ["2layer.pt", "cat.jpg", "data.zip", "digit.png",
                               "fox.jpg", "someones_epi.nii.gz"],
                    "l06": l06_status,
                })
                text = json.dumps(data, ensure_ascii=False)
                self.assertNotIn("sentinel", text)
                self.assertNotIn(str(self.root), text)

                # A read failure must not break loading the lecture.
                with patch.object(live_setup, "lecture_setup",
                                  side_effect=PermissionError("denied")):
                    broken = client.get("/api/live/5/cells")
                    self.assertEqual(broken.status_code, 200, broken.text)
                    body = broken.json()
                    self.assertEqual(body["codes"], {"1": "print(5)"})
                    self.assertEqual(body["setup"], {
                        "packages": [],
                        "files": [],
                        "assets": ["2layer.pt", "cat.jpg", "data.zip", "digit.png",
                                   "fox.jpg", "someones_epi.nii.gz"],
                        "l06": l06_status,
                    })
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
