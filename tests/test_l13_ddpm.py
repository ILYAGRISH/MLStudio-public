"""Tests for the lightweight L13 trained DDPM analog reserve."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import l13_ddpm, live, live_course

BASE = "http://127.0.0.1:18765"
KIT = ROOT / "course-reserve" / "examples" / "L13" / "ddpm-fmnist-28-analog"
PNG_SHA = "423c06666290ef3b46cfa39a413ecab065821dfb11867fef359e2db918c80e27"
METRICS_SHA = "09e12624fba1c711f44faa22436590db42b327e83d5193da36b61b5ec5d7568d"


class L13DdpmTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "root"
        dst = self.root / "course-reserve" / "examples" / "L13" / "ddpm-fmnist-28-analog"
        (dst / "samples").mkdir(parents=True)
        shutil.copyfile(KIT / "samples" / "0009.png", dst / "samples" / "0009.png")
        shutil.copyfile(KIT / "metrics.json", dst / "metrics.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_bundle_hashes_and_status_readonly(self):
        self.assertEqual(hashlib.sha256((KIT / "samples/0009.png").read_bytes()).hexdigest(), PNG_SHA)
        self.assertEqual(hashlib.sha256((KIT / "metrics.json").read_bytes()).hexdigest(), METRICS_SHA)
        self.assertFalse((self.root / "storage").exists())
        status = l13_ddpm.status(self.root)
        self.assertTrue(status["available"])
        self.assertFalse(status["reserve_ready"])
        self.assertFalse(status["is_original"])
        self.assertEqual(status["steps"], 4690)
        self.assertEqual(status["epochs"], 10)
        self.assertFalse((self.root / "storage").exists())
        self.assertEqual(hashlib.sha256(l13_ddpm.sample_bytes(self.root)).hexdigest(), PNG_SHA)
        series = l13_ddpm.series_payload(self.root)
        self.assertEqual(len(series["loss"]), 4690)
        self.assertEqual(len(series["lr"]), 4690)
        self.assertFalse((self.root / "storage").exists())

    def test_prepare_isolated_idempotent_and_repeat(self):
        msg = l13_ddpm.prepare(self.root)
        self.assertIn("mlstudio_ddpm_analog", msg)
        reserve = self.root / "storage/live/L13/mlstudio_ddpm_analog/ddpm-fmnist-28"
        self.assertEqual(hashlib.sha256((reserve / "samples/0009.png").read_bytes()).hexdigest(), PNG_SHA)
        self.assertEqual(hashlib.sha256((reserve / "metrics.json").read_bytes()).hexdigest(), METRICS_SHA)
        self.assertFalse((self.root / "storage/live/L13/ddpm-fmnist-28").exists())
        status = l13_ddpm.status(self.root)
        self.assertTrue(status["reserve_ready"])
        # idempotent second run and recovery of a missing reserve file
        l13_ddpm.prepare(self.root)
        (reserve / "metrics.json").unlink()
        l13_ddpm.prepare(self.root)
        self.assertTrue((reserve / "metrics.json").is_file())
        self.assertEqual((reserve / "samples/0009.png").read_bytes(), (KIT / "samples/0009.png").read_bytes())

    def test_prepare_conflict_never_overwrites(self):
        reserve = self.root / "storage/live/L13/mlstudio_ddpm_analog/ddpm-fmnist-28"
        (reserve / "samples").mkdir(parents=True)
        (reserve / "samples/0009.png").write_bytes(b"user file")
        with self.assertRaises(l13_ddpm.DdpmError) as ctx:
            l13_ddpm.prepare(self.root)
        self.assertIn("Конфликт", str(ctx.exception))
        self.assertEqual((reserve / "samples/0009.png").read_bytes(), b"user file")
        self.assertFalse((reserve / "metrics.json").exists())

    def test_corrupt_bundle_not_available_and_no_writes(self):
        (self.root / "course-reserve/examples/L13/ddpm-fmnist-28-analog/samples/0009.png").write_bytes(b"broken")
        status = l13_ddpm.status(self.root)
        self.assertFalse(status["available"])
        self.assertFalse(status["reserve_ready"])
        self.assertFalse((self.root / "storage").exists())
        with self.assertRaises(l13_ddpm.DdpmError):
            l13_ddpm.prepare(self.root)

    def test_templates_explicit_and_no_network(self):
        cells = live_course.lecture_cells(12)["codes"]
        templates = l13_ddpm.templates(cells)
        self.assertEqual(set(templates["codes"]), {"332", "333", "335"})
        joined = "\n".join(templates["codes"].values())
        for forbidden in ("edunet", "/content", "wget", "!pip", "unzip(", "torch.load"):
            self.assertNotIn(forbidden, joined)
        self.assertIn("l13_ddpm_require", templates["codes"]["332"])
        self.assertIn("l13_ddpm_visual_log as visual_log", templates["codes"]["335"])
        self.assertIn("samples/0009.png", templates["codes"]["332"] + "samples/0009.png")
        self.assertIsNone(l13_ddpm.templates({332: "other", 333: "other", 335: "other"}))

    def test_http_endpoints_readonly(self):
        app = FastAPI()
        app.include_router(live.router)
        client = TestClient(app, base_url=BASE)
        try:
            with patch.object(live, "ROOT", self.root):
                info = client.get("/api/live/12/ddpm-analog")
                self.assertEqual(info.status_code, 200)
                self.assertTrue(info.json()["available"])
                self.assertFalse(info.json()["reserve_ready"])
                img = client.get("/api/live/12/ddpm-analog/sample")
                self.assertEqual(img.status_code, 200)
                self.assertEqual(img.headers["content-type"], "image/png")
                self.assertEqual(hashlib.sha256(img.content).hexdigest(), PNG_SHA)
                series = client.get("/api/live/12/ddpm-analog/series")
                self.assertEqual(series.status_code, 200)
                self.assertEqual(len(series.json()["loss"]), 4690)
                self.assertFalse((self.root / "storage").exists())
        finally:
            client.close()

    def test_kernel_helper_verifies_prepared_reserve_only(self):
        import importlib.util
        helper_dir = self.root / "storage/live/L13"
        helper_dir.mkdir(parents=True)
        helper = helper_dir / (l13_ddpm.kernel_helper_name() + ".py")
        shutil.copyfile(l13_ddpm.KERNEL_FILE, helper)
        spec = importlib.util.spec_from_file_location("l13_ddpm_helper_test", helper)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        with self.assertRaises(FileNotFoundError):
            module.l13_ddpm_require()
        l13_ddpm.prepare(self.root)
        info = module.l13_ddpm_require()
        self.assertEqual(info["sample_sha256"], PNG_SHA)
        self.assertEqual(info["metrics_sha256"], METRICS_SHA)
        self.assertEqual(info["steps"], 4690)
        self.assertFalse(info["is_original"])
        self.assertTrue(Path(info["sample_path"]).is_file())

    def test_action_only_index_12(self):
        self.assertTrue(l13_ddpm.allowed(12, "l13:reserve"))
        self.assertFalse(l13_ddpm.allowed(11, "l13:reserve"))
        self.assertFalse(l13_ddpm.allowed(12, "l13:other"))


if __name__ == "__main__":
    unittest.main()
