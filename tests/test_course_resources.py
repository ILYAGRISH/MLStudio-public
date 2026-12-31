"""Unit tests for the read-only course materials catalog and action allowlists."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend import course_resources as cr
from backend import l13_ddpm, live_materials, live_setup_actions


class CourseResourcesCatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        source_root = cr.ROOT
        (self.root / "backend").mkdir(parents=True)
        for rel in ("backend/course_manifest.json",
                    "course-reserve/examples/manifest.json",
                    "course-reserve/animations/manifest.json"):
            src = source_root / rel
            if src.exists():
                dst = self.root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        for rel in ("course-reserve/examples", "course-reserve/animations"):
            src = source_root / rel
            if src.exists():
                shutil.copytree(src, self.root / rel, dirs_exist_ok=True)
        for src in source_root.glob("requirements-live*.txt"):
            shutil.copy2(src, self.root / src.name)
        (self.root / ".venv-live").mkdir()
        self.env = self.root / ".venv-live"
        self.patcher = mock.patch.multiple(cr, ROOT=self.root, ENV=self.env)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        # Avoid touching the real reading index / CIFAR state in this unit test.
        self.info_patcher = mock.patch.object(cr.reading_ui, "info", side_effect=self.fake_reading_info)
        self.info_patcher.start()
        self.addCleanup(self.info_patcher.stop)
        self.cifar_patcher = mock.patch.object(cr.cifar10_python, "status", side_effect=self.fake_cifar_status)
        self.cifar_patcher.start()
        self.addCleanup(self.cifar_patcher.stop)
        self.notebooks = []
        for index in range(15):
            path = self.root / f"L{index + 1:02d}.ipynb"
            path.write_text("{}", encoding="utf-8")
            self.notebooks.append(path)
        self.inspection = SimpleNamespace(available=True, notebooks=self.notebooks)
        self.catalog = [{"title": f"Курс {i + 1}", "chapters": []} for i in range(15)]
        self.installed_patcher = mock.patch.object(cr.live_setup, "installed_packages", return_value=[])
        self.installed_patcher.start()
        self.addCleanup(self.installed_patcher.stop)

    @staticmethod
    def fake_reading_info():
        return {
            "schema": "mlstudio.reading.info.v1",
            "packages_count": 15, "index_bindings": 694,
            "index_bytes": 233311298, "max_package_bytes": 42593607,
            "packages": [{"lecture": f"L{i:02d}", "bytes": 100, "images": i} for i in range(1, 16)],
            "archives_included": False, "network_downloads": False,
        }

    @staticmethod
    def fake_cifar_status(index, root=None):
        return {
            "schema": "mlstudio.cifar10_python.status.v1", "index": index, "lecture": "L06",
            "supported_lectures": ["L06", "L07", "L08", "L10", "L13"],
            "archive": {"name": "cifar-10-python.tar.gz", "bytes": 170498071,
                        "per_lecture_bytes": 186214026, "all_lectures_bytes": 931070130},
            "cache": {"state": "missing", "reason": None},
            "lectures": [
                {"lecture": name, "state": "missing", "files_present": 0, "files_total": 7,
                 "bytes_present": 0, "bytes_needed": 186214026, "reason": None, "current": name == "L06"}
                for name in ["L06", "L07", "L08", "L10", "L13"]
            ],
        }

    def snapshot(self):
        return sorted((str(p.relative_to(self.root)), p.stat().st_size)
                      for p in self.root.rglob("*") if p.is_file())

    def build(self):
        return cr.build_overview(self.catalog, self.inspection)

    def test_overview_is_read_only_15_lectures_and_real_declarations(self):
        before = self.snapshot()
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network!")):
            data = self.build()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(data["schema"], "mlstudio.course_resources.overview.v1")
        self.assertTrue(data["read_only"])
        self.assertEqual(len(data["lectures"]), 15)
        self.assertEqual(data["summary"]["lectures"], 15)
        self.assertEqual(data["summary"]["notebooks_ready"], 15)
        self.assertEqual(data["summary"]["libraries_ready"], 0)
        self.assertEqual(data["summary"]["by_state"]["conflict"], 0)
        self.assertEqual(data["special"]["cifar10"]["lectures"], ["L06", "L07", "L08", "L10", "L13"])
        self.assertEqual(data["special"]["illustrations"]["packages"], 15)
        self.assertEqual(data["special"]["illustrations"]["bindings"], 694)
        # The three GitHub-capable files expose both fixed actions and no invented sources.
        compatible = []
        for lecture in data["lectures"]:
            for item in lecture["items"]:
                if len(item["sources"]) > 1:
                    compatible.append((lecture["lecture"], item["name"], item["sources"]))
        self.assertEqual({(lec, name) for lec, name, _ in compatible}, {
            ("L05", "universal_approximation.mp4"),
            ("L11", "cat.png"), ("L15", "checkpoint.pth"),
        })
        for lecture, name, sources in compatible:
            self.assertEqual([s["id"] for s in sources], ["original", "github"])
            self.assertEqual([s["action"] for s in sources], [f"asset:{name}", f"github:{name}"])
        # Every catalog action is already allowlisted by the real backend modules.
        for lecture in data["lectures"]:
            for item in lecture["items"]:
                for source in item["sources"]:
                    action = source["action"]
                    index = lecture["index"]
                    if action.startswith("asset:") or action.startswith("data:"):
                        self.assertTrue(live_setup_actions.allowed(index, action), action)
                    elif action.startswith("github:"):
                        self.assertTrue(live_materials.allowed(index, action), action)
                    elif action == "weights:reserve":
                        self.assertEqual(index, 5)
                    elif action == "l13:reserve":
                        self.assertTrue(l13_ddpm.allowed(index, action), action)
                    else:
                        self.fail(f"unexpected action in catalog: {action}")
                if item["selectable"]:
                    self.assertFalse(any(s["action"].startswith("install:") for s in item["sources"]))
        # No absolute/internal paths leaked into the public payload.
        serialized = json.dumps(data, ensure_ascii=False)
        self.assertNotIn(str(self.root), serialized)
        self.assertNotIn(str(self.root).replace("\\", "/"), serialized)
        self.assertNotIn("C:\\", serialized)
        # .venv-live is displayed separately and never becomes a bulk queue item.
        self.assertIn(".venv-live", data["notice"])
        for lecture in data["lectures"]:
            for item in lecture["items"]:
                self.assertNotEqual(item["kind"], "library")

    def test_asset_status_present_unverified_ready_and_unsafe_directory(self):
        lecture = self.root / "storage" / "live" / "L08"
        lecture.mkdir(parents=True)
        dest = lecture / "imagenet_class_index.json"
        dest.write_text("{}", encoding="utf-8")
        data = self.build()
        item = next(i for i in data["lectures"][7]["items"] if i["name"] == "imagenet_class_index.json")
        self.assertEqual(item["state"], "unverified")
        self.assertFalse(item["selectable"])
        manifest = {"lecture": "L08", "resources": {
            "imagenet_class_index.json": {
                "name": "imagenet_class_index.json", "destination": "storage/live/L08/imagenet_class_index.json",
                "bytes": dest.stat().st_size,
            }
        }}
        (lecture / "live_assets.json").write_text(json.dumps(manifest), encoding="utf-8")
        data = self.build()
        item = next(i for i in data["lectures"][7]["items"] if i["name"] == "imagenet_class_index.json")
        self.assertEqual(item["state"], "ready")
        self.assertFalse(item["selectable"])
        # A directory at the requested file path is reported as a conflict, never selected.
        dest.unlink()
        dest.mkdir()
        data = self.build()
        item = next(i for i in data["lectures"][7]["items"] if i["name"] == "imagenet_class_index.json")
        self.assertEqual(item["state"], "conflict")
        self.assertFalse(item["selectable"])

    def test_data_anscombe_local_states_and_no_overwrite(self):
        raw = self.root / "storage" / "datasets" / "anscombe" / "raw" / "anscombe.csv"
        raw.parent.mkdir(parents=True)
        rows = ["dataset,x,y"] + [f"set,{n},{n * 2}" for n in range(44)]
        raw.write_text("\n".join(rows) + "\n", encoding="utf-8")
        data = self.build()
        item = next(i for i in data["lectures"][1]["items"] if i["name"] == "anscombe.csv")
        self.assertEqual(item["state"], "unverified")
        self.assertTrue(item["offline"])
        self.assertTrue(item["selectable"])
        self.assertEqual(item["sources"][0]["action"], "data:anscombe")
        manifest = self.root / "storage" / "datasets" / "anscombe" / "source.json"
        manifest.write_text('{"title":"Anscombe"}', encoding="utf-8")
        data = self.build()
        item = next(i for i in data["lectures"][1]["items"] if i["name"] == "anscombe.csv")
        self.assertEqual(item["state"], "ready")
        self.assertFalse(item["selectable"])
        raw.write_bytes(b"broken")
        data = self.build()
        item = next(i for i in data["lectures"][1]["items"] if i["name"] == "anscombe.csv")
        self.assertEqual(item["state"], "conflict")
        self.assertFalse(item["selectable"])
        self.assertEqual(raw.read_bytes(), b"broken")

    def test_reserves_and_github_sources_are_explicit(self):
        data = self.build()
        l05 = next(i for i in data["lectures"][4]["items"] if i["kind"] == "reserve")
        self.assertEqual(l05["state"], "ready")
        self.assertFalse(l05["selectable"])
        self.assertTrue(l05["not_author_original"])
        self.assertEqual(l05["sources"], [])
        l06 = next(i for i in data["lectures"][5]["items"] if i["name"] == "Резервные веса FCNet ML Studio")
        self.assertEqual((l06["state"], l06["selectable"], l06["offline"]), ("available", True, True))
        self.assertEqual(l06["sources"][0]["action"], "weights:reserve")
        l13 = next(i for i in data["lectures"][12]["items"] if i["name"] == "Учебный аналог DDPM Fashion-MNIST")
        self.assertEqual((l13["state"], l13["selectable"], l13["offline"]), ("available", True, True))
        self.assertEqual(l13["sources"][0]["action"], "l13:reserve")
        # A mismatching user file at a GitHub-capable destination is preserved and not selected.
        work = self.root / "storage" / "live" / "L05"
        work.mkdir(parents=True)
        (work / "universal_approximation.mp4").write_bytes(b"user file")
        data = self.build()
        item = next(i for i in data["lectures"][4]["items"] if i["name"] == "universal_approximation.mp4")
        self.assertEqual(item["state"], "unverified")
        self.assertFalse(item["selectable"])
        self.assertEqual((work / "universal_approximation.mp4").read_bytes(), b"user file")

    def test_existing_allowlists_reject_unsafe_actions_and_keep_three_github_urls(self):
        self.assertEqual(len(live_materials.MATERIALS), 3)
        for index, action in [(4, "github:universal_approximation.mp4"),
                              (10, "github:cat.png"), (14, "github:checkpoint.pth")]:
            self.assertTrue(live_materials.allowed(index, action))
        for bad in ("github:../checkpoint.pth", "github:checkpoint.pth?x=1", "github:https://evil.invalid/x"):
            self.assertFalse(live_materials.allowed(14, bad))
        for bad in ("asset:../secret", "asset:https://evil.invalid/x", "data:https://evil.invalid/x",
                    "install:l06-start", "install:l03", "asset:unknown.txt"):
            self.assertFalse(live_setup_actions.allowed(4, bad))
        self.assertTrue(live_setup_actions.allowed(4, "asset:lc_mnist_weights.txt"))
        self.assertTrue(live_setup_actions.allowed(1, "data:anscombe"))


if __name__ == "__main__":
    unittest.main()
