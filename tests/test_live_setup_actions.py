"""Isolated tests for allowlisted live lecture preparation actions.

All filesystem checks run in temporary directories; subprocesses and network
tools are mocked, so no real packages, datasets or metadata are changed.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend import live_setup_actions as actions
from tools import download_airline, download_mnist, live_assets

SENSITIVE = "token=abc C:\\Users\\private\\secret https://evil.example/?key=secret"


def completed(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class LiveSetupActionsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "root"
        self.root.mkdir()
        patcher = patch.object(actions, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def make_venv_python(self):
        return self.write(".venv-live/Scripts/python.exe", b"fake")

    def make_kernel(self):
        return self.write(".venv-live/share/jupyter/kernels/python3/kernel.json", b"{}")

    def make_ready_env(self):
        self.make_venv_python()
        self.make_kernel()

    def run_calls(self, result=None):
        calls = []

        def fake_run(args, **kwargs):
            calls.append((list(args), dict(kwargs)))
            if isinstance(result, BaseException):
                raise result
            return result or completed()

        return calls, fake_run

    def test_setup_error_is_exception(self):
        self.assertTrue(issubclass(actions.SetupError, Exception))
        with self.assertRaises(actions.SetupError):
            actions.perform(5, "install:l05")

    def test_allowed_install_allowlist(self):
        for index in range(15):
            self.assertTrue(actions.allowed(index, "install:base"))
        for index in (-1, 15, True, False, "0", None, 1.0):
            self.assertFalse(actions.allowed(index, "install:base"))

        for index in range(15):
            own = f"l{index + 1:02d}"
            for number in range(4, 16):
                action = f"install:l{number:02d}"
                self.assertEqual(actions.allowed(index, action),
                                 index >= 3 and action == f"install:{own}")
        self.assertTrue(actions.allowed(2, "install:l03"))
        self.assertFalse(actions.allowed(2, "install:l04"))
        self.assertFalse(actions.allowed(3, "install:l03"))
        self.assertTrue(actions.allowed(5, "install:l06-start"))
        for index in range(15):
            if index != 5:
                self.assertFalse(actions.allowed(index, "install:l06-start"))

        for action in ("", "install:", "install:l00", "install:l16", "install:l06-start ",
                       "install:l06; calc", "install:l06 --extra", "install:../l06",
                       "base", "l06", "install:base\x00", "install:L06"):
            for index in range(15):
                self.assertFalse(actions.allowed(index, action), action)
        for bad in (None, 5, b"install:base", ["install:base"]):
            self.assertFalse(actions.allowed(0, bad))

    def test_allowed_assets_exact_catalog_only_own_safe_resources(self):
        checked = 0
        for lecture, resources in live_assets.CATALOG.items():
            index = int(lecture[1:]) - 1
            for name, resource in resources.items():
                action = f"asset:{name}"
                expected = bool(resource.url) and not resource.manual
                self.assertEqual(actions.allowed(index, action), expected,
                                 (lecture, name))
                checked += 1
                for other_index in range(max(0, index - 1), min(15, index + 2)):
                    if other_index == index:
                        continue
                    other = f"L{other_index + 1:02d}"
                    if name not in live_assets.CATALOG.get(other, {}):
                        self.assertFalse(actions.allowed(other_index, action))
                self.assertFalse(actions.allowed(index, action + " "))
                self.assertFalse(actions.allowed(index, action + ":extra"))
        self.assertGreater(checked, 20)
        self.assertFalse(actions.allowed(4, "asset:2layer.pt"))
        self.assertFalse(actions.allowed(7, "asset:2layer.pt"))
        self.assertFalse(actions.allowed(5, "asset:test.jpg"))
        self.assertFalse(actions.allowed(3, "asset:tSNE.html"))
        self.assertFalse(actions.allowed(4, "asset:focal_loss.py"))
        self.assertFalse(actions.allowed(14, "asset:setup_colab.sh"))
        self.assertFalse(actions.allowed(14, "asset:mdp.py"))
        for action in ("asset:", "asset:../2layer.pt", "asset:..\\2layer.pt",
                       "asset:storage/live/L06/2layer.pt", "asset:2layer.pt\x00"):
            self.assertFalse(actions.allowed(5, action), action)
        for index in (0, 1, 2):
            self.assertFalse(actions.allowed(index, "asset:2layer.pt"))

    def test_allowed_data_actions(self):
        cases = {
            "data:anscombe": {1},
            "data:airline": {8},
            "data:mnist": {4, 6, 11},
            "data:l03": {2},
        }
        for action, expected_indices in cases.items():
            for index in range(15):
                self.assertEqual(actions.allowed(index, action),
                                 index in expected_indices, (index, action))
        for index in range(15):
            for action in ("data:", "data:unknown", "data:anscombe ", "data:../../etc",
                           "data:airline --offline", "data:mnist; calc", "data:l04"):
                self.assertFalse(actions.allowed(index, action), (index, action))

    def test_perform_rechecks_allowlist_and_ignores_client_commands(self):
        with patch.object(actions, "allowed", return_value=True), \
                patch.object(actions.live_assets, "fetch") as fetch, \
                patch.object(actions.subprocess, "run") as run:
            cases = [
                (0, "asset:2layer.pt"),
                (5, "asset:../2layer.pt"),
                (5, "asset:test.jpg"),
                (5, "asset:setup_colab.sh"),
                (1, "data:mnist"),
                (5, "data:l03"),
                (2, "install:l05"),
                (5, "install:l00"),
                (5, "install:l06; calc"),
                (5, "install:base && calc"),
                (-1, "install:base"),
                (15, "install:base"),
                (True, "install:base"),
            ]
            for index, action in cases:
                with self.subTest(index=index, action=action):
                    with self.assertRaises(actions.SetupError) as caught:
                        actions.perform(index, action)
                    text = str(caught.exception)
                    self.assertEqual(text, actions._UNAVAILABLE)
                    self.assertNotIn("calc", text)
            fetch.assert_not_called()
            run.assert_not_called()

    def test_install_base_creates_venv_and_uses_exact_uv_argv(self):
        calls = []

        def fake_run(args, **kwargs):
            calls.append((list(args), dict(kwargs)))
            if args[:2] == ["uv", "venv"] or args[:3] == ["uv", "pip", "install"]:
                self.make_venv_python()
                self.make_kernel()
            return completed()

        with patch.object(actions.subprocess, "run", side_effect=fake_run):
            result = actions.perform(0, "install:base")
        self.assertIsInstance(result, str)
        self.assertTrue(result.strip())
        self.assertEqual([args for args, _ in calls], [
            ["uv", "venv", "--python", "3.12", ".venv-live"],
            ["uv", "pip", "install", "--python", ".venv-live",
             "-r", "requirements-live-roll.txt"],
            [str(self.root / ".venv-live" / "Scripts" / "python.exe"),
             "-X", "utf8", "-m", "tools.live_roll_setup",
             "--group", "base", "--require", "base"],
        ])
        for _, kwargs in calls:
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertIs(kwargs["shell"], False)
            self.assertGreater(kwargs["timeout"], 0)
            self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
            self.assertIs(kwargs["stdout"], subprocess.PIPE)
            self.assertIs(kwargs["stderr"], subprocess.PIPE)
            if os.name == "nt":
                self.assertTrue(kwargs["creationflags"])
        self.assertFalse((self.root / ".venv").exists())

    def test_install_existing_env_and_l06_start_group(self):
        self.make_ready_env()
        calls, fake_run = self.run_calls()
        with patch.object(actions.subprocess, "run", side_effect=fake_run):
            result = actions.perform(5, "install:l06-start")
        self.assertTrue(result)
        self.assertEqual([args for args, _ in calls], [
            ["uv", "pip", "install", "--python", ".venv-live",
             "-r", "requirements-live-roll.txt",
             "-r", "requirements-live-roll-l06-start.txt"],
            [str(self.root / ".venv-live" / "Scripts" / "python.exe"),
             "-X", "utf8", "-m", "tools.live_roll_setup",
             "--group", "base", "--group", "l06-start",
             "--require", "base", "--require", "l06-start"],
        ])
        self.assertFalse((self.root / ".venv").exists())

    def test_install_all_lecture_groups_match_bat_aliases(self):
        self.make_ready_env()
        cases = [
            (2, "install:l03", "requirements-live-l03.txt", None),
            (3, "install:l04", "requirements-live-roll-l04.txt", "l04"),
            (4, "install:l05", "requirements-live-roll-vision.txt", "vision"),
            (5, "install:l06", "requirements-live-roll-vision.txt", "vision"),
            (6, "install:l07", "requirements-live-roll-vision.txt", "vision"),
            (7, "install:l08", "requirements-live-roll-vision.txt", "vision"),
            (8, "install:l09", "requirements-live-roll-l09.txt", "l09"),
            (9, "install:l10", "requirements-live-roll-l10.txt", "l10"),
            (10, "install:l11", "requirements-live-roll-l11.txt", "l11"),
            (11, "install:l12", "requirements-live-roll-vision.txt", "vision"),
            (12, "install:l13", "requirements-live-roll-l13.txt", "l13"),
            (13, "install:l14", "requirements-live-roll-l14.txt", "l14"),
            (14, "install:l15", "requirements-live-roll-l15.txt", "l15"),
        ]
        for index, action, requirement, diagnostic_group in cases:
            with self.subTest(index=index, action=action):
                calls, fake_run = self.run_calls()
                with patch.object(actions.subprocess, "run", side_effect=fake_run):
                    result = actions.perform(index, action)
                self.assertTrue(result)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0][0], [
                    "uv", "pip", "install", "--python", ".venv-live",
                    "-r", "requirements-live-roll.txt",
                    "-r", requirement,
                ])
                diagnostic_args = [
                    str(self.root / ".venv-live" / "Scripts" / "python.exe"),
                    "-X", "utf8", "-m", "tools.live_roll_setup",
                    "--group", "base",
                ]
                requires = ["--require", "base"]
                if diagnostic_group:
                    diagnostic_args += ["--group", diagnostic_group]
                    requires += ["--require", diagnostic_group]
                self.assertEqual(calls[1][0], diagnostic_args + requires)
                self.assertNotIn(".venv", calls[0][0][1:4])
                self.assertIs(calls[0][1]["shell"], False)

    def test_install_refuses_non_empty_incomplete_venv_with_clear_error(self):
        stale = self.write(".venv-live/stale-file.txt", b"user data")
        with patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        run.assert_not_called()
        text = str(caught.exception)
        self.assertIn(".venv-live", text)
        self.assertIn("Python", text)
        self.assertEqual(stale.read_bytes(), b"user data")

    def test_install_checks_python_and_kernel_spec_after_uv_success(self):
        self.make_venv_python()
        with patch.object(actions.subprocess, "run", return_value=completed()) as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        self.assertEqual(run.call_count, 1)
        self.assertIn("ядро Jupyter", str(caught.exception))
        self.assertNotIn("C:\\", str(caught.exception))

        new_root = Path(tempfile.mkdtemp(dir=self.root.parent))
        self.addCleanup(lambda: __import__("shutil").rmtree(new_root, ignore_errors=True))
        with patch.object(actions, "ROOT", new_root), \
                patch.object(actions.subprocess, "run", return_value=completed()) as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        self.assertEqual(run.call_count, 2)
        self.assertIn("Python", str(caught.exception))

    def test_install_diagnostics_failure_is_safe(self):
        self.make_ready_env()
        calls = []

        def fake_run(args, **kwargs):
            calls.append(list(args))
            if args[:3] == ["uv", "pip", "install"]:
                return completed()
            return completed(1, SENSITIVE, SENSITIVE)

        with patch.object(actions.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        self.assertEqual(len(calls), 2)
        text = str(caught.exception)
        self.assertIn("проверка окружения", text)
        for forbidden in ("token", "secret", "C:\\", "Users", "https://", "evil"):
            self.assertNotIn(forbidden, text)

    def test_install_errors_are_safe_and_timeouts_are_limited(self):
        with patch.object(actions.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        self.assertIn("uv", str(caught.exception))
        self.assertNotIn("C:\\", str(caught.exception))

        with patch.object(actions.subprocess, "run", side_effect=subprocess.TimeoutExpired(
                cmd=["uv"], timeout=1)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        self.assertIn("время", str(caught.exception))
        self.assertNotIn("TimeoutExpired", str(caught.exception))

        self.make_ready_env()
        with patch.object(actions.subprocess, "run",
                          return_value=completed(1, SENSITIVE, SENSITIVE)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(0, "install:base")
        text = str(caught.exception)
        self.assertIn("Не удалось установить", text)
        for forbidden in ("token", "secret", "C:\\", "Users", "https://", "evil"):
            self.assertNotIn(forbidden, text)

    def test_asset_uses_catalog_fetch_with_root_and_never_overwrites(self):
        for status in ("downloaded", "reused"):
            with self.subTest(status=status), \
                    patch.object(actions.live_assets, "fetch",
                                 return_value={"status": status}) as fetch:
                result = actions.perform(5, "asset:2layer.pt")
            fetch.assert_called_once_with("L06", "2layer.pt", root=self.root)
            self.assertEqual(result, "Файл подготовлен.")

        with patch.object(actions.live_assets, "fetch",
                          return_value={"status": "exists"}) as fetch:
            result = actions.perform(5, "asset:2layer.pt")
        fetch.assert_called_once_with("L06", "2layer.pt", root=self.root)
        self.assertEqual(result, "Файл уже на месте и не перезаписан.")

    def test_asset_status_is_checked_explicitly(self):
        for result in (None, {}, {"status": "unknown"}, "downloaded",
                       {"status": None}):
            with self.subTest(result=result), \
                    patch.object(actions.live_assets, "fetch",
                                 return_value=result) as fetch:
                with self.assertRaises(actions.SetupError) as caught:
                    actions.perform(5, "asset:2layer.pt")
            fetch.assert_called_once_with("L06", "2layer.pt", root=self.root)
            text = str(caught.exception)
            self.assertIn("Не удалось подтвердить", text)
            self.assertNotIn("2layer.pt", text)
            self.assertNotIn("C:\\", text)

    def test_asset_errors_are_short_safe_and_classify_timeout(self):
        cases = [
            (TimeoutError("https://evil.example/secret"), ["2layer.pt", "время"]),
            (live_assets.AssetError("https://edunet.kea.su/secret: тайм-аут загрузки"),
             ["2layer.pt", "время"]),
            (live_assets.AssetError("https://edunet.kea.su/secret: сетевая ошибка"),
             ["2layer.pt"]),
            (RuntimeError(SENSITIVE), ["2layer.pt"]),
        ]
        for error, expected in cases:
            with self.subTest(error=type(error).__name__):
                with patch.object(actions.live_assets, "fetch", side_effect=error):
                    with self.assertRaises(actions.SetupError) as caught:
                        actions.perform(5, "asset:2layer.pt")
                text = str(caught.exception)
                self.assertLess(len(text), 250)
                for part in expected:
                    self.assertIn(part, text)
                for forbidden in ("token", "secret", "C:\\", "Users", "https://",
                                  "edunet", "evil", "RuntimeError"):
                    self.assertNotIn(forbidden, text)

    def test_anscombe_existing_files_are_not_touched_or_rewritten(self):
        raw = self.write(
            "storage/datasets/anscombe/raw/anscombe.csv",
            b"dataset,x,y\n" + b"I,1,2\n" * 44,
        )
        manifest = self.write("storage/datasets/anscombe/source.json", b'{"custom":1}')
        before_raw, before_manifest = raw.read_bytes(), manifest.read_bytes()
        with patch.object(actions.subprocess, "run") as run:
            result = actions.perform(1, "data:anscombe")
        run.assert_not_called()
        self.assertEqual(result, "Данные Anscombe уже подготовлены.")
        self.assertEqual(raw.read_bytes(), before_raw)
        self.assertEqual(manifest.read_bytes(), before_manifest)

    def test_anscombe_missing_uses_fixed_module_with_outside_timeout(self):
        calls, fake_run = self.run_calls()
        with patch.object(actions.subprocess, "run", side_effect=fake_run):
            result = actions.perform(1, "data:anscombe")
        self.assertEqual(result, "Данные Anscombe подготовлены.")
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args, [sys.executable, "-X", "utf8", "-B", "-m", "tools.live_data"])
        self.assertEqual(kwargs["cwd"], self.root)
        self.assertIs(kwargs["shell"], False)
        self.assertGreater(kwargs["timeout"], 0)
        if os.name == "nt":
            self.assertTrue(kwargs["creationflags"])

    def test_anscombe_errors_and_unsafe_existing_files(self):
        def fresh_root():
            path = Path(tempfile.mkdtemp(dir=self.root.parent))
            self.addCleanup(lambda p=path: __import__("shutil").rmtree(p, ignore_errors=True))
            return path

        bad_raw = self.write("storage/datasets/anscombe/raw/anscombe.csv", b"not anscombe")
        self.assertEqual(bad_raw.read_bytes(), b"not anscombe")
        with patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(1, "data:anscombe")
        run.assert_not_called()
        self.assertIn("Anscombe", str(caught.exception))
        self.assertNotIn("storage", str(caught.exception))
        self.assertEqual(bad_raw.read_bytes(), b"not anscombe")

        new_root = fresh_root()
        manifest = new_root / "storage/datasets/anscombe/source.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_bytes(b'{"custom":1}')
        with patch.object(actions, "ROOT", new_root), \
                patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(1, "data:anscombe")
        run.assert_not_called()
        self.assertIn("не полностью", str(caught.exception))
        self.assertEqual(manifest.read_bytes(), b'{"custom":1}')

        new_root = fresh_root()
        raw = new_root / "storage/datasets/anscombe/raw/anscombe.csv"
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b"x")
        manifest = new_root / "storage/datasets/anscombe/source.json"
        manifest.write_bytes(b"custom")
        with patch.object(actions, "ROOT", new_root), \
                patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError):
                actions.perform(1, "data:anscombe")
        run.assert_not_called()
        self.assertEqual(raw.read_bytes(), b"x")
        self.assertEqual(manifest.read_bytes(), b"custom")

        new_root = fresh_root()
        storage = new_root / "storage"
        storage.write_bytes(b"file instead of directory")
        with patch.object(actions, "ROOT", new_root), \
                patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError):
                actions.perform(1, "data:anscombe")
        run.assert_not_called()
        self.assertEqual(storage.read_bytes(), b"file instead of directory")

    def test_anscombe_subprocess_timeout_and_failure_are_safe(self):
        with patch.object(actions.subprocess, "run", side_effect=subprocess.TimeoutExpired(
                cmd=["python"], timeout=1)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(1, "data:anscombe")
        text = str(caught.exception)
        self.assertIn("Anscombe", text)
        self.assertIn("время", text)
        self.assertNotIn("TimeoutExpired", text)

        with patch.object(actions.subprocess, "run",
                          return_value=completed(1, SENSITIVE, SENSITIVE)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(1, "data:anscombe")
        text = str(caught.exception)
        for forbidden in ("token", "secret", "C:\\", "Users", "https://", "evil"):
            self.assertNotIn(forbidden, text)

    def test_airline_already_prepared_does_not_rewrite_data_or_metadata(self):
        base = self.root / "storage" / "datasets" / "airline"
        raw = base / "raw" / download_airline.FILENAME
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b"user-airline")
        manifest = base / "source.json"
        manifest.write_bytes(b"custom-metadata")
        with patch.object(actions.download_airline, "validate_file") as validate, \
                patch.object(actions.download_airline, "verify_dataset",
                             return_value={}) as verify, \
                patch.object(actions.download_airline, "download_dataset") as download:
            result = actions.perform(8, "data:airline")
        self.assertEqual(result, "Данные AirPassengers уже подготовлены.")
        validate.assert_called_once_with(raw)
        verify.assert_called_once_with(base)
        download.assert_not_called()
        self.assertEqual(raw.read_bytes(), b"user-airline")
        self.assertEqual(manifest.read_bytes(), b"custom-metadata")

    def test_airline_missing_and_partial_calls_fixed_tool_with_temp_root(self):
        base = self.root / "storage" / "datasets" / "airline"
        with patch.object(actions.download_airline, "download_dataset",
                          return_value={}) as download:
            result = actions.perform(8, "data:airline")
        download.assert_called_once_with(root=base)
        self.assertEqual(result, "Данные AirPassengers подготовлены.")

        # A valid raw file without metadata is handed to the standard tool to
        # create source.json; the raw file itself is reused without network.
        raw = base / "raw" / download_airline.FILENAME
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(b"valid")
        with patch.object(actions.download_airline, "validate_file"), \
                patch.object(actions.download_airline, "download_dataset",
                             return_value={}) as download:
            result = actions.perform(8, "data:airline")
        download.assert_called_once_with(root=base)
        self.assertEqual(result, "Данные AirPassengers подготовлены.")
        self.assertEqual(raw.read_bytes(), b"valid")

    def test_airline_corrupt_or_incomplete_files_are_not_overwritten(self):
        base = self.root / "storage" / "datasets" / "airline"
        raw = base / "raw" / download_airline.FILENAME
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b"user-broken")
        with patch.object(actions.download_airline, "validate_file",
                          side_effect=ValueError(SENSITIVE)), \
                patch.object(actions.download_airline, "download_dataset") as download:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(8, "data:airline")
        download.assert_not_called()
        self.assertEqual(raw.read_bytes(), b"user-broken")
        text = str(caught.exception)
        for forbidden in ("token", "secret", "C:\\", "https://", "evil"):
            self.assertNotIn(forbidden, text)

        raw.unlink()
        manifest = base / "source.json"
        manifest.write_bytes(b"user-metadata")
        with patch.object(actions.download_airline, "download_dataset") as download:
            with self.assertRaises(actions.SetupError):
                actions.perform(8, "data:airline")
        download.assert_not_called()
        self.assertEqual(manifest.read_bytes(), b"user-metadata")

    def test_airline_tool_failure_is_safe_and_classifies_timeout(self):
        base = self.root / "storage" / "datasets" / "airline"
        with patch.object(actions.download_airline, "download_dataset",
                          side_effect=TimeoutError(SENSITIVE)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(8, "data:airline")
        text = str(caught.exception)
        self.assertIn("AirPassengers", text)
        self.assertIn("время", text)
        for forbidden in ("token", "secret", "C:\\", "https://", "evil"):
            self.assertNotIn(forbidden, text)

        with patch.object(actions.download_airline, "download_dataset",
                          side_effect=ValueError(SENSITIVE)) as download:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(8, "data:airline")
        self.assertTrue(download.called)
        text = str(caught.exception)
        self.assertIn("AirPassengers", text)
        for forbidden in ("token", "secret", "C:\\", "https://", "evil"):
            self.assertNotIn(forbidden, text)
        self.assertFalse((base / "raw" / download_airline.FILENAME).exists())

    def test_mnist_already_prepared_for_all_supported_lectures(self):
        base = self.root / "storage" / "datasets" / "mnist"
        raw_dir = base / "raw"
        raw_dir.mkdir(parents=True)
        raw_paths = []
        for spec in download_mnist.FILES:
            path = raw_dir / spec["name"]
            path.write_bytes(b"user-" + spec["name"].encode())
            raw_paths.append((path, path.read_bytes()))
        manifest = base / "source.json"
        manifest.write_bytes(b"user-mnist-metadata")
        for index in (4, 6, 11):
            with self.subTest(index=index), \
                    patch.object(actions.download_mnist, "validate_file") as validate, \
                    patch.object(actions.download_mnist, "verify_dataset",
                                 return_value={}) as verify, \
                    patch.object(actions.download_mnist, "download_dataset") as download:
                result = actions.perform(index, "data:mnist")
            self.assertEqual(result, "Данные MNIST уже подготовлены.")
            self.assertEqual(validate.call_count, len(download_mnist.FILES))
            verify.assert_called_once_with(base)
            download.assert_not_called()
            for path, payload in raw_paths:
                self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(manifest.read_bytes(), b"user-mnist-metadata")

    def test_mnist_missing_files_call_fixed_tool_and_preserve_existing(self):
        base = self.root / "storage" / "datasets" / "mnist"
        raw_dir = base / "raw"
        raw_dir.mkdir(parents=True)
        existing = []
        for spec in download_mnist.FILES[:-1]:
            path = raw_dir / spec["name"]
            path.write_bytes(b"valid-" + spec["name"].encode())
            existing.append((path, path.read_bytes()))
        with patch.object(actions.download_mnist, "validate_file") as validate, \
                patch.object(actions.download_mnist, "verify_dataset") as verify, \
                patch.object(actions.download_mnist, "download_dataset",
                             return_value={}) as download:
            result = actions.perform(4, "data:mnist")
        self.assertEqual(result, "Данные MNIST подготовлены.")
        self.assertEqual(validate.call_count, len(download_mnist.FILES) - 1)
        verify.assert_not_called()
        download.assert_called_once_with(root=base)
        for path, payload in existing:
            self.assertEqual(path.read_bytes(), payload)
        self.assertFalse((raw_dir / download_mnist.FILES[-1]["name"]).exists())

    def test_mnist_corrupt_or_incomplete_data_is_not_overwritten(self):
        base = self.root / "storage" / "datasets" / "mnist"
        raw_dir = base / "raw"
        raw_dir.mkdir(parents=True)
        raw = raw_dir / download_mnist.FILES[0]["name"]
        raw.write_bytes(b"user-broken")
        with patch.object(actions.download_mnist, "validate_file",
                          side_effect=ValueError(SENSITIVE)), \
                patch.object(actions.download_mnist, "download_dataset") as download:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(4, "data:mnist")
        download.assert_not_called()
        self.assertEqual(raw.read_bytes(), b"user-broken")
        text = str(caught.exception)
        for forbidden in ("token", "secret", "C:\\", "https://", "evil"):
            self.assertNotIn(forbidden, text)

        raw.unlink()
        manifest = base / "source.json"
        manifest.write_bytes(b"user-metadata")
        with patch.object(actions.download_mnist, "download_dataset") as download:
            with self.assertRaises(actions.SetupError):
                actions.perform(4, "data:mnist")
        download.assert_not_called()
        self.assertEqual(manifest.read_bytes(), b"user-metadata")

        manifest.unlink()
        for spec in download_mnist.FILES:
            (raw_dir / spec["name"]).write_bytes(b"valid")
        raw.write_bytes(b"broken-again")
        with patch.object(actions.download_mnist, "validate_file",
                          side_effect=ValueError("bad")), \
                patch.object(actions.download_mnist, "download_dataset") as download:
            with self.assertRaises(actions.SetupError):
                actions.perform(4, "data:mnist")
        download.assert_not_called()
        self.assertEqual(raw.read_bytes(), b"broken-again")

    def test_mnist_corrupt_manifest_is_not_rewritten(self):
        base = self.root / "storage" / "datasets" / "mnist"
        raw_dir = base / "raw"
        raw_dir.mkdir(parents=True)
        for spec in download_mnist.FILES:
            (raw_dir / spec["name"]).write_bytes(b"valid")
        manifest = base / "source.json"
        manifest.write_bytes(b"tampered")
        with patch.object(actions.download_mnist, "validate_file"), \
                patch.object(actions.download_mnist, "verify_dataset",
                             side_effect=ValueError(SENSITIVE)), \
                patch.object(actions.download_mnist, "download_dataset") as download:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(4, "data:mnist")
        download.assert_not_called()
        self.assertEqual(manifest.read_bytes(), b"tampered")
        text = str(caught.exception)
        for forbidden in ("token", "secret", "C:\\", "https://", "evil"):
            self.assertNotIn(forbidden, text)

    def test_l03_existing_data_and_metadata_are_not_rewritten(self):
        files = [
            ("storage/datasets/heart/raw/heart.csv", b"user-heart"),
            ("storage/datasets/heart/source.json", b"meta-heart"),
            ("storage/datasets/california_housing/raw/cal_housing_py3.pkz", b"user-cali"),
            ("storage/datasets/california_housing/source.json", b"meta-cali"),
        ]
        for relative, payload in files:
            self.write(relative, payload)
        with patch.object(actions.subprocess, "run") as run:
            result = actions.perform(2, "data:l03")
            second = actions.perform(2, "data:l03")
        run.assert_not_called()
        self.assertEqual(result, "Данные L03 уже подготовлены.")
        self.assertEqual(second, result)
        for relative, payload in files:
            self.assertEqual((self.root / relative).read_bytes(), payload)

    def test_l03_clean_state_requires_venv_python_and_runs_fixed_tool(self):
        with patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(2, "data:l03")
        run.assert_not_called()
        self.assertIn("библиотеки", str(caught.exception))

        python = self.make_venv_python()
        calls, fake_run = self.run_calls()
        with patch.object(actions.subprocess, "run", side_effect=fake_run):
            result = actions.perform(2, "data:l03")
        self.assertEqual(result, "Данные L03 подготовлены.")
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args, [str(python), "-X", "utf8", "-B", "-m",
                                "tools.download_live_l03"])
        self.assertEqual(kwargs["cwd"], self.root)
        self.assertIs(kwargs["shell"], False)
        self.assertGreater(kwargs["timeout"], 0)
        if os.name == "nt":
            self.assertTrue(kwargs["creationflags"])
        self.assertFalse((self.root / ".venv").exists())

    def test_l03_partial_state_and_extra_raw_files_are_left_manual(self):
        self.make_venv_python()
        heart = self.write("storage/datasets/heart/raw/heart.csv", b"user-heart")
        with patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(2, "data:l03")
        run.assert_not_called()
        self.assertIn("не полностью", str(caught.exception))
        self.assertEqual(heart.read_bytes(), b"user-heart")

        heart.unlink()
        extra = self.write("storage/datasets/california_housing/raw/existing.tgz",
                           b"user-archive")
        with patch.object(actions.subprocess, "run") as run:
            with self.assertRaises(actions.SetupError):
                actions.perform(2, "data:l03")
        run.assert_not_called()
        self.assertEqual(extra.read_bytes(), b"user-archive")

    def test_l03_timeout_and_failure_are_safe(self):
        self.make_venv_python()
        with patch.object(actions.subprocess, "run", side_effect=subprocess.TimeoutExpired(
                cmd=["python"], timeout=1)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(2, "data:l03")
        text = str(caught.exception)
        self.assertIn("L03", text)
        self.assertIn("время", text)
        self.assertNotIn("TimeoutExpired", text)

        with patch.object(actions.subprocess, "run",
                          return_value=completed(1, SENSITIVE, SENSITIVE)):
            with self.assertRaises(actions.SetupError) as caught:
                actions.perform(2, "data:l03")
        text = str(caught.exception)
        self.assertIn("L03", text)
        for forbidden in ("token", "secret", "C:\\", "Users", "https://", "evil",
                          "stderr"):
            self.assertNotIn(forbidden, text)

    def test_symlink_in_data_path_is_rejected_when_supported(self):
        target = self.root / "outside"
        target.mkdir()
        (self.root / "storage" / "datasets").mkdir(parents=True)
        link = self.root / "storage" / "datasets" / "airline"
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available in this environment")
        with patch.object(actions.download_airline, "download_dataset") as download:
            with self.assertRaises(actions.SetupError):
                actions.perform(8, "data:airline")
        download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
