"""Offline checks for l06-start requirements, diagnostics and install-live-roll.bat."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import live_roll_setup as setup  # noqa: E402


class L06StartRequirementsTests(unittest.TestCase):
    def test_l06_start_contains_only_torch_and_torchvision(self):
        lines = setup.parse_requirements("requirements-live-roll-l06-start.txt")
        self.assertEqual(lines, ["torch==2.16.0", "torchvision==0.29.2"])
        raw = (ROOT / "requirements-live-roll-l06-start.txt").read_text(encoding="utf-8")
        self.assertIn("-r requirements-live-roll-torch.txt", raw)
        for heavy in ("timm", "lightning", "openai-clip", "librosa", "nibabel", "scikit-image", "torch-geometric", "huggingface-hub"):
            self.assertNotIn(heavy, raw)

    def test_vision_reuses_l06_start_and_keeps_its_extras(self):
        lines = setup.parse_requirements("requirements-live-roll-vision.txt")
        self.assertEqual(lines[:2], ["torch==2.16.0", "torchvision==0.29.2"])
        self.assertEqual(lines.count("torch==2.16.0"), 1)
        self.assertEqual(lines.count("torchvision==0.29.2"), 1)
        raw = (ROOT / "requirements-live-roll-vision.txt").read_text(encoding="utf-8")
        self.assertIn("-r requirements-live-roll-l06-start.txt", raw)
        self.assertNotIn("torchvision==", raw)
        for extra in ("timm==1.0.32", "lightning==2.6.6", "openai-clip==1.0.1", "huggingface-hub==0.36.0"):
            self.assertIn(extra, lines)
        self.assertFalse(any(line.startswith("torchaudio") for line in lines), lines)

    def test_groups_and_existing_aliases(self):
        self.assertEqual(setup.canonical_group("l06-start"), "l06-start")
        self.assertEqual(setup.canonical_group("L06-START"), "l06-start")
        self.assertEqual(setup.canonical_group("l06"), "vision")
        for alias in ("l05", "l06", "l07", "l08", "l12"):
            self.assertEqual(setup.canonical_group(alias), "vision", alias)
        for group in ("torch", "l04", "vision", "l09", "l10", "l11", "l13", "l14", "l15"):
            self.assertEqual(setup.canonical_group(group), group, group)
        self.assertEqual(setup.GROUPS["l06-start"], "requirements-live-roll-l06-start.txt")


class L06StartDiagnosticsTests(unittest.TestCase):
    def run_main(self, versions, *args):
        output = io.StringIO()
        argv = ["live_roll_setup", "--no-torch-probe", *args]
        with patch.object(setup, "installed_versions", return_value=versions), \
                patch.object(setup, "KERNEL_SPEC", ROOT / "missing-kernel.json"), \
                patch.object(sys, "argv", argv), \
                patch.object(setup.importlib.util, "find_spec", return_value=None), \
                redirect_stdout(output):
            code = setup.main()
        return code, output.getvalue()

    def test_l06_start_ready_and_weight_command_shown(self):
        code, output = self.run_main({"torch": "2.16.0", "torchvision": "0.29.2"},
                                     "--group", "l06-start", "--require", "l06-start")
        self.assertEqual(code, 0, output)
        self.assertIn("l06-start OK", output)
        self.assertIn(r".\.venv\Scripts\python.exe -m tools.live_assets L06 --fetch 2layer.pt", output)
        self.assertIn(r".\install-live-roll.bat l06-start", output)

    def test_l06_start_missing_torchvision_fails_diagnostics(self):
        code, output = self.run_main({"torch": "2.16.0"},
                                     "--group", "l06-start", "--require", "l06-start")
        self.assertEqual(code, 1, output)
        self.assertIn("нет torchvision==0.29.2", output)

    def test_l06_start_wrong_torchvision_version_fails_diagnostics(self):
        code, output = self.run_main({"torch": "2.16.0", "torchvision": "0.28.0"},
                                     "--group", "l06-start", "--require", "l06-start")
        self.assertEqual(code, 1, output)
        self.assertIn("torchvision: установлен 0.28.0, нужен torchvision==0.29.2", output)

    def test_legacy_l06_alias_is_still_vision(self):
        code, output = self.run_main({"torch": "2.16.0", "torchvision": "0.29.2"},
                                     "--group", "l06")
        self.assertEqual(code, 0, output)
        self.assertIn("vision", output)
        self.assertNotIn("l06-start OK", output)


class InstallLiveRollBatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ROOT / "install-live-roll.bat").read_bytes()
        cls.text = cls.raw.decode("utf-8")
        cls.lines = cls.text.replace("\r\n", "\n").splitlines()

    def test_bat_has_crlf_only(self):
        self.assertEqual(self.raw.count(b"\r\n"), self.raw.count(b"\n"))
        self.assertEqual(self.raw.count(b"\r"), self.raw.count(b"\r\n"))
        self.assertFalse(self.raw.startswith(b"\xef\xbb\xbf"))

    def test_l06_start_known_and_mapped_while_aliases_kept(self):
        known = next(line for line in self.lines if line.startswith("for %%G in ("))
        self.assertIn("l06-start", known)
        for group in ("torch", "vision", "l05", "l06", "l07", "l08", "l12", "l09", "l10", "l11", "l13", "l14", "l15"):
            self.assertIn(group, known)
        self.assertIn('if /I "%GROUP%"=="l06-start" set "REQ=requirements-live-roll-l06-start.txt"', self.lines)
        for alias in ("l05", "l06", "l07", "l08", "l12"):
            self.assertIn(f'if /I "%GROUP%"=="{alias}" set "REQ=requirements-live-roll-vision.txt"', self.lines)
        self.assertIn('if /I "%GROUP%"=="torch" set "REQ=requirements-live-roll-torch.txt"', self.lines)

    def test_uv_link_mode_copy_matches_install_bat_policy(self):
        self.assertIn("if defined UV_LINK_MODE goto after_link_mode", self.lines)
        self.assertIn('for /f "usebackq delims=" %%I in (`uv cache dir 2^>nul ^&^& echo MS_UV_CACHE_OK`) do if not defined MS_UV_CACHE (set "MS_UV_CACHE=%%I") else if "%%I"=="MS_UV_CACHE_OK" set "MS_UV_CACHE_OK=1"', self.lines)
        self.assertIn("set \"MS_PROJECT_DRIVE=%~d0\"", self.lines)
        self.assertIn("set \"MS_CACHE_DRIVE=%MS_UV_CACHE:~0,2%\"", self.lines)
        self.assertIn('if /I "%MS_PROJECT_DRIVE%"=="%MS_CACHE_DRIVE%" goto after_link_mode', self.lines)
        self.assertIn('set "UV_LINK_MODE=copy"', self.lines)
        self.assertNotIn("setx", self.text.lower())

    def test_installer_only_echoes_weight_command_and_does_not_call_it(self):
        weight = r".\.venv\Scripts\python.exe -m tools.live_assets L06 --fetch 2layer.pt"
        self.assertIn(weight, self.text)
        for line in self.lines:
            stripped = line.strip()
            if "tools.live_assets" in stripped:
                self.assertTrue(stripped.lower().startswith("echo "), line)
            if not stripped.lower().startswith("echo "):
                for token in ("install-course.bat", "live_assets", "download_", "urlretrieve", "invoke-webrequest", "curl ", "wget "):
                    self.assertNotIn(token, stripped.lower(), line)

    def test_help_is_offline_and_mentions_l06_start_and_weight(self):
        if os.name != "nt":
            self.skipTest("install-live-roll.bat is Windows-only")
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "install-live-roll.bat"
            shutil.copy2(ROOT / "install-live-roll.bat", copy)
            completed = subprocess.run(
                ["cmd.exe", "/d", "/c", "call", str(copy), "help"],
                cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            )
            output = completed.stdout + completed.stderr
            self.assertEqual(completed.returncode, 0, output)
            self.assertIn("l06-start", output)
            self.assertIn("2layer.pt", output)
            self.assertIn("aliases: l05 l06 l07 l08 l12", output)
            self.assertFalse((Path(tmp) / ".venv-live").exists())


if __name__ == "__main__":
    unittest.main()
