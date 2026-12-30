import contextlib
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import prepare_live_cifar10 as prep

ROOT = Path(__file__).resolve().parents[1]
REAL_ARCHIVE_ENV = os.environ.get("MLSTUDIO_CIFAR10_ARCHIVE", "")
REAL_ARCHIVE = Path(REAL_ARCHIVE_ENV) if REAL_ARCHIVE_ENV else None
CIFAR_PY = Path(os.environ.get(
    "MLSTUDIO_CIFAR_PY",
    ROOT / ".venv-nn" / "Lib" / "site-packages" / "torchvision" / "datasets" / "cifar.py",
))
NAMES = prep.ORDER
BASE_REL = {
    "L06": "storage/live/L06/CIFAR10/cifar-10-batches-py",
    "L07": "storage/live/L07/CIFAR10/cifar-10-batches-py",
    "L08": "storage/live/L08/CIFAR10/cifar-10-batches-py",
    "L10": "storage/live/L10/cifar-10-batches-py",
    "L13": "storage/live/L13/content/cifar-10-batches-py",
}


@contextlib.contextmanager
def temp_project():
    with tempfile.TemporaryDirectory(prefix="mlstudio-cifar10-test-") as td:
        root = Path(td)
        (root / "tools").mkdir()
        shutil.copyfile(Path(prep.__file__), root / "tools" / "prepare_live_cifar10.py")
        yield root


def run_cli(root: Path, archive: Path, *args: str):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "tools.prepare_live_cifar10", "--archive", str(archive), *args],
        cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180,
    )


def run_patched(root: Path, archive: Path, members: dict, *args: str):
    """Быстрый вызов main() с подменёнными константами и корнем в TEMP."""
    out, err = io.StringIO(), io.StringIO()
    size, sha = archive.stat().st_size, hashlib.sha256(archive.read_bytes()).hexdigest()
    with mock.patch.object(prep, "ROOT", root), mock.patch.object(prep, "ORDER", tuple(NAMES)), \
            mock.patch.object(prep, "MEMBERS", members), mock.patch.object(prep, "ARCHIVE_SIZE", size), \
            mock.patch.object(prep, "ARCHIVE_SHA256", sha), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = prep.main(["--archive", str(archive), *args])
        except SystemExit as exc:
            rc = exc.code
    return rc, out.getvalue(), err.getvalue()


def tree(root: Path) -> dict:
    if not root.exists():
        return {}
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.is_dir():
            out[p.relative_to(root).as_posix() + "/"] = "dir"
    return out


def md5_file(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def official_torchvision_md5():
    text = CIFAR_PY.read_text(encoding="utf-8")
    tgz = re.search(r'^\s*tgz_md5\s*=\s*"([0-9a-f]+)"', text, re.M).group(1)
    expected = {}
    for list_name in ("train_list", "test_list"):
        block = re.search(list_name + r"\s*=\s*\[(.*?)\n\s*\]", text, re.S).group(1)
        expected.update(dict(re.findall(r'\[\s*"([^"]+)"\s*,\s*"([0-9a-f]+)"\s*\]', block)))
    meta_file = re.search(r'"filename"\s*:\s*"([^"]+)"', text).group(1)
    meta_md5 = re.search(r'"md5"\s*:\s*"([0-9a-f]+)"', text).group(1)
    expected[meta_file] = meta_md5
    return tgz, expected


def installed_files(project: Path, lecture: str) -> list[Path]:
    base = project / BASE_REL[lecture]
    return sorted(p for p in base.rglob("*") if p.is_file()) if base.is_dir() else []


class RealArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if REAL_ARCHIVE is None:
            raise unittest.SkipTest("MLSTUDIO_CIFAR10_ARCHIVE не задан — реальный тест пропущен")
        if not REAL_ARCHIVE.is_file():
            raise unittest.SkipTest(f"нет реального архива: {REAL_ARCHIVE}")
        if not CIFAR_PY.is_file():
            raise unittest.SkipTest(f"нет torchvision cifar.py: {CIFAR_PY}")
        cls.archive = REAL_ARCHIVE
        cls.tgz_md5, cls.member_md5 = official_torchvision_md5()

    def assert_installed_ok(self, project: Path, lecture: str):
        files = installed_files(project, lecture)
        self.assertEqual([p.name for p in files], sorted(NAMES))
        base = project / BASE_REL[lecture]
        for name in NAMES:
            p = base / name
            size, sha = prep.MEMBERS[name]
            self.assertEqual(p.stat().st_size, size)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), sha)
            self.assertEqual(md5_file(p), self.member_md5[name])
        self.assertFalse((base / "readme.html").exists())
        self.assertEqual(list(project.rglob("*.part")), [])

    def test_real_preview_then_install_repeat_then_all_and_conflict_and_bad_source(self):
        # 1) preview без записи + 2) установка + 3) повтор + проверка MD5 torchvision
        with temp_project() as proj:
            before = tree(proj)
            r = run_cli(proj, self.archive, "--lectures", "L06", "L08")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(tree(proj), before)
            self.assertIn("предпросмотр", r.stdout)
            self.assertIn("SHA-256 совпал с ожидаемым", r.stdout)
            self.assertIn("запись не выполнялась", r.stdout)
            self.assertIn("186214026 байт", r.stdout)
            self.assertIn("L06: это CIFAR10/cifar-10-batches-py", r.stdout)
            self.assertIn("НЕ бинарный cifar-10-binary.tar.gz", r.stdout)
            self.assertIn("storage/live/L06/CIFAR10/cifar-10-batches-py", r.stdout)
            self.assertIn("storage/live/L08/CIFAR10/cifar-10-batches-py", r.stdout)
            self.assertFalse((proj / "storage").exists())

            r = run_cli(proj, self.archive, "--lectures", "L06", "L08", "--install")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("установка завершена", r.stdout)
            self.assertIn("создано 14 файлов, 372428052 байт", r.stdout)
            self.assert_installed_ok(proj, "L06")
            self.assert_installed_ok(proj, "L08")
            self.assertFalse((proj / "storage/live/L07").exists())
            self.assertEqual(md5_file(self.archive), self.tgz_md5)

            before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in installed_files(proj, "L06")}
            r2 = run_cli(proj, self.archive, "--lectures", "L06", "L08", "--install")
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("создано 0 файлов, 0 байт", r2.stdout)
            self.assertIn("уже готово (пропущено) 14 файлов", r2.stdout)
            self.assertNotIn("создано 14 файлов", r2.stdout)
            for p in installed_files(proj, "L06"):
                self.assertEqual((p.stat().st_mtime_ns, p.read_bytes()), before[p])
            self.assertEqual(list(proj.rglob("*.part")), [])

        # 4) --all: все пять корней/назначений, без readme.html
        with temp_project() as proj:
            r = run_cli(proj, self.archive, "--all", "--install")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("создано 35 файлов, 931070130 байт", r.stdout)
            for lec in BASE_REL:
                self.assert_installed_ok(proj, lec)
            self.assertEqual(len([p for p in (proj / "storage/live").rglob("*") if p.is_file()]), 35)

        # 5) конфликт до первой записи: чужие файлы не тронуты, L06 не создан
        with temp_project() as proj:
            bad_target = proj / BASE_REL["L07"] / "data_batch_1"
            bad_target.parent.mkdir(parents=True)
            bad_target.write_bytes(b"chuzhoi-fail")
            before = tree(proj)
            r = run_cli(proj, self.archive, "--lectures", "L06", "L07", "--install")
            self.assertEqual(r.returncode, 1)
            self.assertIn("конфликт до первой записи", r.stderr)
            self.assertIn("data_batch_1", r.stderr)
            self.assertEqual(tree(proj), before)
            self.assertFalse((proj / "storage/live/L06").exists())
            self.assertEqual(bad_target.read_bytes(), b"chuzhoi-fail")

        # 6) неверный источник: размер и SHA-256 (тот же размер) до любой записи
        with temp_project() as proj:
            fake = proj / "fake.tar.gz"
            fake.write_bytes(b"not-a-cifar-archive")
            before = tree(proj)
            r = run_cli(proj, fake, "--lectures", "L06", "--install")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("неверный источник", r.stderr)
            self.assertEqual(tree(proj), before)

            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(prep, "ROOT", proj), \
                    mock.patch.object(prep, "ARCHIVE_SIZE", fake.stat().st_size), \
                    mock.patch.object(prep, "ARCHIVE_SHA256", "0" * 64), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = prep.main(["--archive", str(fake), "--lectures", "L06", "--install"])
            self.assertEqual(rc, 1)
            self.assertIn("неверный источник", err.getvalue())
            self.assertIn("SHA-256", err.getvalue())
            self.assertEqual(tree(proj), before)


class SyntheticTests(unittest.TestCase):
    def make_archive(self, root: Path, payloads: dict[str, bytes], readme: bytes | None = b"<html>readme</html>"):
        path = root / "synthetic.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            if readme is not None:
                info = tarfile.TarInfo(prep.BASE + "/readme.html")
                info.size = len(readme)
                tf.addfile(info, io.BytesIO(readme))
            for name, data in payloads.items():
                info = tarfile.TarInfo(prep.BASE + "/" + name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        members = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()}
        return path, members

    def payloads(self):
        return {name: (name + "-data").encode() for name in NAMES}

    def test_fast_synthetic_paths_repeat_and_conflict(self):
        payloads = self.payloads()
        with tempfile.TemporaryDirectory() as td:
            archive, members = self.make_archive(Path(td), payloads)
            with temp_project() as tmp:
                rc, out, err = run_patched(tmp, archive, members, "--all")
                self.assertEqual(rc, 0, err)
                self.assertFalse((tmp / "storage").exists())
                self.assertIn("предпросмотр", out)
                for rel in BASE_REL.values():
                    self.assertIn(rel, out)
                self.assertIn("НЕ бинарный cifar-10-binary.tar.gz", out)

                rc, out, err = run_patched(tmp, archive, members, "--lectures", "L06", "L10", "--install")
                self.assertEqual(rc, 0, err)
                self.assertIn("создано 14 файлов", out)
                for lec in ("L06", "L10"):
                    base = tmp / BASE_REL[lec]
                    self.assertEqual(sorted(p.name for p in base.iterdir()), sorted(NAMES))
                    for name, data in payloads.items():
                        self.assertEqual((base / name).read_bytes(), data)
                        self.assertEqual(hashlib.sha256((base / name).read_bytes()).hexdigest(), members[name][1])
                self.assertFalse((tmp / BASE_REL["L07"]).exists())
                before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp / BASE_REL["L06"]).iterdir()}
                rc, out, err = run_patched(tmp, archive, members, "--lectures", "L06", "L10", "--install")
                self.assertEqual(rc, 0, err)
                self.assertIn("создано 0 файлов, 0 байт", out)
                self.assertIn("уже готово (пропущено) 14 файлов", out)
                for p in (tmp / BASE_REL["L06"]).iterdir():
                    self.assertEqual((p.stat().st_mtime_ns, p.read_bytes()), before[p])
                self.assertEqual(list(tmp.rglob("*.part")), [])

            with temp_project() as tmp:
                bad_target = tmp / BASE_REL["L07"] / "data_batch_1"
                bad_target.parent.mkdir(parents=True)
                bad_target.write_bytes(b"wrong-existing")
                before = tree(tmp)
                rc, out, err = run_patched(tmp, archive, members, "--lectures", "L06", "L07", "--install")
                self.assertEqual(rc, 1)
                self.assertIn("конфликт до первой записи", err)
                self.assertEqual(tree(tmp), before)
                self.assertFalse((tmp / "storage/live/L06").exists())
                self.assertEqual(bad_target.read_bytes(), b"wrong-existing")

    def test_synthetic_readme_skipped_and_bad_member_rejected(self):
        payloads = self.payloads()
        with tempfile.TemporaryDirectory() as td:
            archive, members = self.make_archive(Path(td), payloads)
            with temp_project() as tmp:
                rc, out, err = run_patched(tmp, archive, members, "--lectures", "L06", "--install")
                self.assertEqual(rc, 0, err)
                base = tmp / BASE_REL["L06"]
                self.assertEqual(sorted(p.name for p in base.iterdir()), sorted(NAMES))
                self.assertFalse((base / "readme.html").exists())
                self.assertEqual((base / "data_batch_1").read_bytes(), payloads["data_batch_1"])

            bad_members = dict(members)
            bad_members["data_batch_1"] = (members["data_batch_1"][0], "0" * 64)
            with temp_project() as tmp:
                rc, out, err = run_patched(tmp, archive, bad_members, "--lectures", "L06", "--install")
                self.assertEqual(rc, 1)
                self.assertIn("неверный источник", err)
                self.assertIn("data_batch_1", err)
                self.assertFalse((tmp / "storage").exists())

    def test_synthetic_unexpected_member_and_reparse_rejected(self):
        payloads = self.payloads()
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            archive, members = self.make_archive(work, payloads)
            extra = work / "extra.tar.gz"
            with tarfile.open(archive, "r:gz") as src, tarfile.open(extra, "w:gz") as dst:
                for m in src.getmembers():
                    data = src.extractfile(m).read() if m.isfile() else b""
                    dst.addfile(m, io.BytesIO(data))
                info = tarfile.TarInfo(prep.BASE + "/evil.txt")
                info.size = 4
                dst.addfile(info, io.BytesIO(b"evil"))
            with temp_project() as tmp:
                rc, out, err = run_patched(tmp, extra, members, "--lectures", "L06", "--install")
                self.assertEqual(rc, 1)
                self.assertIn("неожиданный член", err)
                self.assertFalse((tmp / "storage").exists())

            with temp_project() as tmp:
                fake_link = lambda p: str(p).replace("\\", "/").endswith("/CIFAR10")
                with mock.patch.object(prep, "is_link_reparse", side_effect=fake_link):
                    rc, out, err = run_patched(tmp, archive, members, "--lectures", "L06", "--install")
                self.assertEqual(rc, 1)
                self.assertIn("ссылка/reparse", err)
                self.assertFalse((tmp / "storage").exists())

    def test_abbreviated_install_flag_rejected_without_writes(self):
        payloads = self.payloads()
        with tempfile.TemporaryDirectory() as td:
            archive, members = self.make_archive(Path(td), payloads)
            with temp_project() as tmp:
                rc, out, err = run_patched(tmp, archive, members, "--lectures", "L06", "--i")
                self.assertEqual(rc, 2)
                self.assertFalse((tmp / "storage").exists())
                self.assertEqual(list(tmp.rglob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
