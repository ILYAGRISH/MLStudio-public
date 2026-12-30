"""Isolated checks for the verified L05 linear-template reserve and API option."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RESERVE_DIR = ROOT / "course-reserve" / "examples" / "L05"
HELPER_SOURCE = ROOT / "backend" / "live_course_io.py"
VENV_LIVE_PY = ROOT / ".venv-live" / "Scripts" / "python.exe"
BASE_URL = "http://127.0.0.1:18765"

FILES = {
    "mnist": {
        "name": "mlstudio_alt_l05_mnist_linear_weights.txt",
        "lf_bytes": 94589,
        "lf_sha256": "869be824c4141088df0f47379b157ac4e246267e2238cb82dd970abd9431248f",
        "crlf_bytes": 95374,
        "crlf_sha256": "39085bf3039fbc9ea8ed6bebf05c25e64df90ead3456f75cf4354a026e65d603",
        "shape": (785, 10),
    },
    "cifar10": {
        "name": "mlstudio_alt_l05_cifar10_linear_weights.txt",
        "lf_bytes": 421766,
        "lf_sha256": "3c0d2c6909144548669acfa9a875453d51ff1c6b9c98cf847db79a64c4c025cd",
        "crlf_bytes": 424839,
        "crlf_sha256": "ee687b0e5bab82149977930649788ee8c66ef1eb3c0ed87ce9c97f42423a124d",
        "shape": (3073, 10),
    },
}

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import live
except Exception:  # pragma: no cover - fastapi is optional for unit checks
    FastAPI = TestClient = live = None

from backend import live_course, live_course_io, l05_explanations  # noqa: E402


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_real_reserve(data: bytes) -> bytes:
    """Real checked-out file is LF or pure CRLF; return canonical LF."""
    if b"\r" not in data:
        return data
    if data.count(b"\r\n") != data.count(b"\n") or data.count(b"\r\n") != data.count(b"\r"):
        raise AssertionError("real reserve has mixed line endings")
    return data.replace(b"\r\n", b"\n")


LF = {
    key: normalize_real_reserve((RESERVE_DIR / spec["name"]).read_bytes())
    for key, spec in FILES.items()
}
CRLF = {key: LF[key].replace(b"\n", b"\r\n") for key in FILES}


def snapshot_tree(root: Path) -> dict[str, tuple[bool, bytes, int]]:
    if not root.exists():
        return {}
    result = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        st = path.lstat()
        result[rel] = (
            path.is_dir(),
            b"" if path.is_dir() else path.read_bytes(),
            st.st_mtime_ns,
        )
    return result


def write_reserve(root: Path, key: str, data: bytes) -> Path:
    target = root / "course-reserve" / "examples" / "L05" / FILES[key]["name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def make_fake_root(base: Path, *, crlf: bool = False) -> Path:
    root = base / "install"
    for key, spec in FILES.items():
        write_reserve(root, key, CRLF[key] if crlf else LF[key])
    return root


def load_copied_helper(root: Path, tag: str = "helper"):
    """Copy the current trusted helper into fake root/storage/live/L05 and import it."""
    helper_name, = [live_course._helper_info()[0]]
    work = root / "storage" / "live" / "L05"
    work.mkdir(parents=True, exist_ok=True)
    helper_path = work / f"{helper_name}.py"
    helper_path.write_bytes(HELPER_SOURCE.read_bytes())
    module_name = f"_test_l05_{tag}_{abs(hash(str(helper_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, helper_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, helper_path


def make_dir_link(link: Path, target: Path) -> bool:
    if os.name == "nt":
        try:
            os.symlink(target, link, target_is_directory=True)
            return True
        except OSError:
            pass
        try:
            done = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True, text=True, timeout=30,
            )
            return done.returncode == 0 and link.exists()
        except Exception:
            return False
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError:
        return False


def remove_dir_link(link: Path) -> None:
    try:
        if os.name == "nt":
            try:
                os.rmdir(link)
                return
            except OSError:
                pass
        link.unlink()
    except OSError:
        pass


def base_l05_codes() -> dict[int, str]:
    helper, _, _ = live_course._helper_info()
    sources = l05_explanations.sources()
    notes: dict[int, str] = {}
    return {
        cell: live_course._adapt_cell(4, cell, sources[cell], notes, helper)
        for cell in (15, 16, 19)
    }


class L05ReserveFilesTests(unittest.TestCase):
    def test_real_reserve_bytes_are_canonical_and_match_readme_hashes(self):
        for key, spec in FILES.items():
            with self.subTest(key=key):
                data = LF[key]
                crlf = CRLF[key]
                self.assertEqual(len(data), spec["lf_bytes"])
                self.assertEqual(sha256(data), spec["lf_sha256"])
                self.assertEqual(len(crlf), spec["crlf_bytes"])
                self.assertEqual(sha256(crlf), spec["crlf_sha256"])
                self.assertNotIn(b"\r", data)
                self.assertEqual(crlf.count(b"\r\n"), crlf.count(b"\n"))
                self.assertEqual(data.count(b"\n"), spec["shape"][0])
                readme = (RESERVE_DIR / "README.md").read_text(encoding="utf-8")
                self.assertIn(spec["name"], readme)
                self.assertIn(spec["lf_sha256"][:12], readme)
                self.assertIn(spec["crlf_sha256"][:12], readme)
        readme = (RESERVE_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("92,34", readme)
        self.assertIn("38,32", readme)


class L05ReserveHelperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mlstudio_l05_helper_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = make_fake_root(self.base)
        self.helper, self.helper_path = load_copied_helper(self.root)
        self.work = self.helper_path.parent

    def tearDown(self):
        pass

    def test_reads_are_fresh_revalidated_and_cwd_independent(self):
        before = snapshot_tree(self.root)
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        with contextlib.chdir(elsewhere):
            first = self.helper.l05_template_weights("mnist")
            second = self.helper.l05_template_weights("mnist")
            cifar = self.helper.l05_template_weights("cifar10")
        self.assertIsInstance(first, io.BytesIO)
        self.assertIsInstance(second, io.BytesIO)
        self.assertIsNot(first, second)
        self.assertEqual(first.read(), LF["mnist"])
        self.assertEqual(second.read(), LF["mnist"])
        self.assertEqual(cifar.read(), LF["cifar10"])
        # Reading one stream does not disturb another fresh stream.
        first.seek(0)
        second.seek(0)
        first.read(10)
        self.assertEqual(second.read(), LF["mnist"])
        self.assertTrue(self.helper.l05_templates_available())
        self.assertTrue(self.helper.l05_templates_available(self.root))
        message = self.helper.require_l05_templates()
        self.assertIn("учебные аналоги", message)
        self.assertIn(FILES["mnist"]["name"], message)
        self.assertIn(FILES["cifar10"]["name"], message)
        self.assertIn("785x10", message)
        self.assertIn("3073x10", message)
        with self.assertRaises(ValueError):
            self.helper.l05_template_weights("other")
        self.assertEqual(snapshot_tree(self.root), before)
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_each_read_revalidates_after_corruption(self):
        self.assertEqual(self.helper.l05_template_weights("mnist").read(), LF["mnist"])
        target = self.root / "course-reserve" / "examples" / "L05" / FILES["mnist"]["name"]
        bad = bytearray(LF["mnist"])
        bad[0] ^= 1
        target.write_bytes(bytes(bad))
        self.assertFalse(self.helper.l05_templates_available(self.root))
        with self.assertRaises(ValueError):
            self.helper.l05_template_weights("mnist")
        target.write_bytes(LF["mnist"])
        self.assertEqual(self.helper.l05_template_weights("mnist").read(), LF["mnist"])

    def test_exact_lf_and_crlf_accepted_other_variants_rejected(self):
        reserve = self.root / "course-reserve" / "examples" / "L05"
        for key in ("mnist", "cifar10"):
            path = reserve / FILES[key]["name"]
            crlf = CRLF[key]
            lf = LF[key]
            cases = [
                ("lf", lf, True, "LF"),
                ("crlf", crlf, True, "CRLF"),
                ("mixed_lf_crlf", lf.replace(b"\n", b"\r\n", 1), False, None),
                ("mixed_crlf_lf", crlf.replace(b"\r\n", b"\n", 1), False, None),
                ("lone_cr", lf.replace(b"\n", b"\r"), False, None),
                ("empty", b"", False, None),
            ]
            for label, payload, ok, variant in cases:
                with self.subTest(key=key, case=label):
                    path.write_bytes(payload)
                    self.assertEqual(self.helper.l05_templates_available(self.root), ok)
                    if ok:
                        stream = self.helper.l05_template_weights(key)
                        self.assertEqual(stream.read(), lf)
                        info = self.helper._l05_read_verified(self.root, key)
                        self.assertEqual(info["variant"], variant)
                    else:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            self.helper.l05_template_weights(key)
                path.write_bytes(lf)
        # SHA / size / substitution negatives
        mnist_path = reserve / FILES["mnist"]["name"]
        cifar_path = reserve / FILES["cifar10"]["name"]
        flipped = bytearray(LF["mnist"])
        flipped[100] = ord("9") if flipped[100] != ord("9") else ord("8")
        for label, action in (
            ("truncated", lambda: mnist_path.write_bytes(LF["mnist"][:-1])),
            ("sha_changed_same_size", lambda: mnist_path.write_bytes(bytes(flipped))),
            ("substituted_other_matrix", lambda: mnist_path.write_bytes(LF["cifar10"])),
        ):
            with self.subTest(key="mnist", case=label):
                action()
                self.assertFalse(self.helper.l05_templates_available(self.root))
                with self.assertRaises(ValueError):
                    self.helper.l05_template_weights("mnist")
                mnist_path.write_bytes(LF["mnist"])
        cifar_path.unlink()
        self.assertFalse(self.helper.l05_templates_available(self.root))
        with self.assertRaises(FileNotFoundError):
            self.helper.l05_template_weights("cifar10")
        cifar_path.write_bytes(LF["cifar10"])
        # Replacing a file by a directory must be rejected too.
        mnist_path.unlink()
        mnist_path.mkdir()
        self.assertFalse(self.helper.l05_templates_available(self.root))
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.helper.l05_template_weights("mnist")
        mnist_path.rmdir()
        mnist_path.write_bytes(LF["mnist"])
        self.assertTrue(self.helper.l05_templates_available(self.root))

    def test_symlink_junction_in_reserve_path_is_rejected(self):
        reserve_dir = self.root / "course-reserve" / "examples" / "L05"
        backup = self.root / "course-reserve" / "examples" / "L05-real"
        reserve_dir.rename(backup)
        try:
            if not make_dir_link(reserve_dir, backup):
                self.skipTest("cannot create directory symlink/junction in this environment")
            self.assertFalse(self.helper.l05_templates_available(self.root))
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.helper.l05_template_weights("mnist")
        finally:
            if reserve_dir.exists() or reserve_dir.is_symlink():
                remove_dir_link(reserve_dir)
            if backup.exists() and not reserve_dir.exists():
                backup.rename(reserve_dir)
        self.assertTrue(self.helper.l05_templates_available(self.root))


class L05TemplatesApiTests(unittest.TestCase):
    def setUp(self):
        if TestClient is None or live is None:
            self.skipTest("requires FastAPI/TestClient")
        self.tmp = tempfile.TemporaryDirectory(prefix="mlstudio_l05_api_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = make_fake_root(self.base)
        self.env = self.root / ".venv-live"
        self.patches = [
            mock.patch.object(live, "ROOT", self.root),
            mock.patch.object(live, "ENV", self.env),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])
        app = FastAPI()
        app.include_router(live.router)
        self.client = TestClient(app, base_url=BASE_URL)
        self.addCleanup(self.client.close)

    def reset(self):
        for key in FILES:
            write_reserve(self.root, key, LF[key])

    def get_cells(self):
        response = self.client.get("/api/live/4/cells")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_get_4_cells_adds_verified_templates_without_changing_base_fields(self):
        before = snapshot_tree(self.root)
        base = live_course.lecture_cells(4)
        response = self.client.get("/api/live/4/cells")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(set(data), {
            "codes", "notes", "explanations", "installed", "installer", "setup", "l05_templates",
        })
        encoded_base = json.loads(json.dumps(base, ensure_ascii=False))
        self.assertEqual(data["codes"], encoded_base["codes"])
        self.assertEqual(data["notes"], encoded_base["notes"])
        self.assertEqual(data["explanations"], encoded_base["explanations"])
        setup = self.client.get("/api/live/4/setup").json()
        self.assertEqual(data["setup"], setup["setup"])
        self.assertNotIn("l05_templates", setup)
        materials = self.client.get("/api/live/4/materials").json()
        self.assertEqual(set(materials), {"github", "release"})
        for index in (3, 5):
            other = self.client.get(f"/api/live/{index}/cells").json()
            self.assertNotIn("l05_templates", other)
        templates = data["l05_templates"]
        self.assertEqual(set(templates), {"codes"})
        self.assertEqual(set(templates["codes"]), {"15", "16", "19"})
        c15, c16, c19 = (templates["codes"][key] for key in ("15", "16", "19"))
        self.assertIn("require_l05_templates", c15)
        self.assertIn("учебные аналоги", c15)
        self.assertIn("резерв", c15.lower())
        self.assertNotIn("require_prepared", c15)
        self.assertIn('l05_template_weights("mnist")', c16)
        self.assertIn('l05_template_weights("cifar10")', c19)
        self.assertNotIn('np.loadtxt("lc_', c16)
        self.assertNotIn('np.loadtxt("lc_', c19)
        self.assertIn("резерв", c16.lower())
        self.assertIn("резерв", c19.lower())
        self.assertEqual(len(c16.splitlines()), len(base["codes"][16].splitlines()))
        self.assertEqual(len(c19.splitlines()), len(base["codes"][19].splitlines()))
        changed16 = [
            (a, b) for a, b in zip(base["codes"][16].splitlines(), c16.splitlines()) if a != b
        ]
        changed19 = [
            (a, b) for a, b in zip(base["codes"][19].splitlines(), c19.splitlines()) if a != b
        ]
        self.assertEqual(len(changed16), 1)
        self.assertEqual(len(changed19), 1)
        self.assertTrue(changed16[0][0].startswith('W = np.loadtxt("lc_mnist_weights.txt")'))
        self.assertTrue(changed19[0][0].startswith('W = np.loadtxt("lc_cifar10_weights.txt")'))
        for code in templates["codes"].values():
            compile(code, "L05_templates", "exec")
            self.assertTrue(all(len(line) <= 180 for line in code.splitlines()))
        self.assertEqual(snapshot_tree(self.root), before)

    def test_api_accepts_exact_lf_and_crlf_but_not_mixed_or_corrupt_or_missing(self):
        for variant, writer in (("LF", lambda: self.reset()),
                                ("CRLF", lambda: [write_reserve(self.root, k, CRLF[k]) for k in FILES])):
            with self.subTest(variant=variant):
                writer()
                data = self.get_cells()
                self.assertIn("l05_templates", data)
                self.assertEqual(set(data["l05_templates"]["codes"]), {"15", "16", "19"})
        # mixed endings in one file
        for label, payload in (
            ("mixed_mnist", LF["mnist"].replace(b"\n", b"\r\n", 1)),
            ("mixed_crlf_mnist", CRLF["mnist"].replace(b"\r\n", b"\n", 1)),
            ("wrong_sha_mnist", bytes([LF["mnist"][0] ^ 1]) + LF["mnist"][1:]),
            ("substituted_mnist", LF["cifar10"]),
            ("truncated_mnist", LF["mnist"][:-2]),
        ):
            with self.subTest(case=label):
                self.reset()
                target = self.root / "course-reserve" / "examples" / "L05" / FILES["mnist"]["name"]
                target.write_bytes(payload)
                data = self.get_cells()
                self.assertNotIn("l05_templates", data)
                self.assertEqual(set(data), {
                    "codes", "notes", "explanations", "installed", "installer", "setup",
                })
        for missing in ("mnist", "cifar10"):
            with self.subTest(case=f"missing_{missing}"):
                self.reset()
                (self.root / "course-reserve" / "examples" / "L05" / FILES[missing]["name"]).unlink()
                data = self.get_cells()
                self.assertNotIn("l05_templates", data)
        self.reset()
        self.assertIn("l05_templates", self.get_cells())

    def test_api_omits_option_when_code_anchors_do_not_match(self):
        base_codes = live_course.lecture_cells(4)["codes"]
        mutations = {
            "cell15": {**base_codes, 15: base_codes[15].replace(
                "require_prepared('lc_mnist_weights.txt')", "require_prepared('other.txt')")},
            "cell16": {**base_codes, 16: base_codes[16].replace(
                'W = np.loadtxt("lc_mnist_weights.txt")', 'W = np.loadtxt("other.txt")')},
            "cell19": {**base_codes, 19: base_codes[19].replace(
                'W = np.loadtxt("lc_cifar10_weights.txt")', 'W = np.loadtxt("other.txt")')},
            "missing19": {k: v for k, v in base_codes.items() if k != 19},
        }
        base_payload = live_course.lecture_cells(4)
        for label, mutated_codes in mutations.items():
            with self.subTest(case=label):
                payload = dict(base_payload)
                payload["codes"] = mutated_codes
                with mock.patch.object(live_course, "lecture_cells", return_value=payload):
                    data = self.get_cells()
                self.assertNotIn("l05_templates", data)
                self.assertEqual(set(data["codes"]), {str(k) for k in mutated_codes})
        # Direct builder also refuses mismatched anchors.
        self.assertIsNone(live_course.l05_templates(mutations["cell16"], root=self.root))

    def test_api_omits_option_for_link_in_reserve_path(self):
        reserve_dir = self.root / "course-reserve" / "examples" / "L05"
        backup = self.root / "course-reserve" / "examples" / "L05-real"
        reserve_dir.rename(backup)
        try:
            if not make_dir_link(reserve_dir, backup):
                self.skipTest("cannot create directory symlink/junction in this environment")
            data = self.get_cells()
            self.assertNotIn("l05_templates", data)
        finally:
            if reserve_dir.exists() or reserve_dir.is_symlink():
                remove_dir_link(reserve_dir)
            if backup.exists() and not reserve_dir.exists():
                backup.rename(reserve_dir)
        self.assertIn("l05_templates", self.get_cells())


class L05TemplatesCellsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mlstudio_l05_cells_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_isolated_execution_of_three_adapted_cells_in_venv_live(self):
        if not VENV_LIVE_PY.is_file():
            self.skipTest("requires project .venv-live")
        root = make_fake_root(self.base)
        work = root / "storage" / "live" / "L05"
        live_course.prepare(4, work)
        helper_name, helper_file, helper_bytes = live_course._helper_info()
        self.assertEqual((work / helper_file).read_bytes(), helper_bytes)
        self.assertEqual(sorted(p.name for p in work.iterdir()), [helper_file])
        templates = live_course.l05_templates(base_l05_codes(), root=root)
        self.assertIsNotNone(templates)
        codes = templates["codes"]
        self.assertEqual(set(codes), {"15", "16", "19"})
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        before = snapshot_tree(root)
        reserve_before = {
            key: (snapshot_tree(root)["course-reserve/examples/L05/" + FILES[key]["name"]][1])
            for key in FILES
        }
        config = {
            "work": str(work),
            "elsewhere": str(elsewhere),
            "helper_name": helper_name,
            "codes": codes,
            "out": str(self.base / "result.json"),
        }
        runner = self.base / "run_l05_cells.py"
        runner.write_text(
            """
import contextlib, io, json, os, socket, sys, urllib.request
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
def blocked(*args, **kwargs):
    raise AssertionError("network access is forbidden")
socket.create_connection = blocked
urllib.request.urlopen = blocked
try:
    socket.socket.connect = blocked
except Exception:
    pass
sys.path.insert(0, cfg["work"])
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
results = []
namespace = {"__name__": "__live_l05_cell__"}
for cell in ("15", "16", "19"):
    plt.close("all")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(cfg["codes"][cell], f"L05_template_{cell}", "exec"), namespace, namespace)
    item = {"cell": cell, "stdout": out.getvalue(), "figures": len(plt.get_fignums())}
    if cell in ("16", "19"):
        figs = [plt.figure(num) for num in plt.get_fignums()]
        item["figure_count"] = len(figs)
        if figs:
            fig = figs[-1]
            item["axes"] = len(fig.axes)
            item["image_shapes"] = []
            item["titles"] = []
            for ax in fig.axes:
                item["image_shapes"].append(
                    list(ax.images[0].get_array().shape) if ax.images else None
                )
                item["titles"].append(ax.get_title())
        item["W_shape"] = list(namespace["W"].shape)
        item["templates_shape"] = list(namespace["templates"].shape)
        item["labels"] = list(namespace["labels_names"])
    results.append(item)
helper_module = sys.modules.get(cfg["helper_name"])
Path(cfg["out"]).write_text(json.dumps({
    "results": results,
    "cwd": os.getcwd(),
    "backend": matplotlib.get_backend(),
    "helper_file": getattr(helper_module, "__file__", None),
    "work_entries": sorted(p.name for p in Path(cfg["work"]).iterdir()),
    "elsewhere_entries": sorted(p.name for p in Path(cfg["elsewhere"]).iterdir()),
}, ensure_ascii=False), encoding="utf-8")
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.update({
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(self.base / "mpl-cache"),
            "XDG_CACHE_HOME": str(self.base / "xdg-cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "HTTP_PROXY": "http://127.0.0.1:1",
            "HTTPS_PROXY": "http://127.0.0.1:1",
            "ALL_PROXY": "http://127.0.0.1:1",
            "NO_PROXY": "",
        })
        config_path = self.base / "config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [str(VENV_LIVE_PY), "-B", "-X", "utf8", str(runner), str(config_path)],
            cwd=str(elsewhere), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        result = json.loads((self.base / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(result["backend"].lower(), "agg")
        self.assertEqual(Path(result["cwd"]).resolve(), elsewhere.resolve())
        self.assertEqual(Path(result["helper_file"]).resolve(), (work / helper_file).resolve())
        self.assertEqual(result["work_entries"], [helper_file])
        self.assertEqual(result["elsewhere_entries"], [])
        self.assertEqual(snapshot_tree(root), before)
        items = {item["cell"]: item for item in result["results"]}
        self.assertEqual(set(items), {"15", "16", "19"})
        out15 = items["15"]["stdout"]
        self.assertIn("учебные аналоги", out15)
        self.assertIn(FILES["mnist"]["name"], out15)
        self.assertIn(FILES["cifar10"]["name"], out15)
        self.assertIn("785x10", out15)
        self.assertIn("3073x10", out15)
        self.assertNotIn("Traceback", out15)

        out16 = items["16"]
        self.assertIn("Shape with bias: (785, 10)", out16["stdout"])
        self.assertIn("Shape without bias: (784, 10)", out16["stdout"])
        self.assertEqual(out16["figure_count"], 1)
        self.assertEqual(out16["axes"], 10)
        self.assertEqual(out16["image_shapes"], [[28, 28]] * 10)
        self.assertEqual(out16["titles"], [str(i) for i in range(10)])
        self.assertEqual(out16["W_shape"], [784, 10])
        self.assertEqual(out16["templates_shape"], [784, 10])
        self.assertEqual(out16["labels"], [str(i) for i in range(10)])

        out19 = items["19"]
        self.assertIn("Shape with bias: (3073, 10)", out19["stdout"])
        self.assertIn("Shape without bias: (3072, 10)", out19["stdout"])
        self.assertEqual(out19["figure_count"], 1)
        self.assertEqual(out19["axes"], 10)
        self.assertEqual(out19["image_shapes"], [[32, 32, 3]] * 10)
        self.assertEqual(out19["titles"], [
            "plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
        ])
        self.assertEqual(out19["W_shape"], [3072, 10])
        self.assertEqual(out19["templates_shape"], [3072, 10])
        self.assertEqual(out19["labels"], [
            "plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
        ])
        self.assertEqual(reserve_before, {
            key: LF[key] for key in FILES
        })


if __name__ == "__main__":
    unittest.main()
