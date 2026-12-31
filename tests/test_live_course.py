"""Isolated coverage and safety tests for backend.live_course."""
import contextlib
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import pickle
import re
import struct
import sys
import tempfile
import types
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import app, live, live_course  # noqa: E402


def compile_cell(code, name):
    """Compile a cell after masking only the two IPython magics we preserve."""
    lines = []
    for line in code.splitlines():
        if line.strip() in ("%%time", "%matplotlib inline"):
            continue
        lines.append(line)
    return compile("\n".join(lines), name, "exec")


def helper_file(work: Path):
    files = sorted(work.glob("_live_course_io_*.py"))
    assert len(files) == 1, files
    return files[0]


def load_helper(work: Path):
    path = helper_file(work)
    spec = importlib.util.spec_from_file_location(f"_live_course_helper_{abs(hash(str(work)))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_cell(code, work: Path, namespace=None):
    """Execute an adapted cell with helper importable and cwd=work."""
    namespace = dict(namespace or {"__name__": "__live_test__"})
    with contextlib.chdir(work):
        sys.path.insert(0, str(work))
        try:
            exec(code, namespace)
            return namespace
        finally:
            sys.path.remove(str(work))
            sys.modules.pop(live_course._helper_info()[0], None)


def _write_fixture_dataset(storage: Path, dataset_id: str, entries, top_url: str) -> None:
    """Create a verified-looking local dataset fixture: raw files + source.json manifest."""
    folder = storage / dataset_id
    manifest_files = []
    for raw_rel, data, url in entries:
        raw = folder / "raw" / raw_rel
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(data)
        manifest_files.append({
            "name": f"raw/{raw_rel}",
            "url": url,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        })
    (folder / "source.json").write_text(
        json.dumps({"url": top_url, "files": manifest_files}), encoding="utf8"
    )


def _write_l04_fixtures(storage: Path) -> None:
    """Synthetic L04 datasets with the same schema/counts as the real local copies."""
    titanic_out = io.StringIO(newline="")
    writer = csv.writer(titanic_out, lineterminator="\n")
    writer.writerow([
        "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
        "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
    ])
    for passenger_id in range(1, 892):
        writer.writerow([
            passenger_id, passenger_id % 2, 3, f"Passenger {passenger_id}",
            "male" if passenger_id % 2 else "female", 22, 1, 0,
            f"T{passenger_id}", "7.25", "", "S",
        ])
    titanic = titanic_out.getvalue().encode("utf8")

    customers_out = io.StringIO(newline="")
    writer = csv.writer(customers_out, lineterminator="\n")
    writer.writerow([
        "ID", "Gender", "Ever_Married", "Age", "Fam_Size", "Graduated",
        "Profession", "Work_Experience", "Spending_Score", "Family_Size", "Segmentation",
    ])
    for row in range(8068):
        first = "462809" if row == 0 else str(100000 + row)
        writer.writerow([
            first, "Male", "No", "30", "2", "Yes", "Artist", "1",
            "Average", "2", "A" if row % 2 == 0 else "B",
        ])
    customers_buf = io.BytesIO()
    with zipfile.ZipFile(customers_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train.csv", customers_out.getvalue().encode("utf-8-sig"))
    customers_zip = customers_buf.getvalue()

    wine_buf = io.BytesIO()
    wine_header = [
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
        "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
        "pH", "sulphates", "alcohol", "quality",
    ]
    with zipfile.ZipFile(wine_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for colour, count in (("red", 1599), ("white", 4898)):
            out = io.StringIO(newline="")
            writer = csv.writer(out, delimiter=";", lineterminator="\n")
            writer.writerow(wine_header)
            for row in range(count):
                writer.writerow([
                    "7.4" if colour == "red" and row == 0 else "7.1",
                    "0.7", "0.0", "1.9", "0.076", "11.0", "34.0",
                    "0.9978", "3.51", "0.56", "9.4", "5",
                ])
            zf.writestr(f"winequality-{colour}.csv", out.getvalue().encode("utf8"))
    wine_zip = wine_buf.getvalue()

    _write_fixture_dataset(
        storage, "titanic",
        [("titanic.csv", titanic, live_course.TITANIC_MANIFEST_URL)],
        live_course.TITANIC_MANIFEST_URL,
    )
    _write_fixture_dataset(
        storage, "customers",
        [("customers.zip", customers_zip, live_course.CUSTOMERS_MANIFEST_URL)],
        live_course.CUSTOMERS_MANIFEST_URL,
    )
    _write_fixture_dataset(
        storage, "wine_quality",
        [("wine_quality.zip", wine_zip, live_course.WINE_MANIFEST_URL)],
        live_course.WINE_MANIFEST_URL,
    )


def _write_l09_fixtures(storage: Path) -> None:
    airline = b"Month,Passengers\n1949-01,112\n1949-02,118\n"
    _write_fixture_dataset(
        storage, "airline",
        [("airline-passengers.csv", airline, live_course.AIRLINE_MANIFEST_URL)],
        live_course.AIRLINE_MANIFEST_URL,
    )


def _write_l10_fixtures(storage: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bbc/README.txt", "synthetic bbc fulltext fixture\n")
    archive = buf.getvalue()
    _write_fixture_dataset(
        storage, "bbc",
        [("bbc-fulltext.zip", archive, live_course.BBC_MANIFEST_URL)],
        live_course.BBC_MANIFEST_URL,
    )


def _write_l11_fixtures(storage: Path) -> None:
    annotation = json.dumps({
        "images": [{"id": 1, "file_name": "000000448263.jpg"}],
        "annotations": [], "categories": [],
    }, sort_keys=True).encode("utf8")
    entries = [("instances_val2017.json", annotation, live_course.COCO_MANIFEST_URL)]
    for name in live_course.COCO_IMAGES:
        entries.append((
            name,
            b"\xff\xd8\xff\xe0synthetic-coco-" + name.encode("ascii"),
            f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}",
        ))
    _write_fixture_dataset(storage, "coco11", entries, live_course.COCO_MANIFEST_URL)


def _write_synthetic_idx_gz(path: Path, name: str, size: int) -> None:
    count = 60000 if name.startswith("train-") else 10000
    if "-images-" in name:
        header = struct.pack(">IIII", 2051, count, 28, 28)
    else:
        header = struct.pack(">II", 2049, count)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
            gz.write(header)
            remaining = size - len(header)
            block = b"\0" * (1024 * 1024)
            while remaining > 0:
                chunk = block if remaining >= len(block) else block[:remaining]
                gz.write(chunk)
                remaining -= len(chunk)


def _write_mnist_fixtures(helper, storage: Path, *, fashion: bool) -> None:
    source = helper._MNIST_SOURCES[bool(fashion)]
    folder = storage / source["id"]
    raw_dir = folder / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name in helper._IDX_FILES:
        compressed = name + ".gz"
        path = raw_dir / compressed
        _write_synthetic_idx_gz(path, name, helper._IDX_SIZES[name])
        data = path.read_bytes()
        files.append({
            "name": f"raw/{compressed}",
            "url": source["files"][name],
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        })
    (folder / "source.json").write_text(
        json.dumps({"url": source["top_url"], "files": files}), encoding="utf8"
    )


class LiveCourseCellsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helper = live_course._helper_info()[0]
        cls.cells = {index: live_course.lecture_cells(index) for index in live_course.SUPPORTED}
        cls.sources = {index: app.EXPLANATIONS[index].sources() for index in live_course.SUPPORTED}
        cls.raw_explanations = {
            index: app.EXPLANATIONS[index].explanations() for index in live_course.SUPPORTED
        }

    def test_interface_all_lectures(self):
        self.assertEqual(live_course.SUPPORTED, (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
        for index in live_course.SUPPORTED:
            result = self.cells[index]
            self.assertEqual(set(result), {"codes", "notes", "explanations"})
            self.assertEqual(set(result["codes"]), set(self.sources[index]))
            self.assertEqual(set(result["explanations"]), set(self.sources[index]))
            self.assertEqual(result["explanations"], self.raw_explanations[index])
            self.assertTrue(all(isinstance(k, int) for k in result["codes"]))
            self.assertTrue(all(isinstance(v, str) for v in result["codes"].values()))
            self.assertTrue(all(isinstance(k, int) and isinstance(v, str) and v
                                for k, v in result["notes"].items()))
            self.assertTrue(set(result["notes"]) <= set(result["codes"]))
            self.assertTrue(all(isinstance(v, list) for v in result["explanations"].values()))
        with self.assertRaises(ValueError):
            live_course.lecture_cells(1)

    def test_l01_is_unchanged(self):
        self.assertEqual(self.cells[0]["codes"], self.sources[0])
        self.assertEqual(self.cells[0]["explanations"], self.raw_explanations[0])
        self.assertEqual(self.cells[0]["notes"], {})
        self.assertGreater(len(self.cells[0]["codes"]), 50)

    def test_line_numbers_and_concise_lines_preserved(self):
        for index in live_course.SUPPORTED:
            for cell, source in self.sources[index].items():
                adapted = self.cells[index]["codes"][cell]
                original = source.splitlines()
                out_lines = adapted.splitlines()
                self.assertEqual(len(out_lines), len(original), f"L{index + 1} cell {cell}")
                for line in out_lines:
                    self.assertLessEqual(len(line), 180, f"L{index + 1} cell {cell}: {line}")
                if index == 0:
                    self.assertEqual(out_lines, original)
                elif adapted != source:
                    changed = [n for n, (a, b) in enumerate(zip(original, out_lines), 1) if a != b]
                    self.assertTrue(changed)
                    self.assertIn(cell, self.cells[index]["notes"], f"no note for L{index + 1} cell {cell}")
                note = self.cells[index]["notes"].get(cell, "")
                self.assertLessEqual(len(note), 280, f"L{index + 1} cell {cell}: {note}")

    def test_forbidden_colab_and_network_constructs_removed(self):
        for index in live_course.SUPPORTED:
            for cell, code in self.cells[index]["codes"].items():
                for line in code.splitlines():
                    where = f"L{index + 1} cell {cell}: {line[:150]}"
                    self.assertFalse(line.lstrip().startswith("!"), where)
                    self.assertNotIn("/content/", line, where)
                    self.assertNotRegex(line, r"\bdownload\s*=\s*True\b", where)
                    self.assertNotIn("nltk.download", line, where)
                    self.assertNotIn("requests.get", line, where)
                    self.assertNotIn("download_config", line, where)
                    self.assertNotIn("DownloadConfig", line, where)
                    if "fetch_20newsgroups(" in line:
                        self.assertIn("download_if_missing=False", line, where)
                if "from_pretrained" in code and "nn.Embedding.from_pretrained" not in code:
                    self.assertIn("local_files_only=True", code, f"L{index + 1} cell {cell}")

    def test_magics_and_l07_percent_operator_preserved(self):
        for index, cell, magic in (
            (5, 291, "%%time"), (5, 297, "%%time"), (7, 237, "%%time"),
            (10, 520, "%%time"), (10, 527, "%%time"), (8, 381, "%matplotlib inline"),
        ):
            self.assertIn(magic, self.cells[index]["codes"][cell])
            self.assertEqual(self.cells[index]["codes"][cell], self.sources[index][cell])
        l07 = self.cells[6]["codes"][256]
        self.assertEqual(l07, self.sources[6][256])
        self.assertIn("% (epoch, test_loss, test_loss_dropout)", l07)
        compile(l07, "L07_256", "exec")

    def test_all_cells_compile(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            for index in live_course.SUPPORTED:
                for cell, code in self.cells[index]["codes"].items():
                    compile_cell(code, f"L{index + 1:02d}_{cell}")

    def test_shell_lines_are_concise_checked_adaptations(self):
        for index in live_course.SUPPORTED:
            lecture = f"L{index + 1:02d}"
            installer = f"install-live-roll.bat {lecture.lower()}"
            for cell, source in self.sources[index].items():
                adapted = self.cells[index]["codes"][cell]
                note = self.cells[index]["notes"].get(cell, "")
                lines = source.splitlines()
                for line in lines:
                    stripped = line.lstrip()
                    if stripped.startswith("!pip"):
                        if stripped == "!pip install -q --upgrade tbb":
                            out_line = [
                                out for out, original in zip(adapted.splitlines(), lines)
                                if original.lstrip() == stripped
                            ][0]
                            self.assertNotIn("require_packages", out_line)
                            self.assertNotIn("('tbb'", adapted)
                            self.assertNotIn("find_spec", adapted)
                            self.assertIn("tbb", note)
                            self.assertIn("необязательн", note)
                            self.assertIn(installer, note)
                        else:
                            self.assertIn("require_packages", adapted)
                            self.assertIn(installer, adapted)
                            self.assertIn("JUPYTER-ROLL.md", adapted)
                            self.assertIn(installer, note)
                            self.assertIn("JUPYTER-ROLL.md", note)
                    elif stripped.startswith("!wget"):
                        self.assertTrue(any(token in adapted for token in (
                            "require_prepared", "ensure_coco_annotations", "external_script_disabled"
                        )))
                        self.assertEqual(note.count(f"tools.live_assets {lecture}"), 1)
                        self.assertIn("не все файлы могут быть доступны", note)
                        self.assertIn("вручную", note)
                    elif stripped.startswith("!git clone"):
                        self.assertIn("require_prepared_dir", adapted)
                        self.assertIn("вручную", note)
                    elif stripped.startswith("!mkdir"):
                        self.assertIn("mkdir(parents=True, exist_ok=True)", adapted)
                    elif stripped.startswith("!unzip"):
                        self.assertTrue(
                            "safe_extract_zip" in adapted or "ensure_coco_annotations" in adapted
                        )
                    elif stripped.startswith("!touch"):
                        self.assertIn("setup_marker_not_used", adapted)
                        self.assertNotIn(".touch(", adapted)
                if index == 0:
                    self.assertEqual(self.helper not in adapted, True)
                elif any(k in adapted for k in ("require_", "local_response", "local_image_path",
                                                "ensure_coco_annotations", "safe_extract_zip",
                                                "external_script_disabled", "setup_marker_not_used")):
                    if index != 12 or cell != 126:
                        self.assertIn(self.helper, adapted)

    def test_dataset_reuse_l04_and_l09(self):
        for cell in (78, 299):
            code = self.cells[3]["codes"][cell]
            self.assertIn('require_prepared("titanic.csv")', code)
            self.assertIn("storage/datasets/titanic/raw/titanic.csv", self.cells[3]["notes"][cell])
        code = self.cells[3]["codes"][194]
        self.assertIn('require_prepared("wine_quality_data.csv")', code)
        self.assertIn("storage/datasets/wine_quality/raw/wine_quality.zip", self.cells[3]["notes"][194])
        for cell in (237, 263):
            self.assertIn('require_prepared("customer_segmentation.csv")', self.cells[3]["codes"][cell])
        for cell in (303, 423, 459, 510):
            self.assertIn("require_prepared(", self.cells[3]["codes"][cell])
        for cell in (27, 68, 104):
            code = self.cells[8]["codes"][cell]
            self.assertIn('require_prepared("airline-passengers.csv")', code)
            self.assertIn("storage/datasets/airline/raw/airline-passengers.csv", self.cells[8]["notes"][cell])

    def test_specific_safety_and_l15_adaptations(self):
        l06 = self.cells[5]["codes"]
        self.assertIn("require_prepared('test.jpg', URL)", l06[313])
        self.assertIn('Image.open("test.jpg")', l06[314])
        self.assertIn("safe_extract_zip('data.zip')", l06[346])
        l11 = self.cells[10]["codes"]
        for cell in (11, 59, 416):
            self.assertIn("ensure_coco_annotations()", l11[cell])
        for cell in (13, 60, 417):
            self.assertIn("COCO(ensure_coco_annotations())", l11[cell])
        for cell in (21, 60, 112, 142):
            self.assertIn("local_response(url)", l11[cell])
        for cell in (417, 421):
            self.assertIn("local_image_path(", l11[cell])
        self.assertIn("local_files_only=True", l11[487])
        l12 = self.cells[11]["codes"]
        self.assertIn("require_prepared('test.jpg', URL)", l12[110])
        self.assertIn('Image.open("test.jpg")', l12[110])
        l13 = self.cells[12]["codes"]
        self.assertIn("require_prepared_dir('gan-vae-pretrained-pytorch')", l13[183])
        self.assertNotIn("/content/", l13[185] + l13[188])
        self.assertIn('source="local"', l13[126])
        self.assertIn("pretrained=True", l13[126])
        self.assertNotIn("pretrained=False", l13[126])
        self.assertIn("require_prepared_dir(\"pytorch_GAN_zoo\")", l13[126])
        self.assertIn("загружать веса", self.cells[12]["notes"][126])
        self.assertIn("интернет", self.cells[12]["notes"][126])
        self.assertIn("safe_extract_zip('ddpm_fmnist_28.zip')", l13[332])
        l07 = self.cells[6]["codes"]
        self.assertEqual(l07[384].splitlines()[0], "from tqdm import tqdm")
        self.assertNotIn("tqdm.notebook", l07[384])
        self.assertIn("ipywidgets", self.cells[6]["notes"][384])
        l15 = self.cells[14]["codes"]
        notes15 = self.cells[14]["notes"]
        self.assertEqual(l15[99].splitlines()[0], "import gymnasium as gym")
        for cell in (103, 273):
            self.assertEqual(l15[cell].splitlines()[2] if cell == 103 else l15[cell].splitlines()[0], "from tqdm import tqdm")
            self.assertNotIn("tqdm.notebook", l15[cell])
            self.assertIn("tqdm", notes15[cell])
            self.assertIn("ipywidgets", notes15[cell])
        self.assertIn("state, _ = self.env.reset()", l15[101])
        self.assertIn("state, reward, terminated, truncated, _ = self.env.step(action.numpy()); done = terminated or truncated", l15[101])
        self.assertIn("action.numpy()", notes15[101])
        self.assertIn('torch.save(agent.state_dict(), "checkpoint-cem.pth")', l15[103])
        self.assertNotIn('torch.save(agent.state_dict(), "checkpoint.pth")', l15[103])
        self.assertIn("checkpoint-cem.pth", notes15[103])
        self.assertIn("не перезаписывается", notes15[103])
        old107 = self.sources[14][107]
        new107 = l15[107]
        self.assertEqual(len(new107.splitlines()), len(old107.splitlines()))
        self.assertNotIn("video_recorder", new107)
        self.assertIn('render_mode="rgb_array"', new107)
        self.assertIn("ImageSequenceClip(frames, fps=30)", new107)
        self.assertIn("state, _ = env.reset()", new107)
        self.assertIn("next_state, reward, terminated, truncated, _ = env.step(action.numpy()); done = terminated or truncated", new107)
        self.assertIn('def show_video_of_model(agent, env_name, weights_path="checkpoint.pth", video_name=None):', new107)
        self.assertIn("torch.load(weights_path, weights_only=True, map_location=device)", new107)
        self.assertIn("video_name = video_name or", new107)
        self.assertIn("Path(weights_path).stem", new107)
        self.assertIn('"video/{}.mp4".format(video_name)', new107)
        self.assertIn("weights_path", notes15[107])
        self.assertIn("video_name", notes15[107])
        self.assertIn("stem", notes15[107])
        self.assertIn("action.numpy()", notes15[107])
        self.assertIn("HTML", notes15[107])
        self.assertIn('show_video_of_model(agent, "MountainCarContinuous-v0", "checkpoint-cem.pth", "checkpoint-cem")', l15[108])
        self.assertIn('print("Модель после короткого обучения (checkpoint-cem.pth):")', l15[109])
        self.assertIn('show_video("checkpoint-cem")', l15[109])
        self.assertNotIn("Необученная модель", l15[109])
        self.assertIn("checkpoint-cem.pth", notes15[108])
        self.assertIn("video/checkpoint-cem.mp4", notes15[108])
        self.assertIn("после короткого обучения", notes15[109])
        self.assertIn("video/checkpoint-cem.mp4", notes15[109])
        self.assertIn("require_prepared('checkpoint.pth')", l15[111])
        self.assertIn("tools.live_assets L15", notes15[111])
        self.assertIn("Авторский checkpoint.pth", notes15[111])
        self.assertIn('show_video_of_model(agent, "MountainCarContinuous-v0", "checkpoint.pth", "checkpoint")', l15[112])
        self.assertIn('print("Подготовленная авторская модель (checkpoint.pth):")', l15[113])
        self.assertIn('show_video("checkpoint")', l15[113])
        self.assertIn("Подготовленная авторская модель", notes15[112])
        self.assertIn("video/checkpoint.mp4", notes15[112])
        self.assertNotIn("необученная", notes15[112])
        self.assertIn("video/checkpoint.mp4", notes15[113])
        self.assertIn("video/checkpoint-cem.mp4", notes15[113])
        for cell in (108, 112):
            self.assertEqual(
                len(l15[cell].splitlines()), len(self.sources[14][cell].splitlines())
            )
        self.assertIn("cartpole_dqn.mp4", self.cells[14]["notes"][280])
        self.assertEqual(l15[279].splitlines()[0], "from moviepy import ImageSequenceClip")
        self.assertIn("next_state, reward, terminated, truncated, _ = env.step(action); done = terminated or truncated", l15[279])
        self.assertIn("gymnasium[classic-control]", self.cells[14]["notes"][279])
        self.assertIn("external_script_disabled('setup_colab.sh')", l15[149])
        self.assertIn("require_prepared('mdp.py')", l15[149])
        self.assertIn("setup_marker_not_used('.setup_complete')", l15[149])
        self.assertNotIn("reject_external_script", l15[149])
        self.assertNotIn(".touch(", l15[149])
        self.assertIn(".setup_complete", self.cells[14]["notes"][149])

    def test_l15_clear_output_layout_and_core_adaptations_keep_own_line_numbers(self):
        sources = self.sources[14]
        codes = self.cells[14]["codes"]
        notes = self.cells[14]["notes"]
        # Любая редакция L15 (локальная или публичная) сохраняет построчное соответствие.
        for cell, source in sources.items():
            self.assertEqual(len(codes[cell].splitlines()), len(source.splitlines()), f"L15 cell {cell}")
        # Строки clear_output не переписываются: в публичной редакции импорт перенесён в №279.
        published = any(
            line.strip().startswith("from IPython.display import clear_output")
            for line in sources[279].splitlines()
        )
        if published:
            self.assertNotIn("clear_output", sources[69])
            self.assertNotIn("clear_output", sources[277])
            self.assertIn("from IPython.display import clear_output", sources[279])
            self.assertIn("clear_output()", sources[279])
        else:
            self.assertIn("from IPython.display import clear_output", sources[69])
            self.assertIn("from IPython.display import clear_output", sources[277])
            self.assertNotIn("from IPython.display import clear_output", sources[279])
            self.assertIn("clear_output()", sources[280])
        for cell, source in sources.items():
            original = source.splitlines()
            adapted = codes[cell].splitlines()
            for index, line in enumerate(original):
                if "clear_output" in line:
                    self.assertEqual(adapted[index], line, f"clear_output line changed: cell {cell}, line {index + 1}")
        # !pip, gym, tqdm и видео 103–113 адаптируются по содержимому, а не по старой нумерации.
        for cell in (46, 263):
            original = sources[cell].splitlines()
            for index, line in enumerate(original):
                if line.lstrip().startswith("!pip"):
                    self.assertIn("require_packages", codes[cell].splitlines()[index])
                    self.assertIn("install-live-roll.bat l15", notes[cell])
        for cell in (103, 273):
            original = sources[cell].splitlines()
            for index, line in enumerate(original):
                if line.strip() == "from tqdm.notebook import tqdm":
                    self.assertEqual(codes[cell].splitlines()[index], "from tqdm import tqdm")
                    self.assertIn("ipywidgets", notes[cell])
        original99 = sources[99].splitlines()
        import99 = next(i for i, line in enumerate(original99) if line.strip() == "import gym")
        self.assertEqual(codes[99].splitlines()[import99], "import gymnasium as gym")
        for cell, source_line, expected in (
            (101, "state = self.env.reset()", "state, _ = self.env.reset()"),
            (101, "state, reward, done, _ = self.env.step(action)",
             "state, reward, terminated, truncated, _ = self.env.step(action.numpy()); done = terminated or truncated"),
            (107, "state = env.reset()", "state, _ = env.reset()"),
            (107, "next_state, reward, done, _ = env.step(action)",
             "next_state, reward, terminated, truncated, _ = env.step(action.numpy()); done = terminated or truncated"),
            (279, "from moviepy.editor import ImageSequenceClip", "from moviepy import ImageSequenceClip"),
            (279, "next_state, reward, done, _, _ = env.step(action)",
             "next_state, reward, terminated, truncated, _ = env.step(action); done = terminated or truncated"),
        ):
            original = sources[cell].splitlines()
            index = next(i for i, line in enumerate(original) if line.strip() == source_line)
            self.assertEqual(codes[cell].splitlines()[index].strip(), expected)
        for cell, label, video in ((109, "Модель после короткого обучения", "checkpoint-cem"), (113, "Подготовленная авторская модель", "checkpoint")):
            original = sources[cell].splitlines()
            print_index = next(i for i, line in enumerate(original) if line.strip().startswith("print("))
            show_index = next(i for i, line in enumerate(original) if line.strip().startswith("show_video("))
            self.assertIn(label, codes[cell].splitlines()[print_index])
            self.assertIn(f'show_video("{video}")', codes[cell].splitlines()[show_index])
            self.assertEqual(len(codes[cell].splitlines()), len(original))

    def test_l04_cell_528_tbb_is_optional_and_umap_is_checked(self):
        source = self.sources[3][528]
        adapted = self.cells[3]["codes"][528]
        note = self.cells[3]["notes"][528]
        self.assertEqual(len(adapted.splitlines()), len(source.splitlines()))
        lines = adapted.splitlines()
        self.assertIn("require_packages(('umap',), 'L04')", lines[2])
        self.assertIn("install-live-roll.bat l04", lines[2])
        self.assertRegex(lines[3], r"^(\s*)(#|pass\b)")
        self.assertIn("tbb", lines[3])
        self.assertIn("необязательн", lines[3])
        self.assertNotIn("require_packages", lines[3])
        self.assertNotIn("find_spec", adapted)
        self.assertNotIn("('tbb'", adapted)
        self.assertNotIn('"tbb": ("tbb",)', live_course.PACKAGE_MODULES)
        self.assertIn("umap", note)
        self.assertIn("install-live-roll.bat l04", note)
        self.assertIn("tbb", note)
        self.assertIn("необязательн", note)
        self.assertNotIn("модули: umap, tbb", note)

    def test_notes_for_downloads_gpu_and_packages(self):
        self.assertIn("GPU/CPU", self.cells[4]["notes"][132])
        self.assertIn("GPU/CPU", self.cells[14]["notes"][96])
        for index, cell, needle in (
            (4, 314, "storage/datasets/mnist"),
            (5, 191, "download=False"),
            (6, 10, "storage/datasets/mnist"),
            (8, 208, "NLTK"),
            (10, 487, "local_files_only=True"),
            (12, 264, "local_files_only=True"),
            (13, 81, "download_if_missing=False"),
            (14, 46, "gymnasium[classic-control]"),
            (14, 263, "gymnasium[classic-control]"),
        ):
            self.assertIn(needle, self.cells[index]["notes"].get(cell, ""))
        for index, cell, dataset in ((11, 166, "mnist"), (11, 192, "mnist"),
                                     (12, 145, "fashion"), (12, 244, "fashion")):
            self.assertIn(f"prepare_mnist", self.cells[index]["codes"][cell])
            self.assertIn(f"storage/datasets/{dataset}", self.cells[index]["notes"][cell])
        self.assertIn("install-live-roll.bat", self.cells[3]["notes"][208])
        self.assertIn("JUPYTER-ROLL.md", self.cells[3]["notes"][208])

    def test_l10_network_notes_cover_13_cells_and_keep_existing_notes(self):
        l10_notes = self.cells[9]["notes"]
        expected_phrases = {
            161: ("evaluate.load", "glue", "mrpc", "исполняемый модуль", "кэш датасета", "не заменяет"),
            166: ("evaluate.load", "glue", "mrpc", "исполняемый модуль", "кэш датасета", "не заменяет"),
            172: ("sentiment-analysis", "без model", "сама выберет", "сетевая загрузка", "токенизатор", "заранее"),
            175: ("zero-shot-classification", "без model", "сама выберет", "сетевая загрузка", "токенизатор", "заранее"),
            177: ("distilgpt2", "указаны явно", "сетевая загрузка", "Офлайн не гарантируется", "подготовьте"),
            180: ("fill-mask", "без model", "сама выберет", "сетевая загрузка", "токенизатор", "заранее"),
            183: ("ner", "без model", "сама выберет", "сетевая загрузка", "токенизатор", "заранее"),
            186: ("question-answering", "без model", "сама выберет", "сетевая загрузка", "токенизатор", "заранее"),
            204: ("cointegrated/rubert-tiny2", "указана явно", "сетевая загрузка", "Офлайн не гарантируется"),
            206: ("blanchefort/rubert-base-cased-sentiment", "указана явно", "сетевая загрузка", "Офлайн не гарантируется"),
            215: ("laion/clap-htsat-unfused", "указана явно", "аудио", "процессор", "feature extractor", "сетевая загрузка", "Офлайн не гарантируется"),
            257: ("accuracy", "исполняемый модуль", "кэш датасета", "не заменяет"),
            363: ("from evaluate import load", "bertscore", "исполняемый модуль", "distilbert-base-uncased", "кэш датасета", "не заменяет"),
        }
        self.assertEqual(len(expected_phrases), 13)
        for cell, phrases in expected_phrases.items():
            with self.subTest(cell=cell):
                self.assertIn(cell, l10_notes)
                note = l10_notes[cell]
                self.assertLessEqual(len(note), 280)
                for phrase in phrases:
                    self.assertIn(phrase, note)
        # Exactly the 13 new notes are added; all 46 pre-existing L10 notes are intact.
        self.assertEqual(len(l10_notes), 59)
        preserved = {
            str(cell): note for cell, note in l10_notes.items() if cell not in expected_phrases
        }
        self.assertEqual(len(preserved), 46)
        preserved_blob = json.dumps(
            preserved, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(preserved_blob).hexdigest(),
            "6b28311fd849ef28c54e449554a3606d0cbf8160c5294274f4303075a8db2492",
        )
        # Unrelated L10 pipeline names/comments are not annotated.
        for cell in (42, 414, 416):
            note = l10_notes.get(cell, "")
            self.assertNotIn("без model", note)
            self.assertNotIn("Офлайн не гарантируется", note)
        # L13 pipeline cells keep their existing notes and get no L10 network text.
        l13_codes = self.cells[12]["codes"]
        l13_notes = self.cells[12]["notes"]
        pipeline_cells = [cell for cell, code in l13_codes.items() if "pipeline(" in code]
        self.assertTrue(pipeline_cells)
        for cell in pipeline_cells:
            note = l13_notes.get(cell, "")
            self.assertNotIn("без model", note)
            self.assertNotIn("Офлайн не гарантируется", note)
            self.assertNotIn("feature extractor", note)
        # Direct binding check: exact source line + L10 only (no comments/other lectures).
        probe = {}
        live_course._add_l10_network_notes(
            9, 172, 'classifier = pipeline("sentiment-analysis")', probe
        )
        self.assertIn(172, probe)
        for index, cell, source in (
            (9, 172, '# classifier = pipeline("sentiment-analysis")'),
            (9, 172, 'classifier = pipeline("sentiment-analysis", model="explicit")'),
            (12, 172, 'classifier = pipeline("sentiment-analysis")'),
        ):
            probe = {}
            live_course._add_l10_network_notes(index, cell, source, probe)
            self.assertEqual(probe, {}, f"unexpected note for index={index} cell={cell}")

    def test_all_1563_code_cells_unchanged_by_l10_notes(self):
        codes = {}
        root_variants = (
            str(ROOT),
            str(ROOT).replace("\\", "\\\\"),
            str(ROOT).replace("\\", "/"),
        )
        for index in range(15):
            if index in (1, 2):
                raw_codes = live.LECTURES[index].sources()
            else:
                raw_codes = live_course.lecture_cells(index)["codes"]
            normalized = {}
            for cell, code in raw_codes.items():
                # L03 подставляет абсолютный путь data_home; в TEMP-копии корень иной,
                # поэтому сравниваем коды с нормализованным корнем, а не с путём диска.
                for root_text in root_variants:
                    code = code.replace(root_text, "<ROOT>")
                normalized[str(cell)] = code
            codes[str(index)] = normalized
        self.assertEqual(sum(len(items) for items in codes.values()), 1563)
        blob = json.dumps(
            codes, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest = hashlib.sha256(blob).hexdigest()
        # The helper module name is derived from live_course_io.py bytes, so a checkout's
        # line endings select one of two exact, known content states.  Do not recompute the
        # expected digest from the file under test: any real source edit changes the pair.
        allowed_states = {
            ("9f307ab90a2e778ac3a28f62a5ede34b5caa424f276e1749888aa24cbf77794e",
             "_live_course_io_6e8813cbbcf7"): "CRLF live_course_io.py checkout",
            ("5991ce36fd3f77b9a4985ca58aa816198e8187b3a859474fbff8853907e9ba1b",
             "_live_course_io_5e5fca98a973"): "LF live_course_io.py checkout",
        }
        state = (digest, live_course._helper_info()[0])
        self.assertIn(state, allowed_states,
                      f"unexpected code-cell content/state {state}")

    def test_semantic_accuracy_no_false_network_or_universal_gpu_promises(self):
        model_pattern = re.compile(r"pretrained\s*=\s*True|weights\s*=\s*['\"]|torch\.hub|YOLO\(|clip\.load|timm\.create_model")
        for index in live_course.SUPPORTED:
            for cell, source in self.sources[index].items():
                code = self.cells[index]["codes"][cell]
                note = self.cells[index]["notes"].get(cell, "")
                if model_pattern.search(source):
                    self.assertNotIn("сеть не используется", note, f"L{index + 1} cell {cell}")
                    self.assertNotIn("сеть не предоставляется", note, f"L{index + 1} cell {cell}")
                    self.assertNotIn("без загрузки весов", note, f"L{index + 1} cell {cell}")
                if "load_dataset(" in source:
                    for old_line, new_line in zip(source.splitlines(), code.splitlines()):
                        if "load_dataset" in old_line:
                            self.assertEqual(old_line, new_line, f"load_dataset изменён: L{index + 1} cell {cell}")
                    self.assertNotIn("local_files_only", code, f"L{index + 1} cell {cell}")
                    self.assertIn("параметры не меняются", note, f"L{index + 1} cell {cell}")
                    self.assertNotIn("не скачивается", note, f"L{index + 1} cell {cell}")
                if "torch.cuda.is_available()" in source:
                    self.assertIn("только", note, f"L{index + 1} cell {cell}")
                    self.assertIn("is_available", note, f"L{index + 1} cell {cell}")
                    self.assertNotIn("универсальн", note, f"L{index + 1} cell {cell}")


class LiveCoursePrepareTests(unittest.TestCase):
    def test_prepare_all_indices_in_temp_and_verify_assets(self):
        with tempfile.TemporaryDirectory(prefix="live_course_prepare_") as tmp:
            base = Path(tmp)
            storage = base / "storage" / "datasets"
            _write_l04_fixtures(storage)
            _write_l09_fixtures(storage)
            _write_l10_fixtures(storage)
            _write_l11_fixtures(storage)
            before = {
                str(p.relative_to(storage)): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in storage.rglob("*") if p.is_file()
            }
            self.assertTrue(before)
            helper, helper_name, helper_bytes = live_course._helper_info()
            original_data = live_course.DATA
            with patch.object(live_course, "DATA", storage):
                for index in live_course.SUPPORTED:
                    work = base / "work" / f"L{index + 1:02d}"
                    live_course.prepare(index, work)
                    if index == 0:
                        self.assertFalse(work.exists() and any(work.iterdir()))
                    else:
                        path = work / helper_name
                        self.assertTrue(path.is_file())
                        self.assertEqual(path.read_bytes(), helper_bytes)
                        self.assertTrue(all(helper not in p.parents for p in work.rglob("*") if p.is_file()))
                    if index == 3:
                        for name in ("titanic.csv", "customer_segmentation.csv", "wine_quality_data.csv"):
                            self.assertTrue((work / name).is_file())
                        rows = list(csv.reader((work / "titanic.csv").read_text(encoding="utf8").splitlines()))
                        self.assertEqual((len(rows), len(rows[0])), (892, 12))
                        rows = list(csv.reader(
                            (work / "customer_segmentation.csv").read_text(encoding="utf8").splitlines()
                        ))
                        self.assertEqual((len(rows), len(rows[0])), (8069, 11))
                        rows = list(csv.reader(
                            (work / "wine_quality_data.csv").read_text(encoding="utf8").splitlines()
                        ))
                        self.assertEqual((len(rows), len(rows[0])), (6498, 13))
                        self.assertEqual((rows[0][-1], rows[1][0], rows[-1][-1]), ("is_red", "7.4", "1"))
                    elif index == 8:
                        self.assertEqual((work / "airline-passengers.csv").read_bytes(),
                                         (storage / "airline/raw/airline-passengers.csv").read_bytes())
                    elif index == 9:
                        self.assertEqual((work / "bbc.zip").read_bytes(),
                                         (storage / "bbc/raw/bbc-fulltext.zip").read_bytes())
                    elif index == 10:
                        ann = work / "annotations" / "instances_val2017.json"
                        self.assertEqual(ann.read_bytes(),
                                         (storage / "coco11/raw/instances_val2017.json").read_bytes())
                        for name in live_course.COCO_IMAGES:
                            self.assertEqual((work / name).read_bytes(),
                                             (storage / "coco11/raw" / name).read_bytes())
                        self.assertFalse((work / ".setup_complete").exists())
                    elif index == 14:
                        self.assertFalse((work / ".setup_complete").exists())
            self.assertIs(live_course.DATA, original_data)
            after = {
                str(p.relative_to(storage)): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in storage.rglob("*") if p.is_file()
            }
            self.assertEqual(before, after)

    def make_fake_storage(self, base: Path, files=None):
        """files: dataset_id -> {raw_rel, manifest dict, bytes}"""
        for dataset_id, spec in (files or {}).items():
            folder = base / dataset_id
            raw = folder / "raw" / spec["raw_rel"]
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(spec["bytes"])
            manifest = dict(spec.get("manifest", {}))
            if "sha256" not in manifest and not any("sha256" in f for f in manifest.get("files", [])):
                manifest["sha256"] = hashlib.sha256(spec["bytes"]).hexdigest()
            (folder / "source.json").write_text(json.dumps(manifest), encoding="utf8")
        base.mkdir(parents=True, exist_ok=True)
        return base

    def test_prepare_independent_per_file_and_cell_instruction(self):
        # Empty storage: kernel prep must not fail, no files copied, specific cell error instructs.
        with tempfile.TemporaryDirectory(prefix="live_course_empty_") as tmp:
            base = Path(tmp)
            fake = base / "datasets"
            work = base / "work"
            with patch.object(live_course, "DATA", fake):
                live_course.prepare(3, work)
            self.assertTrue(helper_file(work).is_file())
            self.assertFalse(any((work / n).exists() for n in (
                "titanic.csv", "customer_segmentation.csv", "wine_quality_data.csv"
            )))
            cells = live_course.lecture_cells(3)["codes"]
            fake_pandas = types.ModuleType("pandas")
            fake_pandas.read_csv = lambda path: path
            with patch.dict(sys.modules, {"pandas": fake_pandas}):
                with self.assertRaises(FileNotFoundError) as ctx:
                    run_cell(cells[78], work)
            message = str(ctx.exception)
            self.assertIn("titanic.csv", message)
            self.assertIn(live_course.L04_TITANIC_URL, message)
            self.assertIn("install-live-roll.bat", message)

        # Partial valid + invalid data: only valid file copied, others skipped without blocking.
        with tempfile.TemporaryDirectory(prefix="live_course_partial_") as tmp:
            base = Path(tmp)
            titanic_rows = b"PassengerId,Survived\n1,0\n"
            fake = self.make_fake_storage(base / "datasets", {
                "titanic": {
                    "raw_rel": "titanic.csv",
                    "manifest": {"url": live_course.TITANIC_MANIFEST_URL},
                    "bytes": titanic_rows,
                },
                "wine_quality": {
                    "raw_rel": "wine_quality.zip",
                    "manifest": {"url": live_course.WINE_MANIFEST_URL, "sha256": "0" * 64},
                    "bytes": b"not-a-zip",
                },
            })
            work = base / "work"
            with patch.object(live_course, "DATA", fake):
                live_course.prepare(3, work)
            self.assertEqual((work / "titanic.csv").read_bytes(), titanic_rows)
            self.assertFalse((work / "customer_segmentation.csv").exists())
            self.assertFalse((work / "wine_quality_data.csv").exists())
            self.assertTrue(helper_file(work).is_file())

    def test_prepare_never_blocks_on_user_files_dirs_or_links(self):
        with tempfile.TemporaryDirectory(prefix="live_course_conflict_fixtures_") as fixture_tmp:
            fixture_storage = Path(fixture_tmp) / "storage" / "datasets"
            _write_l04_fixtures(fixture_storage)
            _write_l11_fixtures(fixture_storage)
            original_data = live_course.DATA
            with patch.object(live_course, "DATA", fixture_storage):
                with tempfile.TemporaryDirectory(prefix="live_course_conflict_") as tmp:
                    work = Path(tmp)
                    (work / "titanic.csv").write_text("user data", encoding="utf8")
                    (work / "wine_quality_data.csv").mkdir()
                    live_course.prepare(3, work)
                    self.assertEqual((work / "titanic.csv").read_text(encoding="utf8"), "user data")
                    self.assertTrue((work / "wine_quality_data.csv").is_dir())
                    self.assertTrue((work / "customer_segmentation.csv").is_file())
                    self.assertTrue(helper_file(work).is_file())

                # Old helper version is another file; conflicting user helper is never overwritten or blocking.
                with tempfile.TemporaryDirectory(prefix="live_course_helper_conflict_") as tmp:
                    work = Path(tmp)
                    _, helper_name, helper_bytes = live_course._helper_info()
                    (work / "_live_course_io_000000000000.py").write_text("# old helper", encoding="utf8")
                    (work / helper_name).write_text("# user helper", encoding="utf8")
                    live_course.prepare(4, work)
                    self.assertEqual((work / helper_name).read_text(encoding="utf8"), "# user helper")
                    self.assertEqual((work / "_live_course_io_000000000000.py").read_text(encoding="utf8"), "# old helper")
                    self.assertNotEqual((work / helper_name).read_bytes(), helper_bytes)

                # Repeated prepare is idempotent.
                with tempfile.TemporaryDirectory(prefix="live_course_repeat_") as tmp:
                    work = Path(tmp)
                    live_course.prepare(3, work)
                    snapshot = {p.name: p.read_bytes() for p in work.iterdir() if p.is_file()}
                    live_course.prepare(3, work)
                    self.assertEqual(snapshot, {p.name: p.read_bytes() for p in work.iterdir() if p.is_file()})

                # Symlink target/parent must not be written through (skipped when OS cannot create links).
                with tempfile.TemporaryDirectory(prefix="live_course_links_") as tmp:
                    base = Path(tmp)
                    work = base / "work"
                    outside = base / "outside.txt"
                    outside.write_bytes(b"outside")
                    work.mkdir()
                    link = work / "titanic.csv"
                    try:
                        os.symlink(outside, link)
                    except (OSError, NotImplementedError):
                        link = None
                    if link is not None:
                        live_course.prepare(3, work)
                        self.assertEqual(outside.read_bytes(), b"outside")
                        self.assertTrue(link.is_symlink())
                        self.assertTrue((work / "customer_segmentation.csv").is_file())
                    work2 = base / "work2"
                    outside_dir = base / "outside_dir"
                    outside_dir.mkdir()
                    work2.mkdir()
                    parent_link = work2 / "annotations"
                    try:
                        os.symlink(outside_dir, parent_link, target_is_directory=True)
                    except (OSError, NotImplementedError):
                        parent_link = None
                    if parent_link is not None:
                        live_course.prepare(10, work2)
                        self.assertEqual(list(outside_dir.iterdir()), [])
                        self.assertTrue((work2 / "000000448263.jpg").is_file())

            self.assertIs(live_course.DATA, original_data)

    def test_helper_checks_and_safe_zip(self):
        with tempfile.TemporaryDirectory(prefix="live_course_helper_") as tmp:
            work = Path(tmp)
            live_course.prepare(4, work)
            helper = load_helper(work)
            with contextlib.chdir(work):
                with self.assertRaises(FileNotFoundError) as ctx:
                    helper.require_prepared("missing.bin", "https://example.test/missing.bin", "hint-1")
                message = str(ctx.exception)
                self.assertIn("https://example.test/missing.bin", message)
                self.assertIn(str(work), message)
                self.assertIn("hint-1", message)
                self.assertFalse((work / "missing.bin").exists())
                with self.assertRaises(FileNotFoundError) as ctx:
                    helper.require_prepared("titanic.csv")
                self.assertIn(live_course.L04_TITANIC_URL, str(ctx.exception))
                self.assertIn("install-live-roll.bat", str(ctx.exception))
                self.assertIn("JUPYTER-ROLL.md", str(ctx.exception))

                (work / "empty.bin").write_bytes(b"")
                with self.assertRaises(FileNotFoundError):
                    helper.require_prepared("empty.bin", "https://example.test/empty.bin")
                (work / "ok.bin").write_bytes(b"data")
                self.assertEqual(helper.require_prepared("ok.bin", "https://example.test/ok.bin"), "ok.bin")
                with self.assertRaises(ValueError):
                    helper.require_prepared("../outside.bin", "https://example.test/x")

                with self.assertRaises(FileNotFoundError):
                    helper.require_prepared_dir("repo")
                (work / "repo").mkdir()
                with self.assertRaises(FileNotFoundError):
                    helper.require_prepared_dir("repo", "https://example.test/repo.git")
                (work / "repo" / "file.txt").write_text("x", encoding="utf8")
                self.assertTrue(helper.require_prepared_dir("repo", "https://example.test/repo.git"))

                with self.assertRaises(FileNotFoundError):
                    helper.require_marker(".setup_complete")
                self.assertFalse((work / ".setup_complete").exists())
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertFalse(helper.external_script_disabled("setup_colab.sh"))
                self.assertIsNone(helper.setup_marker_not_used(".setup_complete"))
                self.assertFalse((work / ".setup_complete").exists())

                with self.assertRaises(ImportError) as ctx:
                    helper.require_packages(("__missing_live_roll_pkg__",), "L04")
                self.assertIn("install-live-roll.bat l04", str(ctx.exception))
                self.assertIn("JUPYTER-ROLL.md", str(ctx.exception))
                self.assertTrue(helper.require_packages(("json",), "L04"))
                with self.assertRaises(Exception) as ctx:
                    helper.require_nltk_data("tokenizers/__missing__", "__missing__")
                self.assertIn("__missing__", str(ctx.exception))

                with self.assertRaises(FileNotFoundError) as ctx:
                    helper.local_response("http://images.cocodataset.org/val2017/000000448263.jpg")
                self.assertIn("000000448263.jpg", str(ctx.exception))
                (work / "000000448263.jpg").write_bytes(b"jpeg-bytes")
                self.assertEqual(helper.local_response(
                    "http://images.cocodataset.org/val2017/000000448263.jpg").content, b"jpeg-bytes")
                self.assertEqual(Path(helper.local_image_path(
                    "http://images.cocodataset.org/val2017/000000448263.jpg")).name, "000000448263.jpg")

                unsafe = {
                    "a.zip": "../evil.txt", "b.zip": "/abs.txt", "c.zip": "a/../../evil.txt",
                    "d.zip": "..\\evil.txt", "e.zip": "C:/evil.txt", "f.zip": "sub/../evil.txt",
                }
                for archive, member in unsafe.items():
                    with zipfile.ZipFile(work / archive, "w") as zf:
                        zf.writestr(member, b"bad")
                    with self.assertRaises(ValueError, msg=archive):
                        helper.safe_extract_zip(archive)
                    self.assertFalse((work / "evil.txt").exists())
                    self.assertFalse((work.parent / "evil.txt").exists())

                with zipfile.ZipFile(work / "good.zip", "w") as zf:
                    zf.writestr("sub/ok.txt", b"hello")
                expected_good = [str(Path("sub") / "ok.txt")]
                self.assertEqual(helper.safe_extract_zip("good.zip"), expected_good)
                self.assertEqual((work / "sub/ok.txt").read_bytes(), b"hello")
                before_repeat = (work / "sub/ok.txt").stat()
                snapshot_repeat = (before_repeat.st_size, before_repeat.st_mtime_ns)
                self.assertEqual(helper.safe_extract_zip("good.zip"), expected_good)
                after_repeat = (work / "sub/ok.txt").stat()
                self.assertEqual(
                    (after_repeat.st_size, after_repeat.st_mtime_ns), snapshot_repeat
                )
                with zipfile.ZipFile(work / "overwrite.zip", "w") as zf:
                    zf.writestr("sub/ok.txt", b"new")
                    zf.writestr("sub/new.txt", b"new")
                with self.assertRaises(FileExistsError):
                    helper.safe_extract_zip("overwrite.zip")
                self.assertEqual((work / "sub/ok.txt").read_bytes(), b"hello")
                self.assertFalse((work / "sub/new.txt").exists())
                with zipfile.ZipFile(work / "same_size.zip", "w") as zf:
                    zf.writestr("sub/ok.txt", b"HELLO")
                with self.assertRaises(FileExistsError):
                    helper.safe_extract_zip("same_size.zip")
                self.assertEqual((work / "sub/ok.txt").read_bytes(), b"hello")
                with zipfile.ZipFile(work / "mixed.zip", "w") as zf:
                    zf.writestr("sub/ok.txt", b"hello")
                    zf.writestr("sub/second.txt", b"second")
                self.assertEqual(helper.safe_extract_zip("mixed.zip"), [
                    str(Path("sub") / "ok.txt"), str(Path("sub") / "second.txt"),
                ])
                self.assertEqual((work / "sub/ok.txt").stat().st_mtime_ns, after_repeat.st_mtime_ns)
                self.assertEqual((work / "sub/second.txt").read_bytes(), b"second")
                with zipfile.ZipFile(work / "nested.zip", "w") as zf:
                    zf.writestr("dir/f.txt", b"z")
                helper.safe_extract_zip("nested.zip", "out")
                self.assertEqual((work / "out/dir/f.txt").read_bytes(), b"z")
                with zipfile.ZipFile(work / "dup.zip", "w") as zf:
                    zf.writestr("dup/x.txt", b"1")
                    zf.writestr("dup/x.txt", b"2")
                with self.assertRaises(ValueError):
                    helper.safe_extract_zip("dup.zip")
                link_target = work / "real_dir"
                link_target.mkdir()
                link_path = work / "linked"
                try:
                    os.symlink(link_target, link_path, target_is_directory=True)
                except (OSError, NotImplementedError):
                    link_path = None
                if link_path is not None:
                    with zipfile.ZipFile(work / "link.zip", "w") as zf:
                        zf.writestr("linked/evil.txt", b"bad")
                    with self.assertRaises(ValueError):
                        helper.safe_extract_zip("link.zip")
                    self.assertFalse((link_target / "evil.txt").exists())

    def test_adapted_wget_and_coco_zip_cells(self):
        with tempfile.TemporaryDirectory(prefix="live_course_cell_") as tmp:
            base = Path(tmp)
            work = base / "L06"
            with patch.object(live_course, "DATA", base / "empty"):
                live_course.prepare(5, work)
            cells = live_course.lecture_cells(5)["codes"]
            with self.assertRaises(FileNotFoundError) as ctx:
                run_cell(cells[10], work)
            self.assertIn("2layer.pt", str(ctx.exception))
            self.assertIn("weights/2layer.pt", str(ctx.exception))
            self.assertFalse((work / "2layer.pt").exists())
            (work / "2layer.pt").write_bytes(b"prepared")
            run_cell(cells[10], work)
            with zipfile.ZipFile(work / "data.zip", "w") as zf:
                zf.writestr("for_transforms.Compose/a.jpg", b"jpg")
            run_cell(cells[346], work)
            self.assertEqual((work / "for_transforms.Compose/a.jpg").read_bytes(), b"jpg")

        with tempfile.TemporaryDirectory(prefix="live_course_coco_") as tmp:
            base = Path(tmp)
            work = base / "L11"
            with patch.object(live_course, "DATA", base / "empty"):
                live_course.prepare(10, work)
            cells = live_course.lecture_cells(10)["codes"]
            with self.assertRaises(FileNotFoundError) as ctx:
                run_cell(cells[11], work)
            message = str(ctx.exception)
            self.assertIn("annotations/instances_val2017.json", message)
            self.assertIn("annotations_trainval2017.zip", message)
            with zipfile.ZipFile(work / "annotations_trainval2017.zip", "w") as zf:
                zf.writestr("annotations/instances_val2017.json", b'{"images": []}')
                zf.writestr("annotations/captions_val2017.json", b"other")
            run_cell(cells[11], work)
            self.assertEqual((work / "annotations/instances_val2017.json").read_bytes(), b'{"images": []}')
            self.assertFalse((work / "annotations/captions_val2017.json").exists())

    def test_write_asset_race_does_not_delete_foreign_file(self):
        real_open = open

        with tempfile.TemporaryDirectory(prefix="live_course_race_") as tmp:
            work = Path(tmp)
            target = work / "race.txt"

            def racing_open(file, mode="r", *args, **kwargs):
                if Path(file) == target and mode == "xb":
                    with real_open(target, "wb") as handle:
                        handle.write(b"foreign")
                    raise FileExistsError("race")
                return real_open(file, mode, *args, **kwargs)

            with patch("builtins.open", side_effect=racing_open):
                self.assertFalse(live_course._write_asset(work, "race.txt", b"ours"))
            self.assertEqual(target.read_bytes(), b"foreign")

    def test_prepare_mnist_stages_verified_local_idx_in_temp(self):
        spec = importlib.util.spec_from_file_location("_live_course_io_real", live_course.HELPER_FILE)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        with tempfile.TemporaryDirectory(prefix="live_course_mnist_") as tmp:
            base = Path(tmp)
            fixture_storage = base / "storage" / "datasets"
            _write_mnist_fixtures(helper, fixture_storage, fashion=False)
            _write_mnist_fixtures(helper, fixture_storage, fashion=True)
            fixture_files = sorted(p for p in fixture_storage.rglob("*") if p.is_file())
            fixture_before = {
                str(p.relative_to(fixture_storage)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
                for p in fixture_files
            }
            self.assertTrue(fixture_before)
            original_cwd = Path.cwd()
            original_find = helper._find_dataset_dir
            with contextlib.chdir(base):
                root = base / "L05"
                self.assertIs(helper.prepare_mnist(str(root), fashion=False), False)
                raw = root / "MNIST" / "raw"
                self.assertEqual(sorted(p.name for p in raw.iterdir()), sorted(helper._IDX_FILES))
                for name, size in helper._IDX_SIZES.items():
                    path = raw / name
                    self.assertEqual(path.stat().st_size, size)
                    magic = 2051 if "-images-" in name else 2049
                    self.assertEqual(int.from_bytes(path.read_bytes()[:4], "big"), magic)
                snapshot = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in raw.iterdir()}
                self.assertIs(helper.prepare_mnist(str(root), fashion=False), False)
                self.assertEqual(snapshot, {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
                                            for p in raw.iterdir()})

                fashion_root = base / "L13"
                self.assertIs(helper.prepare_mnist(str(fashion_root), fashion=True), False)
                fashion_raw = fashion_root / "FashionMNIST" / "raw"
                self.assertEqual(sorted(p.name for p in fashion_raw.iterdir()), sorted(helper._IDX_FILES))
                self.assertEqual((fashion_raw / "train-images-idx3-ubyte").stat().st_size, 47040016)

                # Existing torchvision cache is not touched.
                cached = base / "cached"
                cached_raw = cached / "MNIST" / "raw"
                cached_raw.mkdir(parents=True)
                for name in helper._IDX_FILES:
                    (cached_raw / name).write_bytes(b"existing")
                self.assertIs(helper.prepare_mnist(str(cached), fashion=False), False)
                self.assertTrue(all((cached_raw / name).read_bytes() == b"existing" for name in helper._IDX_FILES))

                # Missing storage gives an instruction, not a download.
                with patch.object(helper, "_find_dataset_dir", return_value=None):
                    missing = base / "missing"
                    with self.assertRaises(FileNotFoundError) as ctx:
                        helper.prepare_mnist(str(missing), fashion=False)
                    self.assertIn("storage/datasets/mnist", str(ctx.exception))
                    self.assertIn("install-live-roll.bat", str(ctx.exception))
                    self.assertIn("JUPYTER-ROLL.md", str(ctx.exception))
                    self.assertFalse(missing.exists())
            self.assertEqual(Path.cwd(), original_cwd)
            self.assertIs(helper._find_dataset_dir, original_find)
            fixture_after = {
                str(p.relative_to(fixture_storage)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
                for p in fixture_files
            }
            self.assertEqual(fixture_before, fixture_after)

    def test_l15_two_independent_local_and_prepared_scenarios(self):
        cells = live_course.lecture_cells(14)["codes"]

        def make_video_env(work, printed, written):
            calls = []
            actions = []
            numpy_calls = []

            class FakeEnv:
                def __init__(self, env_name, render_mode=None):
                    self.render_mode = render_mode

                def reset(self):
                    return [0.0, 0.0], {"info": True}

                def step(self, action):
                    actions.append(action)
                    return [0.0, 0.0], 1.0, False, True, {"truncated": True}

                def render(self):
                    return [[0, 0, 0]]

                def close(self):
                    pass

            class FakeClip:
                def __init__(self, frames, fps):
                    written["frames"] = frames
                    written["fps"] = fps

                def write_videofile(self, path, codec=None):
                    written["path"] = path
                    written["codec"] = codec
                    target = work / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(("mp4:" + path).encode("utf8"))

            class FakeTensor:
                def __init__(self, data):
                    self.data = data

                def numpy(self):
                    numpy_calls.append(self.data)
                    return self.data

            fake_gym = types.ModuleType("gymnasium")
            fake_gym.make = lambda env_name, **kwargs: FakeEnv(env_name, **kwargs)
            fake_moviepy = types.ModuleType("moviepy")
            fake_moviepy.ImageSequenceClip = FakeClip
            fake_ipython = types.ModuleType("IPython")
            fake_display = types.ModuleType("IPython.display")
            fake_display.display = lambda *a, **k: None
            fake_display.HTML = lambda *a, **k: ""
            fake_ipython.display = fake_display
            fake_torch = types.ModuleType("torch")

            def fake_load(path, **kwargs):
                calls.append((path, kwargs))
                return pickle.loads((work / path).read_bytes())

            fake_torch.load = fake_load

            class FakeAgent:
                def __init__(self, env=None):
                    self.loaded = None

                def to(self, device):
                    agents.append(self)
                    return self

                def load_state_dict(self, state):
                    self.loaded = state

                def act(self, state):
                    return FakeTensor([0.5])

            agents = []
            namespace = {
                "__name__": "__live__", "torch": fake_torch, "device": "cpu",
                "Agent": FakeAgent, "env": object(), "clear_output": lambda: None,
                "print": lambda *a, **k: printed.append(" ".join(map(str, a))),
            }
            modules = {
                "gymnasium": fake_gym, "moviepy": fake_moviepy,
                "IPython": fake_ipython, "IPython.display": fake_display,
            }
            return namespace, modules, calls, agents, actions, numpy_calls

        with tempfile.TemporaryDirectory(prefix="live_course_l15_models_") as tmp:
            base = Path(tmp)

            # Scenario 1: short CEM training writes checkpoint-cem.pth only, cells 108/109 show it.
            local = base / "local"
            local.mkdir()
            author_original = b"author-checkpoint-must-stay-intact"
            (local / "checkpoint.pth").write_bytes(author_original)
            saved = []
            local_torch = types.ModuleType("torch")

            def save_object(obj, path):
                saved.append(path)
                (local / path).write_bytes(pickle.dumps(obj))

            local_torch.save = save_object

            class FakeArray(list):
                def __mul__(self, other):
                    return FakeArray([value * other for value in self])

                def __rmul__(self, other):
                    return self.__mul__(other)

                def __add__(self, other):
                    return FakeArray([a + b for a, b in zip(self, other)])

                def argsort(self):
                    return sorted(range(len(self)), key=self.__getitem__)

                def mean(self, axis=None):
                    if axis == 0 and self and isinstance(self[0], (list, FakeArray)):
                        return FakeArray([
                            sum(row[index] for row in self) / len(self)
                            for index in range(len(self[0]))
                        ])
                    return sum(self) / len(self)

            fake_np = types.ModuleType("numpy")
            fake_np.array = lambda values: FakeArray(values)
            fake_np.mean = lambda values: sum(values) / len(values)
            fake_np.random = types.SimpleNamespace(
                seed=lambda seed: None,
                randn=lambda count: FakeArray([0.25] * count),
            )
            fake_tqdm = types.ModuleType("tqdm")
            fake_tqdm.tqdm = lambda iterable, **kwargs: iterable
            fake_notebook = types.ModuleType("tqdm.notebook")
            fake_notebook.tqdm = lambda iterable, **kwargs: iterable
            fake_tqdm.notebook = fake_notebook

            class TrainAgent:
                def get_weights_dim(self):
                    return 2

                def evaluate(self, weights, gamma, max_t=1000):
                    return 1.0

                def state_dict(self):
                    return {"weights": [1.0, 2.0]}

            with patch.dict(sys.modules, {
                "numpy": fake_np, "tqdm": fake_tqdm, "tqdm.notebook": fake_notebook,
            }), contextlib.chdir(local):
                ns103 = {"__name__": "__live__", "torch": local_torch}
                exec(cells[103], ns103)
                ns103["cem"](TrainAgent(), n_iterations=2, pop_size=5)
            self.assertEqual(saved, ["checkpoint-cem.pth", "checkpoint-cem.pth"])
            self.assertTrue((local / "checkpoint-cem.pth").is_file())
            self.assertEqual((local / "checkpoint.pth").read_bytes(), author_original)

            printed = []
            written = {}
            namespace, modules, calls, agents, actions, numpy_calls = make_video_env(
                local, printed, written
            )
            with patch.dict(sys.modules, modules), contextlib.chdir(local):
                exec(cells[107], namespace)
                exec(cells[108], namespace)
                exec(cells[109], namespace)
            self.assertEqual(calls, [(
                "checkpoint-cem.pth",
                {"weights_only": True, "map_location": "cpu"},
            )])
            self.assertEqual(agents[-1].loaded, {"weights": [1.0, 2.0]})
            self.assertEqual(actions, [[0.5]])
            self.assertEqual(numpy_calls, [[0.5]])
            self.assertEqual(written["path"], "video/checkpoint-cem.mp4")
            self.assertEqual(written["fps"], 30)
            self.assertEqual(written["codec"], "libx264")
            self.assertTrue((local / "video/checkpoint-cem.mp4").is_file())
            self.assertFalse((local / "video/checkpoint.mp4").exists())
            self.assertEqual((local / "checkpoint.pth").read_bytes(), author_original)
            self.assertTrue(any("после короткого обучения" in text for text in printed))
            self.assertFalse(any("Необученная" in text for text in printed))

            # Scenario 2: cell 111 checks author checkpoint.pth; cells 112/113 show those weights.
            author = base / "author"
            author.mkdir()
            live_course.prepare(14, author)
            with self.assertRaises(FileNotFoundError) as ctx:
                run_cell(cells[111], author)
            self.assertIn("checkpoint.pth", str(ctx.exception))
            author_state = {"weights": [9.0, 8.0]}
            author_bytes = pickle.dumps(author_state)
            (author / "checkpoint.pth").write_bytes(author_bytes)
            run_cell(cells[111], author)
            self.assertEqual((author / "checkpoint.pth").read_bytes(), author_bytes)

            printed2 = []
            written2 = {}
            namespace2, modules2, calls2, agents2, actions2, numpy_calls2 = make_video_env(
                author, printed2, written2
            )
            with patch.dict(sys.modules, modules2), contextlib.chdir(author):
                exec(cells[107], namespace2)
                exec(cells[112], namespace2)
                exec(cells[113], namespace2)
            self.assertEqual(calls2, [(
                "checkpoint.pth",
                {"weights_only": True, "map_location": "cpu"},
            )])
            self.assertEqual(agents2[-1].loaded, author_state)
            self.assertEqual(actions2, [[0.5]])
            self.assertEqual(numpy_calls2, [[0.5]])
            self.assertEqual(written2["path"], "video/checkpoint.mp4")
            self.assertTrue((author / "video/checkpoint.mp4").exists())
            self.assertFalse((author / "video/checkpoint-cem.mp4").exists())
            self.assertEqual((author / "checkpoint.pth").read_bytes(), author_bytes)
            self.assertTrue(any("Подготовленная авторская модель" in text for text in printed2))

    def test_l15_setup_cell_works_when_mdp_prepared_without_marker(self):
        fake_ipython = types.ModuleType("IPython")
        fake_display = types.ModuleType("IPython.display")
        fake_display.clear_output = lambda *a, **k: None
        fake_ipython.display = fake_display
        with tempfile.TemporaryDirectory(prefix="live_course_l15_") as tmp:
            base = Path(tmp)
            work = base / "L15"
            with patch.object(live_course, "DATA", base / "empty"):
                live_course.prepare(14, work)
            cells = live_course.lecture_cells(14)["codes"]
            with patch.dict(sys.modules, {"IPython": fake_ipython, "IPython.display": fake_display}):
                with self.assertRaises(FileNotFoundError) as ctx:
                    run_cell(cells[149], work)
                self.assertIn("mdp.py", str(ctx.exception))
                (work / "mdp.py").write_text("# prepared\n", encoding="utf8")
                with contextlib.redirect_stdout(io.StringIO()):
                    run_cell(cells[149], work)
                self.assertFalse((work / ".setup_complete").exists())


_REAL_DATASET_CACHE = ROOT / "storage" / "datasets"
_REAL_CACHE_REQUIRED = (
    "titanic", "customers", "wine_quality", "airline", "bbc", "coco11", "mnist", "fashion",
)
if all((_REAL_DATASET_CACHE / name).is_dir() for name in _REAL_CACHE_REQUIRED):
    class LiveCourseRealDatasetCacheIntegrationTests(unittest.TestCase):
        """Explicit genuine full-set integration coverage when the local dataset cache exists.

        Clean archives have no storage/datasets and expose exactly the 24 hermetic tests above.
        A developer checkout with the full ignored cache runs this additional integration test
        and verifies prepare()/prepare_mnist() against the real files without modifying them.
        """

        def test_prepare_against_genuine_full_storage_cache(self):
            storage = _REAL_DATASET_CACHE
            before = {
                str(p): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in storage.rglob("*") if p.is_file()
            }
            helper, helper_name, helper_bytes = live_course._helper_info()
            with tempfile.TemporaryDirectory(prefix="live_course_real_cache_") as tmp:
                base = Path(tmp)
                for index in live_course.SUPPORTED:
                    work = base / f"L{index + 1:02d}"
                    live_course.prepare(index, work)
                    if index == 0:
                        self.assertFalse(work.exists() and any(work.iterdir()))
                    else:
                        path = work / helper_name
                        self.assertTrue(path.is_file())
                        self.assertEqual(path.read_bytes(), helper_bytes)
                    if index == 3:
                        for name in ("titanic.csv", "customer_segmentation.csv", "wine_quality_data.csv"):
                            self.assertTrue((work / name).is_file())
                        self.assertEqual(len(list(csv.reader(
                            (work / "titanic.csv").read_text(encoding="utf8").splitlines()))), 892)
                        self.assertEqual(len(list(csv.reader(
                            (work / "customer_segmentation.csv").read_text(encoding="utf8").splitlines()))), 8069)
                        self.assertEqual(len(list(csv.reader(
                            (work / "wine_quality_data.csv").read_text(encoding="utf8").splitlines()))), 6498)
                    elif index == 8:
                        self.assertEqual((work / "airline-passengers.csv").read_bytes(),
                                         (storage / "airline/raw/airline-passengers.csv").read_bytes())
                    elif index == 9:
                        self.assertEqual((work / "bbc.zip").read_bytes(),
                                         (storage / "bbc/raw/bbc-fulltext.zip").read_bytes())
                    elif index == 10:
                        self.assertEqual((work / "annotations" / "instances_val2017.json").read_bytes(),
                                         (storage / "coco11/raw/instances_val2017.json").read_bytes())
                        for name in live_course.COCO_IMAGES:
                            self.assertEqual((work / name).read_bytes(),
                                             (storage / "coco11/raw" / name).read_bytes())
                    elif index == 14:
                        self.assertFalse((work / ".setup_complete").exists())
                spec = importlib.util.spec_from_file_location("_live_course_io_real_cache", live_course.HELPER_FILE)
                helper_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(helper_mod)
                mnist_root = base / "L05"
                self.assertIs(helper_mod.prepare_mnist(str(mnist_root), fashion=False), False)
                fashion_root = base / "L13"
                self.assertIs(helper_mod.prepare_mnist(str(fashion_root), fashion=True), False)
                self.assertEqual((fashion_root / "FashionMNIST" / "raw" / "train-images-idx3-ubyte").stat().st_size,
                                 47040016)
            after = {
                str(p): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in storage.rglob("*") if p.is_file()
            }
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
