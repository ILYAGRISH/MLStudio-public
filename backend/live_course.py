"""Offline-safe live cells for L01 and L04-L15.

Public interface for backend.live:
    lecture_cells(index) -> dict(codes={cell: str}, notes={cell: str},
                                 explanations={cell: list})
    prepare(index, work: Path)

The trusted helper backend/live_course_io.py is copied into work under a
content-hashed name; cells import that exact name.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shlex
import zipfile
from pathlib import Path, PurePosixPath

from . import live_course_io

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "storage" / "datasets"
HELPER_FILE = Path(__file__).with_name("live_course_io.py")
SUPPORTED = (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)

URL_BASE = "https://edunet.kea.su/repo/EduNet-web_dependencies"
L04_TITANIC_URL = f"{URL_BASE}/datasets/titanic.csv"
L04_WINE_URL = f"{URL_BASE}/datasets/wine_quality_data.csv"
L04_CUSTOMERS_URL = f"{URL_BASE}/datasets/customer_segmentation.csv"
L04_RANDOM_URL = f"{URL_BASE}/datasets/random_features.csv"
L04_SCRNA_URL = f"{URL_BASE}/datasets/scRNAseq_CITEseq.txt"
L04_RNA_URL = f"{URL_BASE}/datasets/rnaseq_data.tab.txt"
L09_AIRLINE_URL = f"{URL_BASE}/datasets/airline-passengers.csv"
L10_BBC_URL = f"{URL_BASE}/datasets/bbc.zip"
L11_COCO_URL = f"{URL_BASE}/datasets/annotations_trainval2017.zip"
L14_BOSTON_URL = f"{URL_BASE}/datasets/boston_dataset.csv"

TITANIC_MANIFEST_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
CUSTOMERS_MANIFEST_URL = "https://www.kaggle.com/api/v1/datasets/download/abisheksudarshan/customer-segmentation"
WINE_MANIFEST_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
AIRLINE_MANIFEST_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
BBC_MANIFEST_URL = "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip"
COCO_MANIFEST_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGES = ("000000448263.jpg", "000000060855.jpg", "000000435206.jpg")

# URL argument -> (local file in work, short provenance)
LOCAL_COPY_URLS = {
    L04_TITANIC_URL: ("titanic.csv", "storage/datasets/titanic/raw/titanic.csv"),
    L04_WINE_URL: ("wine_quality_data.csv", "storage/datasets/wine_quality/raw/wine_quality.zip"),
    L04_CUSTOMERS_URL: ("customer_segmentation.csv", "storage/datasets/customers/raw/customers.zip (train.csv)"),
    L09_AIRLINE_URL: ("airline-passengers.csv", "storage/datasets/airline/raw/airline-passengers.csv"),
}

REQUIRED_URLS = {
    L04_RANDOM_URL: "random_features.csv",
    L04_SCRNA_URL: "scRNAseq_CITEseq.txt",
    L04_RNA_URL: "rnaseq_data.tab.txt",
    L14_BOSTON_URL: "boston_dataset.csv",
}

PACKAGE_MODULES = {
    "phik": ("phik",),
    "catboost": ("catboost",),
    "boruta": ("boruta",),
    "umap-learn": ("umap",),
    "torchviz": ("torchviz",),
    "torch_geometric": ("torch_geometric",),
    "lightning==2.5.0": ("lightning",),
    "lightning": ("lightning",),
    "tbparse": ("tbparse",),
    "lion-pytorch": ("lion_pytorch",),
    "timm": ("timm",),
    "torchmetrics": ("torchmetrics",),
    "torchmetrics[image]": ("torchmetrics",),
    "statsforecast": ("statsforecast",),
    "torcheval": ("torcheval",),
    "transformers==4.44.2": ("transformers",),
    "transformers": ("transformers",),
    "transformers[sentencepiece]": ("transformers", "sentencepiece"),
    "accelerate": ("accelerate",),
    "sentencepiece": ("sentencepiece",),
    "sentence_transformers": ("sentence_transformers",),
    "datasets": ("datasets",),
    "huggingface-hub": ("huggingface_hub",),
    "evaluate": ("evaluate",),
    "bert_score": ("bert_score",),
    "segmentation-models-pytorch": ("segmentation_models_pytorch",),
    "albumentations": ("albumentations",),
    "ultralytics": ("ultralytics",),
    "gymnasium": ("gymnasium",),
    "lime": ("lime",),
    "shap": ("shap",),
    "saliency": ("saliency",),
    "captum": ("captum",),
    "grad-cam": ("pytorch_grad_cam",),
    "diffusers[training]": ("diffusers",),
    "diffusers": ("diffusers",),
    "git+https://github.com/huggingface/peft.git": ("peft",),
    "git+https://github.com/facebookresearch/segment-anything.git": ("segment_anything",),
    "git+https://github.com/openai/CLIP.git": ("clip",),
}

NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    "tagsets_json": "taggers/tagsets_json",
    "wordnet": "corpora/wordnet",
}


def _helper_info():
    data = HELPER_FILE.read_bytes()
    module = "_live_course_io_" + hashlib.sha256(data).hexdigest()[:12]
    return module, module + ".py", data


L13_DDPM_HELPER_FILE = Path(__file__).with_name("l13_ddpm_kernel.py")

def _l13_kernel_info():
    data = L13_DDPM_HELPER_FILE.read_bytes()
    module = "_live_l13_ddpm_" + hashlib.sha256(data).hexdigest()[:12]
    return module + ".py", data


def _lecture(index: int) -> str:
    return f"L{index + 1:02d}"


def _add_note(notes: dict, cell: int, text: str) -> None:
    if not text:
        return
    previous = notes.get(cell)
    if previous:
        if text not in previous:
            notes[cell] = f"{previous} {text}"
    else:
        notes[cell] = text


def _safe_rel(rel: str) -> Path:
    posix = PurePosixPath(rel)
    if posix.is_absolute() or not posix.parts or ".." in posix.parts:
        raise ValueError(f"Недопустимый относительный путь: {rel!r}")
    return Path(*posix.parts)


def _is_link(path: Path) -> bool:
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def _path_has_link(path: Path) -> bool:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    while True:
        if _is_link(current):
            return True
        if current == current.parent:
            return False
        current = current.parent


def _read_manifest(dataset_id: str) -> dict:
    path = DATA / dataset_id / "source.json"
    if not path.is_file():
        raise FileNotFoundError(f"Нет манифеста storage/datasets/{dataset_id}/source.json")
    manifest = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Некорректный манифест storage/datasets/{dataset_id}/source.json")
    return manifest


def _manifest_urls(manifest: dict) -> set[str]:
    urls = set()
    for key in ("url", "lecture_url", "homepage"):
        value = manifest.get(key)
        if isinstance(value, str):
            urls.add(value)
    for item in manifest.get("files", []) or []:
        if isinstance(item, dict):
            for key in ("url", "fallback_url", "lecture_url"):
                value = item.get(key)
                if isinstance(value, str):
                    urls.add(value)
    return urls


def _verified_raw(dataset_id: str, raw_rel: str, expected_urls: tuple[str, ...]) -> bytes:
    manifest = _read_manifest(dataset_id)
    urls = _manifest_urls(manifest)
    if not any(url in urls for url in expected_urls):
        raise ValueError(f"{dataset_id}: источник не подтверждён манифестом")
    rel = _safe_rel(raw_rel)
    raw_dir = (DATA / dataset_id / "raw").resolve()
    raw_path = (raw_dir / rel).resolve()
    if not raw_path.is_relative_to(raw_dir) or not raw_path.is_file():
        raise FileNotFoundError(f"Нет исходника storage/datasets/{dataset_id}/raw/{raw_rel}")
    entry_names = {raw_rel, f"raw/{raw_rel}"}
    entry = next(
        (item for item in manifest.get("files", []) or []
         if isinstance(item, dict) and item.get("name") in entry_names),
        None,
    )
    expected_hash = (entry.get("sha256") if entry else None) or manifest.get("sha256")
    if not expected_hash:
        raise ValueError(f"{dataset_id}: в манифесте нет sha256 для {raw_rel}")
    data = raw_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{dataset_id}: sha256 {raw_rel} не совпадает с манифестом")
    if entry and entry.get("bytes") is not None and len(data) != entry["bytes"]:
        raise ValueError(f"{dataset_id}: размер {raw_rel} не совпадает с манифестом")
    return data


def _customers_csv(archive: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        if "train.csv" not in zf.namelist():
            raise ValueError("customers.zip: нет train.csv")
        data = zf.read("train.csv")
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    if (len(rows) != 8069 or len(rows[0]) != 11 or "Segmentation" not in rows[0]
            or rows[1][0] != "462809"):
        raise ValueError("customers.zip: неожиданный формат train.csv")
    return data


def _wine_quality_csv(archive: bytes) -> bytes:
    expected = [
        "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides",
        "free_sulfur_dioxide", "total_sulfur_dioxide", "density", "pH", "sulphates",
        "alcohol", "quality", "is_red",
    ]
    rows_out = []
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = set(zf.namelist())
        for colour_index, colour in enumerate(("red", "white")):
            member = f"winequality-{colour}.csv"
            if member not in names:
                raise ValueError(f"wine_quality.zip: нет {member}")
            rows = list(csv.reader(io.StringIO(zf.read(member).decode("utf-8-sig")), delimiter=";"))
            if len(rows) < 2:
                raise ValueError(f"wine_quality.zip: пустой {member}")
            header = [cell.strip().replace(" ", "_") for cell in rows[0]] + ["is_red"]
            if header != expected:
                raise ValueError(f"wine_quality.zip: неожиданные столбцы в {member}")
            for row in rows[1:]:
                if len(row) != 12:
                    raise ValueError(f"wine_quality.zip: сломанная строка в {member}")
                rows_out.append(row + [str(colour_index)])
    if len(rows_out) != 6497 or rows_out[0][0] != "7.4":
        raise ValueError("wine_quality.zip: неожиданный размер или порядок данных")
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(expected)
    writer.writerows(rows_out)
    return out.getvalue().encode("utf8")


def _asset_builders(index: int) -> dict[str, object]:
    """Independent per-file builders; failures of one never block another."""
    if index == 3:
        return {
            "titanic.csv": lambda: _verified_raw("titanic", "titanic.csv", (TITANIC_MANIFEST_URL,)),
            "customer_segmentation.csv": lambda: _customers_csv(
                _verified_raw("customers", "customers.zip", (CUSTOMERS_MANIFEST_URL,))
            ),
            "wine_quality_data.csv": lambda: _wine_quality_csv(
                _verified_raw("wine_quality", "wine_quality.zip", (WINE_MANIFEST_URL,))
            ),
        }
    if index == 8:
        return {
            "airline-passengers.csv": lambda: _verified_raw(
                "airline", "airline-passengers.csv", (AIRLINE_MANIFEST_URL,)
            )
        }
    if index == 9:
        return {
            "bbc.zip": lambda: _verified_raw("bbc", "bbc-fulltext.zip", (BBC_MANIFEST_URL, L10_BBC_URL))
        }
    if index == 10:
        result = {
            "annotations/instances_val2017.json": lambda: _verified_raw(
                "coco11", "instances_val2017.json", (COCO_MANIFEST_URL,)
            )
        }
        for name in COCO_IMAGES:
            result[name] = (
                lambda name=name: _verified_raw(
                    "coco11", name,
                    (f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}",),
                )
            )
        return result
    return {}


def _write_asset(work: Path, rel: str, data: bytes) -> bool:
    """Write one new file only; never overwrite, never follow symlink/junction."""
    try:
        rel_path = _safe_rel(rel)
    except ValueError:
        return False
    if _is_link(work) or not work.is_dir():
        return False
    current = work
    for part in rel_path.parts[:-1]:
        current = current / part
        if _is_link(current):
            return False
        if current.exists() and not current.is_dir():
            return False
    target = work / rel_path
    if _is_link(target) or target.exists():
        return False
    created = False
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if _is_link(target.parent):
            return False
        with open(target, "xb") as handle:
            created = True
            handle.write(data)
        return True
    except OSError:
        if created:
            try:
                target.unlink()
            except OSError:
                pass
        return False


def prepare(index: int, work: Path):
    """Prepare work directory; each asset/helper is independent and best-effort."""
    if index not in SUPPORTED:
        raise ValueError(f"Лекция {index} не поддерживается live_course")
    work = Path(work)
    try:
        module, helper_filename, helper_bytes = _helper_info()
    except OSError:
        return
    if work.exists() and (_path_has_link(work) or not work.is_dir()):
        return
    if _path_has_link(work):
        return
    try:
        work.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    if _path_has_link(work) or not work.is_dir():
        return
    if index != 0:
        _write_asset(work, helper_filename, helper_bytes)
    if index == 12:
        try:
            kernel_name, kernel_bytes = _l13_kernel_info()
        except OSError:
            pass
        else:
            _write_asset(work, kernel_name, kernel_bytes)
    for rel, builder in _asset_builders(index).items():
        try:
            data = builder()
        except (OSError, ValueError, KeyError, csv.Error, zipfile.BadZipFile):
            continue
        _write_asset(work, rel, data)


def _localized_path(path: str) -> str:
    if path.startswith("/content/"):
        path = path[len("/content/"):]
    path = path.rstrip("/") or "."
    if Path(path).is_absolute() or ".." in PurePosixPath(path.replace("\\", "/")).parts:
        raise ValueError(f"Путь вне рабочего каталога недопустим: {path!r}")
    return path


def _variable_url(source: str, name: str) -> str:
    match = re.search(
        rf"\b{re.escape(name)}\s*=\s*(?:\(\s*)?[\"'](https?://[^\"']+)[\"']", source, re.S
    )
    if not match:
        raise ValueError(f"Не найден URL в переменной ${name}")
    return match.group(1)


def _url_name(url: str) -> str:
    clean = url.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    name = clean.rsplit("/", 1)[-1]
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"Не удалось определить имя файла из URL: {url!r}")
    return name


def _modules_for_spec(spec: str) -> tuple[str, ...]:
    if spec in PACKAGE_MODULES:
        return PACKAGE_MODULES[spec]
    if spec.startswith("git+"):
        raise ValueError(f"Неизвестный git-пакет: {spec!r}")
    base = re.split(r"[=<>!~\[]", spec, 1)[0].strip()
    return (base.lower().replace("-", "_"),)


def _is_tbb_spec(spec: str) -> bool:
    base = re.split(r"[=<>!~\[]", spec, 1)[0].strip().lower().replace("_", "-")
    return base == "tbb"


def _installer_command(lecture: str) -> str:
    return f"install-live-roll.bat {lecture.lower()}"


def _adapt_wget(index, cell, source, line, indent, tokens, notes, lecture, helper, ctx):
    url = None
    output = None
    dynamic = False
    external = any(token in ("|", "bash", "sh", "cmd", "powershell") for token in tokens)
    i = 1
    while i < len(tokens):
        token = tokens[i]
        if token in ("-O", "--output-document"):
            if i + 1 < len(tokens):
                output = tokens[i + 1]
                i += 1
        elif token.startswith("--output-document="):
            output = token.split("=", 1)[1]
        elif token.startswith("-O") and len(token) > 2:
            output = token[2:]
        elif token.startswith(("http://", "https://")):
            url = token
        elif token.startswith("$") and len(token) > 1:
            url = _variable_url(source, token[1:])
            dynamic = True
        i += 1
    if not url:
        raise ValueError(f"{lecture} cell {cell}: не найден URL в wget-строке")
    if output in ("-", ""):
        external = True
    name = _url_name(url) if output in (None, "-", "") else output
    if name.startswith("/content/"):
        name = name[len("/content/"):]
    name = _localized_path(name)
    if external or name.endswith((".sh", ".bash", ".bat", ".cmd", ".ps1")):
        ctx["wget_external"] = name
        return (
            f"{indent}from {helper} import external_script_disabled; "
            f"external_script_disabled({name!r})"
        )
    if index == 10 and name == "annotations_trainval2017.zip":
        return (
            f"{indent}from {helper} import ensure_coco_annotations; "
            "ensure_coco_annotations()"
        )
    ctx["wget"].append(name)
    if dynamic:
        argument = f"{name!r}, URL"
    else:
        argument = repr(name)
    return f"{indent}from {helper} import require_prepared; require_prepared({argument})"


def _adapt_shell(index, cell, source, line, notes, lecture, helper, ctx):
    indent = line[:len(line) - len(line.lstrip())]
    command = line.lstrip()[1:].strip()
    if not command:
        return line
    tokens = shlex.split(command)
    if not tokens:
        return line
    program = tokens[0]
    if program == "pip":
        start = tokens.index("install") + 1 if "install" in tokens else 1
        specs = [token for token in tokens[start:] if not token.startswith("-")]
        if not specs:
            raise ValueError(f"{lecture} cell {cell}: не найдены пакеты в pip-строке")
        required = []
        for spec in specs:
            if _is_tbb_spec(spec):
                ctx["optional_tbb"] = True
            else:
                required.append(spec)
        if not required:
            return (
                f"{indent}# tbb: необязательный нативный runtime Numba; "
                "обновление и проверка не требуются (UMAP работает без него)."
            )
        modules = []
        for spec in required:
            for module in _modules_for_spec(spec):
                if module not in modules:
                    modules.append(module)
            ctx["pip_specs"].append(spec)
            for module in modules:
                if module not in ctx["pip_modules"]:
                    ctx["pip_modules"].append(module)
            if spec.startswith("git+"):
                ctx["pip_git"] = True
        installer = _installer_command(lecture)
        return (
            f"{indent}from {helper} import require_packages; "
            f"require_packages({tuple(modules)!r}, {lecture!r})  # {installer}; JUPYTER-ROLL.md"
        )
    if program == "wget":
        return _adapt_wget(index, cell, source, line, indent, tokens, notes, lecture, helper, ctx)
    if program == "unzip":
        archive = None
        dest = "."
        i = 1
        while i < len(tokens):
            token = tokens[i]
            if token == "-d" and i + 1 < len(tokens):
                dest = tokens[i + 1]
                i += 1
            elif not token.startswith("-"):
                archive = token
            i += 1
        if not archive:
            raise ValueError(f"{lecture} cell {cell}: не найден архив в unzip-строке")
        archive = _localized_path(archive)
        dest = _localized_path(dest)
        if index == 10 and archive == "annotations_trainval2017.zip":
            return f"{indent}from {helper} import ensure_coco_annotations; ensure_coco_annotations()"
        ctx["unzip"].append(archive)
        if dest == ".":
            return f"{indent}from {helper} import safe_extract_zip; safe_extract_zip({archive!r})"
        return f"{indent}from {helper} import safe_extract_zip; safe_extract_zip({archive!r}, {dest!r})"
    if program == "mkdir":
        paths = [_localized_path(token) for token in tokens[1:] if not token.startswith("-")]
        if not paths:
            raise ValueError(f"{lecture} cell {cell}: не найден путь в mkdir-строке")
        ctx["mkdir"].extend(paths)
        actions = "; ".join(f"Path({path!r}).mkdir(parents=True, exist_ok=True)" for path in paths)
        return f"{indent}from pathlib import Path; {actions}"
    if program == "touch":
        paths = [_localized_path(token) for token in tokens[1:] if not token.startswith("-")]
        if not paths:
            raise ValueError(f"{lecture} cell {cell}: не найден путь в touch-строке")
        target = paths[0]
        return (
            f"{indent}from {helper} import setup_marker_not_used; "
            f"setup_marker_not_used({target!r})"
        )
    if program == "git" and len(tokens) > 1 and tokens[1] == "clone":
        url = next((token for token in tokens if token.startswith(("http://", "https://"))), None)
        if not url:
            raise ValueError(f"{lecture} cell {cell}: не найден URL в git clone-строке")
        repo = _url_name(url)
        if repo.endswith(".git"):
            repo = repo[:-4]
        repo = _localized_path(repo)
        ctx["git"] = (repo, url)
        return (
            f"{indent}from {helper} import require_prepared_dir; "
            f"require_prepared_dir({repo!r})"
        )
    raise ValueError(f"{lecture} cell {cell}: неподдержанная shell-команда: {command!r}")


def _finish_ctx(ctx, notes, cell, lecture):
    if ctx["wget"]:
        names = list(dict.fromkeys(ctx["wget"]))
        _add_note(
            notes, cell,
            "wget: подготовьте " + ", ".join(names) +
            f" в рабочем каталоге; список: .venv\\Scripts\\python.exe -m tools.live_assets {lecture} "
            "(не все файлы могут быть доступны; .py и динамические URL вручную).",
        )
    if ctx["wget_external"] and not (lecture == "L15" and cell == 149):
        _add_note(notes, cell, "Внешний скрипт и | bash отключены локально.")
    if ctx["pip_specs"]:
        installer = _installer_command(lecture)
        note = (
            "Пакеты (модули: " + ", ".join(ctx["pip_modules"]) +
            f"): pip не запускается; установка: {installer}; JUPYTER-ROLL.md."
        )
        if ctx["pip_git"]:
            note += " git+URL не клонируется."
        if any("gymnasium" in spec for spec in ctx["pip_specs"]):
            note += " Для L15: gymnasium[classic-control], не legacy gym."
        if ctx.get("optional_tbb"):
            note += " tbb — необязательный нативный runtime Numba; обновление и проверка пропущены."
        _add_note(notes, cell, note)
    elif ctx.get("optional_tbb"):
        _add_note(
            notes, cell,
            "tbb — необязательный нативный runtime Numba; обновление и проверка пропущены (UMAP работает без него).",
        )
    if ctx["mkdir"]:
        _add_note(notes, cell, "Локально создаются каталоги: " + ", ".join(dict.fromkeys(ctx["mkdir"])) + ".")
    if ctx["unzip"]:
        _add_note(notes, cell, "Безопасная распаковка zip: без path traversal и без перезаписи.")
    if ctx["nltk"]:
        _add_note(notes, cell, "Скачивание NLTK отключено: проверяются локальные nltk_data: " + ", ".join(dict.fromkeys(ctx["nltk"])) + ".")
    if ctx["git"]:
        repo, _ = ctx["git"]
        _add_note(notes, cell, f"Клонирование {repo} не выполняется: подготовьте каталог вручную.")


def _adapt_url_line(index, cell, line, notes, helper) -> str | None:
    for url, (target, origin) in LOCAL_COPY_URLS.items():
        if url not in line:
            continue
        match = re.match(r"^(\s*)([\"'])" + re.escape(url) + r"\2(\s*(?:,\s*)?)(?:#.*)?$", line)
        if not match:
            continue
        indent, _, rest = match.groups()
        comma = "," if "," in rest else ""
        _add_note(notes, cell, f"URL заменён на локальную проверку {target} (копия {origin}).")
        return f'{indent}__import__("{helper}").require_prepared("{target}"){comma}'
    for url, target in REQUIRED_URLS.items():
        if url not in line:
            continue
        match = re.match(r"^(\s*)([\"'])" + re.escape(url) + r"\2(\s*(?:,\s*)?)(?:#.*)?$", line)
        if not match:
            continue
        indent, _, rest = match.groups()
        comma = "," if "," in rest else ""
        _add_note(notes, cell, f"URL заменён на локальную проверку {target}: файл не скачивается (JUPYTER-ROLL.md).")
        return f'{indent}__import__("{helper}").require_prepared("{target}"){comma}'
    return None


def _insert_local_files_only(lines: list[str]) -> bool:
    changed = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if ("from_pretrained(" not in line or "nn.Embedding.from_pretrained" in line
                or "local_files_only" in line):
            i += 1
            continue

        def add_arg(match):
            args = match.group(2)
            stripped = args.rstrip()
            if "local_files_only" in stripped:
                return match.group(0)
            if not stripped:
                new_args = "local_files_only=True"
            elif stripped.endswith(","):
                new_args = stripped + " local_files_only=True"
            else:
                new_args = stripped + ", local_files_only=True"
            return match.group(1) + new_args + args[len(stripped):] + match.group(3)

        depth = line.count("(") - line.count(")")
        if depth <= 0:
            new_line = re.sub(r"(\.from_pretrained\()([^()]*)(\))", add_arg, line, count=1)
            if new_line != line:
                lines[i] = new_line
                changed = True
            i += 1
            continue
        j = i + 1
        while j < len(lines):
            depth += lines[j].count("(") - lines[j].count(")")
            if depth <= 0:
                break
            j += 1
        if j < len(lines):
            if lines[j].strip().startswith(")"):
                insertion = j - 1
                stripped = lines[insertion].rstrip()
                lines[insertion] = stripped + (
                    " local_files_only=True," if stripped.endswith(",") else ", local_files_only=True"
                )
                changed = True
            elif lines[j].rstrip().endswith(")"):
                closing = lines[j].rstrip()
                lines[j] = closing[:-1] + ", local_files_only=True)"
                changed = True
        i = j + 1
    return changed


def _adapt_line(index, cell, source, line, notes, lecture, helper, ctx):
    stripped = line.lstrip()
    if stripped.startswith("!"):
        return _adapt_shell(index, cell, source, line, notes, lecture, helper, ctx)
    if "/content/" in line:
        line = line.replace("/content/", "")
        _add_note(notes, cell, "Colab-путь → локальный относительный.")
    if "../../data/mnist" in line:
        line = line.replace("../../data/mnist", "data/mnist")
        _add_note(notes, cell, "Путь ../../data/mnist → data/mnist.")

    if ((index == 6 and cell == 384) or (index == 14 and cell in (103, 273))) and line.strip() == "from tqdm.notebook import tqdm":
        line = line.replace("from tqdm.notebook import tqdm", "from tqdm import tqdm")
        _add_note(notes, cell, "tqdm: текстовый прогресс (from tqdm import tqdm), без ipywidgets.")
    elif index == 14 and cell == 103 and line.strip() == 'torch.save(agent.state_dict(), "checkpoint.pth")':
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}torch.save(agent.state_dict(), "checkpoint-cem.pth")'
    elif index == 14 and cell == 99 and line.strip() == "import gym":
        line = line.replace("import gym", "import gymnasium as gym")
        _add_note(notes, cell, "L15: gymnasium[classic-control] вместо legacy gym.")
    elif index == 14 and cell == 101 and line.strip() == "state = self.env.reset()":
        indent = line[:len(line) - len(line.lstrip())]
        line = f"{indent}state, _ = self.env.reset()"
        _add_note(notes, cell, "Gymnasium: reset возвращает (state, info).")
    elif index == 14 and cell == 101 and line.strip() == "state, reward, done, _ = self.env.step(action)":
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f"{indent}state, reward, terminated, truncated, _ = self.env.step(action.numpy()); "
            "done = terminated or truncated"
        )
        _add_note(
            notes, cell,
            "Gymnasium: step возвращает 5 значений, done = terminated or truncated; "
            "action.numpy() — numpy-массив для Gymnasium.",
        )
    elif index == 14 and cell == 279 and line.strip() == "from moviepy.editor import ImageSequenceClip":
        line = line.replace("from moviepy.editor import ImageSequenceClip", "from moviepy import ImageSequenceClip")
        _add_note(notes, cell, "MoviePy 2: from moviepy import ImageSequenceClip.")
    elif index == 14 and cell == 279 and line.strip() == "next_state, reward, done, _, _ = env.step(action)":
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f"{indent}next_state, reward, terminated, truncated, _ = env.step(action); "
            "done = terminated or truncated"
        )
        _add_note(notes, cell, "Gymnasium: step возвращает 5 значений, done = terminated or truncated.")
    elif index == 14 and cell == 107 and line.strip() == "from gym.wrappers.monitoring import video_recorder":
        line = line.replace(
            "from gym.wrappers.monitoring import video_recorder",
            "from moviepy import ImageSequenceClip; import gymnasium as gym",
        )
    elif index == 14 and cell == 107 and line.strip() == "def show_video(env_name):":
        line = "def show_video(video_name):"
    elif index == 14 and cell == 107 and line.strip() == 'mp4 = "video/{}.mp4".format(env_name)':
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}mp4 = "video/{{}}.mp4".format(video_name); print("Видео сохранено:", mp4)'
    elif index == 14 and cell == 107 and line.strip() == 'video = io.open(mp4, "r+b").read()':
        line = line.replace('"r+b"', '"rb"')
    elif index == 14 and cell == 107 and line.strip() == "def show_video_of_model(agent, env_name):":
        line = 'def show_video_of_model(agent, env_name, weights_path="checkpoint.pth", video_name=None):'
    elif index == 14 and cell == 107 and line.strip() == "env = gym.make(env_name)":
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}env = gym.make(env_name, render_mode="rgb_array")'
    elif index == 14 and cell == 107 and line.strip() == 'vid = video_recorder.VideoRecorder(env, path="video/{}.mp4".format(env_name))':
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f"{indent}frames = []; video_name = video_name or "
            '__import__("pathlib").Path(weights_path).stem'
        )
    elif index == 14 and cell == 107 and line.strip() == 'agent.load_state_dict(torch.load("checkpoint.pth"))':
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f"{indent}agent.load_state_dict(torch.load(weights_path, "
            "weights_only=True, map_location=device))"
        )
    elif index == 14 and cell == 107 and line.strip() == "state = env.reset()":
        indent = line[:len(line) - len(line.lstrip())]
        line = f"{indent}state, _ = env.reset()"
    elif index == 14 and cell == 107 and line.strip() == "vid.capture_frame()":
        indent = line[:len(line) - len(line.lstrip())]
        line = f"{indent}frames.append(env.render())"
    elif index == 14 and cell == 107 and line.strip() == "next_state, reward, done, _ = env.step(action)":
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f"{indent}next_state, reward, terminated, truncated, _ = env.step(action.numpy()); "
            "done = terminated or truncated"
        )
    elif index == 14 and cell == 107 and line.strip() == "env.close()":
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f'{indent}env.close(); ImageSequenceClip(frames, fps=30).write_videofile('
            '"video/{}.mp4".format(video_name), codec="libx264")'
        )
    elif index == 14 and cell == 108 and line.strip() == 'show_video_of_model(agent, "MountainCarContinuous-v0")':
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f'{indent}show_video_of_model(agent, "MountainCarContinuous-v0", '
            '"checkpoint-cem.pth", "checkpoint-cem")'
        )
    elif index == 14 and cell == 109 and line.strip() == 'print("Необученная модель:")':
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}print("Модель после короткого обучения (checkpoint-cem.pth):")'
    elif index == 14 and cell == 109 and line.strip() == 'show_video("MountainCarContinuous-v0")':
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}show_video("checkpoint-cem")'
    elif index == 14 and cell == 112 and line.strip() == 'show_video_of_model(agent, "MountainCarContinuous-v0")':
        indent = line[:len(line) - len(line.lstrip())]
        line = (
            f'{indent}show_video_of_model(agent, "MountainCarContinuous-v0", '
            '"checkpoint.pth", "checkpoint")'
        )
    elif index == 14 and cell == 113 and line.strip() == 'print("Обученная модель:")':
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}print("Подготовленная авторская модель (checkpoint.pth):")'
    elif index == 14 and cell == 113 and line.strip() == 'show_video("MountainCarContinuous-v0")':
        indent = line[:len(line) - len(line.lstrip())]
        line = f'{indent}show_video("checkpoint")'
    elif index == 12 and cell == 126 and line.strip() == '"facebookresearch/pytorch_GAN_zoo:hub",':
        line = (
            f'    __import__("{helper}").require_prepared_dir("pytorch_GAN_zoo"),'
        )
        _add_note(
            notes, cell,
            "torch.hub: проверяется локальный pytorch_GAN_zoo, source='local', pretrained=True сохранён; "
            "hubconf может загружать веса из интернета — подготовьте кэш/веса.",
        )
    elif index == 12 and cell == 126 and line.strip() == "pretrained=True,":
        line = '    pretrained=True, source="local",  # локальный репозиторий; веса могут загружаться'

    if index == 9 and cell == 221 and line.strip() == 'datapath = "./bbc/"':
        line = f'from {helper} import require_prepared_dir; datapath = require_prepared_dir("bbc")'
        _add_note(notes, cell, "Папка bbc проверяется локально (require_prepared_dir).")
    elif index == 9 and cell == 221 and "label.append(dirname.split(\"/\")[-1])" in line:
        line = line.replace('dirname.split("/")[-1]', "os.path.basename(dirname)")
        _add_note(notes, cell, "Windows: имя класса берётся через os.path.basename.")

    match = re.match(
        r'^(\s*)coco = COCO\("annotations/instances_val2017\.json"\)(.*)$', line
    )
    if index == 10 and match:
        indent, tail = match.groups()
        line = f"{indent}from {helper} import ensure_coco_annotations; coco = COCO(ensure_coco_annotations()){tail}"
        _add_note(notes, cell, "Аннотации COCO: готовый JSON или безопасное извлечение из annotations_trainval2017.zip.")
    if index == 10 and 'Image.open("000000448263.jpg")' in line:
        line = line.replace(
            'Image.open("000000448263.jpg")',
            f'Image.open(__import__("{helper}").require_prepared("000000448263.jpg"))',
        )
        _add_note(notes, cell, "Изображение COCO проверяется локально (000000448263.jpg).")
    if index == 10 and 'Image.open("cat.png")' in line:
        line = line.replace(
            'Image.open("cat.png")',
            f'Image.open(__import__("{helper}").require_prepared("cat.png"))',
        )
        _add_note(notes, cell, "Изображение cat.png проверяется локально.")

    url_line = _adapt_url_line(index, cell, line, notes, helper)
    if url_line is not None:
        line = url_line

    match = re.match(r"^(\s*)nltk\.download\((['\"])([^'\"]+)\2\)\s*$", line)
    if match:
        indent, _, package = match.groups()
        resource = NLTK_RESOURCES.get(package, f"corpora/{package}")
        ctx["nltk"].append(package)
        line = (
            f"{indent}from {helper} import require_nltk_data; "
            f"require_nltk_data({resource!r}, {package!r})"
        )
    match = re.match(r"^(\s*)response\s*=\s*requests\.get\(url\)(.*)$", line)
    if match:
        indent, tail = match.groups()
        line = f"{indent}from {helper} import local_response; response = local_response(url){tail}"
        _add_note(notes, cell, "Сетевое чтение изображения заменено локальным файлом (storage/datasets/coco11/raw).")
    match = re.match(r"^(\s*)img\s*=\s*skimage\.io\.imread\((.*coco_url.*)\)\s*$", line)
    if match:
        indent, argument = match.groups()
        line = (
            f"{indent}from {helper} import local_image_path; "
            f"img = skimage.io.imread(local_image_path({argument}))"
        )
        _add_note(notes, cell, "Чтение изображения COCO заменено локальным файлом.")
    if "fetch_20newsgroups(" in line and "download_if_missing" not in line:
        line = re.sub(
            r"fetch_20newsgroups\(([^()]*)\)",
            lambda m: (
                "fetch_20newsgroups(" + m.group(1).rstrip()
                + (", download_if_missing=False)" if m.group(1).strip() and not m.group(1).rstrip().endswith(",")
                   else (" download_if_missing=False)" if m.group(1).strip() else "download_if_missing=False)"))
            ),
            line, count=1,
        )
        _add_note(notes, cell, "fetch_20newsgroups(..., download_if_missing=False): сеть отключена, нужен локальный кэш.")
    if re.search(r"\bdownload\s*=\s*True\b", line):
        mnist_call = None
        dataset_id = None
        if index in (4, 6) and cell in (314, 10):
            mnist_call = f'__import__("{helper}").prepare_mnist("./MNIST", fashion=False)'
            dataset_id = "mnist"
        elif index == 11 and cell in (166, 192):
            mnist_call = f'__import__("{helper}").prepare_mnist(root)'
            dataset_id = "mnist"
        elif index == 12 and cell in (145, 244):
            mnist_call = f'__import__("{helper}").prepare_mnist("data/mnist", fashion=True)'
            dataset_id = "fashion"
        if mnist_call:
            line = re.sub(r"\bdownload\s*=\s*True\b", lambda _: f"download={mnist_call}", line)
            _add_note(
                notes, cell,
                f"{dataset_id}: ленивая подготовка из storage/datasets/{dataset_id} (source.json + sha256) "
                "в raw без .gz при запуске ячейки; сеть не используется, готовый кэш не трогается.",
            )
        else:
            line = re.sub(r"\bdownload\s*=\s*True\b", "download=False", line)
            _add_note(notes, cell, "Автозагрузка отключена (download=False): набор данных должен быть подготовлен заранее.")
    if ("from_pretrained(" in line and "nn.Embedding.from_pretrained" not in line
            and "local_files_only" not in line):
        def add_arg(match):
            args = match.group(2)
            stripped = args.rstrip()
            if "local_files_only" in stripped:
                return match.group(0)
            if not stripped:
                new_args = "local_files_only=True"
            elif stripped.endswith(","):
                new_args = stripped + " local_files_only=True"
            else:
                new_args = stripped + ", local_files_only=True"
            return match.group(1) + new_args + args[len(stripped):] + match.group(3)
        new_line = re.sub(r"(\.from_pretrained\()([^()]*)(\))", add_arg, line, count=1)
        if new_line != line:
            line = new_line
            _add_note(notes, cell, "from_pretrained: local_files_only=True, нужен локальный кэш.")
    return line


_L10_NETWORK_NOTES = {
    161: (
        ('metric = evaluate.load("glue", "mrpc")',),
        'evaluate.load("glue", "mrpc"): метрика может загрузить с сети исполняемый модуль; '
        "локальный кэш датасета её не заменяет. Для работы без сети подготовьте модуль метрики заранее.",
    ),
    166: (
        ('metric = evaluate.load("glue", "mrpc")',),
        'evaluate.load("glue", "mrpc"): метрика может загрузить с сети исполняемый модуль; '
        "локальный кэш датасета её не заменяет. Для работы без сети подготовьте модуль метрики заранее.",
    ),
    172: (
        ('classifier = pipeline("sentiment-analysis")',),
        'transformers.pipeline("sentiment-analysis") без model: библиотека сама выберет модель для задачи '
        "sentiment-analysis; если её нет в локальном кэше, возможна сетевая загрузка. Для работы без сети "
        "модель и токенизатор нужно подготовить заранее.",
    ),
    175: (
        ('classifier = pipeline("zero-shot-classification")',),
        'transformers.pipeline("zero-shot-classification") без model: библиотека сама выберет модель для задачи '
        "zero-shot-classification; если её нет в локальном кэше, возможна сетевая загрузка. Для работы без сети "
        "модель и токенизатор нужно подготовить заранее.",
    ),
    177: (
        ('generator = pipeline("text-generation", model="distilgpt2")',),
        'pipeline("text-generation", model="distilgpt2"): модель и токенизатор distilgpt2 указаны явно; '
        "если их нет в локальном кэше, возможна сетевая загрузка. Офлайн не гарантируется — подготовьте "
        "модель и токенизатор заранее.",
    ),
    180: (
        ('unmasker = pipeline("fill-mask")',),
        'transformers.pipeline("fill-mask") без model: библиотека сама выберет модель для задачи fill-mask; '
        "если её нет в локальном кэше, возможна сетевая загрузка. Для работы без сети модель и токенизатор "
        "нужно подготовить заранее.",
    ),
    183: (
        ('ner = pipeline("ner", aggregation_strategy="simple")',),
        'transformers.pipeline("ner", aggregation_strategy="simple") без model: библиотека сама выберет модель '
        "для задачи ner; если её нет в локальном кэше, возможна сетевая загрузка. Для работы без сети модель "
        "и токенизатор нужно подготовить заранее.",
    ),
    186: (
        ('question_answerer = pipeline("question-answering")',),
        'transformers.pipeline("question-answering") без model: библиотека сама выберет модель для задачи '
        "question-answering; если её нет в локальном кэше, возможна сетевая загрузка. Для работы без сети "
        "модель и токенизатор нужно подготовить заранее.",
    ),
    204: (
        ('model = SentenceTransformer("cointegrated/rubert-tiny2")',),
        'SentenceTransformer("cointegrated/rubert-tiny2"): модель указана явно; если её нет в локальном кэше, '
        "возможна сетевая загрузка. Офлайн не гарантируется — подготовьте модель и токенизатор заранее.",
    ),
    206: (
        ('task="sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment"',),
        'pipeline(task="sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment"): модель указана '
        "явно; если модель и токенизатор отсутствуют в локальном кэше, возможна сетевая загрузка. Офлайн не "
        "гарантируется — подготовьте их заранее.",
    ),
    215: (
        ('task="zero-shot-audio-classification", model="laion/clap-htsat-unfused"',),
        'pipeline(task="zero-shot-audio-classification", model="laion/clap-htsat-unfused"): модель указана явно; '
        "для аудио нужен также процессор (feature extractor). Без локального кэша возможна сетевая загрузка. "
        "Офлайн не гарантируется — подготовьте всё заранее.",
    ),
    257: (
        ('accuracy = evaluate.load("accuracy")',),
        'evaluate.load("accuracy"): метрика может загрузить с сети исполняемый модуль; '
        "локальный кэш датасета её не заменяет. Для работы без сети подготовьте модуль метрики заранее.",
    ),
    363: (
        ('from evaluate import load', 'bertscore = load("bertscore")', 'model_type="distilbert-base-uncased",'),
        'from evaluate import load; load("bertscore"): метрика может загрузить с сети исполняемый модуль, '
        "а compute — веса distilbert-base-uncased; локальный кэш датасета этого не заменяет. Подготовьте "
        "модуль и веса заранее.",
    ),
}


def _add_l10_network_notes(index: int, cell: int, source: str, notes: dict) -> None:
    if index != 9:
        return
    spec = _L10_NETWORK_NOTES.get(cell)
    if spec is None:
        return
    signatures, text = spec
    source_lines = {line.strip() for line in source.splitlines()}
    if all(signature in source_lines for signature in signatures):
        _add_note(notes, cell, text)


def _extra_notes(index, cell, source, notes):
    _add_l10_network_notes(index, cell, source, notes)
    if ("cuda" in source and "is_available" in source) or ".to(device" in source or \
            "to(device)" in source or "to(device=" in source or \
            re.search(r"\bdevice\s*=", source) or "use_gpu" in source or "useGPU" in source or \
            'to("cpu")' in source or "to('cpu')" in source:
        _add_note(
            notes, cell,
            "GPU/CPU: CUDA только если torch.cuda.is_available(), иначе CPU (Windows без CUDA — CPU).",
        )
    if re.search(r"pretrained\s*=\s*True|weights\s*=\s*['\"]|torch\.hub|YOLO\(|clip\.load|timm\.create_model", source):
        if "torch.hub" not in notes.get(cell, "") and "Возможна сетевая загрузка" not in notes.get(cell, ""):
            _add_note(
                notes, cell,
                "Возможна сетевая загрузка весов (torchvision/timm/YOLO/clip и др.); адаптер не скачивает — "
                "нужен локальный кэш/веса.",
            )
    if "load_dataset(" in source and "параметры не меняются" not in notes.get(cell, ""):
        _add_note(
            notes, cell,
            "load_dataset: параметры не меняются; библиотека может обращаться к сети/кэшу — подготовьте датасет заранее.",
        )
    if "fetch_20newsgroups" in source and "download_if_missing=False" not in notes.get(cell, ""):
        _add_note(notes, cell, "fetch_20newsgroups(..., download_if_missing=False): загрузка отключена, нужен локальный кэш.")
    if index == 14 and cell == 103:
        _add_note(
            notes, cell,
            "cem сохраняет веса в отдельный checkpoint-cem.pth; авторский checkpoint.pth не перезаписывается.",
        )
    if index == 14 and cell == 104:
        _add_note(
            notes, cell,
            "Короткое обучение cem сохраняет локальные веса в checkpoint-cem.pth, не в checkpoint.pth.",
        )
    if index == 14 and cell == 107:
        _add_note(
            notes, cell,
            "Запись: Gymnasium render_mode='rgb_array' + MoviePy 2 (нужен ffmpeg); weights_path и video_name "
            "явные, имя видео = stem весов (video/<stem>.mp4); weights_only=True, map_location=device; "
            "env.step(action.numpy()) — numpy-массив; HTML может не отобразиться — откройте файл.",
        )
    if index == 14 and cell == 108:
        _add_note(
            notes, cell,
            "Локальная модель после короткого обучения (ячейки 103-104): используется checkpoint-cem.pth, "
            "не авторский checkpoint.pth. Видео: video/checkpoint-cem.mp4.",
        )
    if index == 14 and cell == 109:
        _add_note(
            notes, cell,
            "Показывается видео локальной модели после короткого обучения: video/checkpoint-cem.mp4 "
            "(не необученная и не авторская).",
        )
    if index == 14 and cell == 111:
        _add_note(
            notes, cell,
            "Авторский checkpoint.pth проверяется на наличие; обучение пишет отдельный checkpoint-cem.pth.",
        )
    if index == 14 and cell == 112:
        _add_note(
            notes, cell,
            "Подготовленная авторская модель из ячейки 111: используется checkpoint.pth, "
            "не модель после короткого обучения. Видео: video/checkpoint.mp4.",
        )
    if index == 14 and cell == 113:
        _add_note(
            notes, cell,
            "Показывается видео подготовленной авторской модели из ячейки 111: video/checkpoint.mp4 "
            "(отдельно от video/checkpoint-cem.mp4).",
        )
    if index == 14 and cell == 280:
        _add_note(notes, cell, "Видео сохраняется в cartpole_dqn.mp4; HTML может отображаться только текстом — откройте файл.")
    if index == 14 and cell == 149:
        _add_note(notes, cell, "setup_colab.sh/|bash и .setup_complete отключены; mdp.py — локально.")
    if index == 10 and cell in (11, 59, 416):
        _add_note(
            notes, cell,
            "COCO: готовый annotations/instances_val2017.json или безопасное извлечение из "
            "annotations_trainval2017.zip; список: .venv\\Scripts\\python.exe -m tools.live_assets L11 "
            "(не все файлы могут быть доступны; .py и динамические URL вручную).",
        )
    if index == 14 and cell == 279:
        _add_note(notes, cell, "L15: gymnasium[classic-control] (не legacy gym).")


def _adapt_cell(index: int, cell: int, source: str, notes: dict, helper: str) -> str:
    lecture = _lecture(index)
    ctx = {
        "wget": [], "wget_external": None, "pip_specs": [], "pip_modules": [],
        "pip_git": False, "optional_tbb": False, "mkdir": [], "unzip": [], "nltk": [], "git": None,
    }
    lines = source.splitlines()
    adapted = []
    for line in lines:
        adapted.append(_adapt_line(index, cell, source, line, notes, lecture, helper, ctx))
    if _insert_local_files_only(adapted):
        _add_note(notes, cell, "from_pretrained: local_files_only=True, нужен локальный кэш.")
    _finish_ctx(ctx, notes, cell, lecture)
    _extra_notes(index, cell, source, notes)
    return "\n".join(adapted)


def _build_l05_template_codes(codes, helper: str) -> dict[str, str]:
    """Build alternative cells 15/16/19 only from the original adapted cells."""
    if not isinstance(codes, dict):
        raise ValueError("L05 template anchors: codes is not a dict")

    def source(cell: int) -> str:
        value = codes.get(cell, codes.get(str(cell)))
        if not isinstance(value, str):
            raise ValueError(f"L05 template anchor missing: cell {cell}")
        return value

    anchor15a = f"from {helper} import require_prepared; require_prepared('lc_mnist_weights.txt')"
    anchor15b = f"from {helper} import require_prepared; require_prepared('lc_cifar10_weights.txt')"
    if source(15).splitlines() != [anchor15a, anchor15b]:
        raise ValueError("L05 template anchor mismatch in cell 15")
    anchor16 = 'W = np.loadtxt("lc_mnist_weights.txt")  # load weigths, shape (785, 10)'
    anchor19 = 'W = np.loadtxt("lc_cifar10_weights.txt")  # load weigths, shape (3073, 10)'
    line16 = (
        f'W = np.loadtxt(__import__("{helper}").l05_template_weights("mnist"))  '
        '# load weigths, shape (785, 10); резерв ML Studio: учебный аналог'
    )
    line19 = (
        f'W = np.loadtxt(__import__("{helper}").l05_template_weights("cifar10"))  '
        '# load weigths, shape (3073, 10); резерв ML Studio: учебный аналог'
    )

    def replace_one(cell: int, anchor: str, replacement: str) -> str:
        lines = source(cell).splitlines()
        found = [i for i, line in enumerate(lines) if line == anchor]
        if len(found) != 1:
            raise ValueError(f"L05 template anchor mismatch in cell {cell}")
        lines[found[0]] = replacement
        return "\n".join(lines)

    code15 = "\n".join([
        "# Резерв ML Studio L05: учебные аналоги весов (не авторские lc_*_weights.txt).",
        f"from {helper} import require_l05_templates",
        "print(require_l05_templates())  # проверяет оба резерва: MNIST 785x10 и CIFAR-10 3073x10",
    ])
    return {
        "15": code15,
        "16": replace_one(16, anchor16, line16),
        "19": replace_one(19, anchor19, line19),
    }


def l05_templates(codes, root=None):
    """Return verified alternative L05 reserve cells, or None if unavailable/changed."""
    try:
        base = Path(root) if root is not None else ROOT
        if not live_course_io.l05_templates_available(base):
            return None
        helper, _, _ = _helper_info()
        return {"codes": _build_l05_template_codes(codes, helper)}
    except Exception:
        return None


def lecture_cells(index: int) -> dict:
    """Return adapted code cells, notes and original line-by-line explanations."""
    if index not in SUPPORTED:
        raise ValueError(f"Лекция {index} не поддерживается live_course")
    from .app import EXPLANATIONS

    helper, _, _ = _helper_info()
    module = EXPLANATIONS[index]
    sources = module.sources()
    explanations = module.explanations()
    codes = {}
    notes: dict[int, str] = {}
    for cell, source in sources.items():
        codes[cell] = _adapt_cell(index, cell, source, notes, helper)
    return {
        "codes": codes,
        "notes": {cell: note for cell, note in notes.items() if cell in codes},
        "explanations": {cell: explanations.get(cell, []) for cell in codes},
    }
