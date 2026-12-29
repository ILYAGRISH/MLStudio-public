"""Read-only catalogue of local dataset materials.

The function is intentionally dependency-light: the web environment only needs
stdlib, not scikit-learn or pandas.  It never hashes or rewrites storage files.
"""
from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

try:  # imported as backend.material_datasets
    from .l04_data import NAMES
except ImportError:  # pragma: no cover - direct module execution
    from l04_data import NAMES

SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
HEX64 = re.compile(r"[0-9a-fA-F]{64}")
RAW_EXT = {".csv", ".tsv", ".parquet", ".zip", ".xlsx", ".gz"}
MAX_MANIFEST = 512 * 1024

TITLES = {"titanic": "Титаник", "mnist": "MNIST", "airline": "Авиапассажиры · AirPassengers"}
ORIGINS = {
    "blobs": "scikit-learn make_blobs, seed 42",
    "moons04": "scikit-learn make_moons, seed 42",
    "circles": "scikit-learn make_circles, seed 42",
    "outliers": "NumPy RandomState, seed 42",
    "wine_skew": "sklearn load_wine, дисбаланс классов",
    "digits": "sklearn load_digits",
    "wine_quality": "UCI Wine Quality",
    "customers": "Kaggle Customer Segmentation",
    "titanic": "Titanic, datasciencedojo",
    "mnist": "MNIST",
    "fashion": "Fashion-MNIST · Zalando",
    "airline": "AirPassengers (Box & Jenkins), 1949–1960",
}
PUBLICATIONS = {
    "wine_quality": [("UCI · Wine Quality", "https://archive.ics.uci.edu/dataset/186/wine+quality")],
    "customers": [("Kaggle · Customer Segmentation",
                   "https://www.kaggle.com/datasets/abisheksudarshan/customer-segmentation")],
}
# L04 laboratory defaults: (method, chapter index, dataset is used by default).
LABS = {
    "blobs": [("kmeans", 1)],
    "moons04": [("dbscan", 1)],
    "circles": [("kmeans", 1)],
    "outliers": [("isolation", 0)],
    "wine_skew": [("balance", 0)],
    "wine_quality": [("selection", 5), ("pca", 6)],
    "digits": [("pca", 6), ("tsne", 6)],
}
TITANIC_SHAPE = (891, 12)
MNIST_SHAPE = (70000, 785)
MNIST_FILES = (
    "raw/train-images-idx3-ubyte.gz",
    "raw/train-labels-idx1-ubyte.gz",
    "raw/t10k-images-idx3-ubyte.gz",
    "raw/t10k-labels-idx1-ubyte.gz",
)
RAW_NAMES = {
    "customers": "raw/customers.zip",
    "wine_quality": "raw/wine_quality.zip",
    "titanic": "raw/titanic.csv",
    "airline": "raw/airline-passengers.csv",
    "bbc": "raw/bbc-fulltext.zip",
}


def _within(base: Path, *parts: str) -> Path | None:
    """Resolve a child only when it stays inside *base* (no traversal/symlinks)."""
    try:
        path = base.joinpath(*parts).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if path != base and base not in path.parents:
        return None
    return path


def _file(base: Path, *parts: str) -> Path | None:
    path = _within(base, *parts)
    return path if path is not None and path.is_file() else None


def _manifest(base: Path) -> tuple[dict, bool]:
    path = _file(base, "source.json")
    if path is None:
        return {}, False
    try:
        limit = 16 * 1024**2 if re.fullmatch(r"images-[0-9a-f]{32}", base.name) else MAX_MANIFEST
        if path.stat().st_size > limit:
            return {}, False
        with path.open(encoding="utf-8-sig") as stream:
            data = json.load(stream)
    except (OSError, ValueError, TypeError, RecursionError):
        return {}, False
    return (data, True) if isinstance(data, dict) else ({}, False)


def _dirs(directory: Path) -> list[tuple[str, Path]]:
    try:
        base = Path(directory).resolve()
    except (OSError, TypeError, ValueError):
        return []
    if not base.is_dir():
        return []
    try:
        children = sorted(base.iterdir(), key=lambda item: item.name.casefold())
    except OSError:
        return []
    result = []
    for child in children:
        if not SAFE_NAME.fullmatch(child.name):
            continue
        path = _within(base, child.name)
        if path is not None and path.is_dir() and path.parent == base:
            result.append((child.name, path))
    return result


def _raw_files(base: Path) -> list[Path]:
    raw = _within(base, "raw")
    if raw is None or not raw.is_dir():
        return []
    try:
        files = sorted(raw.iterdir(), key=lambda item: item.name.casefold())
    except OSError:
        return []
    return [p for p in files
            if SAFE_NAME.fullmatch(p.name) and p.suffix.lower() in RAW_EXT
            and _within(base, "raw", p.name) is not None and p.is_file()]


def _relative(base: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(base).as_posix()
    except (OSError, ValueError):
        return ""


def _safe_relative(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    text = value.strip().replace("\\", "/")
    pure = PurePosixPath(text)
    if pure.is_absolute() or not pure.parts or ":" in pure.parts[0]:
        return ""
    if any(part in ("", ".", "..") for part in pure.parts):
        return ""
    return pure.as_posix()


def _digest(value: object) -> str:
    return value.strip() if isinstance(value, str) and HEX64.fullmatch(value.strip()) else ""


def _positive(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


def _url(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value or len(value) > 2048 or any(ord(ch) < 33 for ch in value):
        return ""
    try:
        parsed = urlparse(value)
    except ValueError:
        return ""
    return value if parsed.scheme.lower() in ("http", "https") and parsed.netloc else ""


def _listed_entries(manifest: dict) -> list[dict]:
    entries = manifest.get("files")
    return [item for item in entries if isinstance(item, dict)] if isinstance(entries, list) else []


def _links(key: str, manifest: dict) -> list[dict]:
    pairs = list(PUBLICATIONS.get(key, []))
    for field, label in (("publication", "Публикация"), ("paper", "Статья"),
                         ("homepage", "Страница датасета"), ("lecture_url", "Ссылка лекции"),
                         ("url", "Источник загрузки")):
        href = _url(manifest.get(field))
        if href:
            pairs.append((label, href))
    for item in _listed_entries(manifest):
        href = _url(item.get("url"))
        name = _safe_relative(item.get("name"))
        if href:
            pairs.append((f"Файл · {PurePosixPath(name).name}" if name else "Источник файла", href))
    result, seen = [], set()
    for label, href in pairs:
        if href not in seen:
            seen.add(href)
            result.append({"label": label, "href": href})
    return result


def _registered_raw(base: Path, key: str, manifest: dict, raws: list[Path]) -> tuple[str, bool]:
    """Return (relative name, exists) for the manifest's source file, if known."""
    explicit = manifest.get("raw") or manifest.get("raw_file") or manifest.get("file")
    relative = _safe_relative(explicit)
    if relative:
        path = _within(base, *PurePosixPath(relative).parts)
        return relative, path is not None and path.is_file()
    if len(raws) == 1:
        return _relative(base, raws[0]), True
    if key in RAW_NAMES:
        path = _within(base, *PurePosixPath(RAW_NAMES[key]).parts)
        return RAW_NAMES[key], path is not None and path.is_file()
    if raws:
        url_name = PurePosixPath(unquote(urlparse(_url(manifest.get("url"))).path)).name
        if SAFE_NAME.fullmatch(url_name) and PurePosixPath(url_name).suffix.lower() in RAW_EXT:
            for raw in raws:
                if raw.name == url_name:
                    return _relative(base, raw), True
        return "", False
    url_name = PurePosixPath(unquote(urlparse(_url(manifest.get("url"))).path)).name
    if SAFE_NAME.fullmatch(url_name) and PurePosixPath(url_name).suffix.lower() in RAW_EXT:
        return "raw/" + url_name, False
    return "", False


def _files(base: Path, key: str, manifest: dict, raws: list[Path]) -> list[dict]:
    result = []
    processed_sha = _digest(manifest.get("processed_sha256"))
    if processed_sha:
        result.append({"name": "processed/table.parquet", "sha256": processed_sha,
                       "present": _file(base, "processed", "table.parquet") is not None})
    raw_sha = _digest(manifest.get("sha256"))
    if raw_sha:
        name, present = _registered_raw(base, key, manifest, raws)
        if name:
            result.append({"name": name, "sha256": raw_sha, "present": present})
    seen = {item["name"] for item in result}
    for item in _listed_entries(manifest):
        name, sha = _safe_relative(item.get("name")), _digest(item.get("sha256"))
        if not name or not sha or name in seen:
            continue
        path = _within(base, *PurePosixPath(name).parts)
        result.append({"name": name, "sha256": sha,
                       "present": path is not None and path.is_file()})
        seen.add(name)
    return result


def _mnist_loaded(base: Path) -> int:
    return sum(_file(base, *PurePosixPath(name).parts) is not None for name in MNIST_FILES)


def _format(local: bool, manifest: dict, raws: list[Path], files: list[dict]) -> str:
    has_parquet = local or bool(_digest(manifest.get("processed_sha256")))
    suffix = raws[0].suffix.lower() if len(raws) == 1 else ""
    if not suffix:
        for item in files:
            if item["name"].startswith("raw/"):
                suffix = PurePosixPath(item["name"]).suffix.lower()
                break
    if not suffix and _digest(manifest.get("sha256")):
        suffix = PurePosixPath(unquote(urlparse(_url(manifest.get("url"))).path)).suffix.lower()
    if has_parquet:
        return "CSV → Parquet" if suffix in {".csv", ".tsv", ".zip", ".xlsx"} else "Parquet"
    return {".csv": "CSV", ".tsv": "TSV", ".parquet": "Parquet",
            ".zip": "ZIP", ".xlsx": "XLSX"}.get(suffix, "Неизвестно")


def _shape(key: str, manifest: dict) -> tuple[int | None, int | None]:
    rows, columns = _positive(manifest.get("rows")), _positive(manifest.get("columns"))
    if rows is None and columns is None:
        return {"titanic": TITANIC_SHAPE, "mnist": MNIST_SHAPE}.get(key, (None, None))
    return rows, columns


def _lecture(manifest: dict, default: int | None) -> int | None:
    value = manifest.get("lecture")
    if isinstance(value, bool):
        return default
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"[Ll](\d+)", value.strip())
        if match:
            return int(match.group(1)) - 1
        if value.strip().isdigit():
            return int(value.strip()) - 1
    return default


def _locations(key: str, local: bool, manifest: dict) -> list[dict]:
    if not local:
        return []
    if re.fullmatch(r"images-[0-9a-f]{32}", key):
        return [{"lecture": 12, "chapter": 2, "href": "#lab/l13/images"}]
    if key == "mnist":
        return [{"lecture": 4, "chapter": 3, "href": "#lab/l05"},
                {"lecture": 5, "chapter": 1, "href": "#lab/l06"},
                {"lecture": 5, "chapter": 2, "href": "#lab/l06/cnn"},
                {"lecture": 6, "chapter": 8, "href": "#lab/l07/training"},
                {"lecture": 7, "chapter": 8, "href": "#lab/l08/training"},
                {"lecture": 11, "chapter": 2, "href": "#lab/l12/ae"},
                {"lecture": 11, "chapter": 3, "href": "#lab/l12/vae"},
                {"lecture": 11, "chapter": 4, "href": "#lab/l12/cvae"}]
    if key == "fashion":
        return [{"lecture": 12, "chapter": chapter, "href": f"#lab/l13/{route}"}
                for chapter, route in [(2, "gan"), (3, "diffusion"), (3, "ddpm")]]
    if key == "bbc":
        return [{"lecture": 9, "chapter": 3, "href": "#lab/l10/news"}]
    if key == "coco11":
        return [{"lecture": 10, "chapter": 2, "href": "#lab/l11/detection"},
                {"lecture": 10, "chapter": 3, "href": "#lab/l11/photo"}]
    lecture = _lecture(manifest, 8 if key == "airline" else 3)
    if key == "titanic":
        return [{"lecture": lecture, "chapter": None, "href": "#practice/titanic"}]
    if key == "airline":
        return [{"lecture": lecture, "chapter": 2, "href": "#lab/l09/forecast"}]
    if key == "customers":
        return [{"lecture": lecture, "chapter": 2, "href": "#practice/customers"}]
    return [{"lecture": lecture, "chapter": chapter, "href": f"#lab/l04/{method}/{key}"}
            for method, chapter in LABS.get(key, [])]


def _note(key: str, manifest: dict, valid: bool, local: bool, raws: list[Path],
          files: list[dict], loaded: int | None = None) -> str:
    rows, columns = _shape(key, manifest)
    shape = f"{rows:,} × {columns}".replace(",", " ") if rows and columns else "размерность не указана"
    if re.fullmatch(r"images-[0-9a-f]{32}", key):
        parts = ["Загрузка пользователя", f"Изображений: {len(files)}", "локальный набор" if local else "нет части файлов"]
    elif key == "coco11":
        parts = ["COCO val2017", f"фотографий: {loaded} из 3",
                 "эталонные маски и рамки" if local else "нет полной разметки или фотографий"]
    elif key in ("mnist", "fashion"):
        count = loaded if loaded is not None else (4 if local else 0)
        status = ("локальная копия IDX · GZip, 4 из 4 файлов" if local else
                  f"неполный набор: {count} из 4 файлов IDX · GZip")
        subject = "изображений одежды и обуви" if key == "fashion" else "цифр"
        parts = [shape, ORIGINS[key], f"60 000 обучающих и 10 000 тестовых {subject} 28×28", status]
    else:
        origin = ORIGINS.get(key)
        if not origin:
            source = manifest.get("source") or manifest.get("generator") or manifest.get("origin")
            origin = source.strip()[:120] if isinstance(source, str) and source.strip() else "источник не указан"
        if key == "titanic":
            status = "локальная таблица CSV" if local else "нет raw/titanic.csv"
        elif key == "airline":
            status = ("локальная таблица CSV, значения в тыс. пассажиров" if local
                      else "нет raw/airline-passengers.csv")
        elif key == "bbc":
            status = "английские тексты и метки тем в ZIP" if local else "нет raw/bbc-fulltext.zip"
        elif local:
            status = "локальная копия Parquet"
            if raws:
                status += (", архив в raw" if raws[0].suffix.lower() == ".zip" else ", исходник в raw")
        elif raws:
            status = ("архив в raw, Parquet не собран" if raws[0].suffix.lower() == ".zip"
                      else "исходник в raw, Parquet не собран")
        else:
            status = "локальной таблицы нет"
        parts = [shape, origin, status]
    if not valid:
        parts.append("манифест отсутствует или повреждён")
    if any(item["sha256"] for item in files):
        parts.append("SHA-256 из манифеста, не проверялась")
    return " · ".join(parts)


def _record(key: str, base: Path) -> dict:
    manifest, valid = _manifest(base)
    loaded = _mnist_loaded(base) if key in ("mnist", "fashion") else None
    if key in ("titanic", "airline", "bbc"):
        table = PurePosixPath(RAW_NAMES[key]).parts
    else:
        table = ("processed", "table.parquet")
    local = loaded == 4 if loaded is not None else _file(base, *table) is not None
    if key == "coco11":
        loaded = sum(_file(base, "raw", f"{n:012}.jpg") is not None for n in (448263, 60855, 435206))
        local = loaded == 3 and _file(base, "raw", "instances_val2017.json") is not None
    raws = _raw_files(base)
    files = _files(base, key, manifest, raws)
    title = TITLES.get(key) or NAMES.get(key)
    if not title:
        candidate = manifest.get("title") or manifest.get("name")
        title = (candidate.strip()[:120] if isinstance(candidate, str) and candidate.strip()
                 else key.replace("_", " ").capitalize())
    if re.fullmatch(r"images-[0-9a-f]{32}", key):
        local = bool(files) and all(f["present"] for f in files)
        fmt = "Изображения"
    elif key in ("mnist", "fashion"):
        fmt = "IDX · GZip"
    elif key == "bbc":
        fmt = "TXT · ZIP"
    elif key == "coco11":
        fmt = "JPEG · JSON"
    elif key in ("titanic", "airline"):
        fmt = "CSV"
    else:
        fmt = _format(local, manifest, raws, files)
    return {
        "kind": "dataset",
        "title": title,
        "local": local,
        "format": fmt,
        "note": _note(key, manifest, valid, local, raws, files, loaded),
        "adapted": False,
        "locations": _locations(key, local, manifest),
        "links": _links(key, manifest),
        "files": files,
    }


def dataset_records(directory: Path) -> list[dict]:
    """Describe local dataset folders without hashing, downloading or mutating them."""
    try:
        base = Path(directory).resolve()
    except (OSError, TypeError, ValueError):
        return []
    if not base.is_dir():
        return []
    found = {}
    for key, path in _dirs(base):
        manifest, valid = _manifest(path)
        has_manifest = _file(path, "source.json") is not None
        local = _file(path, "processed", "table.parquet") is not None
        has_raw = bool(_raw_files(path))
        if key in NAMES or key in ("titanic", "mnist", "fashion", "airline", "bbc"):
            if not (has_manifest or local or has_raw):
                continue  # empty known folder has nothing to catalogue
        elif not has_manifest:
            continue  # empty service folder without a manifest
        elif not valid and not local and not has_raw:
            continue  # broken manifest without any data
        found[key] = _record(key, path)
    order = [key for key in NAMES if key in found]
    order += [key for key in ("titanic", "airline") if key in found and key not in order]
    order += sorted(key for key in found if key not in order)
    return [found[key] for key in order]
