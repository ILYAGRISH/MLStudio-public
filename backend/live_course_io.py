"""Trusted local helpers copied by backend/live_course.py into a work directory.

Offline-only: no network, no installs, no subprocesses, no overwrites.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import re
import shutil
import stat
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

_BASE = "https://edunet.kea.su/repo/EduNet-web_dependencies"
_HINT_GENERIC = "Подготовьте файл заранее в рабочем каталоге; см. notes ячейки и JUPYTER-ROLL.md."
ASSETS = {
    "titanic.csv": (_BASE + "/datasets/titanic.csv",
                    "Локальная копия storage/datasets/titanic/raw/titanic.csv; см. install-live-roll.bat и JUPYTER-ROLL.md."),
    "wine_quality_data.csv": (_BASE + "/datasets/wine_quality_data.csv",
                              "Собирается из storage/datasets/wine_quality/raw/wine_quality.zip; см. install-live-roll.bat и JUPYTER-ROLL.md."),
    "customer_segmentation.csv": (_BASE + "/datasets/customer_segmentation.csv",
                                  "Из storage/datasets/customers/raw/customers.zip (train.csv); см. install-live-roll.bat и JUPYTER-ROLL.md."),
    "airline-passengers.csv": (_BASE + "/datasets/airline-passengers.csv",
                               "Локальная копия storage/datasets/airline/raw/airline-passengers.csv; см. install-live-roll.bat и JUPYTER-ROLL.md."),
    "random_features.csv": (_BASE + "/datasets/random_features.csv", _HINT_GENERIC),
    "scRNAseq_CITEseq.txt": (_BASE + "/datasets/scRNAseq_CITEseq.txt", _HINT_GENERIC),
    "rnaseq_data.tab.txt": (_BASE + "/datasets/rnaseq_data.tab.txt", _HINT_GENERIC),
    "boston_dataset.csv": (_BASE + "/datasets/boston_dataset.csv", _HINT_GENERIC),
    "lc_mnist_weights.txt": (_BASE + "/dev-2.3/L05/lc_mnist_weights.txt", _HINT_GENERIC),
    "lc_cifar10_weights.txt": (_BASE + "/dev-2.3/L05/lc_cifar10_weights.txt", _HINT_GENERIC),
    "universal_approximation.mp4": ("https://edunet.kea.su/repo/EduNet-content/dev-2.3/L05/out/universal_approximation.mp4", _HINT_GENERIC),
    "focal_loss.py": (_BASE + "/dev-2.3/L05/focal_loss.py", "Python-файл подготовьте вручную; см. JUPYTER-ROLL.md."),
    "2layer.pt": (_BASE + "/weights/2layer.pt", _HINT_GENERIC),
    "digit.png": (_BASE + "/dev-2.3/L06/digit.png", _HINT_GENERIC),
    "cat.jpg": (_BASE + "/dev-2.3/L06/cat.jpg", _HINT_GENERIC),
    "fox.jpg": (_BASE + "/dev-2.3/L06/fox.jpg", _HINT_GENERIC),
    "someones_epi.nii.gz": (_BASE + "/datasets/someones_epi.nii.gz", _HINT_GENERIC),
    "data.zip": (_BASE + "/datasets/for_transforms.Compose.zip", _HINT_GENERIC),
    "model_soup_log.zip": ("https://edunet.kea.su/repo/EduNet-content/dev-2.3/L07/weights/model_soup_log.zip", _HINT_GENERIC),
    "imagenet_class_index.json": (_BASE + "/datasets/imagenet_class_index.json", _HINT_GENERIC),
    "imagen.zip": (_BASE + "/datasets/imagen.zip", _HINT_GENERIC),
    "tSNE.html": (_BASE + "/dev-2.3/L04/tSNE.html", _HINT_GENERIC),
    "glove.6B.100d.txt": (_BASE + "/weights/glove.6B.100d.txt", _HINT_GENERIC),
    "eng_sentences.txt": (_BASE + "/datasets/eng_sentences.txt", _HINT_GENERIC),
    "s2s.py": (_BASE + "/dev-2.4/L09/s2s.py (L09) или " + _BASE + "/dev-2.4/L10/s2s.py (L10)",
               "Python-файл подготовьте вручную для нужной лекции; см. JUPYTER-ROLL.md."),
    "eng_rus_vocab.txt": (_BASE + "/datasets/eng_rus_vocab.txt", _HINT_GENERIC),
    "encoder_weights.pth": ("https://edunet.kea.su/repo/EduNet-content/dev-2.4/L09/weights/encoder_weights.pth", _HINT_GENERIC),
    "decoder_weights.pth": ("https://edunet.kea.su/repo/EduNet-content/dev-2.4/L09/weights/decoder_weights.pth", _HINT_GENERIC),
    "logs.zip": ("https://edunet.kea.su/repo/EduNet-content/dev-2.4/L10/weights/logs.zip", _HINT_GENERIC),
    "capybara.jpg": (_BASE + "/dev-2.4/L10/capybara.jpg", _HINT_GENERIC),
    "bbc.zip": (_BASE + "/datasets/bbc.zip",
                "Копия storage/datasets/bbc/raw/bbc-fulltext.zip; см. install-live-roll.bat и JUPYTER-ROLL.md."),
    "bbc": (_BASE + "/datasets/bbc.zip",
            "Нужна распакованная папка bbc из bbc.zip (storage/datasets/bbc/raw/bbc-fulltext.zip); см. JUPYTER-ROLL.md."),
    "annotations_trainval2017.zip": (_BASE + "/datasets/annotations_trainval2017.zip",
                                     "Архив COCO; из него берётся annotations/instances_val2017.json."),
    "annotations/instances_val2017.json": (_BASE + "/datasets/annotations_trainval2017.zip",
        "Готовый файл из storage/datasets/coco11/raw или архив annotations_trainval2017.zip (tools.live_assets L11); см. JUPYTER-ROLL.md."),
    "cat.png": ("https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/semantic_segmentation_1.png", _HINT_GENERIC),
    "barcode.jpg": (_BASE + "/dev-2.4/L11/barcode.jpg", _HINT_GENERIC),
    "barcode_mask.png": (_BASE + "/dev-2.4/L11/barcode_mask.png", _HINT_GENERIC),
    "000000448263.jpg": (_BASE + "/dev-2.4/L11/000000448263.jpg",
                         "Копия storage/datasets/coco11/raw/000000448263.jpg; см. JUPYTER-ROLL.md."),
    "sam_vit_h_4b8939.pth": (_BASE + "/weights/sam_vit_h_4b8939.pth", _HINT_GENERIC),
    "small_face_dataset.zip": (_BASE + "/datasets/small_face_dataset.zip", _HINT_GENERIC),
    "cat_and_dog1.jpg": (_BASE + "/dev-2.4/L14/cat_and_dog1.jpg", _HINT_GENERIC),
    "ddpm_fmnist_28.zip": ("https://edunet.kea.su/repo/EduNet-content/dev-2.4/L13/weights/ddpm_fmnist_28.zip", _HINT_GENERIC),
    "rl_control_system.mp4": (_BASE + "/dev-2.4/L15/rl_control_system.mp4", _HINT_GENERIC),
    "checkpoint.pth": ("https://edunet.kea.su/repo/EduNet-content/dev-2.4/L15/weights/checkpoint.pth", _HINT_GENERIC),
    "setup_colab.sh": (_BASE + "/dev-2.4/L15/setup_colab.sh", "Внешний скрипт не скачивается и не исполняется."),
    "mdp.py": (_BASE + "/dev-2.4/L15/mdp.py", "Python-файл подготовьте вручную; см. JUPYTER-ROLL.md."),
    "pytorch_GAN_zoo": ("https://github.com/facebookresearch/pytorch_GAN_zoo",
                        "Подготовьте локальный репозиторий torch.hub вручную; см. JUPYTER-ROLL.md."),
    "gan-vae-pretrained-pytorch": ("https://github.com/csinva/gan-vae-pretrained-pytorch.git",
                                   "Клонирование не выполняется; подготовьте каталог вручную."),
}


def _cwd() -> Path:
    return Path.cwd().resolve()


def _relative(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Ожидается путь внутри рабочего каталога: {name!r}")
    return path


def _inside_cwd(name: str) -> Path:
    target = (_cwd() / _relative(name)).resolve()
    if not target.is_relative_to(_cwd()):
        raise ValueError(f"Путь вне рабочего каталога: {name!r}")
    return target


def _is_link(path: Path) -> bool:
    try:
        return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def _defaults(name, url, hint):
    known = ASSETS.get(name)
    if known:
        url = url or known[0]
        hint = hint or known[1]
    return url, hint or _HINT_GENERIC


def require_prepared(name: str, url: str | None = None, hint: str | None = None):
    target = _inside_cwd(name)
    ok = (target.is_dir() and any(target.iterdir())) or (
        target.is_file() and target.stat().st_size > 0
    )
    if not ok:
        url, hint = _defaults(name, url, hint)
        raise FileNotFoundError(
            f"Нужен подготовленный файл {name!r}: {target}. "
            f"URL: {url or 'см. оригинал кода лекции'}. Подсказка: {hint}"
        )
    return name


def require_prepared_dir(name: str, url: str | None = None, hint: str | None = None):
    target = _inside_cwd(name)
    if not target.is_dir() or not any(target.iterdir()):
        url, hint = _defaults(name, url, hint)
        raise FileNotFoundError(
            f"Нужен подготовленный каталог {name!r}: {target}. "
            f"URL: {url or 'см. оригинал кода лекции'}. Подсказка: {hint}"
        )
    return str(target)


def require_marker(name: str, hint: str | None = None):
    target = _inside_cwd(name)
    if not target.is_file() or target.stat().st_size == 0:
        raise FileNotFoundError(
            f"Нет реального маркера {name!r} ({target}). "
            f"{hint or 'Маркер не создаётся автоматически.'}"
        )
    return name


def external_script_disabled(name: str, url: str | None = None):
    url = url or (ASSETS.get(name, (None, None))[0])
    print(f"{name}: внешний скрипт и конвейер | bash отключены локально; {url or 'URL см. в оригинале кода'}")
    return False


def setup_marker_not_used(name: str):
    """Marker is intentionally not created and not required in local mode."""
    return None


def require_packages(modules, lecture: str = "", hint: str | None = None):
    missing = []
    for module in modules:
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is None:
            missing.append(module)
    if missing:
        suffix = f" ({lecture})" if lecture else ""
        extra = f" {hint}" if hint else ""
        installer = f"install-live-roll.bat {lecture.lower()}" if lecture else "install-live-roll.bat"
        raise ImportError(
            f"Не установлены модули: {', '.join(missing)}{suffix}. "
            f"Установка из ячейки не выполняется: запустите {installer}; "
            "дополнительные зависимости по лекциям — в JUPYTER-ROLL.md." + extra
        )
    return True


def require_nltk_data(resource: str, package: str):
    try:
        import nltk
    except ImportError as exc:
        raise ImportError(
            f"Не установлен nltk для данных {package!r} ({resource}). "
            "Установите зависимости через install-live-roll.bat "
            "(дополнительные зависимости по лекциям — в JUPYTER-ROLL.md)."
        ) from exc
    try:
        nltk.data.find(resource)
    except LookupError as exc:
        raise FileNotFoundError(
            f"Нет локальных данных NLTK {package!r} ({resource}). "
            "Команда скачивания не выполняется автоматически; подготовьте nltk_data заранее (JUPYTER-ROLL.md)."
        ) from exc
    return resource


def _basename(url: str) -> str:
    clean = url.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    name = clean.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or ".." in name:
        raise ValueError(f"Недопустимое имя локального файла из URL: {url!r}")
    return name


def local_response(url: str):
    name = _basename(url)
    require_prepared(name, url, "Локальная копия изображения подготовлена в рабочем каталоге; сеть не используется.")
    return SimpleNamespace(content=(_cwd() / name).read_bytes())


def local_image_path(url: str) -> str:
    name = _basename(url)
    require_prepared(name, url, "Подготовьте локальную копию изображения; сеть не используется.")
    return str((_cwd() / name).resolve())


def ensure_coco_annotations():
    """Return annotations/instances_val2017.json, extracting only it from the zip if needed."""
    rel = "annotations/instances_val2017.json"
    target = _inside_cwd(rel)
    if target.is_file() and target.stat().st_size > 0:
        return rel
    archive = _inside_cwd("annotations_trainval2017.zip")
    url, hint = _defaults(rel, None, None)
    if not archive.is_file():
        raise FileNotFoundError(
            f"Нужен {rel} ({target}) или архив {archive}. URL: {url}. Подсказка: {hint}"
        )
    for part in (Path("annotations"), target):
        if _is_link(part):
            raise ValueError(f"Отказ писать через symlink/junction: {part}")
    if target.exists() and not target.is_file():
        raise FileExistsError(f"Не перезаписываю существующий путь: {target}")
    try:
        with zipfile.ZipFile(archive) as zf:
            match = None
            for info in zf.infolist():
                raw_name = info.filename.replace("\\", "/")
                parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
                if parts != ["annotations", "instances_val2017.json"]:
                    continue
                if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name) or any(p == ".." for p in parts):
                    raise ValueError(f"Небезопасный путь в zip: {info.filename!r}")
                if info.flag_bits & 1 or info.is_dir():
                    raise ValueError(f"Неподдерживаемая запись zip: {info.filename!r}")
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise ValueError(f"Символическая ссылка внутри zip запрещена: {info.filename!r}")
                match = info
                break
            if match is None:
                raise FileNotFoundError(
                    f"В архиве {archive.name} нет {rel}. Подсказка: {hint}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(match) as source, open(target, "xb") as output:
                shutil.copyfileobj(source, output)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Повреждён архив {archive.name}; подготовьте {rel} или исправьте архив. URL: {url}") from exc
    return rel


_IDX_SIZES = {
    "train-images-idx3-ubyte": 47040016,
    "train-labels-idx1-ubyte": 60008,
    "t10k-images-idx3-ubyte": 7840016,
    "t10k-labels-idx1-ubyte": 10008,
}
_IDX_FILES = tuple(_IDX_SIZES)
_MNIST_SOURCES = {
    False: {
        "id": "mnist",
        "title": "MNIST",
        "top_url": "https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html",
        "files": {name: "https://ossci-datasets.s3.amazonaws.com/mnist/" + name + ".gz" for name in _IDX_FILES},
    },
    True: {
        "id": "fashion",
        "title": "Fashion-MNIST",
        "top_url": "https://github.com/zalandoresearch/fashion-mnist",
        "files": {name: "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/" + name + ".gz" for name in _IDX_FILES},
    },
}


def _find_dataset_dir(dataset_id: str):
    starts = [_cwd(), Path(__file__).resolve().parent]
    for start in starts:
        current = start
        for _ in range(10):
            candidate = current / "storage" / "datasets" / dataset_id
            if candidate.is_dir():
                return candidate
            if current == current.parent:
                break
            current = current.parent
    return None


def _cache_ready(root_path: Path, class_name: str) -> bool:
    raw = root_path / class_name / "raw"
    if all(
        (raw / name).is_file() and not _is_link(raw / name) and (raw / name).stat().st_size > 0
        for name in _IDX_FILES
    ):
        return True
    processed = root_path / class_name / "processed"
    return all(
        (processed / name).is_file() and not _is_link(processed / name) and (processed / name).stat().st_size > 0
        for name in ("training.pt", "test.pt")
    )


def _safe_components(base: Path, target: Path) -> bool:
    try:
        rel = target.relative_to(base)
    except ValueError:
        return False
    current = base
    if current.exists() and _is_link(current):
        return False
    for part in rel.parts:
        current = current / part
        if _is_link(current):
            return False
    return True


def _safe_absolute(path: Path) -> bool:
    current = Path(path.anchor)
    if current.exists() and _is_link(current):
        return False
    for part in path.parts[1:]:
        current = current / part
        if current.exists() and _is_link(current):
            return False
    return True


def prepare_mnist(root: str, fashion: bool = False):
    """Stage verified local MNIST/Fashion-MNIST IDX files for torchvision (no network).

    Returns False for torchvision's ``download=`` argument.  Nothing is unpacked
    until a cell calls this function; an already prepared torchvision cache is
    left untouched.
    """
    source = _MNIST_SOURCES[bool(fashion)]
    class_name = "FashionMNIST" if fashion else "MNIST"
    root_arg = Path(root)
    root_path = root_arg if root_arg.is_absolute() else (_cwd() / root_arg)
    if _cache_ready(root_path, class_name):
        return False
    dataset_dir = _find_dataset_dir(source["id"])
    if dataset_dir is None:
        raise FileNotFoundError(
            f"Нет локального набора storage/datasets/{source['id']} (source.json и raw/*.gz). "
            f"Подготовьте его или укажите корень вручную; см. install-live-roll.bat и JUPYTER-ROLL.md."
        )
    raw_src = dataset_dir / "raw"
    manifest_path = dataset_dir / "source.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Нет {manifest_path} для {source['title']}; см. install-live-roll.bat.")
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if not isinstance(manifest, dict) or manifest.get("url") != source["top_url"]:
        raise ValueError(f"{source['id']}: источник в source.json не совпадает с ожидаемым; данные не используются.")
    entries = {}
    for item in manifest.get("files", []) or []:
        if isinstance(item, dict) and item.get("name", "").startswith("raw/"):
            entries[Path(item["name"]).name] = item
    raw_out = root_path / class_name / "raw"
    if root_arg.is_absolute():
        if not _safe_absolute(root_path) or not _safe_components(root_path, raw_out):
            raise ValueError(f"Отказ писать через symlink/junction: {raw_out}")
    elif not _safe_components(_cwd(), raw_out):
        raise ValueError(f"Отказ писать через symlink/junction: {raw_out}")
    for name in _IDX_FILES:
        compressed = name + ".gz"
        entry = entries.get(compressed)
        if not entry or entry.get("url") != source["files"][name]:
            raise ValueError(f"{source['id']}: источник {compressed} не подтверждён; данные не используются.")
        expected_sha = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        if not expected_sha or not isinstance(expected_bytes, int) or expected_bytes <= 0 or expected_bytes > 32_000_000:
            raise ValueError(f"{source['id']}: некорректные метаданные {compressed}.")
        source_file = raw_src / compressed
        if not source_file.is_file() or _is_link(source_file):
            raise FileNotFoundError(f"Нет исходника {source_file}; подготовьте storage/datasets/{source['id']}/raw.")
        data = source_file.read_bytes()
        if len(data) != expected_bytes or hashlib.sha256(data).hexdigest() != expected_sha:
            raise ValueError(f"{source['id']}: sha256/размер {compressed} не совпадает с source.json.")
        target = raw_out / name
        if _is_link(target):
            raise ValueError(f"Отказ писать через symlink/junction: {target}")
        if target.exists():
            if not target.is_file():
                raise FileExistsError(f"Не перезаписываю существующий путь: {target}")
            continue
        expected_size = _IDX_SIZES[name]
        expected_magic = 2051 if "-images-" in name else 2049
        raw_out.mkdir(parents=True, exist_ok=True)
        if not _safe_components(root_path, target):
            raise ValueError(f"Отказ писать через symlink/junction: {target}")
        created = False
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as src, \
                    open(target, "xb") as dst:
                created = True
                total = 0
                first = b""
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    if not first:
                        first = chunk[:4]
                    total += len(chunk)
                    if total > expected_size:
                        raise ValueError(f"{name}: распакованный размер превышает допустимый.")
                    dst.write(chunk)
            if total != expected_size or int.from_bytes(first, "big") != expected_magic:
                raise ValueError(f"{name}: неожиданный размер или заголовок IDX.")
        except (OSError, ValueError, EOFError, zlib.error):
            if created:
                try:
                    target.unlink()
                except OSError:
                    pass
            raise
    return False


def _same_zip_entry(zf, info, target: Path) -> bool:
    if target.stat().st_size != info.file_size:
        return False
    chunk = 1024 * 1024
    entry_hash = hashlib.sha256()
    with zf.open(info) as source:
        while True:
            block = source.read(chunk)
            if not block:
                break
            entry_hash.update(block)
    file_hash = hashlib.sha256()
    with open(target, "rb") as existing:
        while True:
            block = existing.read(chunk)
            if not block:
                break
            file_hash.update(block)
    return entry_hash.digest() == file_hash.digest()


def safe_extract_zip(archive: str, dest: str = "."):
    archive_path = _inside_cwd(archive)
    if not archive_path.is_file():
        url, hint = _defaults(archive, None, None)
        raise FileNotFoundError(
            f"Нет подготовленного zip-архива {archive!r}: {archive_path}. URL: {url}. {hint}"
        )
    relative_dest = _relative(dest)
    if not _safe_components(_cwd(), _cwd() / relative_dest):
        raise ValueError(f"Отказ писать через symlink/junction: {dest!r}")
    dest_root = _inside_cwd(dest)
    with zipfile.ZipFile(archive_path) as zf:
        entries = []
        planned_files = set()
        planned_dirs = set()
        for info in zf.infolist():
            if info.flag_bits & 1:
                raise ValueError(f"Зашифрованные записи zip не поддерживаются: {info.filename!r}")
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError(f"Символическая ссылка внутри zip запрещена: {info.filename!r}")
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or "\x00" in raw_name or raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Небезопасный путь в zip: {info.filename!r}")
            parts = [part for part in PurePosixPath(raw_name).parts if part not in ("", ".")]
            if any(part == ".." or ":" in part for part in parts):
                raise ValueError(f"Zip traversal запрещён: {info.filename!r}")
            if not parts:
                continue
            target = dest_root / Path(*parts)
            if not target.is_relative_to(dest_root) or target == dest_root:
                raise ValueError(f"Zip traversal запрещён: {info.filename!r}")
            if not _safe_components(dest_root, target):
                raise ValueError(f"Отказ писать через symlink/junction: {target}")
            parent = target.parent
            while parent != dest_root and parent.is_relative_to(dest_root):
                if parent.exists() and not parent.is_dir():
                    raise FileExistsError(f"Путь занят файлом: {parent}")
                parent = parent.parent
            if info.is_dir():
                if target in planned_files or target in planned_dirs:
                    raise ValueError(f"Дублирующаяся запись zip: {info.filename!r}")
                if target.exists() and not target.is_dir():
                    raise FileExistsError(f"Не перезаписываю существующий файл каталогом: {target}")
                planned_dirs.add(target)
                entries.append((info, target, True, False))
            else:
                if target in planned_files or target in planned_dirs:
                    raise ValueError(f"Дублирующаяся запись zip: {info.filename!r}")
                planned_files.add(target)
                skip = False
                if target.exists():
                    if not target.is_file():
                        raise FileExistsError(f"Не перезаписываю существующий путь: {target}")
                    if not _same_zip_entry(zf, info, target):
                        raise FileExistsError(f"Не перезаписываю отличающийся файл: {target}")
                    skip = True
                entries.append((info, target, False, skip))
        for target in planned_files:
            parent = target.parent
            while parent != dest_root:
                if parent in planned_files:
                    raise ValueError(f"Конфликт файла и каталога в zip: {parent}")
                parent = parent.parent
        created = []
        try:
            dest_root.mkdir(parents=True, exist_ok=True)
            for info, target, is_dir, skip in entries:
                if is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if skip:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, open(target, "xb") as output:
                    created.append(target)
                    shutil.copyfileobj(source, output)
        except Exception:
            for path in reversed(created):
                try:
                    path.unlink()
                except OSError:
                    pass
            raise
    return [str(target.relative_to(dest_root)) for _, target, is_dir, _ in entries if not is_dir]


# ---------------------------------------------------------------------------
# L05 linear-classifier template reserve (educational ML Studio analogs)
# ---------------------------------------------------------------------------
L05_TEMPLATE_SPECS = {
    "mnist": {
        "file": "mlstudio_alt_l05_mnist_linear_weights.txt",
        "label": "MNIST",
        "shape": (785, 10),
        "lf_bytes": 94589,
        "lf_sha256": "869be824c4141088df0f47379b157ac4e246267e2238cb82dd970abd9431248f",
        "crlf_bytes": 95374,
        "crlf_sha256": "39085bf3039fbc9ea8ed6bebf05c25e64df90ead3456f75cf4354a026e65d603",
    },
    "cifar10": {
        "file": "mlstudio_alt_l05_cifar10_linear_weights.txt",
        "label": "CIFAR-10",
        "shape": (3073, 10),
        "lf_bytes": 421766,
        "lf_sha256": "3c0d2c6909144548669acfa9a875453d51ff1c6b9c98cf847db79a64c4c025cd",
        "crlf_bytes": 424839,
        "crlf_sha256": "ee687b0e5bab82149977930649788ee8c66ef1eb3c0ed87ce9c97f42423a124d",
    },
}
_L05_REL_PARTS = ("course-reserve", "examples", "L05")


def _l05_is_link(path: Path, st) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return True
    try:
        return bool(hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def _l05_root_from_helper() -> Path:
    """Selected installation root, derived only from the copied helper's __file__."""
    try:
        helper = Path(__file__).resolve()
    except OSError as exc:
        raise FileNotFoundError("L05 reserve: не удалось определить путь helper.") from exc
    parents = helper.parents
    if (len(parents) < 4 or helper.parent.name != "L05" or parents[1].name != "live"
            or parents[2].name != "storage"):
        raise FileNotFoundError(
            "L05 reserve: helper должен быть скопирован в storage/live/L05 выбранной установки ML Studio."
        )
    return parents[3]


def _l05_normalize_lf(data: bytes) -> tuple[bytes, str]:
    """Accept only exact pure LF or exact pure CRLF; reject mixed/lone CR."""
    if b"\r" not in data:
        return data, "LF"
    if data.count(b"\r\n") != data.count(b"\n") or data.count(b"\r\n") != data.count(b"\r"):
        raise ValueError("L05 reserve: смешанные LF/CRLF или одиночные CR запрещены.")
    lf = data.replace(b"\r\n", b"\n")
    if data != lf.replace(b"\n", b"\r\n"):
        raise ValueError("L05 reserve: файл не является точным CRLF-вариантом.")
    return lf, "CRLF"


def _l05_read_verified(root: Path, key: str) -> dict:
    spec = L05_TEMPLATE_SPECS.get(key) if isinstance(key, str) else None
    if spec is None:
        raise ValueError("L05 reserve: неизвестный ключ шаблонов (ожидается 'mnist' или 'cifar10').")
    base = Path(root)
    try:
        root_st = base.lstat()
    except OSError:
        raise FileNotFoundError("L05 reserve: выбранная установка ML Studio не найдена.") from None
    if _l05_is_link(base, root_st) or not stat.S_ISDIR(root_st.st_mode):
        raise ValueError("L05 reserve: корень установки недоступен или является ссылкой.")
    parts = (*_L05_REL_PARTS, spec["file"])
    current = base
    st = None
    for index, part in enumerate(parts):
        current = current / part
        try:
            st = current.lstat()
        except OSError:
            raise FileNotFoundError(
                f"L05 reserve: нет проверенного файла course-reserve/examples/L05/{spec['file']}."
            ) from None
        if _l05_is_link(current, st):
            raise ValueError("L05 reserve: symlink/junction в пути резерва запрещены.")
        if index < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise FileNotFoundError("L05 reserve: каталог резерва L05 отсутствует.")
        elif not stat.S_ISREG(st.st_mode):
            raise ValueError("L05 reserve: ожидается обычный файл весов.")
    if st is None or st.st_size not in (spec["lf_bytes"], spec["crlf_bytes"]):
        raise ValueError("L05 reserve: недопустимый размер файла весов.")
    try:
        with open(current, "rb") as handle:
            data = handle.read(spec["crlf_bytes"] + 1)
    except OSError:
        raise FileNotFoundError("L05 reserve: не удалось прочитать файл весов.") from None
    if len(data) not in (spec["lf_bytes"], spec["crlf_bytes"]):
        raise ValueError("L05 reserve: размер файла весов не совпадает с каноническим.")
    lf, variant = _l05_normalize_lf(data)
    if len(lf) != spec["lf_bytes"] or hashlib.sha256(lf).hexdigest() != spec["lf_sha256"]:
        raise ValueError("L05 reserve: SHA-256 по LF-нормализованным байтам не совпадает.")
    if lf.count(b"\n") != spec["shape"][0]:
        raise ValueError("L05 reserve: число строк матрицы не совпадает с ожидаемой формой.")
    if variant == "LF":
        if len(data) != spec["lf_bytes"] or hashlib.sha256(data).hexdigest() != spec["lf_sha256"]:
            raise ValueError("L05 reserve: LF-вариант не совпадает с каноническим.")
    elif len(data) != spec["crlf_bytes"] or hashlib.sha256(data).hexdigest() != spec["crlf_sha256"]:
        raise ValueError("L05 reserve: CRLF-вариант не совпадает с каноническим.")
    return {
        "key": key,
        "label": spec["label"],
        "file": spec["file"],
        "shape": spec["shape"],
        "bytes": len(data),
        "variant": variant,
        "sha256": spec["lf_sha256"],
        "lf_bytes": lf,
    }


def l05_templates_available(root=None) -> bool:
    """True only if both verified reserve files exist for the selected installation."""
    try:
        base = Path(root) if root is not None else _l05_root_from_helper()
        for key in L05_TEMPLATE_SPECS:
            _l05_read_verified(base, key)
        return True
    except (OSError, ValueError):
        return False


def l05_template_weights(name: str):
    """Independently verify the L05 reserve on every read and return fresh io.BytesIO."""
    root = _l05_root_from_helper()
    info = _l05_read_verified(root, name)
    return io.BytesIO(info["lf_bytes"])


def require_l05_templates() -> str:
    """Verify both L05 reserves from the helper-relative installation and describe them."""
    root = _l05_root_from_helper()
    verified = [_l05_read_verified(root, key) for key in ("mnist", "cifar10")]
    details = "; ".join(
        f"{item['label']} — {item['file']} ({item['shape'][0]}x{item['shape'][1]}, {item['variant']}, "
        f"LF SHA-256 {item['sha256'][:16]}…)"
        for item in verified
    )
    return (
        "L05: используются учебные аналоги весов ML Studio (не авторские lc_mnist_weights.txt / "
        "lc_cifar10_weights.txt): " + details
    )
