"""Личные наборы L13.1. Пути пользователя используются только как подписи."""
import hashlib
import io
import json
import random
import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1] / "storage/datasets"
KEY = re.compile(r"images-[0-9a-f]{32}")
EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_TOTAL = 512 * 1024**2
MAX_ITEM = 16 * 1024**2
MAX_COUNT = 5000


def manifest(key, root=ROOT):
    if not KEY.fullmatch(key):
        raise ValueError("Неверный идентификатор набора.")
    return json.loads((root / key / "source.json").read_bytes())


def summary(info):
    return {k: info[k] for k in ("id", "title", "created", "classes", "counts", "splits", "duplicates", "rows")}


def pictures(uploads):
    """Не распаковываем пути архива на диск, читаем только ограниченные потоки."""
    for name, stream in uploads:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(stream) as archive:
                if len(archive.infolist()) > MAX_COUNT * 2:
                    raise ValueError("Слишком много записей в архиве.")
                for entry in archive.infolist():
                    if entry.is_dir() or PurePosixPath(entry.filename).suffix.lower() not in EXT:
                        continue
                    if entry.file_size > MAX_ITEM or entry.flag_bits & 1:
                        raise ValueError("В ZIP есть защищённый файл или снимок больше 16 МиБ.")
                    with archive.open(entry) as f:
                        yield entry.filename, f
        elif PurePosixPath(name).suffix.lower() in EXT:
            yield name, stream


def read_image(stream):
    with Image.open(stream, formats=("PNG", "JPEG", "WEBP")) as image:
        if image.width * image.height > 24_000_000 or getattr(image, "is_animated", False):
            raise ValueError("Нужны статические изображения до 24 Мп.")
        return ImageOps.exif_transpose(image).convert("RGB")


def create(title, uploads, root=ROOT):
    title = title.strip()
    if not 1 <= len(title) <= 100:
        raise ValueError("Укажите название набора до 100 символов.")
    key = "images-" + uuid4().hex
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        folder = Path(temp) / key
        (folder / "raw").mkdir(parents=True)
        (folder / "preview").mkdir()
        rows, seen = [], {}
        size = duplicates = 0
        for i, (name, stream) in enumerate(pictures(uploads)):
            path = PurePosixPath(name.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in name or len(name) > 512:
                raise ValueError("Недопустимое имя внутри набора.")
            if "__MACOSX" in path.parts or path.name.startswith("."):
                continue
            if i >= MAX_COUNT:
                raise ValueError(f"Выберите не больше {MAX_COUNT} снимков.")
            raw = stream.read(MAX_ITEM+1)
            size += len(raw)
            if size > MAX_TOTAL or len(raw) > MAX_ITEM:
                raise ValueError("Лимит: 16 МиБ на файл и 512 МиБ на набор после распаковки.")
            image = read_image(io.BytesIO(raw))
            label = path.parent.name or "Без класса"
            digest = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError("Одинаковое изображение встречается в разных классах.")
                duplicates += 1
                continue
            seen[digest] = label
            stored = f"raw/{len(rows):05d}{path.suffix.lower()}"
            (folder / stored).write_bytes(raw)
            rows.append(dict(name=stored, original=str(path), label=label, sha256=hashlib.sha256(raw).hexdigest()))
        classes = sorted(set(row["label"] for row in rows))
        if not 1 <= len(classes) <= 100:
            raise ValueError("Нужно от 1 до 100 классов с PNG, JPEG или WebP.")
        rng = random.Random(42)
        counts = []
        for idx, label in enumerate(classes):
            group = sorted((r for r in rows if r["label"] == label), key=lambda r:r["sha256"])
            if len(group) < 3:
                raise ValueError(f"«{label}»: нужно хотя бы 3 разных снимка для обучения, валидации и теста.")
            counts.append(len(group))
            rng.shuffle(group)
            n = max(1, round(len(group)*.1))
            for j, row in enumerate(group):
                row["split"] = "test" if j < n else "validation" if j < 2*n else "train"
                row["class_id"] = idx
            thumb = read_image(folder / group[-1]["name"])
            ImageOps.fit(thumb, (96,96)).save(folder / "preview" / f"{idx}.png")
        splits = {s:sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")}
        info = dict(id=key, title=title, lecture="L13", source="Загрузка пользователя", created=datetime.now().isoformat(),
                    classes=classes, counts=counts, splits=splits, rows=len(rows), duplicates=duplicates, files=rows)
        (folder / "source.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf8")
        folder.rename(root / key)
    return summary(info)
