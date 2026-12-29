"""Проверенная локальная копия BBC Full Text для классификации новостей L10."""
import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from backend.neural_files import atomic_save

DATASET_DIR = Path(__file__).resolve().parents[1] / "storage" / "datasets" / "bbc"
RAW = "raw/bbc-fulltext.zip"
URL = "http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip"
SHA256 = "a351031a62325b3d7ff13146eeb035c22feca8290913b5183d1ff3be35109495"
SIZE = 2_874_079
COUNTS = {"business": 510, "entertainment": 386, "politics": 417, "sport": 511, "tech": 401}


def validate(payload):
    if len(payload) != SIZE or hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("BBC: размер или SHA-256 не совпадает с архивом UCD.")


def manifest(stamp):
    return {
        "title": "Новости BBC · 5 категорий", "lecture": 9,
        "origin": "BBC News, 2004–2005 · D. Greene, P. Cunningham (UCD, ICML 2006)",
        "homepage": "http://mlg.ucd.ie/datasets/bbc.html",
        "publication": "https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification",
        "lecture_url": "https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/bbc.zip",
        "url": URL, "downloaded": stamp, "raw": RAW, "sha256": SHA256,
        "rows": sum(COUNTS.values()), "columns": 2, "classes": COUNTS,
        "files": [{"name": RAW, "bytes": SIZE, "sha256": SHA256, "url": URL}],
    }


def ensure_dataset(root=DATASET_DIR, offline=False):
    target = root / RAW
    source = root / "source.json"
    stamp = date.today().isoformat()
    if target.exists():
        validate(target.read_bytes())
        if source.exists():
            old = json.loads(source.read_text(encoding="utf8"))
            if not isinstance(old, dict) or not isinstance(old.get("downloaded"), str):
                raise ValueError("BBC: неверный формат source.json.")
            stamp = date.fromisoformat(old["downloaded"]).isoformat()
            if offline and old != manifest(stamp):
                raise ValueError("BBC: source.json не соответствует архиву.")
        elif offline:
            raise ValueError("BBC: отсутствует source.json.")
    elif offline:
        raise ValueError(f"Нет {target}. Запустите загрузчик без --offline.")
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            payload = response.read(SIZE + 1)
        validate(payload)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(target, lambda stream: stream.write(payload))

    # Не распаковываем статьи в файловую систему: модель читает ZIP напрямую.
    with ZipFile(target) as archive:
        counts = Counter(name.split("/")[1] for name in archive.namelist()
                         if re.fullmatch(r"bbc/[a-z]+/\d{3}\.txt", name))
        if counts != COUNTS or archive.testzip():
            raise ValueError("BBC: не удалось подтвердить состав или CRC архива.")
    if not offline:
        content = json.dumps(manifest(stamp), ensure_ascii=False, indent=2) + "\n"
        atomic_save(source, lambda stream: stream.write(content.encode("utf8")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="только проверка без скачивания и записи")
    try:
        ensure_dataset(offline=parser.parse_args().offline)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")
    print(f"OK BBC: {sum(COUNTS.values())} текстов, {len(COUNTS)} категорий, SHA-256 и CRC проверены.")


if __name__ == "__main__":
    main()
