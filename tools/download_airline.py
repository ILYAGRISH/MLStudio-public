"""Download and verify the AirPassengers series for L09 (stdlib only).

Run from the project root:
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_airline
    .venv\\Scripts\\python.exe -X utf8 -m tools.download_airline --offline

The authentic file (144 monthly observations, 1949-01..1960-12, thousands of
passengers) is stored as raw/airline-passengers.csv.  A local file that fails
validation is never overwritten: the user's copy is left untouched and the
command exits with an error.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "storage" / "datasets" / "airline"
FILENAME = "airline-passengers.csv"
RAW_RELATIVE = "raw/" + FILENAME
MIRROR_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
LECTURE_URL = "https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/airline-passengers.csv"
TITLE = "Авиапассажиры · AirPassengers"
LECTURE = 8
ROWS = 144
COLUMNS = 2
BYTES = 2180
SHA256 = "8cb51be753a718d9be5d76d7e238cc224792754676adc21faa59e954b0201621"
CHUNK = 64 * 1024
MAX_DOWNLOAD = 1024 * 1024
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")
FIRST = (112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118)
LAST = (417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432)
UNITS = "тыс. пассажиров"
ORIGIN = "AirPassengers (Box & Jenkins), 1949-01…1960-12"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def parse_csv(payload: bytes) -> list[tuple[str, int]]:
    """Parse and sanity-check the AirPassengers CSV without third-party modules."""
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{FILENAME}: файл не в UTF-8: {exc}") from exc
    if "\x00" in text:
        raise ValueError(f"{FILENAME}: файл содержит нулевые байты")
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        raise ValueError(f"{FILENAME}: некорректный CSV: {exc}") from exc
    if not rows:
        raise ValueError(f"{FILENAME}: пустой файл")
    header = [cell.strip() for cell in rows[0]]
    if header != ["Month", "Passengers"]:
        raise ValueError(f"{FILENAME}: заголовок {header!r}, ожидалось ['Month', 'Passengers']")
    data = rows[1:]
    if len(data) != ROWS:
        raise ValueError(f"{FILENAME}: строк {len(data)}, ожидалось {ROWS}")
    parsed: list[tuple[str, int]] = []
    year, month = 1949, 1
    for index, row in enumerate(data):
        if len(row) != 2:
            raise ValueError(f"{FILENAME}: строка {index + 2} содержит {len(row)} столбцов")
        label, raw_value = row[0].strip(), row[1].strip()
        match = MONTH.fullmatch(label)
        if not match or (int(match.group(1)), int(match.group(2))) != (year, month):
            expected = f"{year:04d}-{month:02d}"
            raise ValueError(f"{FILENAME}: строка {index + 2}: месяц {label!r}, ожидалось {expected}")
        if not raw_value.isdigit():
            raise ValueError(f"{FILENAME}: строка {index + 2}: пассажиры {raw_value!r} не целое число")
        value = int(raw_value)
        if not 0 < value < 10_000:
            raise ValueError(f"{FILENAME}: строка {index + 2}: значение {value} вне допустимого диапазона")
        parsed.append((label, value))
        month += 1
        if month == 13:
            year, month = year + 1, 1
    values = [value for _, value in parsed]
    if tuple(values[:len(FIRST)]) != FIRST:
        raise ValueError(f"{FILENAME}: первые значения {values[:len(FIRST)]} не совпадают с AirPassengers")
    if tuple(values[-len(LAST):]) != LAST:
        raise ValueError(f"{FILENAME}: последние значения {values[-len(LAST):]} не совпадают с AirPassengers")
    return parsed


def validate_file(path: Path, expected_sha256: str | None = None,
                  expected_bytes: int | None = None) -> None:
    """Check size, fixed SHA-256 and the known AirPassengers shape/landmarks."""
    expected_sha256 = SHA256 if expected_sha256 is None else expected_sha256
    expected_bytes = BYTES if expected_bytes is None else expected_bytes
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.name}: файл отсутствует")
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"{path.name}: размер {actual_bytes}, ожидалось {expected_bytes} байт")
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 {actual_sha}, ожидалось {expected_sha256}")
    parse_csv(path.read_bytes())


def _manifest(downloaded: str) -> dict:
    return {
        "title": TITLE,
        "lecture": LECTURE,
        "lecture_url": LECTURE_URL,
        "url": MIRROR_URL,
        "downloaded": downloaded,
        "rows": ROWS,
        "columns": COLUMNS,
        "units": UNITS,
        "origin": ORIGIN + " · 144 строки, 2180 байт · " + UNITS,
        "source_name": FILENAME,
        "source_bytes": BYTES,
        "sha256": SHA256,
        "raw": RAW_RELATIVE,
        "files": [{
            "name": RAW_RELATIVE,
            "url": MIRROR_URL,
            "sha256": SHA256,
            "bytes": BYTES,
        }],
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _existing_date(root: Path) -> str | None:
    try:
        data = json.loads((root / "source.json").read_text(encoding="utf-8"))
        value = data.get("downloaded")
        if isinstance(value, str) and ISO_DATE.fullmatch(value):
            date.fromisoformat(value)
            return value
    except (OSError, UnicodeError, ValueError, AttributeError, TypeError):
        pass
    return None


def _download_temp(url: str, raw_dir: Path, opener, expected_sha256: str, expected_bytes: int) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=FILENAME + ".", suffix=".part", dir=raw_dir)
    os.close(fd)
    tmp = Path(name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "MLStudio-AirPassengers/1.0"})
        with opener(request, timeout=60) as response, tmp.open("wb") as out:
            status = getattr(response, "status", None)
            if status is not None and status != 200:
                raise ValueError(f"{url}: HTTP {status}")
            headers = getattr(response, "headers", None)
            declared = headers.get("Content-Length") if headers is not None else None
            if declared is not None and str(declared).isdigit() and int(declared) != expected_bytes:
                raise ValueError(f"{url}: Content-Length {declared}, ожидалось {expected_bytes}")
            total = 0
            while chunk := response.read(CHUNK):
                total += len(chunk)
                if total > min(MAX_DOWNLOAD, expected_bytes):
                    raise ValueError(f"{url}: ответ длиннее {expected_bytes} байт")
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if total != expected_bytes:
            raise ValueError(f"{url}: получено {total} байт, ожидалось {expected_bytes}")
        validate_file(tmp, expected_sha256, expected_bytes)
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def download_dataset(root: Path = DATASET_DIR, opener=None, downloaded: str | None = None) -> dict:
    """Reuse a valid local CSV or download it atomically; never replace corrupt files."""
    root = Path(root)
    raw_dir = root / "raw"
    target = raw_dir / FILENAME
    opener = opener or urllib.request.urlopen
    fetched = False
    if target.exists():
        try:
            if not target.is_file():
                raise ValueError(f"{RAW_RELATIVE}: это не обычный файл")
            validate_file(target, SHA256, BYTES)
        except ValueError as exc:
            raise ValueError(
                f"Повреждён локальный файл {RAW_RELATIVE}: {exc}. "
                "Файл не перезаписываю; удалите или переместите его вручную."
            ) from exc
        print(f"OK {RAW_RELATIVE} — уже на месте, {BYTES} байт", flush=True)
    else:
        print(f"Загрузка {MIRROR_URL}", flush=True)
        tmp = _download_temp(MIRROR_URL, raw_dir, opener, SHA256, BYTES)
        try:
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        validate_file(target, SHA256, BYTES)
        fetched = True
        print(f"OK {RAW_RELATIVE} — {BYTES} байт", flush=True)

    if downloaded is not None:
        if not ISO_DATE.fullmatch(downloaded):
            raise ValueError(f"неверная дата: {downloaded!r}")
        date.fromisoformat(downloaded)
        stamp = downloaded
    elif not fetched and (old := _existing_date(root)):
        stamp = old
    else:
        stamp = date.today().isoformat()
    payload = _manifest(stamp)
    _atomic_write_json(root / "source.json", payload)
    print(f"OK source.json — {stamp}", flush=True)
    return payload


def _verify_manifest(payload: object) -> None:
    if not isinstance(payload, dict):
        raise ValueError("source.json: ожидался JSON-объект")
    expected = _manifest(payload.get("downloaded")) if isinstance(payload.get("downloaded"), str) else None
    if expected is None or not ISO_DATE.fullmatch(payload["downloaded"]):
        raise ValueError("source.json: неверная дата загрузки")
    try:
        date.fromisoformat(payload["downloaded"])
    except ValueError as exc:
        raise ValueError("source.json: неверная дата загрузки") from exc
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"source.json: поле {key!r} не совпадает с ожидаемым")


def verify_dataset(root: Path = DATASET_DIR) -> dict:
    """Verify raw CSV and source.json locally without any network access."""
    root = Path(root)
    path = root / "raw" / FILENAME
    if not path.is_file():
        raise ValueError(f"нет локального файла {RAW_RELATIVE}; запустите загрузку без --offline")
    validate_file(path, SHA256, BYTES)
    manifest_path = root / "source.json"
    if not manifest_path.is_file():
        raise ValueError("нет source.json; запустите загрузку без --offline")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"source.json: не удалось прочитать: {exc}") from exc
    _verify_manifest(payload)
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Загрузка и проверка AirPassengers (L09)")
    parser.add_argument("--offline", action="store_true", help="только проверить локальные файлы, без сети")
    args = parser.parse_args(argv)
    try:
        if args.offline:
            verify_dataset()
            print(f"OK AirPassengers офлайн: {ROWS} × {COLUMNS}, {UNITS}", flush=True)
        else:
            download_dataset()
            print(f"OK AirPassengers: {ROWS} × {COLUMNS}, {UNITS} в {DATASET_DIR}", flush=True)
    except (ValueError, OSError, csv.Error) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
