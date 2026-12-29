"""Stage L03 datasets for offline execution."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from sklearn.datasets import fetch_california_housing
from sklearn.datasets._california_housing import ARCHIVE


DATA = Path(__file__).resolve().parents[1] / "storage/datasets"
HEART = ("https://raw.githubusercontent.com/Ankit152/Heart-Disease-Prediction/"
         "033656afbe508c7436b4a86e046e7115ffc9bae6/heart.csv")
HEART_SHA256 = "e31e52eb5ee890c1a11a3baef3df95e8174718d5b94b0a8b77665ec3c07328ff"


def manifest(folder, raw, **metadata):
    metadata.update(raw=raw.relative_to(folder).as_posix(),
                    sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
    (folder / "source.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")


def main():
    folder = DATA / "heart"
    raw = folder / "raw/heart.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists():
        data = raw.read_bytes()
    else:
        with urlopen(HEART, timeout=30) as response:
            data = response.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != HEART_SHA256:
        raise ValueError(f"Контрольная сумма Heart Disease не совпала: {raw}")
    if not raw.exists():
        raw.write_bytes(data)
    manifest(folder, raw, url=HEART, title="Heart Disease", rows=303)
    folder = DATA / "california_housing"
    cache = folder / "raw"
    housing = fetch_california_housing(data_home=str(cache))
    if housing.data.shape != (20640, 8):
        raise ValueError("Неожиданный размер California Housing")
    raw, = cache.glob("cal_housing*.pkz")
    manifest(folder, raw, url=ARCHIVE.url, archive_sha256=ARCHIVE.checksum,
             title="California Housing", rows=20640)
    print("OK: Heart Disease, California Housing")


if __name__ == "__main__":
    main()
