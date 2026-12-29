"""Run from project root with .venv-ml: python -m tools.download_l04."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
import sklearn

from backend.l04_data import DATA, examples, processed

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/"
SOURCES = {
    "titanic": ("titanic.csv", "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"),
    "wine_quality": ("wine_quality.zip", "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"),
    "customers": ("customers.zip", "https://www.kaggle.com/api/v1/datasets/download/abisheksudarshan/customer-segmentation"),
    "random_features": ("random_features.csv", BASE + "random_features.csv"),
    "citeseq": ("scRNAseq_CITEseq.txt", BASE + "scRNAseq_CITEseq.txt"),
    "rnaseq": ("rnaseq_data.tab.txt", BASE + "rnaseq_data.tab.txt"),
}
SIZES = {"random_features": 12941, "citeseq": 17128751, "rnaseq": 310406843}
RESERVES = {
    "wine_quality": {
        "path": "course-reserve/examples/L04/wine_quality.zip",
        "sha256": "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
        "bytes": 91353,
        "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
        "attribution": (
            "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). "
            "Wine Quality [Dataset]. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C56S3T"
        ),
    },
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_info(key, **fields):
    path = DATA / key / "source.json"
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(dict(lecture="L04", **fields), indent=2, ensure_ascii=False), encoding="utf8")
    part.replace(path)


def save(key, frame):
    path = processed(key)
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(".tmp")
    frame.to_parquet(part, index=False)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_parquet(part))
    part.replace(path)
    print(key, frame.shape, flush=True)
    return dict(rows=len(frame), columns=len(frame.columns), processed_sha256=digest(path))


def prepare(key, path):
    if key == "wine_quality":
        with ZipFile(path) as z:
            # Keep the notebook's convention: 0 = red, 1 = white (L04, cell 194).
            parts = [pd.read_csv(z.open(f"winequality-{color}.csv"), sep=";").assign(is_red=i)
                     for i, color in enumerate(["red", "white"])]
        frame = pd.concat(parts, ignore_index=True)
        frame.columns = frame.columns.str.replace(" ", "_")
        if frame.shape != (6497, 13) or frame.fixed_acidity.iloc[0] != 7.4:
            raise ValueError("Wine Quality: unexpected format")
        return save(key, frame)
    if key == "customers":
        with ZipFile(path) as z:
            frame = pd.read_csv(z.open("train.csv"))
        if frame.shape != (8068, 11) or frame.ID.iloc[0] != 462809 or "Segmentation" not in frame:
            raise ValueError("Customer Segmentation: unexpected format")
        return save(key, frame)
    if key == "titanic":
        frame = pd.read_csv(path)
        if frame.shape != (891, 12) or "Survived" not in frame:
            raise ValueError("Titanic: unexpected format")
    if key in SIZES:
        if path.stat().st_size != SIZES[key]:
            raise ValueError(f"{key}: check course revision and file size")
        with path.open("rb") as f:
            header = f.readline()
            if key == "random_features":
                if pd.read_csv(path).shape != (891, 5) or b"random_1" not in header:
                    raise ValueError("Unexpected noise features")
            elif header.count(b"\t") < (976 if key == "citeseq" else 71586):
                raise ValueError("Unexpected TSV header")
    return {}


def local_reserve(key):
    """Return (path, provenance) for a verified course-reserve copy, if listed."""
    spec = RESERVES.get(key)
    if not spec:
        return None
    source = ROOT / spec["path"]
    if not source.is_file():
        return None
    data = source.read_bytes()
    if len(data) != spec["bytes"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"{key}: повреждён локальный резерв {spec['path']}")
    provenance = {field: spec[field] for field in ("path", "sha256", "bytes", "license", "attribution")}
    return source, provenance


def fetch(key, offline):
    filename, url = SOURCES[key]
    path = DATA / key / "raw" / filename
    path.parent.mkdir(exist_ok=True, parents=True)
    manifest = DATA / key / "source.json"
    try:
        if path.exists():
            old = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
            if old.get("sha256") and old["sha256"] != digest(path):
                raise ValueError("SHA-256 mismatch")
            if old.get("processed_sha256") and processed(key).is_file():
                if digest(processed(key)) != old["processed_sha256"]:
                    raise ValueError("Processed SHA-256 mismatch")
            else:
                info = prepare(key, path)
                if not old:
                    write_info(key, url=url, downloaded=str(date.today()), sha256=digest(path), **info)
                elif info:
                    write_info(key, **(old | info))
        else:
            reserve = local_reserve(key)
            if reserve:
                source, provenance = reserve
                part = path.with_suffix(path.suffix + ".part")
                try:
                    with source.open("rb") as src, part.open("wb") as dst:
                        while chunk := src.read(1024**2):
                            dst.write(chunk)
                    if digest(part) != provenance["sha256"] or part.stat().st_size != provenance["bytes"]:
                        raise ValueError("Reserve copy SHA-256 mismatch")
                    info = prepare(key, part)
                    part.replace(path)
                except Exception:
                    part.unlink(missing_ok=True)
                    raise
                fields = dict(url=url, downloaded=str(date.today()), sha256=digest(path),
                              reserve=provenance, reserve_path=provenance["path"], **info)
                write_info(key, **fields)
            else:
                if offline:
                    raise ValueError("нет локальной копии")
                part = path.with_suffix(path.suffix + ".part")
                with urlopen(url, timeout=25) as response, part.open("wb") as f:
                    while chunk := response.read(1024**2):
                        f.write(chunk)
                        if f.tell() > SIZES.get(key, 10_000_000):
                            raise ValueError("Unexpected file size")
                info = prepare(key, part)
                part.replace(path)
                write_info(key, url=url, downloaded=str(date.today()), sha256=digest(path), **info)
        print("OK", key, path.stat().st_size, flush=True)
        return True
    except Exception as exc:
        print("MISSING", key, exc, flush=True)
        return False


def main(offline, keys):
    for key, df in examples():
        manifest = DATA / key / "source.json"
        if processed(key).is_file() and manifest.exists():
            if digest(processed(key)) != json.loads(manifest.read_bytes())["processed_sha256"]:
                raise ValueError(f"{key}: processed SHA-256 mismatch")
            continue
        write_info(key, source="backend/l04_data.py", version=sklearn.__version__,
                   seed=42, created=str(date.today()), **save(key, df))
    if not keys:
        return
    with ThreadPoolExecutor(3) as pool:
        ready = dict(zip(keys, pool.map(lambda k: fetch(k, offline), keys)))
    if ready.get("random_features") and ready.get("titanic"):
        frames = [pd.read_csv(DATA / k / "raw" / SOURCES[k][0]) for k in ("titanic", "random_features")]
        write_info("titanic_noise", source=["titanic", "random_features"],
                   **save("titanic_noise", pd.concat(frames, axis=1)))
    if not all(ready.values()):
        raise SystemExit("Недоступны: " + ", ".join(k for k, ok in ready.items() if not ok))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--examples-only", action="store_true", help="Only generate the six offline examples")
    mode.add_argument("--datasets", nargs="+", choices=SOURCES, default=["titanic", "customers", "wine_quality"])
    args = parser.parse_args()
    main(args.offline, [] if args.examples_only else list(dict.fromkeys(args.datasets)))
