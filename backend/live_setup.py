"""Read-only detection of components available for live lectures.

Only reads directory entries and metadata under ``.venv-live/Lib/site-packages``
and checks known non-empty regular files in ``storage/live/Lxx`` (with a small
fallback to standard dataset raw files). It never imports from ``.venv-live``,
launches Python/Jupyter, writes files, or accesses the network.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

from tools import download_airline, download_coco11, download_mnist, live_assets

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-live"
REQUIREMENT_GLOBS = ("requirements-live-roll*.txt", "requirements-live-l03.txt")

# Additional files expected by backend/live_course.py, backend/live_l02.py and
# backend/live_l03.py (CATALOG covers the remaining prepared assets).
_EXTRA_FILES = {
    1: ("anscombe.csv",),
    2: ("heart.csv",),
    3: (
        "titanic.csv",
        "wine_quality_data.csv",
        "customer_segmentation.csv",
        "random_features.csv",
        "scRNAseq_CITEseq.txt",
        "rnaseq_data.tab.txt",
    ),
    8: ("airline-passengers.csv",),
    9: ("bbc.zip",),
    10: (
        "annotations/instances_val2017.json",
        "000000060855.jpg",
        "000000435206.jpg",
    ),
    13: ("boston_dataset.csv",),
}

# Only L02/L03 copy their raw dataset file directly (live_l02/live_l03).
# Assets prepared through backend.live_course._verified_raw (e.g. L09
# airline-passengers.csv) additionally require a matching manifest and SHA,
# so they are reported only when present in storage/live/Lxx.
_RAW_FALLBACK = {
    1: {"anscombe.csv": ("anscombe", "anscombe.csv")},
    2: {"heart.csv": ("heart", "heart.csv")},
}

# Read-only dataset checks use the same paths and expected metadata as the
# downloaders in tools/. Large files are only stat-ed, never loaded.
_MNIST_LECTURES = frozenset({4, 6, 11})  # L05, L07, L12
_CAL_HOUSING = "cal_housing_py3.pkz"
_AIRLINE_FILE = "airline-passengers.csv"
_COCO_PHOTO = "000000435206.jpg"
_COCO_ANNOTATION = "annotations/instances_val2017.json"
_MAX_HASH_BYTES = 1024 * 1024
_MAX_MANIFEST_BYTES = 256 * 1024


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _is_link(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except OSError:
        return None


def _read_requirement_file(path: Path, seen: set[Path], allowed: set[str]) -> None:
    try:
        resolved = path.resolve()
    except OSError:
        return
    if resolved in seen:
        return
    seen.add(resolved)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            parts = line.split(None, 1)
            if len(parts) == 2:
                nested = Path(parts[1].strip())
                if not nested.is_absolute():
                    nested = path.parent / nested
                _read_requirement_file(nested, seen, allowed)
            continue
        if line.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if match:
            allowed.add(_canonical(match.group(1)))


def requirement_names(root: Path | str | None = None) -> set[str]:
    """Return canonical names from the public live requirements whitelist."""
    base = Path(root) if root is not None else ROOT
    allowed: set[str] = set()
    seen: set[Path] = set()
    try:
        paths: list[Path] = []
        for pattern in REQUIREMENT_GLOBS:
            paths.extend(sorted(base.glob(pattern)))
        for path in paths:
            _read_requirement_file(path, seen, allowed)
    except OSError:
        pass
    return allowed


def _metadata_name(path: Path) -> str | None:
    st = _lstat(path)
    if st is None or _is_link(st) or not stat.S_ISREG(st.st_mode):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for _ in range(64):
                line = handle.readline(4096)
                if not line:
                    break
                if not line.strip():
                    break
                key, sep, value = line.partition(":")
                if sep and key.strip().lower() == "name":
                    name = value.strip()
                    return name or None
    except (OSError, UnicodeError):
        return None
    return None


def installed_packages(*, env: Path | str | None = None,
                       root: Path | str | None = None) -> list[str]:
    """Return whitelisted installed distribution names from only ENV site-packages."""
    env_path = Path(env) if env is not None else ENV
    allowed = requirement_names(root)
    if not allowed:
        return []
    site = env_path / "Lib" / "site-packages"
    found: set[str] = set()
    try:
        with os.scandir(site) as entries:
            for entry in entries:
                lower = entry.name.lower()
                try:
                    if lower.endswith(".dist-info"):
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                        metadata = Path(entry.path) / "METADATA"
                    elif lower.endswith(".egg-info"):
                        path = Path(entry.path)
                        st = _lstat(path)
                        if st is None or _is_link(st):
                            continue
                        if stat.S_ISDIR(st.st_mode):
                            metadata = path / "PKG-INFO"
                        elif stat.S_ISREG(st.st_mode):
                            metadata = path
                        else:
                            continue
                    else:
                        continue
                except OSError:
                    continue
                name = _metadata_name(metadata)
                if name:
                    canonical = _canonical(name)
                    if canonical in allowed:
                        found.add(canonical)
    except OSError:
        return []
    return sorted(found)


def _name_parts(name: str) -> tuple[str, ...] | None:
    if not isinstance(name, str) or not name or "\\" in name:
        return None
    posix = PurePosixPath(name)
    if posix.is_absolute() or not posix.parts:
        return None
    if any(part in ("", ".", "..") for part in posix.parts):
        return None
    return posix.parts


def _safe_regular_path(root: Path, parts: tuple[str, ...]) -> tuple[Path, int] | None:
    if not parts:
        return None
    current = root
    for index, part in enumerate(parts):
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            return None
        current = current / part
        st = _lstat(current)
        if st is None or _is_link(st):
            return None
        if index < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                return None
        else:
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                return None
            return current, st.st_size
    return None


def _safe_regular(root: Path, parts: tuple[str, ...]) -> bool:
    return _safe_regular_path(root, parts) is not None


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _valid_sha(value: object) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        return None
    return value.lower()


def _safe_json_object(root: Path, parts: tuple[str, ...]) -> dict | None:
    item = _safe_regular_path(root, parts)
    if item is None:
        return None
    path, size = item
    if size > _MAX_MANIFEST_BYTES:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) != size:
        return None
    try:
        payload = json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


def _sha256_matches(root: Path, parts: tuple[str, ...], expected_sha: object,
                    expected_bytes: object | None = None) -> bool:
    digest = _valid_sha(expected_sha)
    if digest is None:
        return False
    if expected_bytes is not None and not _positive_int(expected_bytes):
        return False
    item = _safe_regular_path(root, parts)
    if item is None:
        return False
    path, size = item
    if expected_bytes is not None and size != expected_bytes:
        return False
    if size > _MAX_HASH_BYTES:
        return False
    try:
        data = path.read_bytes()
    except OSError:
        return False
    if len(data) != size:
        return False
    return hashlib.sha256(data).hexdigest() == digest


def _manifest_entry(manifest: dict, raw_name: str,
                    extra_names: tuple[str, ...] = ()) -> dict | None:
    entries = manifest.get("files")
    if not isinstance(entries, list):
        return None
    names = {raw_name, f"raw/{raw_name}", *extra_names}
    for item in entries:
        if isinstance(item, dict) and item.get("name") in names:
            return item
    return None


def _mnist_available(base: Path) -> bool:
    try:
        specs = download_mnist.FILES
    except AttributeError:
        return False
    if not specs:
        return False
    for spec in specs:
        if not isinstance(spec, dict):
            return False
        name = spec.get("name")
        expected = spec.get("bytes")
        parts = _name_parts(name) if isinstance(name, str) else None
        if parts is None or not _positive_int(expected):
            return False
        item = _safe_regular_path(base, ("storage", "datasets", "mnist", "raw", *parts))
        if item is None or item[1] != expected:
            return False
    return True


def _california_available(base: Path) -> bool:
    return _safe_regular_path(
        base, ("storage", "datasets", "california_housing", "raw", _CAL_HOUSING)
    ) is not None


def _airline_available(base: Path) -> bool:
    try:
        filename = download_airline.FILENAME
        expected_bytes = download_airline.BYTES
        expected_sha = download_airline.SHA256
        mirror_url = download_airline.MIRROR_URL
        lecture_url = getattr(download_airline, "LECTURE_URL", None)
    except AttributeError:
        return False
    expected_digest = _valid_sha(expected_sha)
    if filename != _AIRLINE_FILE or expected_digest is None or not _positive_int(expected_bytes):
        return False
    manifest = _safe_json_object(base, ("storage", "datasets", "airline", "source.json"))
    if manifest is None:
        return False
    urls: list[object] = []
    for key in ("url", "lecture_url", "homepage"):
        if key in manifest:
            urls.append(manifest.get(key))
    for key in ("source_bytes", "bytes"):
        if key in manifest and manifest.get(key) != expected_bytes:
            return False
    size_confirmed = any(key in manifest for key in ("source_bytes", "bytes"))
    shas: list[object] = []
    if "sha256" in manifest:
        shas.append(manifest.get("sha256"))
    entries = manifest.get("files")
    if entries is not None:
        if not isinstance(entries, list):
            return False
        entry = _manifest_entry(manifest, filename)
        if entry is None:
            return False
        for key in ("url", "fallback_url", "lecture_url"):
            if key in entry:
                urls.append(entry.get(key))
        if "bytes" in entry:
            if not _positive_int(entry.get("bytes")) or entry.get("bytes") != expected_bytes:
                return False
            size_confirmed = True
        if "sha256" in entry:
            shas.append(entry.get("sha256"))
    if "raw" in manifest and manifest.get("raw") not in (
        filename, f"raw/{filename}",
    ):
        return False
    if "source_name" in manifest and manifest.get("source_name") != filename:
        return False
    allowed_urls = {mirror_url}
    if isinstance(lecture_url, str) and lecture_url:
        allowed_urls.add(lecture_url)
    if any(not isinstance(url, str) or url not in allowed_urls for url in urls):
        return False
    if mirror_url not in urls:
        return False
    if not size_confirmed:
        return False
    if not shas or any(_valid_sha(sha) != expected_digest for sha in shas):
        return False
    return _sha256_matches(
        base, ("storage", "datasets", "airline", "raw", filename),
        expected_digest, expected_bytes,
    )


def _coco_manifest(base: Path) -> dict | None:
    return _safe_json_object(base, ("storage", "datasets", "coco11", "source.json"))


def _coco_photo_available(base: Path) -> bool:
    try:
        expected_url = download_coco11._photo_url(435206)
        archive_url = download_coco11.ANNOTATION_ZIP_URL
        fallback_url = getattr(download_coco11, "ANNOTATION_FALLBACK_URL", None)
    except AttributeError:
        return False
    manifest = _coco_manifest(base)
    if manifest is None:
        return False
    allowed_top = {archive_url}
    if isinstance(fallback_url, str) and fallback_url:
        allowed_top.add(fallback_url)
    if "url" in manifest and manifest.get("url") not in allowed_top:
        return False
    entry = _manifest_entry(manifest, _COCO_PHOTO)
    if entry is None:
        return False
    expected_bytes = entry.get("bytes")
    expected_sha = _valid_sha(entry.get("sha256"))
    if not _positive_int(expected_bytes) or expected_bytes > _MAX_HASH_BYTES:
        return False
    if expected_sha is None or entry.get("url") != expected_url:
        return False
    return _sha256_matches(
        base, ("storage", "datasets", "coco11", "raw", _COCO_PHOTO),
        expected_sha, expected_bytes,
    )


def _coco_annotation_available(base: Path) -> bool:
    try:
        raw_rel = download_coco11.JSON_NAME
        archive_url = download_coco11.ANNOTATION_ZIP_URL
        fallback_url = getattr(download_coco11, "ANNOTATION_FALLBACK_URL", None)
    except AttributeError:
        return False
    if not isinstance(raw_rel, str):
        return False
    raw_name = raw_rel[4:] if raw_rel.startswith("raw/") else raw_rel
    if raw_name != "instances_val2017.json":
        return False
    manifest = _coco_manifest(base)
    if manifest is None:
        return False
    allowed_urls = {archive_url}
    if isinstance(fallback_url, str) and fallback_url:
        allowed_urls.add(fallback_url)
    if "url" in manifest and manifest.get("url") not in allowed_urls:
        return False
    entry = _manifest_entry(manifest, raw_name, (_COCO_ANNOTATION,))
    if entry is None:
        return False
    expected_bytes = entry.get("bytes")
    expected_sha = _valid_sha(entry.get("sha256"))
    if not _positive_int(expected_bytes) or expected_sha is None:
        return False
    if entry.get("url") not in allowed_urls:
        return False
    if "fallback_url" in entry and entry.get("fallback_url") not in allowed_urls:
        return False
    parts = ("storage", "datasets", "coco11", "raw", raw_name)
    item = _safe_regular_path(base, parts)
    if item is None or item[1] != expected_bytes:
        return False
    if expected_bytes <= _MAX_HASH_BYTES:
        return _sha256_matches(base, parts, expected_sha, expected_bytes)
    # The real annotation JSON is large: verify its declared size and source
    # metadata against download_coco11 without loading the file.
    try:
        official_bytes = download_coco11.JSON_SIZE
        official_sha = _valid_sha(download_coco11.JSON_SHA256)
    except AttributeError:
        return False
    return (
        _positive_int(official_bytes)
        and expected_bytes == official_bytes
        and expected_sha == official_sha
    )


# For L11 the small photo is hashed (with a size cap); the large annotation
# JSON is only stat-ed after checking the manifest entry.


def expected_files(index: int) -> list[str]:
    """Return known file names for lecture index (0-based) without touching disk."""
    lecture = f"L{index + 1:02d}"
    names: set[str] = set()
    try:
        resources = getattr(live_assets, "CATALOG", {}).get(lecture, {})
        for resource in resources.values():
            name = getattr(resource, "dest_name", None)
            if isinstance(name, str) and name:
                names.add(name)
    except Exception:
        pass
    names.update(_EXTRA_FILES.get(index, ()))
    return sorted(names)


def available_files(index: int, *, root: Path | str | None = None) -> list[str]:
    """Return known non-empty regular files present for the lecture."""
    base = Path(root) if root is not None else ROOT
    lecture = f"L{index + 1:02d}"
    found: set[str] = set()
    for name in expected_files(index):
        parts = _name_parts(name)
        if parts is None:
            continue
        direct = ("storage", "live", lecture, *parts)
        if _safe_regular(base, direct):
            found.add(name)
            continue
        if _lstat(base.joinpath(*direct)) is not None:
            continue
        fallback = _RAW_FALLBACK.get(index, {}).get(name)
        if fallback:
            dataset, raw_name = fallback
            raw_parts = _name_parts(raw_name)
            if raw_parts is not None and _safe_regular(
                base, ("storage", "datasets", dataset, "raw", *raw_parts)
            ):
                found.add(name)
        if index == 8 and name == _AIRLINE_FILE:
            if _airline_available(base):
                found.add(name)
        elif index == 10 and name == _COCO_PHOTO:
            if _coco_photo_available(base):
                found.add(name)
        elif index == 10 and name == _COCO_ANNOTATION:
            if _coco_annotation_available(base):
                found.add(name)
    if index in _MNIST_LECTURES and _mnist_available(base):
        found.add("MNIST")
    if index == 2 and _california_available(base):
        found.add(_CAL_HOUSING)
    return sorted(found)


def lecture_setup(index: int, *, root: Path | str | None = None,
                  env: Path | str | None = None,
                  repo_root: Path | str | None = None) -> dict[str, list[str]]:
    """Return ``{"packages": [...], "files": [...]}`` for one lecture (read-only)."""
    if not isinstance(index, int) or not 0 <= index < 15:
        return {"packages": [], "files": []}
    try:
        packages = installed_packages(env=env, root=repo_root)
    except Exception:
        packages = []
    try:
        files = available_files(index, root=root)
    except Exception:
        files = []
    return {"packages": packages, "files": files}
