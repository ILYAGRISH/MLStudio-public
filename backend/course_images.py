"""Cache the course illustrations without modifying the original notebooks."""
import hashlib
import json
import re
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "storage" / "course" / "images"
GIF_DIR = ROOT.parent / "MSU" / "GIF"
RESERVE = ROOT / "course-reserve" / "examples"
MANIFEST = CACHE.parent / "sources.json"
RESERVE_IMAGES = {
    "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L02/out/learning_rate_optimal_value.png":
        ("L02/learning_rate_optimal_value.png",
         "567162cf19dd3d87e4e4f7b96a5d2556e03d8fd3b4daddac41acfd9244fd93ac"),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.3/L06/out/lenet_architecture.png":
        ("L06/lenet_architecture.png",
         "85b1ce60ee98039a22bef6e21ce7b07c461305ebff5c9602ad3761d4f08437f8"),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/semantic_mask2.png":
        ("L11/semantic_mask2.png",
         "61306ccc6c04a37209a5584343cdfc4d03800fe269e3efa97bf11d2f79d03b59"),
}
RESERVE_NAMES = {Path(path).name: (path, digest) for path, digest in RESERVE_IMAGES.values()}
BEALE = "https://storage.ghost.io/c/bd/89/bd89d480-b8e0-47e6-8bae-dcb0d061b8d7/content/images/2016/09/contours_evaluation_optimizers.gif"
RADFORD = "https://imgur.com/a/visualizing-optimization-algos-Hqolp"
IMAGE = re.compile(r"""<img\b[^>]*?\bsrc\s*=\s*["'](https://edunet\.kea\.su/repo/[\w./-]+|"""
                   + re.escape(BEALE) + r""")["']""", re.I)
REVISION = "61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db"
RENAMED = {
    "accelerometer_solution_nn.png": "accelerometr_solution_nn.png",
    "classification.png": "classification_task.png",
    "regression.png": "regression_task.png",
    "clustering.png": "clustering_task.png",
    "conf_matrix.png": "confmatrix.png",
}
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".gif": "GIF", ".webp": "WEBP", ".svg": "SVG"}


def image_format(path):
    return FORMATS.get(Path(path).suffix.lower(), Path(path).suffix.lstrip(".").upper() or "Изображение")


def filename(url):
    return hashlib.sha256(url.encode()).hexdigest() + Path(url).suffix.lower()


def reserve_bytes(name):
    entry = RESERVE_NAMES.get(name)
    if entry is None:
        return None
    relative, expected = entry
    path = RESERVE / relative
    try:
        if path.is_symlink() or not path.is_file():
            return None
        blob = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(blob).hexdigest() != expected:
        return None
    return blob


def reserve_image(url):
    entry = RESERVE_IMAGES.get(url)
    if entry is None:
        return None
    relative, expected = entry
    name = Path(relative).name
    return (RESERVE / relative, expected) if reserve_bytes(name) is not None else None


def supplied_gif(lecture, name):
    if not re.fullmatch(r"L\d{2}", lecture) or not re.fullmatch(r"[\w.-]+\.gif", name, re.I):
        return None
    path = GIF_DIR / lecture / name
    try:
        with path.open("rb") as stream:
            if stream.read(6) in (b"GIF87a", b"GIF89a"):
                return path
    except OSError:
        pass
    return None


@lru_cache(maxsize=1)
def _sources(modified):
    return json.loads(MANIFEST.read_bytes()) if modified else {}


def sources():
    return _sources(MANIFEST.stat().st_mtime_ns if MANIFEST.exists() else 0)


def supplement(cells):
    if not (CACHE / filename(BEALE)).is_file():
        return
    for cell in cells:
        if "methods_with_momentum_in_saddle_point.gif" in "".join(cell["source"]):
            cell["source"] = ["".join(cell["source"]), f"""

### Дополнение ML Studio · Функция Била

Что происходит, когда начальный градиент очень велик? Проследите за траекториями Momentum и Adagrad в первые несколько шагов и сравните их с RMSProp.

<center><img src="{BEALE}" width="520" alt="Сравнение оптимизаторов на функции Била"></center>

[Alec Radford · Visualizing Optimization Algos]({RADFORD})
"""]
            break


def resolve(url, lecture, log=None):
    info = (sources() if log is None else log).get(url, {})
    override = supplied_gif(lecture, Path(url).stem + ".gif")
    path = CACHE / filename(url)
    if override:
        return dict(src=f"/api/animations/{lecture}/{quote(override.name)}?v={override.stat().st_mtime_ns}",
                    kind="override", file=override, format="GIF", info=info)
    if path.is_file():
        return dict(src=f"/api/illustrations/{path.name}?v={path.stat().st_mtime_ns}",
                    kind="cache", file=path, format=image_format(path), info=info)
    if path.suffix == ".gif" and path.with_suffix(".png").is_file():
        momentum = Path(url).name == "problem_of_big_momentum_value.gif"
        mode = "demo=momentum" if momentum else "frame=pdf"
        return dict(src=f"/api/illustrations/{path.stem}.png?{mode}", kind="momentum" if momentum else "frame",
                    file=path.with_suffix(".png"), format="Интерактив" if momentum else "PNG", info=info)
    reserved = reserve_image(url)
    if reserved:
        file, digest = reserved
        return dict(src=f"/api/illustrations/reserve/{quote(file.name)}?v={digest[:16]}",
                    kind="reserve", file=file, format="PNG", info=info)
    return None


def localize(source, lecture, links=None):
    log = sources()

    def replace(match):
        url = match[1]
        resolved = resolve(url, lecture, log)
        if not resolved:
            return match[0]
        info = resolved["info"]
        src = resolved["src"]
        if links is not None:
            reference = info.get("reference") or info.get("source", "")
            if not reference.startswith(("https://", "http://")):
                reference = None if info.get("page") else url
            links[src] = dict(href=reference, page=info.get("page"),
                              adapted=bool(info.get("adapted")) and resolved["kind"] != "override")
        return match[0].replace(url, src)
    return IMAGE.sub(replace, source)


def download(mirrors=False):
    urls = sorted({url for path in (ROOT.parent / "MSU").glob("L*.ipynb")
                   for cell in json.loads(path.read_text(encoding="utf8"))["cells"]
                   if cell["cell_type"] == "markdown"
                   for url in IMAGE.findall("".join(cell["source"]))})
    CACHE.mkdir(parents=True, exist_ok=True)
    log = json.loads(MANIFEST.read_text(encoding="utf8")) if MANIFEST.exists() else {}
    paths = set()
    if mirrors:
        with urlopen(f"https://api.github.com/repos/EPC-MSU/EduNet-content/git/trees/{REVISION}?recursive=1",
                     timeout=20) as response:
            paths = {row["path"] for row in json.load(response)["tree"] if "/out/" in row["path"]}

    def fetch(url):
        target = CACHE / filename(url)
        if target.exists():
            return
        src = url
        if mirrors:
            path = url.split("/", 6)[-1].replace("//", "/")
            if path.startswith("L01/out/"):
                path = "L01/out/" + RENAMED.get(Path(path).name, Path(path).name)
            if path not in paths:
                matches = [p for p in paths if p.endswith("/" + Path(path).name)]
                if len(matches) != 1 or "EduNet-web_dependencies" in url:
                    return
                path = matches[0]
            src = f"https://raw.githubusercontent.com/EPC-MSU/EduNet-content/{REVISION}/{quote(path)}"
        try:
            with urlopen(src, timeout=15) as response:
                blob = response.read(40 * 1024**2 + 1)
            if len(blob) > 40 * 1024**2 or not (blob.startswith((b"\x89PNG\r\n", b"GIF8", b"\xff\xd8\xff"))
                                                or blob[8:12] == b"WEBP"):
                raise ValueError("неизвестный формат")
            target.write_bytes(blob)
            return dict(source=src, file=target.name, sha256=hashlib.sha256(blob).hexdigest())
        except (OSError, ValueError) as error:
            print(src, error, flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for url, info in zip(urls, pool.map(fetch, urls)):
            if info:
                log[url] = info
    MANIFEST.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Локально: {sum((CACHE / log.get(u, {}).get('file', filename(u))).is_file() for u in urls)} из {len(urls)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", action="store_true", help="Использовать репозиторий EPC-MSU")
    download(parser.parse_args().mirror)
