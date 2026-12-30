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
ANIMATIONS = ROOT / "course-reserve" / "animations"
MOMENTUM_URL = "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.3/L07/problem_of_big_momentum_value.gif"
MOMENTUM_SRC = "/api/momentum?demo=momentum"
MOMENTUM_INFO = {
    "source": "ML Studio: frontend/src/Momentum.tsx",
    "reference": "https://distill.pub/2017/momentum/",
    "adapted": True,
}
MOMENTUM_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="220" viewBox="0 0 640 220">'
    '<rect width="640" height="220" fill="#f5f8fc"/>'
    '<rect x="28" y="30" width="584" height="160" rx="16" fill="#ffffff" stroke="#dce5f0" stroke-width="2"/>'
    '<text x="52" y="88" font-family="Arial, sans-serif" font-size="26" font-weight="700" fill="#1f2a44">'
    'Интерактивная демонстрация Momentum</text>'
    '<text x="52" y="126" font-family="Arial, sans-serif" font-size="18" fill="#5d6b82">'
    'Открывается в интерфейсе ML Studio; отдельный кадр не требуется.</text>'
    '<text x="52" y="158" font-family="Arial, sans-serif" font-size="15" fill="#2457a6">'
    'Собственная интерактивная реализация ML Studio</text>'
    '</svg>'
).encode("utf-8")
# URL -> (relative path, sha256, bytes, canonical lecture, public metadata)
RESERVE_ANIMATIONS = {
    "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L09/character_by_character_generation_example.gif":
        ("L09/character_by_character_generation_example.gif",
         "72a08650a4365fdb319a76a578c24834b684531afb124a049df1cd5cc299f092", 150418, "L09",
         {"source": "ML Studio: самостоятельная учебная анимация",
          "reference": "https://karpathy.github.io/2015/05/21/rnn-effectiveness/", "adapted": True}),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/interpolation_1d.gif":
        ("L11/interpolation_1d.gif",
         "c65f5d47dc06b02f6b131b842986d8e0c26ef9b0dbef531cf1550f51b394c706", 141737, "L11",
         {"source": "ML Studio: tools/restore_animations.py",
          "reference": "https://en.wikipedia.org/wiki/Bilinear_interpolation", "adapted": True}),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/interpolation_2d.gif":
        ("L11/interpolation_2d.gif",
         "351d9c21f842705a61e424e01423a1da6163ff2cbfd5079d07f10bbdc8f2a058", 164309, "L11",
         {"source": "ML Studio: tools/restore_animations.py",
          "reference": "https://en.wikipedia.org/wiki/Bilinear_interpolation", "adapted": True}),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/bicubic.gif":
        ("L11/bicubic.gif",
         "296f85cdb6507c829176220f77bd7dce375837166806d02caa3366bde873cb76", 190809, "L11",
         {"source": "ML Studio: tools/restore_animations.py",
          "reference": "https://en.wikipedia.org/wiki/Bicubic_interpolation", "adapted": True}),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L11/out/naive_way_object_detection_multiple_object.gif":
        ("L11/naive_way_object_detection_multiple_object.gif",
         "a13d28c30b87f49c696671aff3a03ab3310708117fe5e411ffa412401de9229e", 191194, "L11",
         {"source": "ML Studio: tools/import_course.py#sliding_window", "adapted": True}),
    "https://edunet.kea.su/repo/EduNet-content/dev-2.4/L12/out/sigma_decreasing_progress.gif":
        ("L12/sigma_decreasing_progress.gif",
         "2317d5f7a7372335004668eb8d474e65157a24fa3277751b9a5e9fc2c2980de8", 211984, "L12",
         {"source": "ML Studio: tools/restore_animations.py", "adapted": True}),
    "https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L13/gan_training_process.gif":
        ("L13/gan_training_process.gif",
         "b7c2cfad83a68370dd072113f5e9813d0f632bc2f6cd3c821bf89e1b076b67a8", 673401, "L13",
         {"source": "ML Studio: tools/restore_animations.py",
          "reference": "https://colab.research.google.com/drive/1nFYebZOhK4hLlG95-0PBwlfbJbi-3965", "adapted": True}),
}
RESERVE_ANIMATION_NAMES = {
    (lecture, Path(relative).name): (relative, digest, size, lecture, info)
    for relative, digest, size, lecture, info in RESERVE_ANIMATIONS.values()
}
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


def _verified_animation(relative, expected, size):
    path = ANIMATIONS / relative
    try:
        if path.is_symlink() or not path.is_file():
            return None
        blob = path.read_bytes()
    except OSError:
        return None
    if len(blob) != size or hashlib.sha256(blob).hexdigest() != expected:
        return None
    if not blob.startswith((b"GIF87a", b"GIF89a")):
        return None
    return blob


def reserve_animation(url):
    entry = RESERVE_ANIMATIONS.get(url)
    if entry is None:
        return None
    relative, expected, size, lecture, info = entry
    path = ANIMATIONS / relative
    if _verified_animation(relative, expected, size) is None:
        return None
    return path, expected, lecture, dict(info)


def reserve_animation_bytes(lecture, name):
    entry = RESERVE_ANIMATION_NAMES.get((lecture, name))
    if entry is None:
        return None
    relative, expected, size, _, _ = entry
    return _verified_animation(relative, expected, size)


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
    info = dict((sources() if log is None else log).get(url, {}))
    if url == MOMENTUM_URL:
        info = {**MOMENTUM_INFO, **info}
    override = supplied_gif(lecture, Path(url).stem + ".gif")
    path = CACHE / filename(url)
    if override:
        return dict(src=f"/api/animations/{lecture}/{quote(override.name)}?v={override.stat().st_mtime_ns}",
                    kind="override", file=override, format="GIF", info=info)
    if path.is_file():
        return dict(src=f"/api/illustrations/{path.name}?v={path.stat().st_mtime_ns}",
                    kind="cache", file=path, format=image_format(path), info=info)
    if path.suffix == ".gif" and path.with_suffix(".png").is_file():
        momentum = url == MOMENTUM_URL
        mode = "demo=momentum" if momentum else "frame=pdf"
        return dict(src=f"/api/illustrations/{path.stem}.png?{mode}", kind="momentum" if momentum else "frame",
                    file=path.with_suffix(".png"), format="Интерактив" if momentum else "PNG", info=info)
    if url == MOMENTUM_URL:
        return dict(src=MOMENTUM_SRC, kind="momentum", file=None, format="Интерактив", info=info)
    reserved = reserve_animation(url)
    if reserved:
        file, digest, canonical_lecture, meta = reserved
        merged = {**info, **meta}
        return dict(src=f"/api/animations/reserve/{canonical_lecture}/{quote(file.name)}?v={digest[:16]}",
                    kind="reserve_animation", file=file, format="GIF", info=merged)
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
