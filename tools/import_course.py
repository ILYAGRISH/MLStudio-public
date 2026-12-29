"""Import the reviewed MSU printouts: python -m tools.import_course."""
import hashlib
import io
import json
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from backend.course_credits import lecture_pdf
from backend.course_images import CACHE, IMAGE, MANIFEST, ROOT, filename

# SHA-256 prefix of PDF + ipynb, then zero-based positions to omit in the
# notebook and PDF respectively. Count cell outputs too, to keep positions
# aligned. These offsets are only valid for the reviewed pair of documents.
PAIRS = {
    1: ("998fbb0fb27b792a", [20, 25], [22, 23, 24, 25, 26, 27, 28, 32]),
    2: ("6a079c9c66b922ff", [32], []),
    3: ("5ed097c3d6d83b43", [], [92, 98]),
    4: ("f5470c2364b9eb65", [108, 109], []),
    5: ("83fbd071556217d8", [], []),
    6: ("3f34e69f72fddb49", [8, 39], []),
    7: ("1e64ac6b8d847c6a", [43, 61], []),
    8: ("e403ff50ab936f6f", [], []),
    9: ("70e61cfb18715f09", [27, 28, 29, 31], []),
    10: ("6031fd808d67d40c", [32], []),
    11: ("035ca48cd51ce278", [62], []),
    12: ("42c51495bf37f724", [], [26]),
    13: ("50c1b2f94774a968", [], [60]),
    14: ("f269e8979dd1a067", [], [12, 18, 19, 28, 30, 37, 40, 47, 48, 49, 50, 54]),
    15: ("15d9feb2c187c052", [], [3, 6, 8, 24, 25, 26, 27, 67]),
}

# Sources cited in the notebooks where printouts omit the animation.
ANIMATIONS = {
    "gangnam.gif": "https://bair.berkeley.edu/static/blog/sfv/gangnam.gif",
    "alpha.gif": "https://storage.googleapis.com/gdm-deepmind-com-prod-public/media/original_images/62277caa7b7ddd67e5c7a0ad_Fig202.gif",
    "loss_landscape_with_regularization.gif": "https://people.eecs.berkeley.edu/~jrs/189/ridgelassoItayEvron.gif",
    "gpt3.gif": "https://jalammar.github.io/images/gpt3/08-gpt3-tokens-transformer-blocks.gif",
}


def sliding_window():
    """Original teaching example for the missing L11 sliding-window GIF."""
    font = ImageFont.truetype("arial.ttf", 23)
    bold = ImageFont.truetype("arialbd.ttf", 24)
    base = Image.new("RGB", (900, 390), "white")
    draw = ImageDraw.Draw(base)
    draw.text((24, 15), "Скользящее окно", fill="#23243e", font=bold)
    draw.text((595, 15), "Фрагмент", fill="#23243e", font=bold)
    draw.rounded_rectangle((24, 65, 524, 365), 10, fill="#eef2fa")
    shapes = {(150, 100): "Круг", (400, 150): "Квадрат", (250, 250): "Круг"}
    for (x, y), label in shapes.items():
        box = (24+x-33, 65+y-33, 24+x+33, 65+y+33)
        if label == "Круг":
            draw.ellipse(box, fill="#069a92")
        else:
            draw.rectangle(box, fill="#f19842")
    frames = []
    for y in range(50, 251, 50):
        for x in range(50, 451, 50):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            window = (24+x-50, 65+y-50, 24+x+50, 65+y+50)
            frame.paste(base.crop(window).resize((200, 200)), (595, 65))
            draw.rectangle(window, outline="#6045d4", width=4)
            draw.rectangle((595, 65, 795, 265), outline="#6045d4", width=4)
            label = shapes.get((x, y), "Фон")
            draw.text((595, 286), f"Класс: {label.lower()}", fill="#23243e", font=bold)
            draw.text((595, 330), "Пример ML Studio", fill="#61647b", font=font)
            frames.append(frame)
    output = io.BytesIO()
    frames[0].save(output, "GIF", save_all=True, append_images=frames[1:], loop=0,
                   duration=[950 if (50 + k % 9 * 50, 50 + k // 9 * 50) in shapes else 230
                             for k in range(len(frames))])
    return output.getvalue()


def notebook_images(cells):
    for cell in cells:
        yield from IMAGE.findall("".join(cell["source"]))
        for output in cell.get("outputs", []):
            if {"image/png", "image/jpeg"} & output.get("data", {}).keys():
                yield None


def figures(doc):
    for page in doc:
        for info in page.get_image_info(xrefs=True):
            box = pymupdf.Rect(info["bbox"])
            if min(info["width"], info["height"]) >= 48 and box.width >= 40 and box.height >= 18:
                yield page.number + 1, info["xref"]


def extract(doc, ref):
    data = doc.extract_image(ref)
    image = Image.open(io.BytesIO(data["image"])).convert("RGB")
    if data["smask"]:
        mask = doc.extract_image(data["smask"])
        alpha = Image.open(io.BytesIO(mask["image"])).convert("L").resize(image.size)
        image = Image.composite(image, Image.new("RGB", image.size, "white"), alpha)
    return image


def write(log, url, target, blob, **metadata):
    with Image.open(io.BytesIO(blob)) as image:
        image.verify()
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(target)
    log[url] = dict(file=target.name, sha256=hashlib.sha256(blob).hexdigest(), **metadata)


def import_lesson(i, log):
    digest, skip_cells, skip_pdf = PAIRS[i]
    notebook = next((ROOT.parent / "MSU").glob(f"L{i:02}*.ipynb"))
    path = lecture_pdf(notebook)
    if not path or not hashlib.sha256(path.read_bytes() + notebook.read_bytes()).hexdigest().startswith(digest):
        raise ValueError(f"L{i:02}: изменились исходники, нужно заново сверить рисунки")
    items = list(notebook_images(json.loads(notebook.read_bytes())["cells"]))
    with pymupdf.open(path) as doc:
        pics = list(figures(doc))
        remaining = [n for n in range(len(pics)) if n not in skip_pdf]
        matches = dict(zip((n for n in range(len(items)) if n not in skip_cells), remaining, strict=True))
        for n, url in enumerate(items):
            if not url:
                continue
            target = CACHE / filename(url)
            previous = log.get(url, {})
            if target.exists() and (target.suffix == ".gif" or not previous.get("source", "").startswith("https://raw.githubusercontent.com/")):
                continue
            if target.suffix == ".gif" and n not in matches:
                if Path(url).name in ANIMATIONS:
                    src = ANIMATIONS[Path(url).name]
                    cached = Path(tempfile.gettempdir()) / "opencode" / "msu-figures" / Path(src).name
                    if cached.exists():
                        blob = cached.read_bytes()
                    else:
                        with urlopen(src, timeout=45) as response:
                            blob = response.read()
                    write(log, url, target, blob, source=src)
                elif i == 11:
                    write(log, url, target, sliding_window(), source="ML Studio: tools/import_course.py#sliding_window")
                continue
            if n not in matches:
                continue
            b = matches[n]
            page, ref = pics[b]
            # Keep higher-resolution originals for the rasterized L14 printout.
            if i == 14 and target.exists():
                continue
            image = extract(doc, ref)
            meta = dict(source=path.name, page=page, xref=ref)
            if i == 14 and b == 39:
                tail = extract(doc, pics[40][1])
                joined = Image.new("RGB", (image.width, image.height + tail.height))
                joined.paste(image)
                joined.paste(tail, (0, image.height))
                image = joined
                meta.update(continued_on=page + 1, continued_xref=pics[40][1])
            if target.suffix == ".gif":
                target = target.with_suffix(".png")
                meta["static_frame"] = True
            out = io.BytesIO()
            image.save(out, Image.registered_extensions()[target.suffix], quality=95)
            write(log, url, target, out.getvalue(), **meta)
    return {u for u in items if u}


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    log = json.loads(MANIFEST.read_bytes()) if MANIFEST.exists() else {}
    urls = set()
    for number in PAIRS:
        urls.update(import_lesson(number, log))
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf8")
        tmp.replace(MANIFEST)
    missing = [u for u in urls if u not in log or not (CACHE / log[u]["file"]).is_file()]
    print(f"Локально: {len(urls) - len(missing)} из {len(urls)}", missing)
    print(Counter("frame" if item.get("static_frame") else "pdf" if item.get("page") else "other"
                  for item in log.values()))
