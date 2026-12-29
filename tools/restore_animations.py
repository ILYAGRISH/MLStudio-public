"""Restore the reviewed course animations and retain PDF fallback provenance."""
import io
import html
import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from backend.course_images import CACHE, MANIFEST, RADFORD, BEALE, IMAGE, ROOT, filename
from tools import animate_figures
from tools.import_course import write

WORK = Path(tempfile.gettempdir()) / "opencode" / "msu-figures"
CVAE = "https://habr.com/ru/articles/331664/"
INTERPOLATION = "https://en.wikipedia.org/wiki/Bilinear_interpolation"
REFERENCES = {
    "gangnam.gif": "https://bair.berkeley.edu/blog/2018/10/09/sfv/",
    "alpha.gif": "https://deepmind.google/discover/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/",
    "loss_landscape_with_regularization.gif": "https://people.eecs.berkeley.edu/~jrs/189/",
    "problem_of_big_momentum_value.gif": "https://distill.pub/2017/momentum/",
    "methods_without_adaptive_learning_rate.gif": RADFORD,
    "methods_with_momentum_in_saddle_point.gif": RADFORD,
    Path(BEALE).name: RADFORD,
    "lookup_table.gif": "https://lena-voita.github.io/nlp_course/word_embeddings.html",
    "character_by_character_generation_example.gif": "https://karpathy.github.io/2015/05/21/rnn-effectiveness/",
    "encoder_self_attention.gif": "https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html",
    "gpt3.gif": "https://jalammar.github.io/how-gpt3-works-visualizations-animations/",
    "interpolation_1d.gif": INTERPOLATION,
    "interpolation_2d.gif": INTERPOLATION,
    "bicubic.gif": "https://en.wikipedia.org/wiki/Bicubic_interpolation",
    "gen_cvae_7.gif": CVAE,
    "lat_cvae_7.gif": CVAE,
    "gan_training_process.gif": "https://colab.research.google.com/drive/1nFYebZOhK4hLlG95-0PBwlfbJbi-3965",
    "mountain-car-v0.gif": "https://gymnasium.farama.org/environments/classic_control/mountain_car/",
    "q_learning.gif": "https://habr.com/ru/articles/443240/",
    "cart_pole.gif": "https://gymnasium.farama.org/environments/classic_control/cart_pole/",
}
FILES = {
    "methods_without_adaptive_learning_rate.gif": BEALE.replace("contours_evaluation", "saddle_point_evaluation"),
    "methods_with_momentum_in_saddle_point.gif": (
        "https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEi9JzBXNfW9sm4yKCyV_MhyfOJiwqwocsPOpnY8i_pLy0AcN0rcz9LTn6Wp3-UG4CQYM_vU1CxKfqdKdS9KkZmc0AWu1gJxiCfYfd3DZRpz5Btx8q25Qs9I9PJFnEpxsHMUNdqH/s1600/Saddle+Point+-+Imgur.gif"
    ),
    Path(BEALE).name: BEALE,
    "lookup_table.gif": "https://lena-voita.github.io/resources/lectures/word_emb/lookup_table.gif",
    "character_by_character_generation_example.gif": "https://karpathy.github.io/assets/rnn/charseq.jpeg",
    "encoder_self_attention.gif": "https://lena-voita.github.io/resources/lectures/seq2seq/transformer/encoder_self_attention.mp4",
    "gen_cvae_7.gif": "https://habrastorage.org/web/fde/44c/174/fde44c1743f64d82bd8c7b912ae5495e.gif",
    "lat_cvae_7.gif": "https://habrastorage.org/web/6d4/7b6/dba/6d47b6dba1264a688915f4aef0997be2.gif",
    "mountain-car-v0.gif": "https://gymnasium.farama.org/_images/mountain_car.gif",
    "q_learning.gif": "https://habrastorage.org/webt/mj/q0/sh/mjq0shtkn3u37zlhdpptbh2oppe.gif",
    "cart_pole.gif": "https://gymnasium.farama.org/_images/cart_pole.gif",
}


def render(name):
    if name == "sigma_decreasing_progress.gif":
        return animate_figures.sigma()
    if name in ("interpolation_1d.gif", "interpolation_2d.gif", "bicubic.gif"):
        return animate_figures.interpolation(name)
    if name == "gan_training_process.gif":
        from tools.animate_gan import train
        if not (WORK / name).exists():
            (WORK / name).write_bytes(train())
        return (WORK / name).read_bytes()
    src = FILES[name]
    raw = WORK / Path(src).name
    if not raw.exists():
        with urlopen(src, timeout=35) as response:
            raw.write_bytes(response.read())
    if raw.suffix == ".jpeg":
        return animate_figures.characters(raw.read_bytes())
    if raw.suffix == ".mp4":
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", raw, "-filter_complex",
                        "fps=12,scale=850:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer",
                        "-loop", "0", WORK / name], check=True)
        return (WORK / name).read_bytes()
    return raw.read_bytes()


def cited_pages():
    """Link unambiguous image captions; leave multi-image cells to manual review."""
    caption = re.compile(r'''(?:Source|Источник)\s*:\s*<a\s+href\s*=\s*["'](https?://[^"']+)''', re.I)
    for path in sorted((ROOT.parent / "MSU").glob("L*.ipynb")):
        for cell in json.loads(path.read_bytes())["cells"]:
            text = "".join(cell["source"])
            images, urls = IMAGE.findall(text), caption.findall(text)
            if len(images) == len(urls) == 1:
                yield images[0], html.unescape(urls[0]).strip()


def restore():
    WORK.mkdir(exist_ok=True, parents=True)
    log = json.loads(MANIFEST.read_bytes())
    for url, page in cited_pages():
        if url in log:
            log[url].setdefault("reference", page)
    log.setdefault(BEALE, {})
    for url, info in log.items():
        name = Path(url).name
        if name in REFERENCES:
            info["reference"] = REFERENCES[name]
        if name == "problem_of_big_momentum_value.gif":
            info["interactive"] = "frontend/src/Momentum.tsx"
            continue
        if name == "naive_way_object_detection_multiple_object.gif":
            info.update(adapted=True, page=38)
        target = CACHE / filename(url)
        if target.exists() and info.get("file") == target.name:
            continue
        if not info.get("static_frame") and url != BEALE:
            continue
        blob = render(name)
        with Image.open(io.BytesIO(blob)) as image:
            if image.format != "GIF" or image.n_frames < 2:
                raise ValueError(name)
            print(name, image.n_frames, flush=True)
        meta = dict(source=FILES.get(name, "ML Studio: tools/restore_animations.py"),
                    adapted=not FILES.get(name, "").endswith((".gif", ".mp4")))
        if info.get("page"):
            meta.update(page=info["page"], printout=info.copy())
        if name in REFERENCES:
            meta.update(reference=REFERENCES[name])
        write(log, url, target, blob, **meta)
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(MANIFEST)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(MANIFEST)


if __name__ == "__main__":
    restore()
