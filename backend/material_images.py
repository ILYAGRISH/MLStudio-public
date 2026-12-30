"""Read-only registry of illustrations visible in the course reader."""
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import course_images

IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp", "image/svg+xml")


def title(url):
    stem = Path(unquote(urlparse(url).path)).stem
    words = re.sub(r"[_-]+", " ", stem).strip()
    return words[:1].upper() + words[1:]


def links(url, info):
    result = []
    seen = set()
    for label, href in (("Публикация", info.get("reference")),
                        ("Оригинал", url),
                        ("Загрузка", info.get("source"))):
        if not isinstance(href, str) or not href.startswith(("https://", "http://")) or href in seen:
            continue
        seen.add(href)
        result.append(dict(label=label, href=href))
    return result


def note(resolved, info):
    if not resolved:
        return "Локальная копия не найдена"
    page = info.get("page")
    kind = resolved["kind"]
    if kind == "override":
        return "Пользовательская замена GIF" + (f" · PDF, с. {page}" if page else "")
    if kind == "momentum":
        frame = f" · кадр из PDF, с. {page}" if resolved.get("file") and page else ""
        return "Интерактивная демонстрация ML Studio" + frame
    if kind == "reserve_animation":
        return "Собственная анимация ML Studio · локальный резерв (не авторский GIF)"
    if kind == "frame":
        return "Кадр из PDF" + (f", с. {page}" if page else "")
    return f"PDF, с. {page}" if page else ""


def record(url, occurrences):
    log = course_images.sources()
    info = log.get(url, {})
    resolved = next((item for index in dict.fromkeys(location["lecture"] for location in occurrences)
                     if (item := course_images.resolve(url, f"L{index + 1:02d}", log))), None)
    if resolved:
        info = resolved.get("info") or info
        local, fmt = True, resolved["format"]
        adapted = bool(info.get("adapted")) and resolved["kind"] != "override"
    else:
        local, fmt, adapted = False, course_images.image_format(urlparse(url).path), False
    return dict(kind="image", title=title(url), local=local, format=fmt, note=note(resolved, info),
                adapted=adapted, locations=occurrences, links=links(url, info))


def image_records(lectures, notebook):
    uses = {}
    for index, lesson in enumerate(lectures):
        cells = notebook(index)
        chapters = lesson.get("chapters", [])
        for chapter, section in enumerate(chapters):
            end = chapters[chapter + 1]["start"] if chapter + 1 < len(chapters) else len(cells)
            number = 0
            for cell in cells[section["start"]:end]:
                if cell.get("cell_type") == "markdown":
                    for match in course_images.IMAGE.finditer("".join(cell.get("source", []))):
                        number += 1
                        uses.setdefault(match.group(1), []).append(
                            dict(lecture=index, chapter=chapter, href=f"#course/{index}/{chapter}/{number}"))
                else:
                    number += sum(any(mime in output.get("data", {}) for mime in IMAGE_TYPES)
                                  for output in cell.get("outputs", []))
    return [record(url, occurrences) for url, occurrences in uses.items()]
