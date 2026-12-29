"""Read-only inventory of the course files, using the reader's route indices."""
from .course_credits import PROGRAMME, lecture_pdf
from .material_datasets import dataset_records
from .material_images import image_records


def document_records(lectures, notebooks):
    records = []
    known = set()
    for index, (lesson, path) in enumerate(zip(lectures, notebooks, strict=True)):
        number = int(path.name[1:3])
        known.add(number)
        links = ([dict(label="Страница лекции", href=lesson["original"])]
                 if lesson.get("original") else [])
        title = f"L{number:02} · {lesson['title']}"
        pdf = lecture_pdf(path)
        version = lesson.get("pdf")
        for kind, file, href, note in (
            ("notebook", path, f"#course/{index}/0", lesson.get("lecturer", {}).get("name", "")),
            ("pdf", pdf, f"/api/course/{index}/pdf", f"Версия {version}" if version and version != "PDF" else ""),
        ):
            local = bool(file and file.is_file())
            records.append(dict(
                kind=kind, title=title, local=local, format="IPYNB" if kind == "notebook" else "PDF",
                note=" · ".join(filter(None, [note, file.name if local else "Файл не найден"])),
                adapted=False, links=links,
                locations=[dict(lecture=index, chapter=0 if kind == "notebook" else None,
                                href=href if local else "")],
            ))
    for number in sorted(PROGRAMME.keys() - known):
        records.append(dict(
            kind="notebook", title=f"L{number:02} · Лекция отсутствует в каталоге", local=False,
            format="IPYNB", note="Проверьте папку MSU и перезапустите сервер.", adapted=False,
            locations=[], links=[dict(label="Страница лекции", href=f"https://msu.ai/{PROGRAMME[number][1]}")],
        ))
    return records


def inventory(lectures, notebooks, notebook, datasets):
    def available(index):
        return notebook(index) if notebooks[index].is_file() else []

    return [
        *document_records(lectures, notebooks),
        *dataset_records(datasets),
        *image_records(lectures, available),
    ]
