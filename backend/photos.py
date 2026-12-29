"""L11: локальные примеры COCO и применение Mask R-CNN без обучения."""
import json
import subprocess
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from tools.download_coco11 import (DATASET_DIR, JSON_NAME, PHOTO_FILES, ROOT, SAMPLES,
                                   WEIGHTS, WEIGHTS_SHA256)
from . import neural

router = APIRouter(prefix="/api/l11")
TITLES = {448263: "Бейсбол", 60855: "Фрукты", 435206: "Берег"}
MAX_BYTES = 10 * 1024 * 1024
CACHE = DATASET_DIR / "predictions"


def sample_path(sample):
    if sample not in SAMPLES:
        raise HTTPException(404, "Такого примера COCO нет.")
    return DATASET_DIR / PHOTO_FILES[sample]["name"]


def missing(store):
    packages = store.python.parents[1] / "Lib" / "site-packages"
    if not store.python.is_file() or not all((packages / name).is_dir() for name in
                                             ("torch", "torchvision", "PIL", "pycocotools")):
        return "Для распознавания установите зависимости: install-l11.bat (для CPU: install-l11.bat cpu)."
    if not WEIGHTS.is_file() or not (DATASET_DIR / JSON_NAME).is_file():
        return "Нет весов или разметки COCO. Запустите .venv\\Scripts\\python.exe -m tools.download_coco11."
    return ""


@router.get("")
def status():
    store = neural.state()
    reason = missing(store)
    samples = [dict(id=n, title=TITLES[n], url=f"/api/l11/photos/{n}",
                    source=f"https://cocodataset.org/#explore?id={n}") for n in SAMPLES]
    return dict(ready=not reason, reason=reason, busy=store.busy_lab("photo"), samples=samples)


@router.get("/photos/{sample}")
def photo(sample: int):
    path = sample_path(sample)
    if not path.is_file():
        raise HTTPException(404, "Фото отсутствует. Запустите .venv\\Scripts\\python.exe -m tools.download_coco11.")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/examples/{sample}")
def cached(sample: int):
    path = sample_path(sample)
    result = CACHE / f"{sample}.json"
    if not result.is_file() or not path.is_file() or result.stat().st_mtime < path.stat().st_mtime:
        return None
    return FileResponse(result, media_type="application/json")


@router.post("/analyze")
def analyze(file: UploadFile | None = None, sample: int | None = Form(None)):
    if (sample is None) == (file is None):
        raise HTTPException(422, "Выберите один пример COCO или загрузите фотографию.")
    data = b""
    if file is not None:
        data = file.file.read(MAX_BYTES + 1)
        if not data or len(data) > MAX_BYTES:
            raise HTTPException(422, "Нужен непустой файл до 10 МиБ.")
    elif not sample_path(sample).is_file():
        raise HTTPException(404, "Фотография COCO не загружена.")
    store = neural.state()
    if reason := missing(store):
        raise HTTPException(409, reason)
    with store.guard:
        if store.busy():
            raise HTTPException(409, "Дождитесь завершения текущего запуска нейросети.")
        store.inference = "photo"
    try:
        process = subprocess.run([str(store.python), "-X", "utf8", "-m", "backend.photo_worker", str(sample or 0)],
                                 cwd=store.root, input=data, capture_output=True, timeout=120, check=True)
        result = json.loads(process.stdout)
        if "error" in result:
            raise HTTPException(422, result["error"])
        if sample:
            CACHE.mkdir(exist_ok=True, parents=True)
            neural.write_json(CACHE / f"{sample}.json", result)
        return result
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Распознавание не завершилось за две минуты.") from exc
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise HTTPException(409, "Ошибка Mask R-CNN. Проверьте веса и зависимости через install-l11.bat.") from exc
    finally:
        with store.guard:
            store.inference = None


@router.get("/code")
def code(sample: int, score: float = Query(.5, ge=.1, le=1), threshold: float = Query(.5, ge=.05, le=1)):
    path = sample_path(sample).relative_to(ROOT).as_posix() if sample else "photo.jpg"
    source = Path(__file__).with_name("photo_model.py").read_text(encoding="utf8")
    return {"code": (
        "# Из корня ML Studio: .venv-nn\\Scripts\\python.exe -X utf8 photo.py [путь_к_фото]\n"
        f"{source}\n\nif __name__ == '__main__':\n"
        "    import sys\n"
        f"    photo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path({path!r})\n"
        f"    sample = 0 if len(sys.argv) > 1 else {sample}\n"
        f"    weights = Path('{WEIGHTS.relative_to(ROOT).as_posix()}')\n"
        f"    demo(photo, sample, weights, '{WEIGHTS_SHA256}', {score}, {threshold})\n"
    )}
