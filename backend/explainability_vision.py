"""L14: API объяснений ResNet-18 для реальных фото COCO.

Модуль не импортирует torch: расчёт идёт в отдельном процессе .venv-nn
(backend/explainability_vision_worker.py), а общий с L05–L13.1 GPU-замок —
neural.state().guard / neural.state().inference.

Маршруты (полные пути, без префикса):
  GET  /api/explainability/gradients/examples
       -> {examples: [{id, title, url}], ready, reason}
  POST /api/explainability/gradients
       {example, method: "saliency"|"smoothgrad"|"ig"|"cam"|"campp",
        target?: 0..999, steps?: 1..300}
       -> {original, overlay, targets: [{id, label, probability}], target,
           convergence}
       original/overlay — PNG data URL 224×224 (кадр, который видит сеть);
       convergence — невязка полноты IG (единицы логита) или null.

Примеры — три проверенных фото COCO val2017 из L11; url ведёт на уже
существующий маршрут L11 /api/l11/photos/{id}.
"""
import json
import subprocess
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tools.download_coco11 import DATASET_DIR, PHOTO_FILES
from tools.download_explainability import EXAMPLES, WEIGHTS, WEIGHTS_SIZE
from . import neural

router = APIRouter()

# neural.NeuralRuns.busy_lab() знает маркер "explainability" (L14 · Градиентные
# карты): пока идёт расчёт, общий inference-слот занят и другие лаборатории
# видят активный GPU-замок.
INFERENCE = "explainability"
TIMEOUT = 180
DOWNLOAD_HINT = (
    "Запустите .venv\\Scripts\\python.exe -X utf8 -m tools.download_explainability."
)
WORKER = "backend/explainability_vision_worker.py"
METHODS = ("saliency", "smoothgrad", "ig", "cam", "campp")


class GradientRequest(BaseModel):
    example: int
    method: Literal["saliency", "smoothgrad", "ig", "cam", "campp"]
    target: int | None = Field(default=None, ge=0, le=999)
    steps: int | None = Field(default=None, ge=1, le=300)


def missing(store):
    """Причина неготовности (пустая строка — всё готово)."""
    packages = store.python.parents[1] / "Lib" / "site-packages"
    if not store.python.is_file() or not all(
        (packages / name).is_dir() for name in ("torch", "torchvision", "PIL", "numpy")
    ):
        return (
            "Для объяснений установите torchvision, Pillow и numpy в .venv-nn: "
            "install-l14.bat (для CPU: install-l14.bat cpu) или install-l11.bat."
        )
    if not (store.root / WORKER).is_file():
        return f"Не найден {WORKER}."
    if not WEIGHTS.is_file():
        return "Нет весов ResNet-18 (ImageNet-1K). " + DOWNLOAD_HINT
    if WEIGHTS.stat().st_size != WEIGHTS_SIZE:
        return "Файл весов ResNet-18 повреждён. " + DOWNLOAD_HINT
    for sample in EXAMPLES:
        if not (DATASET_DIR / PHOTO_FILES[sample]["name"]).is_file():
            return "Нет фотографий COCO из L11. " + DOWNLOAD_HINT
    return ""


@router.get("/api/explainability/gradients/examples")
def gradient_examples():
    store = neural.state()
    reason = missing(store)
    examples = [
        {"id": sample, "title": title, "url": f"/api/l11/photos/{sample}"}
        for sample, title in EXAMPLES.items()
    ]
    return {"examples": examples, "ready": not reason, "reason": reason}


@router.post("/api/explainability/gradients")
def gradients(request: GradientRequest):
    if request.example not in EXAMPLES:
        raise HTTPException(422, "Выберите один из примеров COCO: 448263, 60855 или 435206.")
    store = neural.state()
    reason = missing(store)
    if reason:
        raise HTTPException(409, reason)
    payload = {
        "example": request.example,
        "method": request.method,
        "target": request.target,
        "steps": request.steps,
    }
    with store.guard:
        if store.busy():
            raise HTTPException(409, "Дождитесь завершения текущего запуска нейросети.")
        store.inference = INFERENCE
    try:
        process = subprocess.run(
            [str(store.python), "-X", "utf8", "-m", "backend.explainability_vision_worker"],
            cwd=store.root,
            input=json.dumps(payload, ensure_ascii=False).encode("utf8"),
            capture_output=True,
            timeout=TIMEOUT,
        )
        if process.returncode:
            tail = process.stderr.decode("utf8", "replace").strip().splitlines()
            detail = tail[-1][-240:] if tail else "проверьте .venv-nn."
            raise HTTPException(409, "Ошибка расчёта объяснения: " + detail)
        result = json.loads(process.stdout)
        if not isinstance(result, dict):
            raise ValueError("Ответ вычислителя не является JSON-объектом.")
        if "error" in result:
            raise HTTPException(409, str(result["error"]))
        if not (
            isinstance(result.get("original"), str)
            and result["original"].startswith("data:image/png;base64,")
            and isinstance(result.get("overlay"), str)
            and result["overlay"].startswith("data:image/png;base64,")
            and isinstance(result.get("targets"), list)
            and isinstance(result.get("target"), int)
            and (result.get("convergence") is None
                 or isinstance(result.get("convergence"), (int, float)))
        ):
            raise ValueError("Ответ вычислителя неполный.")
        return result
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            504,
            "Расчёт объяснения не завершился за три минуты. Уменьшите steps или повторите запрос.",
        ) from exc
    except HTTPException:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise HTTPException(
            409,
            "Ошибка ResNet-18. Проверьте веса и зависимости через install-l11.bat.",
        ) from exc
    finally:
        with store.guard:
            store.inference = None
