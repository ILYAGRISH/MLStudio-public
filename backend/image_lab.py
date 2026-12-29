"""API практикума по генерации на личных данных."""
import json
import subprocess
import zipfile
from typing import Literal

from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from . import image_data, neural
from tools.download_sd import FILES, ROOT

router = APIRouter(prefix="/api/images")


class Training(BaseModel):
    dataset: str = Field(pattern=r"^images-[0-9a-f]{32}$")
    variant: Literal["dcgan", "cgan", "ddpm", "vae", "lora"]
    channels: Literal[1, 3] = 3
    size: Literal[32, 64, 256, 512] = 32
    steps: Literal[50, 100, 200] = 100
    spectral: bool = True
    flip: bool = False
    beta: float = Field(default=.001, ge=.00001, le=.1)
    batch: Literal[8, 16, 32, 64] = 32
    epochs: int = Field(ge=1, le=100)
    rate: float = Field(ge=.000001, le=.003)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    seed: int = Field(default=42, ge=0, le=1000000)
    caption: str = Field(default="a photo of {class}", max_length=240)
    rank: Literal[4, 8, 16] = 4


class Generate(BaseModel):
    model: str = Field(pattern=r"^(sd15|[0-9a-f]{32})$")
    seed: int = Field(default=42, ge=0, le=1000000)
    count: int = Field(default=1, ge=1, le=12)
    label: int | None = Field(default=None, ge=0, le=99)
    solver: Literal["ddpm", "ddim"] = "ddim"
    prompt: str = Field(default="", max_length=500)
    negative: str = Field(default="", max_length=500)
    steps: int = Field(default=25, ge=5, le=60)
    guidance: float = Field(default=7.5, ge=1, le=18)
    size: Literal[256, 384, 512] = 512
    strength: float = Field(default=1, ge=0, le=1.5)


def sd_ready():
    packages = neural.state().python.parents[1] / "Lib/site-packages"
    return (all((packages/name).is_dir() for name in ["diffusers", "transformers", "peft", "accelerate"])
            and (ROOT/"source.json").is_file() and all((ROOT/name).is_file() for name in FILES))


def get_dataset(key):
    try:
        return image_data.manifest(key)
    except (ValueError, OSError) as exc:
        raise HTTPException(404, "Набор не найден.") from exc


@router.get("")
def status():
    state = neural.lab_state("images")
    datasets = []
    for directory in image_data.ROOT.glob("images-*"):
        try:
            datasets.append(image_data.summary(image_data.manifest(directory.name)))
        except (ValueError, OSError, KeyError):
            continue
    return dict(**state, datasets=sorted(datasets, key=lambda v:v["created"], reverse=True), sd=sd_ready())


@router.get("/example.zip")
def example_zip():
    from tools.example_images import example
    return Response(example(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="shapes.zip"'})


@router.post("/upload")
def upload(files: list[UploadFile], title: str = Form(), paths: str = Form("[]")):
    try:
        names = json.loads(paths)
        if not isinstance(names, list) or (names and len(files) != len(names)) or not all(isinstance(n,str) for n in names):
            raise ValueError("Проверьте список файлов.")
        if sum(f.size or 0 for f in files) > image_data.MAX_TOTAL:
            raise ValueError("Размер загрузки превышает 512 МиБ.")
        items = [(names[i] if names else f.filename or "", f.file) for i,f in enumerate(files)]
        return image_data.create(title, items)
    except (zipfile.BadZipFile, Image.DecompressionBombError, OSError, RuntimeError, EOFError, SyntaxError) as exc:
        raise HTTPException(422, "Не удалось прочитать изображение или ZIP. Проверьте формат и размер.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/preview/{key}/{index}")
def preview(key: str, index: int):
    if not image_data.KEY.fullmatch(key) or not 0 <= index < 100:
        raise HTTPException(404, "Нет такого примера.")
    path = image_data.ROOT / key / "preview" / f"{index}.png"
    if not path.is_file():
        raise HTTPException(404, "Пример не найден.")
    return FileResponse(path)


@router.post("/train")
def train(config: Training):
    info = get_dataset(config.dataset)
    if config.variant == "lora":
        if not sd_ready():
            raise HTTPException(409, "Для LoRA запустите install-l13-1.bat.")
        if config.size < 256 or config.channels != 3 or config.device == "cpu" or not config.caption.strip():
            raise HTTPException(422, "Для LoRA нужны CUDA, RGB, разрешение 256 или 512 и описание.")
        if config.rate > .0005:
            raise HTTPException(422, "Для LoRA выберите шаг до 0,0005.")
    elif config.size > 64:
        raise HTTPException(422, "Выберите разрешение 32 или 64.")
    if config.variant == "cgan" and len(info["classes"]) < 2:
        raise HTTPException(422, "Для cGAN нужны хотя бы два класса. Разложите изображения по подпапкам.")
    return neural.state().submit(dict(architecture="images", **config.model_dump()))


@router.get("/adapter/{key}")
def adapter(key: str):
    store = neural.state()
    run = store.get(key)
    path = store.folder(key)/"adapter.safetensors"
    if run["config"].get("variant") != "lora" or not path.is_file():
        raise HTTPException(404, "Адаптер не найден.")
    return FileResponse(path, filename=f"MLStudio-{key[:8]}.safetensors")


@router.post("/generate")
def generate(request: Generate):
    store = neural.state()
    command = [str(store.python), "-X", "utf8", "-m", "backend.image_worker"]
    text = request.model == "sd15"
    with store.guard:
        if store.busy():
            raise HTTPException(409, "Дождитесь завершения активного запуска.")
        if not text:
            run = store.get(request.model)
            cfg = run["config"]
            if cfg.get("architecture") != "images" or not run["checkpoint"] or not run["result"]:
                raise HTTPException(409, "Сначала завершите хотя бы одну эпоху.")
            text = cfg["variant"] == "lora"
            if request.label is not None and (cfg["variant"] != "cgan" or request.label >= len(run["result"]["classes"])):
                raise HTTPException(422, "Выберите доступный класс.")
            command.append(str(store.folder(request.model)))
        if text:
            if not sd_ready():
                raise HTTPException(409, "Для Stable Diffusion запустите install-l13-1.bat.")
            if not request.prompt.strip() or request.count > 4:
                raise HTTPException(422, "Введите описание и выберите до четырёх изображений.")
        store.inference = "sd" if text else request.model
    try:
        proc = subprocess.run([*command, "--predict"], cwd=store.root, input=request.model_dump_json().encode(),
                              capture_output=True, timeout=600 if text else 180)
        if proc.returncode:
            tail = proc.stderr.decode("utf8", "replace").strip().splitlines()
            raise HTTPException(409, "Ошибка генерации: " + (tail[-1][-240:] if tail else "проверьте .venv-nn"))
        return json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(409, "Нет ответа от модели. Проверьте установку или уменьшите размер.") from exc
    finally:
        with store.guard:
            store.inference = None
