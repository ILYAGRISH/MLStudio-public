"""Локальные запуски нейросетей L05–L12 в отдельном окружении .venv-nn.

Основное приложение не импортирует torch: обучение идёт в дочернем процессе,
а обмен состоянием выполняется через файлы в папке задания.
"""
import gzip
import json
import os
import re
import struct
import subprocess
import zlib
from datetime import datetime
from pathlib import Path
from threading import RLock, Thread
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, Field

from . import recurrent, vision
from .neural_files import atomic_save

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"[0-9a-f]{32}")
MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)
ACTIVE = ("running", "testing")
STATUSES = ("running", "testing", "done", "cancelled", "error")
BBC = Path("storage/datasets/bbc/raw/bbc-fulltext.zip")
WORKERS = {"forecast": "forecast_worker", "char": "char_worker", "news": "news_worker",
           "latent": "latent_worker", "generative": "generative_worker", "images": "image_worker",
           "rl_cartpole": "rl_worker"}
LABS = {
    "mlp": ("#lab/l05", "L05 · Нейронная сеть"),
    "cnn": ("#lab/l06/cnn", "L06 · Свёрточная сеть"),
    "study": ("#lab/l07/training", "L07 · Режимы обучения"),
    "vision": ("#lab/l08/training", "L08 · Архитектуры CNN"),
    "forecast": ("#lab/l09/forecast", "L09 · Прогноз пассажиропотока"),
    "char": ("#lab/l09/text", "L09 · Генерация текста"),
    "news": ("#lab/l10/news", "L10 · Классификация новостей"),
    "photo": ("#lab/l11/photo", "L11 · Mask R-CNN"),
    "latent": ("#lab/l12", "L12 · Автоэнкодеры"),
    "generative": ("#lab/l13", "L13 · Генеративные модели"),
    "images": ("#lab/l13/images", "L13.1 · Свои изображения"),
    "rl_cartpole": ("#lab/l15/cartpole", "L15 · CartPole"),
}


class Config(BaseModel):
    architecture: Literal["mlp", "cnn"] = "mlp"
    epochs: int = Field(ge=1, le=15)
    hidden: int = Field(ge=16, le=512)
    rate: float = Field(ge=.001, le=1)
    batch: Literal[32, 64, 128, 256]
    seed: int = Field(ge=0, le=1000000)
    device: Literal["auto", "cpu", "cuda"]
    limit: int = Field(ge=1000, le=50000)


class VisionConfig(Config):
    architecture: Literal["vision"]
    family: vision.Family
    hidden: vision.Width
    rate: float = Field(ge=.00001, le=1)


class StudyConfig(Config):
    architecture: Literal["study"]
    rate: float = Field(ge=.00001, le=1)
    optimizer: Literal["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"]
    momentum: float = Field(ge=.01, le=.99)
    dropout: float = Field(ge=0, le=.8)
    batchnorm: bool
    weight_decay: float = Field(ge=0, le=.1)
    schedule: Literal["constant", "step"]
    step_size: int = Field(ge=1, le=10)
    gamma: float = Field(ge=.1, le=.9)
    patience: int = Field(ge=0, le=10)


class NewsConfig(BaseModel):
    architecture: Literal["news"]
    hidden: Literal[32, 64]
    heads: Literal[2, 4]
    length: Literal[32, 64, 96]
    epochs: int = Field(ge=1, le=25)
    rate: float = Field(ge=.0001, le=.02)
    seed: int = Field(ge=0, le=1_000_000)
    positions: bool


class NewsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)


class LatentConfig(BaseModel):
    architecture: Literal["latent"]
    variant: Literal["ae", "vae", "cvae"]
    latent: Literal[2, 8, 16, 32]
    limit: int = Field(ge=1000, le=50000)
    epochs: int = Field(ge=1, le=30)
    rate: float = Field(ge=.0001, le=.01)
    seed: int = Field(ge=0, le=1_000_000)
    beta: float = Field(ge=0, le=.05)
    noise: float = Field(ge=0, le=.8)
    device: Literal["auto", "cuda", "cpu"]


class GenerativeConfig(BaseModel):
    architecture: Literal["generative"]
    variant: Literal["dcgan", "cgan", "ddpm"]
    spectral: bool = True
    steps: Literal[50, 100, 200] = 100
    limit: int = Field(ge=1000, le=50000)
    epochs: int = Field(ge=1, le=30)
    rate: float = Field(ge=.00005, le=.002)
    seed: int = Field(ge=0, le=1_000_000)
    device: Literal["auto", "cuda", "cpu"]


class SampleRequest(BaseModel):
    seed: int = Field(ge=0, le=1_000_000)
    label: int | None = Field(default=None, ge=0, le=9)
    solver: Literal["ddpm", "ddim"] = "ddpm"


class ArithmeticRequest(BaseModel):
    task: Literal["arithmetic"]


class LatentRequest(BaseModel):
    a: int = Field(ge=0, le=9)
    b: int = Field(ge=0, le=9)
    label: int = Field(ge=0, le=9)
    noise: float = Field(ge=0, le=.8)
    seed: int = Field(ge=0, le=1_000_000)
    image: list[int] | None = Field(default=None, min_length=784, max_length=784)
    z: list[float] | None = Field(default=None, min_length=2, max_length=32)


TrainingConfig = (Config | StudyConfig | VisionConfig | recurrent.ForecastConfig | recurrent.CharConfig
                  | NewsConfig | LatentConfig | GenerativeConfig)


def write_json(path, data):
    """Запись через временный файл, чтобы читатель не увидел половину JSON."""
    content = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8")
    atomic_save(path, lambda stream: stream.write(content))


class NeuralRuns:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = self.root / "storage" / "neural"
        self.python = self.root / ".venv-nn" / "Scripts" / "python.exe"
        self.worker = self.root / "backend" / "mnist_worker.py"
        self.mnist = self.root / "storage" / "datasets" / "mnist" / "raw"
        self.guard = RLock()
        self.active = None
        self.inference = None
        self.restore()

    def folder(self, key):
        return self.directory / key

    def readiness(self, architecture="mlp"):
        if not self.python.is_file():
            return False, "Для установки PyTorch и MNIST запустите install-l05.bat (для CPU: install-l05.bat cpu)."
        if not (self.python.parents[1] / "Lib" / "site-packages" / "torch" / "__init__.py").is_file():
            return False, "В .venv-nn не найден PyTorch. Запустите install-l05.bat."
        if architecture in WORKERS:
            worker = WORKERS[architecture]
            if not (self.root / "backend" / f"{worker}.py").is_file():
                return False, f"Не найден backend/{worker}.py."
            if architecture == "forecast" and not (self.root / recurrent.AIRLINE).is_file():
                return False, "Нет AirPassengers. Запустите .venv\\Scripts\\python.exe -m tools.download_airline."
            if architecture == "news" and not (self.root / BBC).is_file():
                return False, "Нет новостей BBC. Запустите .venv\\Scripts\\python.exe -m tools.download_bbc."
            if architecture == "generative":
                if not all((self.root / "storage/datasets/fashion/raw" / name).is_file() for name in MNIST_FILES):
                    return False, "Нет Fashion-MNIST. Запустите install-l13.bat."
            if architecture == "images" and not (self.python.parents[1] / "Lib/site-packages/PIL").is_dir():
                return False, "Для работы с изображениями запустите install-l13-1.bat images."
            if architecture == "rl_cartpole":
                packages = self.python.parents[1] / "Lib" / "site-packages"
                if not (packages / "gymnasium").is_dir():
                    return False, ("В .venv-nn не найден Gymnasium. Запустите install-l15.bat "
                                   "(для CPU: install-l15.bat cpu).")
                return True, ""
            if architecture != "latent":
                return True, ""
        elif not self.worker.is_file():
            return False, "Не найден backend/mnist_worker.py."
        missing = [name for name in MNIST_FILES if not (self.mnist / name).is_file()]
        if missing:
            return False, ("Нет файлов MNIST в storage/datasets/mnist/raw: "
                           + ", ".join(missing) + ".")
        return True, ""

    def meta(self, key):
        path = self.folder(key) / "status.json"
        try:
            data = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("status") in STATUSES else None

    def result(self, key):
        path = self.folder(key) / "result.json"
        try:
            data = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def load(self, key, group=None):
        folder = self.folder(key)
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None
        if not isinstance(config, dict):
            return None
        kind = config.get("architecture", "mlp")
        if group and group != (kind if kind in WORKERS else "mnist"):
            return None
        meta = self.meta(key) or {}
        created = meta.get("created")
        if not isinstance(created, str):
            created = datetime.fromtimestamp(folder.stat().st_mtime).isoformat()
        return dict(
            id=key, created=created, config=config, status=meta.get("status", "cancelled"),
            error=str(meta.get("error") or ""), checkpoint=(folder / "checkpoint.pt").is_file(),
            result=self.result(key),
        )

    def update(self, key, **fields):
        meta = self.meta(key) or dict(created=datetime.now().isoformat())
        meta.update(fields)
        meta.setdefault("created", datetime.now().isoformat())
        write_json(self.folder(key) / "status.json", meta)

    def restore(self):
        """Незавершённые задания после перезапуска сервера больше не выполняются."""
        if not self.directory.is_dir():
            return
        for folder in self.directory.iterdir():
            if not folder.is_dir() or not HEX.fullmatch(folder.name):
                continue
            meta = self.meta(folder.name)
            if not meta or meta["status"] not in ACTIVE:
                continue
            result = self.result(folder.name)
            if result and result.get("test"):
                self.update(folder.name, status="done", error="")
            else:
                self.update(folder.name, status="cancelled",
                            error="Сервер был остановлен. Сохранённые эпохи оставлены без изменений.")

    def history(self, group=None):
        with self.guard:
            runs = []
            if self.directory.is_dir():
                for folder in self.directory.iterdir():
                    if folder.is_dir() and HEX.fullmatch(folder.name):
                        run = self.load(folder.name, group)
                        if run:
                            runs.append(run)
            return sorted(runs, key=lambda run: (run["created"], run["id"]), reverse=True)

    def get(self, key):
        with self.guard:
            if not HEX.fullmatch(key) or not (self.folder(key) / "config.json").is_file():
                raise HTTPException(404, "Задание не найдено.")
            run = self.load(key)
            if run is None:
                raise HTTPException(404, "Задание не найдено.")
            return run

    def busy(self):
        if self.inference:
            return self.inference
        if self.active and self.active[1].poll() is None:
            return self.active[0]
        if self.directory.is_dir():
            for folder in self.directory.iterdir():
                if folder.is_dir() and HEX.fullmatch(folder.name):
                    meta = self.meta(folder.name)
                    if meta and meta["status"] in ACTIVE:
                        return folder.name
        return None

    def busy_lab(self, group):
        with self.guard:
            active = self.busy()
            if not active:
                return None
            if active == "sd":
                return dict(href="#lab/l13/prompt", title="L13.1 · Stable Diffusion")
            if active == "explainability":
                return dict(href="#lab/l14/gradients", title="L14 · Градиентные карты")
            if active == "photo":
                kind = "photo"
            else:
                cfg = self.get(active)["config"]
                kind = cfg.get("architecture", "mlp")
                if group == (kind if kind in WORKERS else "mnist") and not self.inference:
                    return None
            href, title = LABS[kind]
            if kind == "vision":
                href += f"/{cfg['family']}/{cfg['hidden']}"
            elif kind == "latent":
                href += f"/{cfg['variant']}"
            elif kind == "generative":
                href += "/ddpm" if cfg["variant"] == "ddpm" else "/gan"
            return dict(href=href, title=title)

    def infer(self, key, request):
        """Короткий процесс читает сохранённую модель, не меняя историю обучения."""
        if isinstance(request, SampleRequest):
            kind = "generative"
        elif isinstance(request, (LatentRequest, ArithmeticRequest)):
            kind = "latent"
        else:
            kind = "char" if isinstance(request, recurrent.Generation) else "news"
        flag = "--generate" if kind == "char" else "--predict"
        with self.guard:
            run = self.get(key)
            if run["config"].get("architecture") != kind or not run["checkpoint"]:
                raise HTTPException(409, "Сначала обучите модель в этой лаборатории.")
            if self.busy():
                raise HTTPException(409, "Дождитесь завершения текущего запуска.")
            if kind == "char" and set(request.prompt) - set(run["config"]["text"]):
                raise HTTPException(422, "В начале фразы есть символы вне алфавита модели.")
            if kind == "news" and not re.search(r"[a-zA-Z]", request.text):
                raise HTTPException(422, "Введите новость на английском языке.")
            if isinstance(request, LatentRequest):
                if request.image is not None and any(not 0 <= x <= 255 for x in request.image):
                    raise HTTPException(422, "Яркость каждого пикселя должна лежать в диапазоне 0–255.")
                if request.z is not None and (len(request.z) != run["config"]["latent"]
                                              or any(not -100 <= x <= 100 for x in request.z)):
                    raise HTTPException(422, "Проверьте размер кода и диапазон координат от −100 до 100.")
            self.inference = key
        try:
            result = subprocess.run(
                [str(self.python), "-X", "utf8", "-m", f"backend.{WORKERS[kind]}", str(self.folder(key)), flag],
                input=request.model_dump_json().encode("utf8"), capture_output=True, cwd=self.root,
                timeout=120 if kind == "generative" else 45)
            if result.returncode:
                raise HTTPException(409, "Не удалось применить модель. Проверьте контрольную точку и .venv-nn.")
            return json.loads(result.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(409, "Нет ответа от модели. Проверьте установку PyTorch.") from exc
        finally:
            with self.guard:
                self.inference = None

    def start(self, key, action):
        kind = self.get(key)["config"].get("architecture")
        worker = WORKERS.get(kind, "mnist_worker")
        command = [str(self.python), "-X", "utf8", "-m", f"backend.{worker}",
                   str(self.folder(key))]
        if action == "resume":
            command.append("--resume")
        elif action == "test":
            command.append("--test")
        with (self.folder(key) / "error.log").open("ab") as log:
            process = subprocess.Popen(command, cwd=str(self.root), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log)
        self.active = (key, process)
        Thread(target=self.watch, args=(key, process, action), daemon=True).start()

    def launch(self, key, action):
        try:
            self.start(key, action)
        except OSError:
            message = "Не удалось запустить обучение. Проверьте окружение .venv-nn и журнал error.log."
            self.update(key, status="error", error=message)
            raise HTTPException(409, message)

    def watch(self, key, process, action):
        code = process.wait()
        with self.guard:
            if not self.active or self.active[1] is not process:
                return  # отменённый процесс не должен завершать новый запуск
            self.active = None
            meta = self.meta(key)
            if not meta or meta["status"] not in ACTIVE:
                return
            result = self.result(key)
            tested = bool(result and result.get("test"))
            if tested and (code == 0 or action == "test"):
                self.update(key, status="done", error="")
            elif code == 0 and result and (action != "test" or tested):
                self.update(key, status="done", error="")
            else:
                self.update(key, status="error", error=self.failure(key, code, action))

    def failure(self, key, code, action):
        tail = ""
        try:
            text = (self.folder(key) / "error.log").read_text(encoding="utf8", errors="replace")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            tail = lines[-1][-300:] if lines else ""
        except OSError:
            pass
        name = "теста" if action == "test" else "обучения"
        message = f"Ошибка {name} (код {code})."
        if tail:
            return message + " Последняя строка журнала: " + tail
        return message + " Подробности в журнале error.log."

    def stop(self, process):
        if process.poll() is not None:
            return
        if os.name == "nt":  # завершить и возможные дочерние процессы загрузчика данных
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def submit(self, config):
        with self.guard:
            ready, reason = self.readiness(config.get("architecture"))
            if not ready:
                raise HTTPException(409, reason)
            if self.busy():
                raise HTTPException(409, "Уже выполняется задание. Дождитесь завершения или остановите его.")
            key = uuid4().hex
            folder = self.folder(key)
            folder.mkdir(parents=True)
            write_json(folder / "config.json", config)
            self.update(key, status="running", error="", created=datetime.now().isoformat())
            self.launch(key, "train")
            return self.get(key)

    def resume(self, key):
        with self.guard:
            run = self.get(key)
            if run["config"].get("architecture") == "rl_cartpole":
                raise HTTPException(
                    409, "Для обучения с подкреплением продолжение не предусмотрено: "
                         "каждый запуск обучает новую политику с нуля. Создайте новый запуск.")
            ready, reason = self.readiness(run["config"].get("architecture"))
            if not ready:
                raise HTTPException(409, reason)
            if run["status"] in ACTIVE:
                raise HTTPException(409, "Задание уже выполняется.")
            if not run["checkpoint"]:
                raise HTTPException(409, "Нет контрольной точки. Сначала завершите обучение.")
            if run["result"] and run["result"].get("test"):
                raise HTTPException(409, "Тест уже выполнен. Продолжение обучения недоступно.")
            if run["result"] and run["result"].get("early_stopped"):
                raise HTTPException(409, "Сработала ранняя остановка. Начните новый эксперимент.")
            if self.busy():
                raise HTTPException(409, "Уже выполняется задание. Дождитесь завершения или остановите его.")
            self.update(key, status="running", error="")
            self.launch(key, "resume")
            return self.get(key)

    def test(self, key):
        with self.guard:
            run = self.get(key)
            if run["config"].get("architecture") == "rl_cartpole":
                raise HTTPException(
                    409, "Для обучения с подкреплением финальный тест не предусмотрен: "
                         "качество оценивается на фиксированных seed во время обучения.")
            if run["config"].get("architecture") == "char":
                raise HTTPException(409, "Для посимвольного генератора нет тестовой выборки.")
            ready, reason = self.readiness(run["config"].get("architecture"))
            if not ready:
                raise HTTPException(409, reason)
            if run["status"] in ACTIVE:
                raise HTTPException(409, "Задание уже выполняется.")
            if not run["checkpoint"]:
                raise HTTPException(409, "Нет контрольной точки. Сначала завершите обучение.")
            if run["result"] and run["result"].get("test"):
                raise HTTPException(409, "Тест уже выполнен.")
            if self.busy():
                raise HTTPException(409, "Уже выполняется задание. Дождитесь завершения или остановите его.")
            self.update(key, status="testing", error="")
            self.launch(key, "test")
            return self.get(key)

    def cancel(self, key):
        with self.guard:
            run = self.get(key)
            if run["status"] not in ACTIVE:
                return run
            self.update(key, status="cancelled",
                        error="Задание остановлено. Сохранённые эпохи оставлены без изменений.")
            if self.active and self.active[0] == key:
                self.stop(self.active[1])
                self.active = None
            return self.get(key)

    def close(self):
        with self.guard:
            if not self.active:
                return
            key, process = self.active
            meta = self.meta(key)
            if meta and meta["status"] in ACTIVE:
                self.update(key, status="cancelled",
                            error="Сервер был остановлен. Сохранённые эпохи оставлены без изменений.")
            self.stop(process)
            self.active = None


runs = None
factory = RLock()


def state():
    global runs
    with factory:
        if runs is None:
            runs = NeuralRuns(ROOT)
        return runs


router = APIRouter()


def convolution_digits(directory: Path):
    """Read just the first occurrence of each digit from the training split."""
    by_label = {}
    with (gzip.open(directory / MNIST_FILES[0]) as images,
          gzip.open(directory / MNIST_FILES[1]) as labels):
        if (struct.unpack(">4I", images.read(16)) != (2051, 60000, 28, 28)
                or struct.unpack(">2I", labels.read(8)) != (2049, 60000)):
            raise ValueError("MNIST: некорректный заголовок IDX.")
        for label in labels.read(1000):
            pixels = images.read(28 * 28)
            if len(pixels) != 784 or label > 9:
                raise ValueError("MNIST: некорректное изображение или метка.")
            if label not in by_label:
                by_label[label] = [list(pixels[i:i + 28]) for i in range(0, 784, 28)]
                if len(by_label) == 10:
                    return [dict(label=n, pixels=by_label[n]) for n in range(10)]
    raise ValueError("MNIST: недостаточно классов.")


@router.get("/api/convolution")
def convolution():
    try:
        return convolution_digits(ROOT / "storage" / "datasets" / "mnist" / "raw")
    except (OSError, EOFError, ValueError, struct.error, zlib.error) as exc:
        raise HTTPException(409, "Не удалось прочитать MNIST. Запустите install-l05.bat.") from exc


def lab_state(group):
    store = state()
    ready, reason = store.readiness(group)
    with store.guard:
        return dict(ready=ready, reason=reason, runs=store.history(group), busy=store.busy_lab(group))


@router.get("/api/neural")
def neural_runs():
    return lab_state("mnist")


@router.get("/api/forecast")
def forecast_runs():
    data = lab_state("forecast")
    try:
        data["series"] = recurrent.visible_series(state().root)
    except (ValueError, OSError):
        data.update(series=[], ready=False, reason="Не удалось прочитать AirPassengers. "
                    "Запустите .venv\\Scripts\\python.exe -m tools.download_airline.")
    return data


@router.get("/api/char")
def char_runs():
    return lab_state("char")


@router.post("/api/char/{key}/generate")
def generate_text(key: str, request: recurrent.Generation):
    return state().infer(key, request)


@router.get("/api/news")
def news_runs():
    return lab_state("news")


@router.post("/api/news/{key}/predict")
def predict_news(key: str, request: NewsRequest):
    return state().infer(key, request)


@router.get("/api/latent")
def latent_runs():
    return lab_state("latent")


@router.post("/api/latent/{key}/predict")
def decode_digit(key: str, request: LatentRequest | ArithmeticRequest):
    return state().infer(key, request)


@router.get("/api/generative")
def generative_runs():
    return lab_state("generative")


@router.get("/api/generative/examples")
def fashion_examples():
    try:
        return convolution_digits(ROOT / "storage/datasets/fashion/raw")
    except (OSError, EOFError, ValueError, struct.error, zlib.error) as exc:
        raise HTTPException(409, "Проверьте Fashion-MNIST: запустите install-l13.bat.") from exc


@router.post("/api/generative/{key}/predict")
def sample_images(key: str, request: SampleRequest):
    return state().infer(key, request)


@router.post("/api/neural")
def create_run(config: TrainingConfig):
    return state().submit(config.model_dump())


@router.post("/api/neural/code")
def neural_code(config: TrainingConfig):
    if isinstance(config, GenerativeConfig):
        source = Path(__file__).with_name("generative_model.py").read_text(encoding="utf8")
        return {"code": f"{source}\n\nif __name__ == '__main__':\n    demo({config.model_dump()!r})\n"}
    if isinstance(config, LatentConfig):
        source = Path(__file__).with_name("latent_model.py").read_text(encoding="utf8")
        return {"code": (
            "# ML Studio · L12. Из корня проекта: .venv-nn\\Scripts\\python.exe -X utf8 latent.py\n"
            f"{source}\n\nif __name__ == '__main__':\n"
            "    from pathlib import Path\n"
            f"    cfg = {config.model_dump()!r}\n"
            "    demo(cfg, Path('storage/datasets/mnist/raw'))\n"
        )}
    if isinstance(config, NewsConfig):
        source = Path(__file__).with_name("news_model.py").read_text(encoding="utf8")
        return {"code": (
            "# ML Studio · L10. Из корня проекта: .venv-nn\\Scripts\\python.exe -X utf8 news.py\n"
            f"{source}\n\n\nif __name__ == '__main__':\n"
            "    from pathlib import Path\n"
            f"    cfg = {config.model_dump()!r}\n"
            f"    result = demo(cfg, Path('{BBC.as_posix()}'))\n"
        )}
    if isinstance(config, (recurrent.ForecastConfig, recurrent.CharConfig)):
        return {"code": recurrent.training_script(config)}
    from .mnist_export import training_script

    return {"code": training_script(config.model_dump())}


@router.post("/api/vision")
def vision_summary(width: vision.Width = Body(embed=True)):
    return vision.compare(width)


@router.post("/api/neural/{key}/{action}")
def change_run(key: str, action: str, body: dict | None = Body(default=None)):
    store = state()
    if action == "resume":
        return store.resume(key)
    if action == "test":
        return store.test(key)
    if action == "cancel":
        return store.cancel(key)
    raise HTTPException(404, "Неизвестное действие. Доступны resume, test и cancel.")


def shutdown():
    if runs is not None:
        runs.close()
