import base64
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import asynccontextmanager, closing
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock, RLock
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware
from . import course_cloud, course_installation
from . import bookmarks, convolution_exercises, course_images, exercises, materials, neural, neural_exercises, progress
from .course_credits import credits, lecture_pdf
from .jobs import SearchQueue
from .l04_data import NAMES
from . import l01_explanations, l04_explanations, l05_explanations, l06_explanations, l07_explanations, l08_explanations, l09_explanations, l10_explanations, l11_explanations, l12_explanations, l13_explanations, l14_explanations, l15_explanations
from . import architecture_exercises, optimization_exercises, optimizers, recurrent_exercises
from . import (explainability_exercises, explainability_vision, generative_exercises,
               image_lab, photos, reinforcement_exercises, representation_exercises,
               segmentation_exercises, transformer_exercises)

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "storage"
STORE.mkdir(exist_ok=True)
NOTEBOOKS = sorted((ROOT.parent / "MSU").glob("L*.ipynb"))
COURSE_DIR = ROOT.parent / "MSU"
COURSE_UNAVAILABLE_DETAIL = (
    "Курс не установлен или неполный. Запустите .\\install-course.bat из корня ML Studio "
    "(--help покажет выбор источника) и перезапустите ML Studio."
)
_course_lock = RLock()
_course_cache = {"key": None, "inspection": None, "catalog_key": None, "catalog": None}
ML = ROOT / ".venv-ml" / "Scripts" / "python.exe"
lock = Lock()
comparison_save_lock = Lock()
worker = None


def course_inspection():
    """Проверенный комплект курса или диагностика, почему его нельзя показывать."""
    candidates = tuple(NOTEBOOKS)
    key = (str(COURSE_DIR), course_installation.signature(candidates))
    with _course_lock:
        if _course_cache["inspection"] is None or _course_cache["key"] != key:
            inspection = course_installation.inspect_course(candidates, directory=COURSE_DIR)
            _course_cache.update(key=key, inspection=inspection, catalog_key=None, catalog=None)
        return _course_cache["inspection"]


def compute(op, **kwargs):
    global worker
    with lock:
        if worker is None or worker.poll() is not None:
            worker = subprocess.Popen(
                [ML, "-X", "utf8", "backend/worker.py"], cwd=ROOT,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8"
            )
        worker.stdin.write(json.dumps(dict(op=op, **kwargs)) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
    if not line:
        raise HTTPException(500, "Процесс обучения остановлен. Повторите запуск.")
    response = json.loads(line)
    if "error" in response:
        raise HTTPException(422, response["error"])
    return response["data"]


def db():
    return sqlite3.connect(STORE / "studio.db")


def record(kind, obj):
    with closing(db()) as con, con:
        con.execute("INSERT INTO library VALUES (?, ?, ?)", (kind, obj["id"], json.dumps(obj)))


def records(kind):
    with closing(db()) as con:
        rows = con.execute(
            "SELECT body FROM library WHERE kind=? ORDER BY rowid DESC", (kind,)).fetchall()
    result = []
    for (body,) in rows:
        try:
            item = json.loads(body)
        except (TypeError, ValueError):
            continue
        if isinstance(item, dict):
            result.append(item)
    return result


def validate_task_id(task_id, cfg):
    if task_id is None:
        return None
    from . import studio_tasks
    key = task_id.hex if isinstance(task_id, UUID) else str(task_id)
    task = studio_tasks.get_task(key)
    task_config = task.get("config") or {}
    if task_config.get("dataset") != cfg.get("dataset"):
        raise HTTPException(409, "Задача относится к другому набору данных.")
    return task.get("id") or key


def tuning_links_lookup(models):
    from . import app as studio_module, tuning_links
    links = tuning_links.lookup(studio_module, models)
    return links if isinstance(links, dict) else {}


@asynccontextmanager
async def lifespan(app):
    with closing(db()) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
        progress.init(con)
        bookmarks.init(con)
    exercise_reports.cache_clear()
    app.state.examples = compute("examples")
    app.state.jobs = SearchQueue(ROOT, ML)
    yield
    ai_settings.llama_process.stop()
    live.pool.submit(live.close).result()
    neural.shutdown()
    app.state.jobs.close()
    global worker
    if worker is not None:
        process = worker
        worker = None
        process.terminate()
        process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.include_router(neural.router)
app.include_router(photos.router)
from . import ai_settings, course_resources, live, reading_ui, reinforcement, rl_cartpole
app.include_router(live.router)
app.include_router(reading_ui.router)
app.include_router(course_resources.router)
app.include_router(ai_settings.router)
app.include_router(image_lab.router)
app.include_router(explainability_vision.router)
app.include_router(reinforcement.router)
app.include_router(rl_cartpole.router)


@app.get("/api/reinforcement/code")
def reinforcement_code():
    return FileResponse(ROOT / "backend/reinforcement.py", media_type="text/x-python",
                        filename="L15-reinforcement.py")


class OptimizerDemo(BaseModel):
    surface: Literal["bowl", "ravine", "beale"]
    x: float = Field(ge=-4.5, le=4.5)
    y: float = Field(ge=-4.5, le=4.5)
    steps: int = Field(ge=1, le=300)
    rates: dict[Literal["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"],
                Annotated[float, Field(ge=.00001, le=1)]] = Field(min_length=1)
    momentum: float = Field(default=.9, ge=.01, le=.99)


@app.post("/api/optimizers")
def optimizer_demo(config: OptimizerDemo):
    return optimizers.simulate(**config.model_dump())


class LocalExplanation(BaseModel):
    x: float = Field(ge=-2, le=2)
    y: float = Field(ge=-2, le=2)
    width: float = Field(ge=.15, le=2)
    seed: int = Field(ge=0, le=1000000)


@app.get("/api/explainability/tabular")
def explainability_tabular():
    return compute("explainability_tabular")


@app.post("/api/explainability/perturbation")
def explainability_perturbation(config: LocalExplanation):
    return compute("explainability_perturbation", config=config.model_dump())


@app.get("/api/explainability/ice")
def explainability_ice(feature: Annotated[int, Query(ge=0, le=9)] = 2,
                       example: Annotated[int, Query(ge=1, le=111)] = 1):
    return compute("explainability_ice", feature=feature, example=example)


@app.get("/api/explainability/code")
def explainability_code():
    return FileResponse(ROOT / "backend/explainability.py", media_type="text/x-python",
                        filename="L14-explainability.py")


app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


def dataset_card(item):
    view = dict(item)
    key = str(item.get("id") or "")
    uploaded = bool(re.fullmatch(r"[0-9a-f]{32}\.(csv|tsv|xlsx|parquet)", key))
    if uploaded:
        path = STORE / key
        available = path.is_file()
        view["available"] = available
        if available:
            view["size_bytes"] = path.stat().st_size
        else:
            view.pop("size_bytes", None)
        created = item.get("created_at")
        if not created and available:
            created = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
        if created:
            view["created_at"] = created
        else:
            view.pop("created_at", None)
    else:
        available = item.get("available")
        view["available"] = True if available is None else bool(available)
        if not item.get("created_at"):
            view.pop("created_at", None)
        if item.get("size_bytes") is None:
            view.pop("size_bytes", None)
    return view


@app.get("/api/studio")
def studio():
    datasets = [dataset_card(item) for item in
                list(getattr(app.state, "examples", [])) + records("dataset")]
    saved = []
    for item in records("model"):
        view = dict(item)
        view["available"] = (STORE / (str(item.get("id")) + ".joblib")).is_file()
        saved.append(view)
    links = tuning_links_lookup(saved)
    if links:
        for item in saved:
            config = item.get("config") or {}
            job_id = links.get(item.get("id"))
            if job_id and config.get("tuning") and not item.get("job_id"):
                item["job_id"] = job_id
    return dict(datasets=datasets, saved=saved, python=sys.version.split()[0])


def upload(file):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in {".csv", ".tsv", ".xlsx", ".parquet"} or (file.size or 0) > 25 * 1024**2:
        raise HTTPException(400, "Выберите CSV, TSV, XLSX или Parquet до 25 МБ.")
    path = STORE / (uuid4().hex + ext)
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return path


@app.post("/api/upload")
def add_dataset(file: UploadFile):
    path = upload(file)
    try:
        info = dict(compute("describe", file=path.name, name=file.filename),
                    created_at=datetime.now().isoformat())
        record("dataset", info)
        return dataset_card(info)
    except Exception:
        path.unlink(missing_ok=True)
        raise


class DatasetKey(BaseModel):
    dataset: str = Field(pattern=r"^(wine|iris|moons|students|titanic|" + "|".join(NAMES) +
                         r"|[0-9a-f]{32}\.(csv|tsv|xlsx|parquet))$")


class Exploration(DatasetKey):
    method: Literal["kmeans", "dbscan", "isolation", "balance", "selection", "pca", "tsne", "umap"]
    features: list[str] = Field(min_length=2, max_length=128)
    target: str = ""
    scale: bool = False
    clusters: int = Field(default=3, ge=2, le=12)
    eps: float = Field(default=.15, ge=.01, le=20)
    minimum: int = Field(default=5, ge=2, le=100)
    contamination: int = Field(default=5, ge=1, le=40)
    sampling: Literal["over", "under", "weights"] = "over"
    keep: int = Field(default=3, ge=1, le=143)
    generate: bool = False
    perplexity: int = Field(default=30, ge=2, le=100)
    neighbors: int = Field(default=15, ge=2, le=100)
    distance: float = Field(default=.1, ge=0, le=1)


@app.post("/api/explore")
def explore(config: Exploration):
    return compute("explore", config=config.model_dump())


def find_exercise(key):
    if key not in exercises.BY_ID:
        raise HTTPException(404, "Упражнение не найдено.")
    return exercises.BY_ID[key]


@lru_cache(maxsize=32)
def exercise_reports(key):
    """Only server-defined, deterministic course examples can enter this cache."""
    reports = []
    for run in find_exercise(key)["runs"]:
        if run["config"].get("method") == "reinforcement":
            reports.append(reinforcement_exercises.report(key))
            continue
        if run["config"].get("method") == "explainability":
            reports.append(explainability_exercises.report(key))
            continue
        if run["config"].get("method") == "generative":
            reports.append(generative_exercises.report(key))
            continue
        if run["config"].get("method") == "representation":
            reports.append(representation_exercises.report(key))
            continue
        if run["config"].get("method") == "segmentation":
            reports.append(segmentation_exercises.report(key))
            continue
        if run["config"].get("method") == "transformer":
            reports.append(transformer_exercises.report(key))
            continue
        if run["config"].get("method") == "recurrent":
            reports.append(recurrent_exercises.report(key))
            continue
        if run["config"].get("method") == "architecture":
            reports.append(architecture_exercises.report(key))
            continue
        if run["config"].get("method") == "optimization":
            reports.append(optimization_exercises.report(key))
            continue
        if run["config"].get("method") == "convolution":
            reports.append(convolution_exercises.report(key))
            continue
        if run["config"].get("method") == "mnist":
            reports.append(neural_exercises.report(key))
            continue
        if "algorithm" in run["config"]:
            reports.append(compute("train", config=Config(**run["config"]).model_dump(),
                                   exercise=True))
            continue
        config = Exploration(**run["config"])
        if not any(ds["id"] == config.dataset for ds in app.state.examples):
            raise HTTPException(409, "Нет учебных данных L04. Запустите install.bat и перезапустите сервер.")
        reports.append(explore(config))
    return reports


@app.get("/api/exercises")
def exercise_list():
    with closing(db()) as con:
        saved = progress.read(con)
    return [dict(id=item["id"], title=item["title"], lecture=item["lecture"], chapter=item["chapter"],
                 progress=saved.get(item["id"]))
            for item in exercises.EXERCISES]


@app.get("/api/exercises/{key}")
def exercise_detail(key: str):
    item = find_exercise(key)
    reports = exercise_reports(key)
    with closing(db()) as con:
        state = progress.read(con).get(key)
    feedback = None
    if state:
        correct, message = exercises.grade(key, reports, state["answer"])
        feedback = dict(correct=correct, message=message, progress=state)
    runs = [dict(run, config=Config(**run["config"]).model_dump()) if "algorithm" in run["config"] else run
            for run in item["runs"]]
    return dict(item, runs=runs, reports=reports, feedback=feedback)


class Answer(BaseModel):
    answer: str = Field(min_length=1, max_length=12)


@app.post("/api/exercises/{key}")
def check_answer(key: str, body: Answer):
    item = find_exercise(key)
    answer = body.answer.strip()
    if not re.fullmatch(r"[0-9]+", answer):
        raise HTTPException(422, "Введите неотрицательное целое число.")
    if item["options"] and int(answer) >= len(item["options"]):
        raise HTTPException(422, "Выберите один из предложенных ответов.")
    answer = str(int(answer))
    correct, message = exercises.grade(key, exercise_reports(key), answer)
    with closing(db()) as con, con:
        state = progress.record(con, key, answer, correct)
    return dict(correct=correct, message=message, progress=state)


class Bookmark(BaseModel):
    lecture: int = Field(ge=0)
    chapter: int = Field(ge=0)
    active: bool


@app.get("/api/bookmarks")
def list_bookmarks():
    with closing(db()) as con:
        return bookmarks.read(con)


@app.post("/api/bookmarks")
def change_bookmark(body: Bookmark):
    lessons = catalog()
    if body.lecture >= len(lessons) or body.chapter >= len(lessons[body.lecture]["chapters"]):
        raise HTTPException(404, "Раздел курса не найден.")
    with closing(db()) as con, con:
        bookmarks.set_bookmark(con, body.lecture, body.chapter, body.active)
        return bookmarks.read(con)


class Profile(DatasetKey):
    column: str


@app.post("/api/profile")
def profile(params: Profile):
    return compute("profile", **params.model_dump())


class Config(DatasetKey):
    algorithm: Literal["knn", "tree", "linear", "gd"] = "knn"
    x: str
    y: str = ""
    target: str
    k: int = Field(default=5, ge=1, le=31)
    metric: Literal["euclidean", "manhattan", "chebyshev"] = "euclidean"
    scale: bool = True
    test: int = Field(ge=10, le=50)
    depth: int = Field(default=3, ge=1, le=10)
    leaf: int = Field(default=1, ge=1, le=30)
    criterion: Literal["gini", "entropy"] = "gini"
    rate: float = Field(default=0.1, ge=0.01, le=1)
    steps: int = Field(default=25, ge=1, le=100)


class Comparison(BaseModel):
    metric: Literal["f1", "accuracy", "mae", "rmse"]
    folds: int = Field(default=5, ge=2, le=10)


class Tuning(Comparison):
    method: Literal["grid", "random", "optuna"]
    trials: int = Field(default=10, ge=1, le=60)
    timeout: int = Field(default=120, ge=5, le=3600)


class TableConfig(DatasetKey):
    version: Literal[2]
    algorithm: Literal["table"]
    task: Literal["classification", "regression"]
    target: str
    features: list[str] = Field(min_length=1, max_length=499)
    categorical: list[str] = Field(max_length=499)
    impute: Literal["median", "mean", "most_frequent"] = "median"
    category_impute: Literal["most_frequent", "constant"] = "most_frequent"
    scale: bool = True
    interactions: bool = False
    top_k: int = Field(default=0, ge=0, le=500)
    estimator: Literal["baseline", "linear", "tree", "forest", "boost"] = "linear"
    comparison: Comparison | None = None
    tuning: Tuning | None = None
    depth: int = Field(default=5, ge=1, le=30)
    test: int = Field(default=20, ge=10, le=50)
    seed: int = Field(default=42, ge=0, le=4294967295)


@app.post("/api/train")
def train(config: Config | TableConfig):
    if isinstance(config, TableConfig) and config.tuning:
        raise HTTPException(422, "Подбор выполняется через очередь заданий.")
    run_id = uuid4().hex
    result = compute("train", config=config.model_dump(), run_id=run_id)
    if isinstance(result, dict) and "run_id" not in result:
        result = dict(result, run_id=run_id)
    return result


@app.get("/api/runs/{run_id}")
def run_result(run_id: UUID):
    run_hex = run_id.hex
    missing = None
    try:
        return compute("get_run", run_id=run_hex)
    except HTTPException as exc:
        if exc.status_code != 422:
            raise
        missing = exc
    for item in records("model"):
        if item.get("run_id") != run_hex:
            continue
        if item.get("has_report") and not (STORE / (str(item.get("id")) + ".joblib")).is_file():
            continue
        try:
            report_data = compute("report", model=item["id"])
        except HTTPException:
            continue
        if not isinstance(report_data, dict) or report_data.get("run_id") != run_hex:
            continue
        config = dict(item.get("config") or {})
        if config.get("comparison") and item.get("original_estimator") is not None:
            config["estimator"] = item["original_estimator"]
        return dict(run_id=run_hex, config=config, report=report_data)
    raise HTTPException(404, missing.detail) from missing


@app.post("/api/jobs")
def enqueue(config: TableConfig, task_id: UUID | None = None):
    if not config.tuning or config.comparison or config.estimator == "baseline" or (
            config.estimator == "linear" and config.task == "regression"):
        raise HTTPException(422, "Выберите алгоритм для подбора параметров.")
    cfg = config.model_dump()
    task = validate_task_id(task_id, cfg)
    return app.state.jobs.submit(cfg, task_id=task)


@app.get("/api/jobs")
def jobs(task_id: UUID | None = None):
    items = app.state.jobs.history()
    if task_id is None:
        return items
    key = task_id.hex
    return [item for item in items if item.get("task_id") == key]


@app.get("/api/jobs/{key}")
def job(key: UUID):
    return app.state.jobs.get(key.hex)


@app.post("/api/jobs/{key}/cancel")
def cancel(key: UUID):
    return app.state.jobs.cancel(key.hex)


@app.post("/api/jobs/{key}/select/{index}")
def select_trial(key: UUID, index: int):
    return app.state.jobs.select(key.hex, index)


def finished(key: UUID):
    state = job(key)
    if state["status"] != "complete":
        raise HTTPException(409, "Финальный тест ещё не выполнен.")
    return app.state.jobs.folder(state)


@app.get("/api/jobs/{key}/report")
def job_report(key: UUID):
    return FileResponse(finished(key) / "report.json", media_type="application/json")


@app.get("/api/jobs/{key}/log")
def job_log(key: UUID):
    path = app.state.jobs.folder(job(key)) / "error.log"
    return {"text": path.read_text(encoding="utf8", errors="replace")[-12000:] if path.exists() else ""}


class Explanation(BaseModel):
    row: int = Field(ge=1, le=100000)
    run_id: UUID | None = None
    model: UUID | None = None
    job: UUID | None = None


@app.post("/api/explain")
def explain(body: Explanation):
    if body.job:
        finished(body.job)
    return compute("explain", row=body.row, run_id=body.run_id.hex if body.run_id else None,
                   model=body.model.hex if body.model else None, job=body.job.hex if body.job else None)


@app.post("/api/query")
def query(config: Config, point: tuple[float, float],
          model_id: UUID | None = None, run_id: UUID | None = None):
    if model_id or run_id:
        return compute("query", config=config.model_dump(), point=point,
                       model=model_id.hex if model_id else None,
                       run_id=run_id.hex if run_id else None)
    return compute("train", config=config.model_dump(), point=point)


def existing_saved_run(run_id, cfg):
    """Find a saved model by run_id without loading weights or refitting."""
    if not run_id:
        return None
    for item in records("model"):
        if item.get("run_id") != run_id:
            continue
        existing = item.get("config") or {}
        if existing.get("comparison") and not existing.get("tuning"):
            saved_estimator = existing.get("estimator")
            original = item.get("original_estimator")
            allowed = {saved_estimator}
            if original is not None:
                allowed.add(original)
            if cfg.get("estimator") not in allowed:
                raise HTTPException(409, "Алгоритм не совпадает ни с исходным запуском, ни с его победителем.")
            if {**cfg, "estimator": saved_estimator} != existing:
                raise HTTPException(409, "Конфигурация не совпадает с сохранённым запуском.")
            return item
        if existing.get("tuning") or cfg.get("tuning"):
            if cfg != existing:
                raise HTTPException(409, "Конфигурация не совпадает с сохранённым запуском.")
            return item
        if cfg != existing:
            raise HTTPException(409, "Конфигурация не совпадает с сохранённым запуском.")
        return item
    return None


def check_saved_task(existing, task_id):
    stored = existing.get("task_id")
    if task_id is not None and stored != task_id:
        raise HTTPException(409, "Сохранённая модель уже привязана к другой задаче.")
    return existing


def attach_run_meta(result, saved):
    saved = saved if isinstance(saved, dict) else {}
    if saved.get("data_hash") is not None:
        result["data_hash"] = saved["data_hash"]
    if saved.get("split_id") is not None:
        result["split_id"] = saved["split_id"]


def save_comparison(cfg, run_id, task_id=None):
    key = uuid4().hex
    target = STORE / (key + ".joblib")
    try:
        saved = compute("save_comparison", config=cfg, run_id=run_id, save=key, meta=True)
        result = dict(id=key, date=datetime.now().isoformat(),
                      config={**cfg, "estimator": saved["winner"]}, scores=saved["scores"],
                      original_estimator=cfg["estimator"], run_id=run_id, has_report=True)
        attach_run_meta(result, saved)
        if task_id is not None:
            result["task_id"] = task_id
        record("model", result)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return result


def save_exact(cfg, run_id, task_id=None):
    if not run_id:
        raise HTTPException(422, "Этот запуск больше не в памяти: укажите run_id и запустите обучение заново.")
    key = uuid4().hex
    target = STORE / (key + ".joblib")
    try:
        saved = compute("save_run", config=cfg, run_id=run_id, save=key, meta=True)
        result = dict(id=key, date=datetime.now().isoformat(), config=cfg,
                      scores=saved["scores"], run_id=run_id, has_report=True)
        attach_run_meta(result, saved)
        if task_id is not None:
            result["task_id"] = task_id
        record("model", result)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return result


def save_tuning(cfg, run_id, task_id=None):
    if not run_id:
        raise HTTPException(409, "Конфигурация не совпадает с заданием.")
    queue = getattr(app.state, "jobs", None)
    if queue is None:
        raise HTTPException(404, "Задание не найдено.")
    state = queue.get(run_id)
    if TableConfig(**state["config"]).model_dump() != cfg:
        raise HTTPException(409, "Конфигурация не совпадает с заданием.")
    if state.get("status") != "complete":
        raise HTTPException(409, "Финальный тест ещё не выполнен.")
    folder = queue.folder(state)
    report_path, model_path = folder / "report.json", folder / "model.joblib"
    if not report_path.is_file() or not model_path.is_file():
        raise HTTPException(409, "Отчёт или модель завершённого задания не найдены.")
    try:
        report_data = json.loads(report_path.read_text(encoding="utf8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "Отчёт задания повреждён или не соответствует сохранённому заданию.") from exc
    tuning = report_data.get("tuning") if isinstance(report_data, dict) else None
    report_hash = tuning.get("data_hash") if isinstance(tuning, dict) else None
    if (not isinstance(report_data, dict) or not isinstance(tuning, dict)
            or report_data.get("run_id") != state.get("id")
            or state.get("id") != run_id
            or not isinstance(report_hash, str) or not report_hash
            or report_hash != state.get("data_hash")
            or tuning.get("selected") != state.get("selected")):
        raise HTTPException(409, "Отчёт задания не соответствует сохранённому заданию.")
    key = uuid4().hex
    target = STORE / (key + ".joblib")
    try:
        shutil.copyfile(model_path, target)
        result = dict(id=key, date=datetime.now().isoformat(), config=cfg,
                      scores=report_data["scores"], run_id=run_id, job_id=run_id,
                      has_report=True)
        data_hash = report_data.get("data_hash") or (report_data.get("tuning") or {}).get("data_hash")
        if data_hash is not None:
            result["data_hash"] = data_hash
        if report_data.get("split_id") is not None:
            result["split_id"] = report_data["split_id"]
        if task_id is not None:
            result["task_id"] = task_id
        record("model", result)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return result


@app.post("/api/save")
def save(config: Config | TableConfig, run_id: UUID | None = None, task_id: UUID | None = None):
    cfg = config.model_dump()
    run_hex = run_id.hex if run_id else None
    if cfg.get("tuning"):
        requested_task = None
        queue = getattr(app.state, "jobs", None)
        if run_hex and queue is not None:
            try:
                state = queue.get(run_hex)
            except HTTPException:
                state = None
            if state and state.get("task_id"):
                requested_task = state["task_id"]
    else:
        requested_task = validate_task_id(task_id, cfg) if task_id else None
    with comparison_save_lock:
        if run_hex is not None:
            existing = existing_saved_run(run_hex, cfg)
            if existing is not None:
                return check_saved_task(existing, requested_task)
        if cfg.get("tuning"):
            return save_tuning(cfg, run_hex, requested_task)
        if cfg.get("comparison"):
            return save_comparison(cfg, run_hex, requested_task)
        return save_exact(cfg, run_hex, requested_task)


@app.get("/api/report/{model_id}")
def report(model_id: UUID):
    item = next((entry for entry in records("model") if entry.get("id") == model_id.hex), None)
    if item is None:
        raise HTTPException(404, "Сохранённое сравнение не найдено.")
    config = item.get("config") or {}
    if not (item.get("has_report") or config.get("comparison") or config.get("tuning")):
        raise HTTPException(404, "Полный отчёт не сохранялся.")
    if item.get("has_report") and not (STORE / (model_id.hex + ".joblib")).is_file():
        raise HTTPException(404, "Файл модели не найден.")
    result = compute("report", model=model_id.hex)
    if config.get("tuning") and not item.get("job_id"):
        from . import app as studio, tuning_links
        tuning_links.remember(studio, item, result)
    return result


@app.post("/api/predict/{model}")
def predict(model: str, file: UploadFile):
    if not any(item["id"] == model for item in records("model")):
        raise HTTPException(404, "Модель не найдена.")
    path = upload(file)
    out = STORE / (path.name + ".xlsx")
    try:
        compute("predict", model=model, file=path.name)
        return FileResponse(out, filename="predictions.xlsx", background=BackgroundTask(out.unlink))
    finally:
        path.unlink(missing_ok=True)


def text(cell):
    return "".join(cell["source"]).strip()


def plain(value):
    return re.sub(r"<[^>]+>", "", value).strip("# \n*")


@lru_cache(maxsize=3)
def _notebook_cells(path_text, mtime_ns, size):
    path = Path(path_text)
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    cells = document["cells"]
    if path.stem.startswith("L07_"):
        course_images.supplement(cells)
    metadata = document.get("metadata")
    github = isinstance(metadata, dict) and metadata.get("mlstudio_source") == "github"
    return cells, github


def _notebook(index):
    inspection = course_inspection()
    if not inspection.available:
        raise HTTPException(404, COURSE_UNAVAILABLE_DETAIL)
    if not 0 <= index < len(inspection.notebooks):
        raise HTTPException(404, "Лекция не найдена.")
    path = inspection.notebooks[index]
    try:
        stat = path.stat()
        return _notebook_cells(str(path), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(500, f"Не удалось прочитать ноутбук {path.name}: {exc}") from exc


def notebook(index):
    return _notebook(index)[0]


def catalog():
    with _course_lock:
        inspection = course_inspection()
        if not inspection.available:
            return []
        key = _course_cache["key"]
        if _course_cache["catalog"] is None or _course_cache["catalog_key"] != key:
            result = []
            cloud = course_cloud.lecture_cloud_links(inspection.notebooks)
            for i, path in enumerate(inspection.notebooks):
                cells, github = _notebook(i)
                chapters = [dict(start=j, title=plain(text(c).splitlines()[0]))
                            for j, c in enumerate(cells) if c["cell_type"] == "markdown"
                            and re.match(r"^#\s+", text(c))]
                if not chapters or chapters[0]["start"] != 2:
                    chapters.insert(0, dict(start=2, title="Введение"))
                for k, chapter in enumerate(chapters):
                    end = chapters[k+1]["start"] if k+1 < len(chapters) else len(cells)
                    chapter["images"] = sum(
                        len(course_images.IMAGE.findall(text(cell))) if cell["cell_type"] == "markdown"
                        else 0 if github
                        else sum(any(m in o.get("data", {}) for m in IMAGE_TYPES) for o in cell.get("outputs", []))
                        for cell in cells[chapter["start"]:end])
                result.append(dict(title=plain(text(cells[1])), chapters=chapters, **credits(path),
                                   **cloud[i], code=sum(c["cell_type"] == "code" for c in cells),
                                   github=github))
            _course_cache["catalog"] = result
            _course_cache["catalog_key"] = key
        return list(_course_cache["catalog"])


@app.get("/api/course")
def course():
    return catalog()


@app.get("/api/course/status")
def course_status():
    return course_inspection().as_dict()


@app.get("/api/materials")
def course_materials():
    inspection = course_inspection()
    if not inspection.available:
        return materials.inventory([], [], notebook, STORE / "datasets")
    return materials.inventory(catalog(), inspection.notebooks, notebook, STORE / "datasets")


@app.get("/api/course/{index}/pdf")
def course_pdf(index: int):
    inspection = course_inspection()
    pdf = lecture_pdf(inspection.notebooks[index]) if (
        inspection.available and 0 <= index < len(inspection.notebooks)
    ) else None
    if not pdf:
        raise HTTPException(404, "PDF лекции не найден.")
    return FileResponse(pdf, media_type="application/pdf", filename=pdf.name, content_disposition_type="inline")


IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp", "image/svg+xml")


@app.get("/api/momentum")
def momentum_fallback():
    return Response(course_images.MOMENTUM_SVG, media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/illustrations/reserve/{name}")
def reserve_illustration(name: str):
    blob = course_images.reserve_bytes(name)
    if blob is None:
        raise HTTPException(404, "Изображение не найдено.")
    return Response(blob, media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/illustrations/{name}")
def illustration(name: str):
    if not re.fullmatch(r"[a-f0-9]{64}\.(png|jpe?g|gif|webp)", name) or not (course_images.CACHE / name).is_file():
        raise HTTPException(404, "Изображение не найдено.")
    return FileResponse(course_images.CACHE / name, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/animations/reserve/{lecture}/{name}")
def reserve_animation(lecture: str, name: str):
    blob = course_images.reserve_animation_bytes(lecture, name)
    if blob is None:
        raise HTTPException(404, "Анимация не найдена.")
    return Response(blob, media_type="image/gif",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/animations/{lecture}/{name}")
def animation(lecture: str, name: str):
    path = course_images.supplied_gif(lecture, name)
    if not path:
        raise HTTPException(404, "GIF не найден.")
    return FileResponse(path, media_type="image/gif")


EXPLANATIONS = {module.INDEX: module for module in (l01_explanations, l04_explanations, l05_explanations, l06_explanations, l07_explanations, l08_explanations, l09_explanations, l10_explanations, l11_explanations, l12_explanations, l13_explanations, l14_explanations, l15_explanations)}


@app.get("/api/course/{index}/explanations")
def course_explanations(index: int):
    module = EXPLANATIONS.get(index)
    if module is None:
        raise HTTPException(404, "Пояснения к этой лекции недоступны.")
    return {"explanations": module.explanations()}


MARKDOWN_EXPLANATIONS = {
    l01_explanations.INDEX: l01_explanations,
    l04_explanations.INDEX: l04_explanations,
    l05_explanations.INDEX: l05_explanations,
    l06_explanations.INDEX: l06_explanations,
    l07_explanations.INDEX: l07_explanations,
    l08_explanations.INDEX: l08_explanations,
    l09_explanations.INDEX: l09_explanations,
    l10_explanations.INDEX: l10_explanations,
    l11_explanations.INDEX: l11_explanations,
    l12_explanations.INDEX: l12_explanations,
    l13_explanations.INDEX: l13_explanations,
    l14_explanations.INDEX: l14_explanations,
    l15_explanations.INDEX: l15_explanations,
}


@app.get("/api/course/{index}/markdown-explanations")
def course_markdown_explanations(index: int):
    module = MARKDOWN_EXPLANATIONS.get(index)
    if module is None or not hasattr(module, "markdown_blocks"):
        raise HTTPException(404, "Пояснения к блокам кода в Markdown этой лекции недоступны.")
    return {"blocks": module.markdown_blocks()}


@app.get("/api/course/{index}/{chapter}")
def section(index: int, chapter: int):
    cells = notebook(index)
    inspection = course_inspection()
    lectures = catalog()
    if (
        not inspection.available
        or not 0 <= index < len(inspection.notebooks)
        or index >= len(lectures)
    ):
        raise HTTPException(404, "Лекция не найдена.")
    chapters = lectures[index]["chapters"]
    if not 0 <= chapter < len(chapters):
        raise HTTPException(404, "Раздел не найден.")
    start = chapters[chapter]["start"]
    end = chapters[chapter + 1]["start"] if chapter + 1 < len(chapters) else len(cells)
    output = []
    github = bool(lectures[index].get("github"))
    for j in range(start, end):
        cell = cells[j]
        results = []
        for o in ([] if github else cell.get("outputs", [])):
            data = o.get("data", {})
            mime = next((m for m in IMAGE_TYPES if m in data), None)
            if mime:
                raw = "".join(data[mime])
                if mime == "image/svg+xml":
                    raw = base64.b64encode(raw.encode()).decode()
                results.append({"image": raw, "mime": mime})
            elif "text/plain" in data or o.get("name") in ("stdout", "stderr"):
                raw = "".join(data.get("text/plain", o.get("text", "")))
                results.append({"text": raw, "stderr": o.get("name") == "stderr"})
        source = text(cell)
        links = {}
        if cell["cell_type"] == "markdown":
            source = course_images.localize(source, inspection.notebooks[index].stem[:3], links)
        output.append(dict(id=j, type=cell["cell_type"], source=source, results=results, links=links))
    return output


from . import studio_tasks, experiment_log, result_actions
studio_tasks.register(app)
experiment_log.register(app)
result_actions.register(app)


@app.get("/")
def studio_page():
    # Корневой HTML ссылается на имена модулей текущей сборки Vite.
    return FileResponse(ROOT / "frontend" / "dist" / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=ROOT / "frontend" / "dist", html=True))
