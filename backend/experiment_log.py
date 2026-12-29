"""Единый журнал экспериментов NAV-06 (только чтение, без загрузки весов)."""
import json
import math
import re
import sqlite3
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from threading import Lock
from urllib.parse import quote

from fastapi import FastAPI, HTTPException

SOURCES = {"classic", "single", "comparison", "job", "neural", "tuning"}
HEX32 = re.compile(r"[0-9a-f]{32}")
UUID_LIKE = re.compile(r"[0-9a-fA-F]{8}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{4}-?[0-9a-fA-F]{12}")
CLASSIC_ALGORITHMS = {"knn", "tree", "linear", "gd"}
ALGORITHM_LABELS = {
    "knn": "Метод k-ближайших соседей", "tree": "Дерево решений",
    "linear": "Линейная регрессия", "gd": "Градиентный спуск",
}
ESTIMATOR_LABELS = {
    "baseline": "Базовая модель", "tree": "Дерево решений",
    "forest": "Случайный лес", "boost": "Градиентный бустинг",
}
BUILTIN_DATASETS = {"iris": "Iris", "wine": "Wine", "moons": "Moons",
                    "students": "Students", "titanic": "Titanic"}
JOB_STATUSES = {
    "queued": "queued", "running": "running", "finalizing": "running",
    "ready": "choice", "complete": "complete", "cancelled": "cancelled",
    "timeout": "stopped", "error": "error",
}
NEURAL_STATUSES = {"running": "running", "testing": "running", "done": "complete",
                   "cancelled": "cancelled", "error": "error"}
VISION_FAMILIES = {"vgg", "inception", "resnet", "resnext"}
VISION_WIDTHS = {16, 32, 64}
LATENT_VARIANTS = {"ae", "vae", "cvae"}
GEN_VARIANTS = {"dcgan", "cgan", "ddpm"}
IMAGE_VARIANTS = {"dcgan", "cgan", "ddpm", "vae", "lora"}
NEURAL = {
    "mlp": ("Нейронная сеть MLP", "lab/l05", "MNIST"),
    "cnn": ("Свёрточная сеть CNN", "lab/l06/cnn", "MNIST"),
    "study": ("Режимы обучения", "lab/l07/training", "MNIST"),
    "vision": ("Архитектуры CNN", "lab/l08", "MNIST"),
    "forecast": ("Прогноз пассажиропотока", "lab/l09/forecast", "AirPassengers"),
    "char": ("Генерация текста", "lab/l09/text", "Текст"),
    "news": ("Классификация новостей", "lab/l10/news", "BBC"),
    "latent": ("Автоэнкодер", "lab/l12", "MNIST"),
    "generative": ("Генеративная модель", "lab/l13", "Fashion-MNIST"),
    "images": ("Свои изображения", "lab/l13/images", ""),
    "rl_cartpole": ("CartPole", "lab/l15/cartpole", "CartPole"),
}
METRIC_LABELS = {"f1": "F1 macro", "accuracy": "Точность", "mae": "MAE",
                 "rmse": "RMSE", "r2": "R²"}
SECRET_WORDS = ("password", "passwd", "secret", "token", "api_key", "apikey",
                "authorization", "credential", "private_key", "access_key",
                "session_key", "cookie")
_CACHE = OrderedDict()
_CACHE_LIMIT = 128
_CACHE_LOCK = Lock()


def _read_json(path):
    try:
        with path.open("r", encoding="utf8") as stream:
            return json.load(stream), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, str(exc) or "ошибка чтения"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _iso(value, fallback_path=None):
    if isinstance(value, str) and value.strip():
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            return value
        except ValueError:
            pass
    if fallback_path is not None:
        try:
            return datetime.fromtimestamp(fallback_path.stat().st_mtime).isoformat()
        except OSError:
            pass
    return "1970-01-01T00:00:00"


def _norm_id(value):
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    return value.replace("-", "").lower() if UUID_LIKE.fullmatch(value) else value


def _summary(kind, path, builder):
    with _CACHE_LOCK:
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (kind, str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        value = builder(path)
        _CACHE[key] = value
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_LIMIT:
            _CACHE.popitem(last=False)
        return value


def _report_summary(path):
    data, error = _read_json(path)
    if error or not isinstance(data, dict):
        return {"error": error or "ожидался объект", "scores": {}}
    raw = data.get("scores")
    scores = ({key: float(value) for key, value in raw.items()
               if key in METRIC_LABELS and _finite(value)}
              if isinstance(raw, dict) else {})
    return {"scores": scores}


def _result_summary(path):
    data, error = _read_json(path)
    if error or not isinstance(data, dict):
        return {"metric": None, "epochs_done": 0, "has_test": False}
    history = data.get("history")
    return {"metric": _neural_metric(data),
            "epochs_done": len(history) if isinstance(history, list) else 0,
            "has_test": bool(data.get("test"))}


def _dataset_label(dataset_id, names, store):
    if not isinstance(dataset_id, str) or not dataset_id:
        return ""
    if dataset_id in names:
        return names[dataset_id]
    if dataset_id in BUILTIN_DATASETS:
        return BUILTIN_DATASETS[dataset_id]
    if re.fullmatch(r"images-[0-9a-f]{32}", dataset_id):
        manifest, _ = _read_json(store / "datasets" / dataset_id / "source.json")
        if isinstance(manifest, dict) and isinstance(manifest.get("title"), str):
            return manifest["title"] or dataset_id
    return dataset_id


def _estimator_label(cfg):
    estimator = cfg.get("estimator")
    if estimator == "linear":
        return "Логистическая регрессия" if cfg.get("task") == "classification" else "Линейная регрессия"
    return ESTIMATOR_LABELS.get(estimator, "Табличная модель")


def _title(body, method, dataset_id, names, store):
    name = body.get("name") if isinstance(body, dict) else None
    if isinstance(name, str) and name.strip():
        return name.strip()
    label = _dataset_label(dataset_id, names, store)
    return " · ".join(part for part in (method, label) if part) or "Эксперимент"


def _metric_for_key(scores, key, sample):
    if not isinstance(scores, dict) or not _finite(scores.get(key)):
        return None
    return {"label": METRIC_LABELS.get(key, key), "value": float(scores[key]), "sample": sample}


def _metric_from_scores(scores, cfg, sample="тест"):
    if not isinstance(scores, dict):
        return None
    requested = next((cfg.get(mode).get("metric") for mode in ("tuning", "comparison")
                      if isinstance(cfg.get(mode), dict)
                      and isinstance(cfg.get(mode).get("metric"), str)), None)
    if requested in METRIC_LABELS:
        metric = _metric_for_key(scores, requested, sample)
        if metric:
            return metric
    regression = ("r2" in scores or cfg.get("task") == "regression"
                  or (cfg.get("algorithm") in ("linear", "gd")
                      and cfg.get("target") is not None
                      and not any(key in scores for key in ("accuracy", "f1", "correct", "total"))))
    for key in (("rmse", "mae", "r2") if regression else ("f1", "accuracy")):
        metric = _metric_for_key(scores, key, sample)
        if metric:
            return metric
    return None


def _neural_metric(result):
    if not isinstance(result, dict):
        return None
    test = result.get("test")
    if isinstance(test, dict):
        for key, label in (("accuracy", "Точность"), ("macro_f1", "F1 macro"),
                           ("rolling_rmse", "RMSE (рекурсивный)"), ("rmse", "RMSE"),
                           ("score", "Оценка")):
            if _finite(test.get(key)):
                return {"label": label, "value": float(test[key]), "sample": "тест"}
    validation = result.get("validation")
    if isinstance(validation, dict):
        nested = validation.get("transformer")
        if isinstance(nested, dict):
            for key, label in (("macro_f1", "F1 macro"), ("accuracy", "Точность")):
                if _finite(nested.get(key)):
                    return {"label": label, "value": float(nested[key]), "sample": "валидация"}
        for key, label in (("rolling_rmse", "RMSE (рекурсивный)"), ("rmse", "RMSE"),
                           ("macro_f1", "F1 macro"), ("accuracy", "Точность"),
                           ("mse", "MSE"), ("loss", "Потеря")):
            if _finite(validation.get(key)):
                return {"label": label, "value": float(validation[key]), "sample": "валидация"}
        if _finite(validation):
            return {"label": "Оценка", "value": float(validation), "sample": "валидация"}
    if _finite(result.get("best_score")):
        return {"label": "Лучшая награда", "value": float(result["best_score"]), "sample": "обучение"}
    history = result.get("history")
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        last = history[-1]
        for key, label, sample in (
                ("val_accuracy", "Точность (валидация)", "валидация"),
                ("val_rmse", "RMSE (валидация)", "валидация"),
                ("val_loss", "Потеря (валидация)", "валидация"),
                ("evaluation", "Оценка", "валидация"),
                ("macro_f1", "F1 macro", "обучение"), ("accuracy", "Точность", "обучение"),
                ("reward", "Награда", "обучение"), ("loss", "Потеря", "обучение")):
            if _finite(last.get(key)):
                return {"label": label, "value": float(last[key]), "sample": sample}
    return None


def _trial_metric(trials, cfg):
    if not isinstance(trials, list):
        return None
    means = [trial["mean"] for trial in trials
             if isinstance(trial, dict) and _finite(trial.get("mean"))]
    if not means:
        return None
    tuning = cfg.get("tuning") if isinstance(cfg, dict) else None
    name = tuning.get("metric") if isinstance(tuning, dict) else None
    return {"label": METRIC_LABELS.get(name, "Оценка"), "value": float(max(means)),
            "sample": "кросс-валидация"}


def _job_progress(status, job):
    total = job.get("total") if isinstance(job.get("total"), int) and not isinstance(job.get("total"), bool) else None
    if total is None or total < 0:
        cfg = job.get("config") if isinstance(job.get("config"), dict) else {}
        tuning = cfg.get("tuning") if isinstance(cfg.get("tuning"), dict) else {}
        total = tuning.get("trials") if isinstance(tuning.get("trials"), int) else None
    trials = job.get("trials") if isinstance(job.get("trials"), list) else []
    done = len(trials)
    selected = job.get("selected") if isinstance(job.get("selected"), int) and not isinstance(job.get("selected"), bool) else None
    if status == "queued":
        if selected is not None and total:
            return f"Финальный тест в очереди · попытка {selected + 1} из {total}"
        return "Задание в очереди"
    if status in ("running", "finalizing"):
        if selected is not None and total:
            return f"Финальный тест · попытка {selected + 1} из {total}"
        return f"Попыток завершено: {done} из {total}" if total else "Подбор выполняется"
    if status == "ready":
        return f"Попыток завершено: {done} из {total}" if total else "Выберите попытку"
    return None


def _neural_progress(status, cfg, epochs_done):
    if status not in ("running", "testing"):
        return None
    epochs = cfg.get("epochs") if isinstance(cfg.get("epochs"), int) and not isinstance(cfg.get("epochs"), bool) else None
    if status == "testing":
        return f"Финальный тест · эпоха {epochs_done} из {epochs}" if epochs else "Финальный тест"
    return f"Эпоха {epochs_done} из {epochs}" if epochs else "Обучение выполняется"


def _neural_kind(config):
    if "architecture" not in config:
        return "mlp", None  # исторический контракт: только отсутствие ключа означает MLP
    kind = config.get("architecture")
    if not isinstance(kind, str) or kind not in NEURAL:
        return None, "неизвестная архитектура"
    if kind == "latent":
        variant = config.get("variant")
        if not isinstance(variant, str) or variant not in LATENT_VARIANTS:
            return None, "неизвестный вариант автоэнкодера"
    elif kind == "generative":
        variant = config.get("variant")
        if not isinstance(variant, str) or variant not in GEN_VARIANTS:
            return None, "неизвестный вариант генеративной модели"
    elif kind == "images":
        variant = config.get("variant")
        if not isinstance(variant, str) or variant not in IMAGE_VARIANTS:
            return None, "неизвестный вариант обучения изображений"
    elif kind == "vision":
        family, width = config.get("family"), config.get("hidden", config.get("width"))
        if (not isinstance(family, str) or family not in VISION_FAMILIES
                or not isinstance(width, int) or isinstance(width, bool) or width not in VISION_WIDTHS):
            return None, "некорректная архитектура или ширина L08"
    elif kind == "rl_cartpole" and "algorithm" in config and not isinstance(config.get("algorithm"), str):
        return None, "некорректный алгоритм CartPole"
    return kind, None


def _neural_route(kind, cfg, run_id):
    safe_id = quote(run_id, safe="")
    if kind == "vision":
        return "lab/l08", f"#lab/l08/training/{cfg['family']}/{cfg['hidden'] if 'hidden' in cfg else cfg['width']}?run={safe_id}"
    if kind == "latent":
        return f"lab/l12/{cfg['variant']}", f"#lab/l12/{cfg['variant']}?run={safe_id}"
    if kind == "generative":
        path = "lab/l13/ddpm" if cfg["variant"] == "ddpm" else "lab/l13/gan"
        return path, f"#{path}?run={safe_id}"
    path = NEURAL[kind][1]
    return path, f"#{path}?run={safe_id}"


def _neural_method(kind, cfg):
    if kind == "latent":
        return {"ae": "Автоэнкодер", "vae": "VAE", "cvae": "CVAE"}[cfg["variant"]]
    if kind == "generative":
        return {"dcgan": "DCGAN", "cgan": "CGAN", "ddpm": "DDPM"}[cfg["variant"]]
    if kind == "images":
        return "Свои изображения (LoRA)" if cfg["variant"] == "lora" else "Свои изображения"
    if kind == "rl_cartpole":
        algorithm = str(cfg.get("algorithm") or "").upper()
        return f"CartPole ({algorithm})" if algorithm else "CartPole"
    return NEURAL[kind][0]


def _neural_title(kind, cfg, dataset_label):
    if kind == "char":
        return "Генерация текста"
    if kind == "images":
        return f"Свои изображения · {dataset_label}" if dataset_label else "Свои изображения"
    if kind == "latent":
        method = _neural_method(kind, cfg)
        if method in ("VAE", "CVAE"):
            return f"Вариационный автоэнкодер ({method}) · {dataset_label or 'MNIST'}"
        return f"Автоэнкодер · {dataset_label or 'MNIST'}"
    if kind == "generative":
        return f"Обучение {_neural_method(kind, cfg)} · {dataset_label or 'Fashion-MNIST'}"
    if kind == "rl_cartpole":
        algorithm = str(cfg.get("algorithm") or "").upper()
        return f"Обучение CartPole · {algorithm}" if algorithm else "Обучение CartPole"
    if kind == "forecast":
        return "Прогноз пассажиропотока · AirPassengers"
    return f"{NEURAL[kind][0]} · {dataset_label}" if dataset_label else NEURAL[kind][0]


def _sanitize(value):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
            if (name in {"key", "secret", "token", "password"}
                    or name.endswith(("_key", "_token", "_secret", "_password"))
                    or any(word in name for word in SECRET_WORDS)):
                continue
            result[key] = _sanitize(item)
        return result
    return [_sanitize(item) for item in value] if isinstance(value, list) else value


def _empty_entry(**values):
    entry = {
        "source": values["source"], "id": values["id"], "date": values["date"],
        "status": values["status"], "title": values["title"], "tool": values["tool"],
        "href": values["href"], "model_ids": list(values.get("model_ids") or []),
        "available": bool(values.get("available", True)),
    }
    for key in ("dataset", "method", "target", "metric", "progress", "task_id", "error"):
        value = values.get(key)
        if value is not None and value != "":
            entry[key] = value
    return entry


def _read_library(store, warnings):
    path = store / "studio.db"
    if not path.exists():
        warnings.append("Сохранённые модели недоступны: файл studio.db не найден.")
        return {}, []
    if not path.is_file():
        warnings.append("Не удалось прочитать сохранённые модели: studio.db не является файлом.")
        return {}, []
    try:
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error as exc:
        warnings.append(f"Не удалось открыть сохранённые модели: {exc}.")
        return {}, []
    try:
        try:
            rows = con.execute("SELECT kind, id, body FROM library ORDER BY rowid DESC").fetchall()
        except sqlite3.Error as exc:
            warnings.append(f"Не удалось прочитать таблицу сохранённых моделей: {exc}.")
            return {}, []
    finally:
        con.close()
    names, models = {}, []
    for kind, item_id, body_text in rows:
        try:
            body = json.loads(body_text)
        except (TypeError, ValueError):
            warnings.append(f"Запись библиотеки {item_id}: повреждённый JSON, пропущена.")
            continue
        if not isinstance(body, dict):
            warnings.append(f"Запись библиотеки {item_id}: ожидался объект JSON, пропущена.")
            continue
        if kind == "dataset":
            if isinstance(body.get("name"), str) and body["name"].strip():
                names[item_id] = body["name"].strip()
            continue
        if kind != "model":
            continue
        if not isinstance(item_id, str) or not item_id:
            warnings.append("Запись модели без идентификатора пропущена.")
            continue
        models.append((item_id, body))
    return names, models


def _read_jobs(store, warnings):
    directory = store / "jobs"
    jobs = {}
    if not directory.exists():
        return jobs
    if not directory.is_dir():
        warnings.append("Источник заданий подбора недоступен: storage/jobs не является папкой.")
        return jobs
    try:
        folders = list(directory.iterdir())
    except OSError as exc:
        warnings.append(f"Не удалось прочитать задания подбора: {exc}.")
        return jobs
    for folder in sorted(folders, key=lambda path: path.name):
        if not folder.is_dir() or not HEX32.fullmatch(folder.name):
            continue
        path = folder / "status.json"
        if not path.exists():
            continue
        data, error = _read_json(path)
        if error or not isinstance(data, dict):
            warnings.append(f"Задание {folder.name}: повреждён status.json, запись пропущена.")
            continue
        job_id = data.get("id")
        if not isinstance(job_id, str) or not job_id:
            warnings.append(f"Задание {folder.name}: нет корректного id, запись пропущена.")
            continue
        if not isinstance(data.get("status"), str):
            warnings.append(f"Задание {folder.name}: некорректный status, запись пропущена.")
            continue
        cfg = data.get("config")
        if (not isinstance(cfg, dict) or cfg.get("algorithm") != "table"
                or not isinstance(cfg.get("tuning"), dict)):
            warnings.append(f"Задание {folder.name}: некорректный config, запись пропущена.")
            continue
        key = _norm_id(job_id) or folder.name
        if key in jobs:
            warnings.append(f"Задание {folder.name}: повторяющийся id {job_id}, пропущено.")
            continue
        jobs[key] = (folder, data)
    return jobs


def _build_job_entry(folder, raw, store, names, warnings):
    folder_id = raw["id"]
    cfg = raw["config"]
    raw_status = raw["status"]
    status = JOB_STATUSES.get(raw_status, "unknown")
    dataset_id = cfg.get("dataset") if isinstance(cfg.get("dataset"), str) else None
    method = _estimator_label(cfg)
    title = _title(raw, method, dataset_id, names, store)
    target = cfg.get("target") if isinstance(cfg.get("target"), str) else None
    task_id = raw.get("task_id") if isinstance(raw.get("task_id"), str) and raw.get("task_id") else None
    error = raw.get("error") if isinstance(raw.get("error"), str) and raw.get("error") else None
    if raw_status == "timeout" and not error:
        error = "Время подбора истекло."
    metric, available = None, True
    report_path = folder / "report.json"
    if status == "complete":
        missing = []
        if report_path.is_file():
            summary = _summary("report", report_path, _report_summary)
            if summary.get("error"):
                warnings.append(f"Задание {folder_id}: повреждён report.json.")
            metric = _metric_from_scores(summary.get("scores"), cfg, "тест")
        else:
            missing.append("report.json")
        if not (folder / "model.joblib").is_file():
            missing.append("model.joblib")
        if missing:
            available = False
            error = "Не найдены файлы задания: " + ", ".join(missing) + "."
    if metric is None:
        metric = _trial_metric(raw.get("trials"), cfg)
    entry = _empty_entry(
        source="job", id=folder_id, date=_iso(raw.get("date"), folder), status=status,
        title=title, tool="practice", href=f"#practice/job/{quote(folder_id, safe='')}",
        dataset=dataset_id, method=method, target=target, metric=metric,
        progress=_job_progress(raw_status, raw), task_id=task_id,
        available=available, error=error,
    )
    return entry, cfg


def _build_model_record(model_id, body, store, names):
    cfg = body.get("config")
    if not isinstance(cfg, dict):
        return None, "конфиг не является объектом"
    algorithm = cfg.get("algorithm")
    if not isinstance(algorithm, str) or (algorithm not in CLASSIC_ALGORITHMS and algorithm != "table"):
        return None, "неизвестный или некорректный алгоритм"
    if algorithm == "table":
        for key in ("tuning", "comparison"):
            if cfg.get(key) is not None and not isinstance(cfg.get(key), dict):
                return None, f"поле {key} должно быть объектом"
        if cfg.get("tuning"):
            source = "tuning"
        elif cfg.get("comparison"):
            source = "comparison"
        else:
            source = "single"
        method, tool = _estimator_label(cfg), "practice"
        href = f"#practice/saved/{quote(model_id, safe='')}"
    else:
        source, method = "classic", ALGORITHM_LABELS[algorithm]
        tool = f"lab/{algorithm}"
        href = f"#models/classic/{quote(model_id, safe='')}"
    dataset_id = cfg.get("dataset") if isinstance(cfg.get("dataset"), str) else None
    target = cfg.get("target") if isinstance(cfg.get("target"), str) else None
    title = _title(body, method, dataset_id, names, store)
    metric = _metric_from_scores(body.get("scores"), cfg, "тест")
    task_id = body.get("task_id") if isinstance(body.get("task_id"), str) and body.get("task_id") else None
    artifact = store / f"{model_id}.joblib"
    declared = body.get("available")
    available = artifact.is_file() and (declared if isinstance(declared, bool) else True)
    error = None
    if not artifact.is_file():
        error = "Файл модели не найден."
    elif available is False:
        error = body.get("error") if isinstance(body.get("error"), str) and body.get("error") else "Модель недоступна."
    date = body.get("date")
    date = _iso(date) if isinstance(date, str) and date.strip() else _iso(None, artifact)
    entry = _empty_entry(
        source=source, id=model_id, date=date, status="complete",
        title=title, tool=tool, href=href, model_ids=[model_id],
        dataset=dataset_id, method=method, target=target, metric=metric,
        task_id=task_id, available=available, error=error,
    )
    return {
        "id": model_id, "body": body, "config": cfg, "source": source, "entry": entry,
        "job_id": body.get("job_id") if isinstance(body.get("job_id"), str) else None,
        "run_id": body.get("run_id") if isinstance(body.get("run_id"), str) else None,
    }, None


def _read_neural_run(store, folder, warnings, restart=False):
    run_id = folder.name
    config, error = _read_json(folder / "config.json")
    if error or not isinstance(config, dict):
        warnings.append(f"Запуск {run_id}: не удалось прочитать config.json, запись пропущена.")
        return None, None
    kind, problem = _neural_kind(config)
    if problem:
        warnings.append(f"Запуск {run_id}: {problem}, запись пропущена.")
        return None, None
    meta = {}
    meta_path = folder / "status.json"
    if meta_path.exists():
        loaded, meta_error = _read_json(meta_path)
        if not meta_error and isinstance(loaded, dict):
            raw_status = loaded.get("status")
            if "status" in loaded and not isinstance(raw_status, str):
                warnings.append(f"Запуск {run_id}: некорректный status, запись пропущена.")
                return None, None
            if isinstance(raw_status, str) and raw_status not in NEURAL_STATUSES:
                warnings.append(f"Запуск {run_id}: неизвестный status, запись пропущена.")
                return None, None
            meta = loaded
    raw_status = meta.get("status")
    status = NEURAL_STATUSES.get(raw_status, "cancelled")
    result_path = folder / "result.json"
    summary = (_summary("result", result_path, _result_summary)
               if result_path.is_file() else {"metric": None, "epochs_done": 0, "has_test": False})
    run_error = meta.get("error")
    run_error = run_error if isinstance(run_error, str) and run_error else None
    if restart and raw_status in ("running", "testing"):
        # Ленивый restore() ещё не выполнялся: активный статус с диска остался от старого процесса.
        if summary.get("has_test"):
            status, run_error = "complete", None
        else:
            status, run_error = "stopped", "Сервер был остановлен. Сохранённые эпохи оставлены без изменений."
        raw_status = None
    created = meta.get("created")
    date = _iso(created if isinstance(created, str) and created.strip() else None, folder)
    dataset_id = config.get("dataset") if isinstance(config.get("dataset"), str) else None
    dataset_label = (_dataset_label(dataset_id, {}, store)
                     if kind == "images" and dataset_id else NEURAL[kind][2])
    tool, href = _neural_route(kind, config, run_id)
    target = config.get("target") if isinstance(config.get("target"), str) else None
    task_id = config.get("task_id") if isinstance(config.get("task_id"), str) and config.get("task_id") else None
    entry = _empty_entry(
        source="neural", id=run_id, date=date, status=status,
        title=_neural_title(kind, config, dataset_label), tool=tool, href=href,
        dataset=dataset_id, method=_neural_method(kind, config), target=target,
        metric=summary.get("metric"),
        progress=_neural_progress(raw_status, config, summary.get("epochs_done", 0)),
        task_id=task_id, available=True, error=run_error,
    )
    return entry, config


def _read_neural(store, warnings, restart=False):
    directory = store / "neural"
    entries, configs = [], {}
    if not directory.exists():
        return entries, configs
    if not directory.is_dir():
        warnings.append("Источник нейросетевых запусков недоступен: storage/neural не является папкой.")
        return entries, configs
    try:
        folders = list(directory.iterdir())
    except OSError as exc:
        warnings.append(f"Не удалось прочитать нейросетевые запуски: {exc}.")
        return entries, configs
    for folder in sorted(folders, key=lambda path: path.name):
        if not folder.is_dir() or not HEX32.fullmatch(folder.name):
            continue
        entry, config = _read_neural_run(store, folder, warnings, restart)
        if entry is not None:
            entries.append(entry)
            configs[entry["id"]] = config
    return entries, configs


def _same_store(store, studio):
    try:
        return Path(studio.STORE).resolve() == Path(store).resolve()
    except (AttributeError, TypeError, OSError):
        return False


def _restart_mode(store, studio, restart):
    if isinstance(restart, bool):
        return restart
    if studio is None or not _same_store(store, studio):
        return False
    neural = getattr(studio, "neural", None)
    if neural is None or not hasattr(neural, "runs"):
        return False
    return getattr(neural, "runs", None) is None


def _verified_job(record, job_id, raw_jobs):
    cfg = record["config"]
    if not (isinstance(cfg.get("tuning"), dict) and cfg.get("tuning") and not cfg.get("comparison")):
        return None, "конфигурация не является подбором"
    key = _norm_id(job_id)
    if not key or key not in raw_jobs:
        return None, "задание не найдено"
    folder, raw = raw_jobs[key]
    if raw.get("id") != folder.name:
        return None, "ID status.json не совпадает с папкой"
    if _norm_id(raw.get("id")) != _norm_id(job_id):
        return None, "ID задания не совпадает"
    if raw.get("status") != "complete":
        return None, "задание не завершено"
    job_cfg = raw.get("config")
    if not isinstance(job_cfg, dict) or not (job_cfg.get("tuning") and not job_cfg.get("comparison")):
        return None, "конфигурация задания не является подбором"
    if job_cfg != cfg:
        return None, "конфигурация не совпадает"
    body = record["body"]
    for field in ("dataset", "target"):
        value = body.get(field)
        if isinstance(value, str) and value and job_cfg.get(field) != value:
            return None, f"поле {field} не совпадает"
    model_task = body.get("task_id") if isinstance(body.get("task_id"), str) and body.get("task_id") else None
    job_task = raw.get("task_id") if isinstance(raw.get("task_id"), str) and raw.get("task_id") else None
    if not job_task and isinstance(job_cfg.get("task_id"), str) and job_cfg.get("task_id"):
        job_task = job_cfg["task_id"]
    if model_task and job_task and model_task != job_task:
        return None, "task_id не совпадает"
    run_id = record["run_id"]
    if run_id and _norm_id(run_id) != _norm_id(raw["id"]):
        return None, "run_id не совпадает"
    return key, None


def collect(store, studio=None, restart=None):
    """Build compact journal entries; studio is used only when its STORE matches."""
    store = Path(store)
    warnings = []
    names, models = _read_library(store, warnings)
    raw_jobs = _read_jobs(store, warnings)
    restart = _restart_mode(store, studio, restart)
    neural_entries, neural_configs = _read_neural(store, warnings, restart)
    job_entries, job_configs, job_model_ids = {}, {}, {}
    for key, (folder, raw) in raw_jobs.items():
        entry, cfg = _build_job_entry(folder, raw, store, names, warnings)
        job_entries[key] = entry
        job_configs[key] = cfg
        job_model_ids[key] = []

    cached_links = {}
    if studio is not None and _same_store(store, studio):
        from . import tuning_links
        try:
            cached = tuning_links.lookup(studio, [body for _, body in models])
            if isinstance(cached, dict):
                cached_links = cached
        except Exception as exc:
            warnings.append(f"Не удалось прочитать индекс старых подборов: {exc}.")

    details, model_entries = {}, []
    for model_id, body in models:
        record, problem = _build_model_record(model_id, body, store, names)
        if record is None:
            warnings.append(f"Запись модели {model_id}: {problem}, пропущена.")
            continue
        entry = record["entry"]
        details[(record["source"], model_id)] = (entry, record["config"])
        if record["source"] != "tuning":
            model_entries.append(entry)
            continue
        job_id = record["job_id"]
        if not job_id:
            cached = cached_links.get(model_id)
            if isinstance(cached, str) and cached:
                job_id = cached
        if not job_id:
            job_id = record["run_id"]
        key, reason = _verified_job(record, job_id, raw_jobs) if job_id else (None, None)
        if key is None and job_id:
            warnings.append(f"Модель {model_id}: связь с заданием {job_id} не подтверждена "
                            f"({reason}), запись показана отдельно.")
        if key is not None:
            job_model_ids[key].append(model_id)
        else:
            model_entries.append(entry)

    for key, entry in job_entries.items():
        entry["model_ids"] = list(job_model_ids.get(key) or [])
        details[("job", entry["id"])] = (entry, job_configs.get(key, {}))
    for entry in neural_entries:
        details[("neural", entry["id"])] = (entry, neural_configs.get(entry["id"], {}))

    items = model_entries + list(job_entries.values()) + neural_entries

    def sort_key(entry):
        try:
            moment = datetime.fromisoformat(entry["date"].replace("Z", "+00:00")).replace(tzinfo=None)
        except (TypeError, ValueError):
            moment = datetime.min
        return moment, entry["source"], entry["id"]

    items.sort(key=sort_key, reverse=True)
    return items, warnings, details


def register(app: FastAPI):
    def context():
        from backend import app as studio
        return studio, Path(studio.STORE)

    @app.get("/api/experiments")
    def experiments():
        studio, store = context()
        items, warnings, _ = collect(store, studio)
        return {"items": items, "warnings": warnings}

    @app.get("/api/experiments/{source}/{id}")
    def experiment(source: str, id: str):
        if source not in SOURCES:
            raise HTTPException(404, "Запись эксперимента не найдена.")
        studio, store = context()
        _, _, details = collect(store, studio)
        found = details.get((source, id))
        if found is None:
            raise HTTPException(404, "Запись эксперимента не найдена.")
        entry, config = found
        return {**entry, "config": _sanitize(config)}
