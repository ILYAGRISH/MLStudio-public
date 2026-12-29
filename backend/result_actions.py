"""NAV-07: переименование, удаление и сравнение сохранённых моделей.

Работает только с доверенными локальными метаданными (library, status.json)
и не загружает веса моделей.
"""
import json
import math
import os
import shutil
from contextlib import closing, nullcontext
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .split_identity import split_id

JOB_ACTIVE = ("queued", "running", "finalizing")
NEURAL_ACTIVE = ("running", "testing")
CLASSIC_CLASSIFICATION = ("knn", "tree")
CLASSIC_REGRESSION = ("linear", "gd")
TASKS = ("classification", "regression")
TEST_METRICS = {
    "classification": ("accuracy", "f1"),
    "regression": ("r2", "mae", "rmse"),
}
METRIC_LABELS = {
    "accuracy": "Accuracy", "f1": "F1 macro",
    "r2": "R²", "mae": "MAE", "rmse": "RMSE",
}
SELECTION_METRICS = {
    "classification": {"accuracy", "f1"},
    "regression": {"mae", "rmse"},
}


class RenameRequest(BaseModel):
    name: str


def _uuid_hex(value, field="id"):
    try:
        return UUID(str(value)).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(422, f"Некорректный идентификатор {field}.") from exc


def _clean_name(value):
    name = value.strip() if isinstance(value, str) else ""
    if not name:
        raise HTTPException(422, "Имя не может быть пустым.")
    if len(name) > 200:
        raise HTTPException(422, "Имя не должно превышать 200 символов.")
    if any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise HTTPException(422, "Имя не должно содержать управляющие символы.")
    return name


def _silent_unlink(path):
    if path is not None:
        try:
            os.unlink(path)
        except OSError:
            pass


def _contains(value, target):
    if isinstance(value, str):
        return value == target
    if isinstance(value, dict):
        return any(_contains(item, target) for item in value.values())
    if isinstance(value, list):
        return any(_contains(item, target) for item in value)
    return False


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except Exception:
        return None


def _queue(studio):
    app = getattr(studio, "app", None)
    state = getattr(app, "state", None) if app is not None else None
    return getattr(state, "jobs", None) if state is not None else None


def _locked(obj):
    guard = getattr(obj, "guard", None)
    return guard if guard is not None else nullcontext()


def _id_activity(studio, identifier):
    """True if this exact identifier is an active job/neural object."""
    store = Path(studio.STORE)
    job_folder = store / "jobs" / identifier
    if job_folder.is_dir():
        status = _read_json(job_folder / "status.json")
        if not isinstance(status, dict) or status.get("status") in JOB_ACTIVE:
            return True
    queue = _queue(studio)
    if queue is not None:
        with _locked(queue):
            job = getattr(queue, "jobs", {}).get(identifier)
            active = getattr(queue, "active", None)
            if (isinstance(job, dict) and job.get("status") in JOB_ACTIVE) or (
                    active and active[0] == identifier):
                return True
    neural_folder = store / "neural" / identifier
    if neural_folder.is_dir():
        meta = _read_json(neural_folder / "status.json")
        if not isinstance(meta, dict) or meta.get("status") in NEURAL_ACTIVE:
            return True
    neural = getattr(studio, "neural", None)
    runs = getattr(neural, "runs", None) if neural is not None else None
    if runs is not None:
        with _locked(runs):
            active = getattr(runs, "active", None)
            if (active and active[0] == identifier) or getattr(
                    runs, "inference", None) == identifier:
                return True
    return False


def _foreign_object(studio, identifier):
    store = Path(studio.STORE)
    if (store / "jobs" / identifier).exists() or (store / "neural" / identifier).exists():
        return True
    try:
        with closing(studio.db()) as con:
            rows = con.execute(
                "SELECT kind FROM library WHERE id=? AND kind!='model'", (identifier,)
            ).fetchall()
        return bool(rows)
    except Exception as exc:
        raise HTTPException(500, "Не удалось проверить связи модели.") from exc


def _referenced_elsewhere(studio, identifier):
    try:
        with closing(studio.db()) as con:
            rows = con.execute(
                "SELECT id, body FROM library WHERE NOT (kind='model' AND id=?)",
                (identifier,)).fetchall()
    except Exception as exc:
        raise HTTPException(500, "Не удалось проверить связи модели.") from exc
    for row_id, body in rows:
        if row_id == identifier:
            return True
        try:
            record = json.loads(body)
        except (TypeError, ValueError):
            if isinstance(body, str) and identifier in body:
                return True
            continue
        if _contains(record, identifier):
            return True
    jobs = Path(studio.STORE) / "jobs"
    if jobs.is_dir():
        for path in jobs.glob("*/status.json"):
            try:
                text = path.read_text(encoding="utf8")
            except OSError:
                return True
            if identifier in text:
                try:
                    if _contains(json.loads(text), identifier):
                        return True
                except ValueError:
                    return True
    return False


def _model_record(studio, model_id):
    try:
        with closing(studio.db()) as con:
            row = con.execute(
                "SELECT body FROM library WHERE kind='model' AND id=?", (model_id,)
            ).fetchone()
    except Exception as exc:
        raise HTTPException(500, "Не удалось прочитать библиотеку моделей.") from exc
    if row is None:
        raise HTTPException(404, "Модель не найдена.")
    try:
        record = json.loads(row[0])
    except (TypeError, ValueError) as exc:
        raise HTTPException(500, "Запись модели повреждена.") from exc
    if not isinstance(record, dict):
        raise HTTPException(500, "Запись модели повреждена.")
    return record


def _restore_model_row(con, model_id, original_body):
    try:
        con.execute(
            "INSERT OR REPLACE INTO library(kind, id, body) VALUES ('model', ?, ?)",
            (model_id, original_body))
        con.commit()
        return True
    except Exception:
        try:
            con.rollback()
        except Exception:
            pass
        return False


def _rename_model(studio, raw_id, name):
    model_id = _uuid_hex(raw_id)
    name = _clean_name(name)
    try:
        with closing(studio.db()) as con:
            row = con.execute(
                "SELECT body FROM library WHERE kind='model' AND id=?", (model_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Модель не найдена.")
            try:
                record = json.loads(row[0])
            except (TypeError, ValueError) as exc:
                raise HTTPException(500, "Запись модели повреждена.") from exc
            if not isinstance(record, dict):
                raise HTTPException(500, "Запись модели повреждена.")
            record["name"] = name
            cursor = con.execute(
                "UPDATE library SET body=? WHERE kind='model' AND id=?",
                (json.dumps(record, ensure_ascii=False), model_id))
            if cursor.rowcount != 1:
                con.rollback()
                raise HTTPException(404, "Модель не найдена.")
            con.commit()
            return record
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            500, "Не удалось переименовать модель: запись не изменена.") from exc


def _delete_model(studio, raw_id, confirm):
    model_id = _uuid_hex(raw_id)
    if confirm is None or not str(confirm).strip():
        raise HTTPException(422, "Укажите подтверждение удаления confirm.")
    if _uuid_hex(confirm, "confirm") != model_id:
        raise HTTPException(409, "Подтверждение удаления не совпадает с идентификатором модели.")
    lock = getattr(studio, "comparison_save_lock", None)
    with lock if lock is not None else nullcontext():
        original = _model_record(studio, model_id)
        original_body = json.dumps(original)
        if _foreign_object(studio, model_id):
            raise HTTPException(409, "Идентификатор модели совпадает с другим объектом.")
        if _id_activity(studio, model_id):
            raise HTTPException(409, "Модель связана с активным заданием; удаление отменено.")
        if _referenced_elsewhere(studio, model_id):
            raise HTTPException(409, "На модель ссылаются другие записи; удаление отменено.")

        store = Path(studio.STORE)
        path = store / f"{model_id}.joblib"
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise HTTPException(409, "Файл модели имеет неожиданный тип; удаление отменено.")
        backup = None
        try:
            con = studio.db()
        except Exception as exc:
            raise HTTPException(500, "Не удалось удалить модель: запись не изменена.") from exc
        with closing(con):
            row = con.execute(
                "SELECT body FROM library WHERE kind='model' AND id=?", (model_id,)
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Модель не найдена.")
            original_body = row[0]
            if path.exists():
                backup = store / f".{model_id}.{uuid4().hex}.bak"
                try:
                    try:
                        os.link(path, backup)
                    except OSError:
                        shutil.copy2(path, backup)
                except Exception as exc:
                    _silent_unlink(backup)
                    raise HTTPException(
                        500, "Не удалось подготовить удаление файла модели. "
                             "Запись не изменена.") from exc
            try:
                cursor = con.execute(
                    "DELETE FROM library WHERE kind='model' AND id=?", (model_id,))
                if cursor.rowcount != 1:
                    raise RuntimeError("model row disappeared")
                con.commit()
            except Exception as exc:
                con.rollback()
                _silent_unlink(backup)
                raise HTTPException(
                    500, "Не удалось удалить запись модели. Файл сохранён.") from exc
            if path.exists():
                try:
                    path.unlink()
                except Exception as exc:
                    restored = _restore_model_row(con, model_id, original_body)
                    _silent_unlink(backup)
                    message = ("Не удалось удалить файл модели. Изменения отменены."
                               if restored else
                               "Не удалось удалить файл модели; файл сохранён.")
                    raise HTTPException(500, message) from exc
            if backup is not None and backup.exists():
                try:
                    os.unlink(backup)
                except Exception as exc:
                    restored = _restore_model_row(con, model_id, original_body)
                    try:
                        if not path.exists():
                            os.replace(backup, path)
                        file_restored = True
                    except OSError:
                        file_restored = False
                    message = ("Не удалось завершить удаление модели. Изменения отменены."
                               if restored and file_restored else
                               "Не удалось завершить удаление модели; резервная копия сохранена.")
                    raise HTTPException(500, message) from exc
    return {"deleted": model_id}


def _model_info(record, label, reasons):
    config = record.get("config")
    if not isinstance(config, dict):
        reasons.append(f"Не доказана задача {label}: отсутствует конфигурация.")
        return None
    algorithm = config.get("algorithm")
    if algorithm == "table":
        if config.get("version") != 2:
            reasons.append(f"Не доказана процедура разбиения {label}: нужна версия 2.")
            return None
        kind, task = "table", config.get("task")
    elif algorithm in CLASSIC_CLASSIFICATION:
        kind, task = "classic", "classification"
    elif algorithm in CLASSIC_REGRESSION:
        kind, task = "classic", "regression"
    else:
        reasons.append(f"Не доказана задача {label}: неизвестный алгоритм.")
        return None
    if task not in TASKS:
        reasons.append(f"Не доказана задача {label}.")
        return None
    return dict(config=config, kind=kind, task=task, label=label)


def _record_hash(record, config):
    top = record.get("data_hash")
    inner = config.get("data_hash")
    if top not in (None, "") and inner not in (None, "") and str(top) != str(inner):
        return None, True
    value = top if top not in (None, "") else inner
    return (str(value) if value not in (None, "") else None), False


def _number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _scores_errors(record, info, reasons):
    label = info["label"]
    scores = record.get("scores")
    if not isinstance(scores, dict):
        reasons.append(f"Не доказано определение тестовой метрики у {label}: нет scores.")
        return None
    for key in TEST_METRICS[info["task"]]:
        if key not in scores:
            reasons.append(
                f"Не доказано определение тестовой метрики у {label}: отсутствует {key}.")
        elif scores[key] is None and info["task"] == "regression" and key == "r2":
            continue
        elif not _number(scores[key]):
            reasons.append(f"Не доказано значение тестовой метрики {key} у {label}.")
    for field in ("comparison", "tuning"):
        section = info["config"].get(field)
        if section is None:
            continue
        if not isinstance(section, dict) or section.get("metric") not in SELECTION_METRICS[info["task"]]:
            reasons.append(f"Определение метрики у {label} не подходит задаче {info['task']}.")
    return scores


def _compare_models(studio, raw_left, raw_right):
    left_id = _uuid_hex(raw_left, "id")
    right_id = _uuid_hex(raw_right, "other_id")
    try:
        records = studio.records("model")
    except Exception as exc:
        raise HTTPException(500, "Не удалось прочитать библиотеку моделей.") from exc
    by_id = {item.get("id"): item for item in records if isinstance(item, dict)}
    if left_id not in by_id or right_id not in by_id:
        raise HTTPException(404, "Модель не найдена.")
    left, right = by_id[left_id], by_id[right_id]
    reasons = []
    left_info = _model_info(left, "левой модели", reasons)
    right_info = _model_info(right, "правой модели", reasons)
    if left_info is None or right_info is None:
        return dict(compatible=False, reasons=list(dict.fromkeys(reasons)), metrics=[])

    left_cfg, right_cfg = left_info["config"], right_info["config"]
    if left_info["task"] != right_info["task"]:
        reasons.append(f"Задачи моделей различаются: {left_info['task']} и {right_info['task']}.")
    if left_info["kind"] != right_info["kind"]:
        reasons.append(
            "Нельзя сравнивать табличную и классическую модели: "
            "различается процедура разбиения и определения метрик.")

    left_dataset, right_dataset = left_cfg.get("dataset"), right_cfg.get("dataset")
    if not isinstance(left_dataset, str) or not left_dataset:
        reasons.append("Не доказана версия данных левой модели: отсутствует dataset.")
    if not isinstance(right_dataset, str) or not right_dataset:
        reasons.append("Не доказана версия данных правой модели: отсутствует dataset.")
    if (isinstance(left_dataset, str) and left_dataset and isinstance(right_dataset, str)
            and right_dataset and left_dataset != right_dataset):
        reasons.append(f"Версии данных различаются: {left_dataset} и {right_dataset}.")

    left_hash, left_conflict = _record_hash(left, left_cfg)
    right_hash, right_conflict = _record_hash(right, right_cfg)
    if left_conflict:
        reasons.append("Поле data_hash левой модели противоречит конфигурации.")
    if right_conflict:
        reasons.append("Поле data_hash правой модели противоречит конфигурации.")
    if left_hash is None:
        reasons.append("Не доказана версия данных левой модели: отсутствует data_hash.")
    if right_hash is None:
        reasons.append("Не доказана версия данных правой модели: отсутствует data_hash.")
    if left_hash and right_hash and left_hash != right_hash:
        reasons.append("Версии данных различаются: data_hash не совпадает.")

    left_target, right_target = left_cfg.get("target"), right_cfg.get("target")
    if not isinstance(left_target, str) or not left_target:
        reasons.append("Не доказан целевой столбец левой модели.")
    if not isinstance(right_target, str) or not right_target:
        reasons.append("Не доказан целевой столбец правой модели.")
    if (isinstance(left_target, str) and left_target and isinstance(right_target, str)
            and right_target and left_target != right_target):
        reasons.append(f"Целевые столбцы различаются: {left_target} и {right_target}.")

    left_test, right_test = left_cfg.get("test"), right_cfg.get("test")
    if not _number(left_test) or not _number(right_test):
        reasons.append("Не доказана доля тестовой выборки моделей.")
    elif left_test != right_test:
        reasons.append(f"Доли тестовой выборки различаются: {left_test} и {right_test}.")
    if left_info["kind"] == "table":
        left_seed, right_seed = left_cfg.get("seed"), right_cfg.get("seed")
        if (isinstance(left_seed, bool) or not isinstance(left_seed, int)
                or isinstance(right_seed, bool) or not isinstance(right_seed, int)):
            reasons.append("Не доказан seed разбиения табличных моделей.")
        elif left_seed != right_seed:
            reasons.append(f"Seed разбиения различается: {left_seed} и {right_seed}.")
    elif left_info["task"] == right_info["task"] and left_info["task"] == "classification":
        for field in ("x", "y"):
            lvalue, rvalue = left_cfg.get(field), right_cfg.get(field)
            if not isinstance(lvalue, str) or not lvalue or not isinstance(rvalue, str) or not rvalue:
                reasons.append(f"Не доказан признак {field} классических моделей.")
            elif lvalue != rvalue:
                reasons.append(
                    f"Признаки {field} классических моделей различаются: {lvalue} и {rvalue}.")
    elif left_info["task"] == right_info["task"] == "regression":
        lvalue, rvalue = left_cfg.get("x"), right_cfg.get("x")
        if not isinstance(lvalue, str) or not lvalue or not isinstance(rvalue, str) or not rvalue:
            reasons.append("Не доказан признак x классических моделей.")
        elif lvalue != rvalue:
            reasons.append(f"Признаки x классических моделей различаются: {lvalue} и {rvalue}.")

    left_scores = _scores_errors(left, left_info, reasons)
    right_scores = _scores_errors(right, right_info, reasons)
    left_total = left_scores.get("total") if isinstance(left_scores, dict) else None
    right_total = right_scores.get("total") if isinstance(right_scores, dict) else None
    if not _number(left_total) or not _number(right_total):
        reasons.append("Не доказан размер тестовой выборки моделей.")
    elif left_total != right_total:
        reasons.append(f"Размер тестовой выборки различается: {left_total} и {right_total}.")

    expected = {}
    stored = {}
    for side, record, info, hash_value in (
            ("left", left, left_info, left_hash),
            ("right", right, right_info, right_hash)):
        label = info["label"]
        try:
            expected[side] = split_id(info["config"], hash_value)
        except ValueError as exc:
            expected[side] = None
            reasons.append(f"Не доказано точное разбиение {label}: {exc}")
        explicit = record.get("split_id", info["config"].get("split_id"))
        if explicit is not None and (not isinstance(explicit, str) or not explicit.strip()):
            reasons.append(f"Не доказан split_id {label}.")
            explicit = None
        if explicit is not None:
            stored[side] = explicit
            if expected[side] is not None and explicit != expected[side]:
                reasons.append(
                    f"Сохранённый split_id {label} противоречит конфигурации и data_hash.")
    if expected["left"] and expected["right"] and expected["left"] != expected["right"]:
        reasons.append("Точные разбиения данных различаются.")
    if "left" in stored and "right" in stored and stored["left"] != stored["right"]:
        reasons.append("Сохранённые split_id моделей различаются.")

    reasons = list(dict.fromkeys(reasons))
    if reasons:
        return dict(compatible=False, reasons=reasons, metrics=[])
    metrics = [
        dict(key=key, label=METRIC_LABELS[key],
             left=left_scores[key], right=right_scores[key])
        for key in TEST_METRICS[left_info["task"]]
        if left_scores.get(key) is not None and right_scores.get(key) is not None
    ]
    return dict(compatible=True, reasons=[], metrics=metrics)


def register(app: FastAPI):
    from backend import app as studio

    @app.patch("/api/models/{model_id}")
    def rename_model(model_id: str, body: RenameRequest):
        return _rename_model(studio, model_id, body.name)

    @app.delete("/api/models/{model_id}")
    def delete_model(model_id: str, confirm: str | None = Query(default=None)):
        return _delete_model(studio, model_id, confirm)

    @app.get("/api/models/{model_id}/compare/{other_id}")
    def compare_models(model_id: str, other_id: str):
        return _compare_models(studio, model_id, other_id)
