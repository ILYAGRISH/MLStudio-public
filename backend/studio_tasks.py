"""Named practice tasks (NAV-05b).

Owns one private table in ``studio.db``. Other tables and ``storage`` files
are never changed. Reads do not migrate an old database; the table is created
lazily inside the first successful write transaction.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

TABLE = "studio_tasks"
UPLOADED = re.compile(r"^[0-9a-f]{32}\.(csv|tsv|xlsx|parquet)$")
STABLE_DATASET_FIELDS = ("id", "columns", "numeric", "rows", "counts",
                         "missing", "targets", "preview", "hash", "sha256")


class TaskCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    config: dict[str, Any]
    modes: dict[str, Any] | None = None


class TaskUpdate(BaseModel):
    revision: int = Field(ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=200)
    config: dict[str, Any] | None = None
    modes: dict[str, Any] | None = None


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _next_timestamp(previous):
    current = datetime.now(timezone.utc)
    try:
        old = datetime.fromisoformat(previous.replace("Z", "+00:00"))
        if old.tzinfo is None:
            old = old.replace(tzinfo=timezone.utc)
        if current <= old:
            current = old + timedelta(microseconds=1)
    except (AttributeError, TypeError, ValueError):
        pass
    return current.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _validation_error(prefix, exc):
    details = "; ".join(
        f"{'.'.join(str(part) for part in error.get('loc', ()))}: {error.get('msg', '')}".strip(": ")
        for error in exc.errors())
    raise HTTPException(422, f"{prefix}: {details}") from exc


def _name(value):
    value = (value or "").strip()
    if not value:
        raise HTTPException(422, "Укажите название задачи.")
    if len(value) > 200:
        raise HTTPException(422, "Название задачи не должно превышать 200 символов.")
    return value


def _parse_config(studio, raw):
    if not isinstance(raw, dict):
        raise HTTPException(422, "config: ожидается объект настроек.")
    try:
        return studio.TableConfig(**raw).model_dump()
    except ValidationError as exc:
        _validation_error("config", exc)


def _dataset_signature(info):
    stable = {key: info[key] for key in STABLE_DATASET_FIELDS if key in info}
    payload = json.dumps(stable, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def _dataset(studio, key):
    if UPLOADED.fullmatch(key) and not (Path(studio.STORE) / key).is_file():
        raise HTTPException(404, f"Файл набора данных «{key}» не найден.")
    info = None
    examples = getattr(studio.app.state, "examples", ()) or ()
    if isinstance(examples, dict):
        examples = examples.values()
    for item in examples:
        if isinstance(item, dict) and item.get("id") == key:
            info = item
            break
    if info is None:
        try:
            with closing(studio.db()) as con:
                row = con.execute(
                    "SELECT body FROM library WHERE kind='dataset' AND id=?",
                    (key,)).fetchone()
            if row:
                info = json.loads(row[0])
        except sqlite3.OperationalError:
            info = None
    if not isinstance(info, dict):
        raise HTTPException(
            404, f"Набор данных «{key}» не найден. Отсутствующие данные не заменяются другими.")
    return info, _dataset_signature(info)


def _validate_metric(config, metric):
    allowed = {"f1", "accuracy"} if config["task"] == "classification" else {"mae", "rmse"}
    if metric not in allowed:
        raise HTTPException(
            422, f"Метрика «{metric}» не подходит для задачи «{config['task']}».")


def _validate_tuning_estimator(config):
    estimator = config["estimator"]
    if estimator == "baseline" or (estimator == "linear" and config["task"] == "regression"):
        raise HTTPException(422, "Выберите алгоритм для подбора параметров.")


def _validate_config(config, info):
    columns = info.get("columns")
    if not isinstance(columns, list) or not columns:
        raise HTTPException(409, "Схема выбранного набора данных недоступна.")
    column_set = set(columns)
    features, target, categorical = config["features"], config["target"], config["categorical"]
    if len(set(features)) != len(features):
        raise HTTPException(422, "Признаки не должны повторяться.")
    if len(set(categorical)) != len(categorical):
        raise HTTPException(422, "Категориальные признаки не должны повторяться.")
    if target not in column_set:
        raise HTTPException(422, f"Целевой столбец «{target}» отсутствует в данных.")
    if target in features:
        raise HTTPException(422, "Целевой столбец нельзя выбирать среди признаков.")
    missing = [name for name in features if name not in column_set]
    if missing:
        raise HTTPException(422, "В данных нет признаков: " + ", ".join(missing) + ".")
    if not set(categorical).issubset(features):
        raise HTTPException(422, "Категориальными можно отметить только выбранные признаки.")
    numeric = info.get("numeric")
    if isinstance(numeric, list):
        numeric_set = set(numeric)
        text = [name for name in features
                if name not in categorical and name not in numeric_set]
        if text:
            raise HTTPException(
                422, "Для нечисловых признаков выберите тип «Категория»: "
                     + ", ".join(text) + ".")
        if config["task"] == "regression" and target not in numeric_set:
            raise HTTPException(422, "Для регрессии целевой столбец должен быть числовым.")
    rows = info.get("rows")
    if isinstance(rows, (int, float)) and not isinstance(rows, bool) and rows < 4:
        raise HTTPException(422, "Для задачи нужно не менее четырёх строк.")
    counts = info.get("counts")
    if isinstance(counts, list) and len(counts) == len(columns):
        unique = counts[columns.index(target)]
        if isinstance(unique, (int, float)) and not isinstance(unique, bool) and unique < 2:
            raise HTTPException(422, "В целевом столбце должно быть не менее двух значений.")


def _validate_modes(studio, raw, config):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise HTTPException(422, "modes: ожидается объект настроек режимов.")
    result = {}
    for name, model in (("comparison", studio.Comparison), ("tuning", studio.Tuning)):
        value = raw.get(name)
        if value is None:
            continue
        if not isinstance(value, dict):
            raise HTTPException(422, f"modes.{name}: ожидается объект настроек.")
        try:
            parsed = model(**value).model_dump()
        except ValidationError as exc:
            _validation_error(f"modes.{name}", exc)
        _validate_metric(config, parsed["metric"])
        result[name] = parsed
    return result


def _validate_embedded_modes(config):
    comparison, tuning = config.get("comparison"), config.get("tuning")
    if comparison and tuning:
        raise HTTPException(422, "Нельзя одновременно включить сравнение и подбор.")
    if comparison:
        _validate_metric(config, comparison["metric"])
    if tuning:
        _validate_metric(config, tuning["metric"])
        _validate_tuning_estimator(config)


def _ensure_schema(con):
    con.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, config TEXT NOT NULL,
        modes TEXT NOT NULL, revision INTEGER NOT NULL, created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL, dataset_sig TEXT NOT NULL
    )""")
    columns = {row[1] for row in con.execute(f"PRAGMA table_info({TABLE})")}
    if "dataset_sig" not in columns:
        con.execute(f"ALTER TABLE {TABLE} ADD COLUMN dataset_sig TEXT")


@contextmanager
def _transaction(studio):
    with closing(studio.db()) as con, con:
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("BEGIN IMMEDIATE")
        _ensure_schema(con)
        yield con


def _has_table(con):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                       (TABLE,)).fetchone() is not None


def _insert_task(con, record):
    con.execute(
        f"""INSERT INTO {TABLE}
            (id, name, config, modes, revision, created_at, updated_at, dataset_sig)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (record["id"], record["name"], json.dumps(record["config"], ensure_ascii=False),
         json.dumps(record["modes"], ensure_ascii=False), record["revision"],
         record["created_at"], record["updated_at"], record["dataset_sig"]))


def _update_task(con, task_id, old_revision, record):
    return con.execute(
        f"""UPDATE {TABLE} SET name=?, config=?, modes=?, revision=?,
            updated_at=?, dataset_sig=? WHERE id=? AND revision=?""",
        (record["name"], json.dumps(record["config"], ensure_ascii=False),
         json.dumps(record["modes"], ensure_ascii=False), record["revision"],
         record["updated_at"], record["dataset_sig"], task_id, old_revision))


def _delete_task(con, task_id, revision):
    return con.execute(f"DELETE FROM {TABLE} WHERE id=? AND revision=?",
                       (task_id, revision))


def _row_internal(row):
    return dict(id=row[0], name=row[1], config=json.loads(row[2]),
                modes=json.loads(row[3]), revision=row[4], created_at=row[5],
                updated_at=row[6], dataset_sig=row[7])


def _public(record):
    return {key: record[key] for key in
            ("id", "name", "config", "modes", "revision", "created_at", "updated_at")}


def _fetch_internal(studio, task_id):
    with closing(studio.db()) as con:
        con.execute("PRAGMA busy_timeout=5000")
        if not _has_table(con):
            return None
        row = con.execute(
            f"""SELECT id, name, config, modes, revision, created_at, updated_at,
                dataset_sig FROM {TABLE} WHERE id=?""", (task_id,)).fetchone()
    if row is None:
        return None
    try:
        return _row_internal(row)
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(500, "Запись задачи повреждена.") from exc


def _task_or_404(studio, task_id):
    task = _fetch_internal(studio, task_id)
    if task is None:
        raise HTTPException(404, "Задача не найдена.")
    return task


def _list_tasks(studio):
    with closing(studio.db()) as con:
        con.execute("PRAGMA busy_timeout=5000")
        if not _has_table(con):
            return []
        rows = con.execute(
            f"""SELECT id, name, config, modes, revision, created_at, updated_at,
                dataset_sig FROM {TABLE} ORDER BY updated_at DESC, rowid DESC""").fetchall()
    tasks = []
    for row in rows:
        try:
            tasks.append(_public(_row_internal(row)))
        except (TypeError, ValueError, KeyError):
            continue
    return tasks


def _create(studio, body):
    name = _name(body.name)
    config = _parse_config(studio, body.config)
    info, signature = _dataset(studio, config["dataset"])
    _validate_config(config, info)
    _validate_embedded_modes(config)
    modes = _validate_modes(studio, body.modes, config)
    now = _now()
    record = dict(id=uuid4().hex, name=name, config=config, modes=modes,
                  revision=1, created_at=now, updated_at=now, dataset_sig=signature)
    with _transaction(studio) as con:
        _insert_task(con, record)
    return _public(record)


def _update(studio, task_id, body):
    existing = _task_or_404(studio, task_id)
    if body.revision != existing["revision"]:
        raise HTTPException(409, "Задача уже изменена. Обновите её и повторите сохранение.")
    fields = body.model_fields_set
    if "name" in fields:
        if body.name is None:
            raise HTTPException(422, "Укажите название задачи.")
        name = _name(body.name)
    else:
        name = existing["name"]
    if "config" in fields:
        if body.config is None:
            raise HTTPException(422, "config: ожидается объект настроек.")
        config = _parse_config(studio, body.config)
        if config["dataset"] != existing["config"]["dataset"]:
            raise HTTPException(
                409, "Версию данных задачи нельзя менять незаметно. Создайте новую задачу.")
    else:
        config = existing["config"]
    info, signature = _dataset(studio, config["dataset"])
    if existing.get("dataset_sig") and signature != existing["dataset_sig"]:
        raise HTTPException(
            409, "Версия данных изменилась. Откройте новую версию отдельной задачей.")
    _validate_config(config, info)
    _validate_embedded_modes(config)
    raw_modes = body.modes if "modes" in fields else existing["modes"]
    modes = _validate_modes(studio, raw_modes, config)
    record = dict(
        id=task_id, name=name, config=config, modes=modes,
        revision=existing["revision"] + 1, created_at=existing["created_at"],
        updated_at=_next_timestamp(existing["updated_at"]), dataset_sig=signature)
    with _transaction(studio) as con:
        row = con.execute(f"SELECT revision FROM {TABLE} WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Задача не найдена.")
        if row[0] != body.revision:
            raise HTTPException(409, "Задача уже изменена. Обновите её и повторите сохранение.")
        result = _update_task(con, task_id, body.revision, record)
        if result.rowcount != 1:
            raise HTTPException(409, "Задача уже изменена. Обновите её и повторите сохранение.")
    return _public(record)


def _delete(studio, task_id, revision):
    with _transaction(studio) as con:
        row = con.execute(
            f"""SELECT id, name, config, modes, revision, created_at, updated_at,
                dataset_sig FROM {TABLE} WHERE id=?""", (task_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Задача не найдена.")
        try:
            existing = _row_internal(row)
        except (TypeError, ValueError, KeyError) as exc:
            raise HTTPException(500, "Запись задачи повреждена.") from exc
        if existing["revision"] != revision:
            raise HTTPException(409, "Задача уже изменена. Обновите её и повторите удаление.")
        result = _delete_task(con, task_id, revision)
        if result.rowcount != 1:
            raise HTTPException(409, "Задача уже изменена. Обновите её и повторите удаление.")
    return _public(existing)


def get_task(task_id: str) -> dict:
    """Return a public Task by ID or raise HTTPException(404)."""
    from backend import app as studio
    return _public(_task_or_404(studio, task_id))


def register(app):
    """Register task routes on ``app`` (before the static mount)."""
    if getattr(app, "_studio_tasks_registered", False):
        return
    from backend import app as studio

    @app.get("/api/tasks")
    def list_tasks():
        return _list_tasks(studio)

    @app.get("/api/tasks/{task_id}")
    def get_task_route(task_id: str):
        return _public(_task_or_404(studio, task_id))

    @app.post("/api/tasks")
    def create_task(body: TaskCreate):
        return _create(studio, body)

    @app.put("/api/tasks/{task_id}")
    def update_task(task_id: str, body: TaskUpdate):
        return _update(studio, task_id, body)

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: str, revision: int = Query(..., ge=1)):
        return _delete(studio, task_id, revision)

    setattr(app, "_studio_tasks_registered", True)
