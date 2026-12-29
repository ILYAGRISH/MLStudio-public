"""Восстановимый индекс старых сохранённых моделей подбора в отдельной таблице studio.db."""
import json, re, sqlite3
from contextlib import closing
from pathlib import Path

HEX32 = re.compile(r"[0-9a-f]{32}")
TABLE = "tuning_links"

def _root(studio):
    return Path(getattr(studio, "STORE", studio))

def _artifact(root, model_id):
    ok = (isinstance(model_id, str) and model_id not in ("", ".", "..")
          and not any(c in model_id for c in "/\\\0"))
    return root / (model_id + ".joblib") if ok else None

def _fingerprint(path):
    try:
        stat = path.stat() if path is not None and path.is_file() else None
    except OSError:
        stat = None
    return (stat.st_size, stat.st_mtime_ns) if stat is not None else None

def _normalize(studio, config):
    if not isinstance(config, dict): return None
    cls = getattr(studio, "TableConfig", None)
    if cls is None:
        from .app import TableConfig as cls
    try: return cls(**config).model_dump()
    except Exception: return None

def _tuning_config(studio, config):
    if not isinstance(config, dict) or not config.get("tuning") or config.get("comparison"): return None
    normalized = _normalize(studio, config)
    return normalized if normalized and normalized.get("tuning") and not normalized.get("comparison") else None

def _job(studio, job_id):
    if not isinstance(job_id, str) or not HEX32.fullmatch(job_id): return None
    try: state = json.loads((_root(studio) / "jobs" / job_id / "status.json").read_text(encoding="utf8"))
    except Exception: return None
    if not isinstance(state, dict) or state.get("status") != "complete": return None
    return state if state.get("id") == job_id else None

def _connect(studio):
    connect = getattr(studio, "db", None)
    return connect() if callable(connect) else sqlite3.connect(_root(studio) / "studio.db")

def remember(studio, item, report):
    """Проверить и запомнить связь старой модели с завершённым подбором."""
    if not isinstance(item, dict) or not isinstance(report, dict) or item.get("job_id"):
        return None
    root, model_id = _root(studio), item.get("id")
    artifact = _artifact(root, model_id)
    config = _tuning_config(studio, item.get("config"))
    fingerprint = _fingerprint(artifact)
    run_id, state = report.get("run_id"), _job(studio, report.get("run_id"))
    if fingerprint is None or config is None or state is None:
        return None
    if _tuning_config(studio, state.get("config")) != config:
        return None
    tuning = report.get("tuning")
    data_hash = tuning.get("data_hash") if isinstance(tuning, dict) else None
    if not isinstance(data_hash, str) or not data_hash or data_hash != state.get("data_hash"):
        return None
    if ("selected" in tuning or "selected" in state) and tuning.get("selected") != state.get("selected"):
        return None
    scores = item.get("scores")
    if not isinstance(scores, dict) or not scores or scores != report.get("scores"):
        return None
    try:
        with closing(_connect(studio)) as con, con:
            con.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} ("
                        "model_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, "
                        "size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL)")
            for old_id, old_size, old_mtime in con.execute(
                    f"SELECT model_id, size, mtime_ns FROM {TABLE}").fetchall():
                if _fingerprint(_artifact(root, old_id)) != (old_size, old_mtime):
                    con.execute(f"DELETE FROM {TABLE} WHERE model_id=?", (old_id,))
            con.execute(f"INSERT OR REPLACE INTO {TABLE} VALUES (?, ?, ?, ?)",
                        (model_id, run_id, fingerprint[0], fingerprint[1]))
    except Exception:
        pass
    return run_id

def lookup(studio, models):
    """Вернуть проверенные связи model_id -> job_id только для актуальных моделей."""
    try:
        root = _root(studio)
        if not (root / "studio.db").is_file() or not models:
            return {}
        entries = []
        if isinstance(models, dict):
            entries = [(key, body if isinstance(body, dict) else {}) for key, body in models.items()]
        else:
            for raw in models:
                if isinstance(raw, dict):
                    entries.append((raw.get("id"), raw))
                elif isinstance(raw, (tuple, list)) and len(raw) >= 2 and isinstance(raw[1], dict):
                    item = dict(raw[1])
                    item.setdefault("id", raw[0])
                    entries.append((raw[0], item))
        wanted = {mid: item for mid, item in entries
                  if _artifact(root, mid) is not None and not item.get("job_id")}
        if not wanted:
            return {}
        with closing(_connect(studio)) as con:
            rows = con.execute(f"SELECT model_id, job_id, size, mtime_ns FROM {TABLE}").fetchall()
        found = {}
        for model_id, job_id, size, mtime_ns in rows:
            item = wanted.get(model_id)
            if item is None or not isinstance(job_id, str) or not HEX32.fullmatch(job_id):
                continue
            config, state = _tuning_config(studio, item.get("config")), _job(studio, job_id)
            if (config is not None and state is not None
                    and _fingerprint(_artifact(root, model_id)) == (size, mtime_ns)
                    and _tuning_config(studio, state.get("config")) == config):
                found[model_id] = job_id
        return found
    except Exception:
        return {}
