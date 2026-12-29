"""Deterministic split identity shared by result_actions and worker.

Stdlib only so it can be imported from both backend.app and worker.py.
"""
import hashlib
import json


def split_id(config, data_hash):
    """Return the canonical deterministic holdout split identifier."""
    algorithm = config.get("algorithm")
    dataset = config.get("dataset")
    target = config.get("target")
    test = config.get("test")
    if not isinstance(dataset, str) or not dataset or not isinstance(target, str) or not target:
        raise ValueError("Не указаны данные или цель для идентификатора разбиения.")
    if isinstance(test, bool) or not isinstance(test, (int, float)) or not 0 < test < 100:
        raise ValueError("Некорректная доля тестовой выборки.")
    if algorithm == "table" or (algorithm is None and config.get("version") == 2):
        if config.get("version") != 2:
            raise ValueError("Табличная модель должна иметь версию 2.")
        seed = config.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Не указан seed табличной модели.")
        identity = {
            "schema": "result-actions-split-v1",
            "procedure": "practice.split_table.v1",
            "dataset": dataset, "data_hash": data_hash, "task": config.get("task"),
            "target": target, "test": test, "seed": seed,
        }
    elif algorithm in ("knn", "tree"):
        if not isinstance(config.get("x"), str) or not config.get("x") or \
                not isinstance(config.get("y"), str) or not config.get("y"):
            raise ValueError("Не указаны признаки x и y классической модели.")
        identity = {
            "schema": "result-actions-split-v1",
            "procedure": "classic.classification.v1",
            "dataset": dataset, "data_hash": data_hash, "task": "classification",
            "target": target, "test": test, "seed": 42,
            "x": config.get("x"), "y": config.get("y"),
        }
    elif algorithm in ("linear", "gd"):
        if not isinstance(config.get("x"), str) or not config.get("x"):
            raise ValueError("Не указан признак x классической модели.")
        identity = {
            "schema": "result-actions-split-v1",
            "procedure": "classic.regression.v1",
            "dataset": dataset, "data_hash": data_hash, "task": "regression",
            "target": target, "test": test, "seed": 42,
            "x": config.get("x"),
        }
    else:
        raise ValueError("Неизвестный алгоритм для идентификатора разбиения.")
    canonical = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf8")).hexdigest()
