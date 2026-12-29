"""Short-lived ML process: CV and final evaluation are separate jobs."""
import json
import platform
import sys
import traceback
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV, cross_val_score

from . import practice, worker


def emit(**event):
    print(json.dumps(event, allow_nan=False), flush=True)


def search_space(cfg):
    algorithm = cfg["estimator"]
    if algorithm == "boost":
        space = dict(max_depth=[1, 2, 3, 5], learning_rate=[.03, .1, .2], n_estimators=[50, 100, 150])
    elif algorithm in ("tree", "forest"):
        space = dict(max_depth=[2, 3, 5, 8, 12], min_samples_leaf=[1, 3, 7, 15])
        if algorithm == "forest":
            space["n_estimators"] = [50, 100, 150]
    elif algorithm == "linear" and cfg["task"] == "classification":
        space = dict(C=[.001, .01, .1, 1., 10., 100.], class_weight=[None, "balanced"])
    else:
        raise ValueError("Выберите дерево, лес, бустинг или логистическую регрессию.")
    return {"model__" + name: values for name, values in space.items()}


def search(df, cfg, notify=emit):
    options = cfg["tuning"]
    X, _, y, _ = practice.split_table(df, cfg)
    folds, scorer = practice.cv_plan(X, y, cfg, options)
    model = practice.build_pipeline(cfg)
    space = search_space(cfg)
    count = min(options["trials"], len(ParameterGrid(space)))
    sign = -1 if scorer.startswith("neg_") else 1
    versions = {"Python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "NumPy": np.__version__, "pandas": practice.pd.__version__}
    if options["method"] == "optuna":
        import optuna
        versions["Optuna"] = optuna.__version__
    notify(total=count, data_hash=practice.table_hash(df), train=len(X), versions=versions)

    def record(params, values, start):
        values = sign * np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Некорректная оценка. Проверьте диапазон значений.")
        notify(trial=dict(params=params, mean=float(values.mean()), std=float(values.std()),
                          values=values.tolist(), seconds=perf_counter()-start))
        return float(values.mean())

    if options["method"] == "optuna":
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=cfg["seed"], n_startup_trials=min(5, max(1, count//3)))
        study = optuna.create_study(direction="maximize" if sign == 1 else "minimize", sampler=sampler)

        def objective(trial):
            params = {key: trial.suggest_categorical(key, choices) for key, choices in space.items()}
            start = perf_counter()
            scores = cross_val_score(model.set_params(**params), X, y, cv=folds,
                                     scoring=scorer, error_score="raise")
            return record(params, scores, start)

        study.optimize(objective, n_trials=count)
        return

    # BaseSearchCV's scheduling hook lets us publish each completed candidate.
    base = GridSearchCV if options["method"] == "grid" else RandomizedSearchCV

    class ReportingSearch(base):
        def _run_search(self, evaluate_candidates):
            def report(candidates):
                for params in candidates:
                    start = perf_counter()
                    results = evaluate_candidates([params])
                    record(params, [results[f"split{i}_test_score"][-1] for i in range(len(folds))], start)
            super()._run_search(report)

    if options["method"] == "grid":
        grid = list(ParameterGrid(space))
        # A limited budget covers the range instead of just the shallowest trees.
        selected = [grid[i] for i in np.linspace(0, len(grid)-1, count, dtype=int)]
        args = dict(param_grid=[{k: [v] for k, v in item.items()} for item in selected])
    else:
        args = dict(param_distributions=space, n_iter=count, random_state=cfg["seed"])
    ReportingSearch(model, **args, cv=folds, scoring=scorer, refit=False, error_score="raise").fit(X, y)


def finalize(df, state, folder):
    cfg = state["config"]
    if practice.table_hash(df) != state["data_hash"]:
        raise ValueError("Данные изменились после подбора. Создайте новое задание.")
    selected = state["selected"]
    params = state["trials"][selected]["params"]
    split = practice.split_table(df, cfg)
    model, scores, observed, pred = practice.evaluate_table(split, cfg, params)
    # Replay the actual candidates, including partial searches stopped by the user.
    candidates = [t["params"] for t in state["trials"]]
    command = f"""# Повторяем только завершённые попытки в исходном порядке.
split = split_table(df, config)
X, _, y, _ = split
folds, scorer = cv_plan(X, y, config, config['tuning'])
candidates = {candidates!r}
for params in candidates:
    scores_cv = cross_val_score(build_pipeline(config).set_params(**params), X, y,
                                cv=folds, scoring=scorer, error_score='raise')
    print(params, abs(scores_cv.mean()), scores_cv.std())
model, scores, *_ = evaluate_table(split, config, candidates[{selected}])
print(scores)
# Разбор первой тестовой строки (нужен shap):
# print(explain_row(model, explanation_sample(split, config), int(split[1].index[0])+1, config['seed']))"""
    report = worker.table_report(df, cfg, model, scores, observed, pred, command)
    report["run_id"] = state["id"]
    report["tuning"] = {k: state[k] for k in ("selected", "trials", "data_hash", "versions", "seconds")}
    joblib.dump(dict(version=2, config=cfg, model=model, report=report,
                     sample=practice.explanation_sample(split, cfg)), folder / "model.joblib")
    (folder / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    folder = worker.STORE / "jobs" / sys.argv[1]
    try:
        state = json.loads((folder / "status.json").read_text(encoding="utf8"))
        config = state["config"]
        frame = worker.dataset(config["dataset"])
        if state.get("selected") is None:
            search(frame, config)
        else:
            finalize(frame, state, folder)
        emit(done=True)
    except Exception as exc:
        traceback.print_exc()
        emit(error=str(exc) if isinstance(exc, ValueError) else "Ошибка расчёта. Подробнее в error.log.")
