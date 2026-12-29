"""Persistent scikit-learn process. One JSON request/response per line."""
import hashlib
import inspect
import json
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, make_moons
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from . import explainability, practice, exploration, l04_data
    from .regression import GradientLine, fit_line
    from .split_identity import split_id as canonical_split_id
else:
    import practice
    import explainability
    import exploration
    import l04_data
    from regression import GradientLine, fit_line
    from split_identity import split_id as canonical_split_id

STORE = Path("storage")
TITANIC = STORE / "datasets/titanic/raw/titanic.csv"
EXAMPLES = {
    "wine": ("Wine", "flavanoids", "color_intensity"),
    "iris": ("Iris", "petal length (cm)", "petal width (cm)"),
    "moons": ("Две луны", "x", "y"),
    "students": ("Учёба и баллы", "Hours", "Scores"),
}
if TITANIC.is_file():
    EXAMPLES["titanic"] = ("Titanic", "Age", "Fare")
for key, name in l04_data.NAMES.items():
    if l04_data.processed(key).is_file():
        EXAMPLES[key] = (name,)


def read_table(path):
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path).reset_index(drop=True)
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            with path.open(encoding=encoding) as stream:
                header = stream.readline()
            # sep=None misidentifies letters in single-column prediction files.
            sep = max((",", ";", "\t", "|"), key=header.count)
            return pd.read_csv(path, sep=sep, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось определить кодировку CSV.")


def table(path):
    try:
        df = read_table(path)
    except Exception as e:
        raise ValueError("Не удалось прочитать таблицу. Проверьте формат файла и заголовки.") from e
    df.columns = df.columns.map(str)
    if not df.columns.is_unique or df.empty or len(df) > 100_000 or len(df.columns) > 500:
        raise ValueError("Нужны уникальные заголовки, от 1 до 100 000 строк и до 500 столбцов.")
    return df


def dataset(key):
    if key in l04_data.NAMES:
        return table(l04_data.processed(key))
    if key == "titanic":
        return table(TITANIC)
    if key == "students":
        # Mirror of the L02 table: github.com/AdiPersonalWorks/Random, student_scores - student_scores.csv
        return pd.read_csv(Path(__file__).with_name("student_scores.csv"))
    if key == "moons":
        x, y = make_moons(260, noise=0.16, random_state=42)
        return pd.DataFrame(x, columns=["x", "y"]).assign(target=y)
    if key in EXAMPLES:
        return (load_wine if key == "wine" else load_iris)(as_frame=True).frame
    return table(STORE / key)


def describe(key, name):
    df = dataset(key)
    nums = list(df.select_dtypes(include="number"))
    counts = df.nunique()
    targets = [col for col in df if 2 <= counts[col] <= 8 and len(set(nums) - {col}) >= 2]
    target = next((col for col in targets if col.lower() in ("target", "class", "label", "класс")),
                  targets[-1] if targets else "")
    if key in ("titanic", "titanic_noise"):
        target = "Survived"
    if key == "customers":
        target = "Segmentation"
    if key == "digits":
        target = ""  # Ten classes exceed the original lab's eight-class limit.
    axes = list(EXAMPLES.get(key, ())[1:]) or [n for n in nums if n != target and counts[n] > 1][:2]
    if len(axes) < 2:
        axes = [n for n in nums if n != target][:2]
    return dict(id=key, name=name, rows=len(df), columns=list(df), numeric=nums,
                targets=targets, target=target, axes=axes, counts=counts.tolist(),
                missing=df.isna().sum().tolist(), preview=json.loads(df.head(10).to_json(orient="values")))


def profile(key, column):
    df = dataset(key)
    if column not in df:
        raise ValueError("Столбец не найден.")
    series = df[column].replace([np.inf, -np.inf], np.nan).dropna()
    info = dict(valid=len(series), duplicates=int(df.duplicated().sum()), correlations=[])
    if series.empty:
        return info
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        info["categories"] = [(str(label), int(count))
                              for label, count in series.value_counts().head(10).items()]
        return info
    values = series.to_numpy(dtype=float)
    info["summary"] = [values.min(), values.mean(), np.median(values), values.std(), values.max()]
    if series.nunique() <= 10:
        info["categories"] = [(str(label), int(count))
                              for label, count in series.value_counts().sort_index().items()]
    else:
        counts, edges = np.histogram(values, bins=min(20, max(6, int(np.sqrt(len(values))))))
        info.update(counts=counts.tolist(), edges=edges.tolist())
    if values.std() > 0:
        for name in df.select_dtypes(include="number"):
            if name == column:
                continue
            other = df[name].replace([np.inf, -np.inf], np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = series.corr(other, min_periods=3)
            if np.isfinite(r):
                info["correlations"].append((name, float(r)))
        info["correlations"].sort(key=lambda item: -abs(item[1]))
    return info


def fit(df, x, y, target, test, k=None, metric=None, scale=None, depth=None, leaf=None, criterion=None):
    data = df[[x, y, target]].replace([np.inf, -np.inf], np.nan).dropna()
    labels = data[target].astype(str)
    if not 2 <= labels.nunique() <= 8 or labels.value_counts().min() < 2:
        raise ValueError("Нужно от 2 до 8 классов, минимум по 2 полные строки в каждом.")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            data[[x, y]].to_numpy(dtype=float), labels.to_numpy(),
            stratify=labels, test_size=test / 100, random_state=42
        )
    except ValueError as e:
        raise ValueError("Недостаточно данных для разбиения. Увеличьте долю теста или число строк.") from e
    if depth is not None:
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf,
                                       criterion=criterion, random_state=42)
    else:
        if k > len(X_train):
            raise ValueError(f"Уменьшите k до {len(X_train)}: столько строк в обучающей выборке.")
        model = make_pipeline(
            StandardScaler() if scale else "passthrough",
            KNeighborsClassifier(n_neighbors=k, metric=metric, algorithm="kd_tree")
        )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = dict(accuracy=accuracy_score(y_test, pred), f1=f1_score(y_test, pred, average="macro"),
                  correct=int((pred == y_test).sum()), total=len(pred),
                  train_accuracy=accuracy_score(y_train, model.predict(X_train)))
    return model, scores, X_train, y_train, X_test, y_test, pred


def source(key, cfg, trainer):
    code = """import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
"""
    if trainer is fit_line:
        code += """from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
"""
        if "rate" in cfg:
            code += "\n" + inspect.getsource(GradientLine) + "\n"
    else:
        code += """from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
"""
    code += data_source(key)
    return code + f"\n{inspect.getsource(trainer)}\nmodel, scores, *_ = {trainer.__name__}(df, **{cfg!r})\nprint(scores)\n"


def data_source(key):
    code = ""
    if key == "students":
        csv = dataset(key).to_csv(index=False)
        code += f"from io import StringIO\ndf = pd.read_csv(StringIO({csv!r}))\n"
    elif key == "moons":
        code += """from sklearn.datasets import make_moons
X, y = make_moons(260, noise=0.16, random_state=42)
df = pd.DataFrame(X, columns=["x", "y"]).assign(target=y)
"""
    elif key in ("wine", "iris"):
        code += f"from sklearn.datasets import load_{key}\ndf = load_{key}(as_frame=True).frame\n"
    else:
        path = TITANIC if key == "titanic" else STORE / key
        if key in l04_data.NAMES:
            path = l04_data.processed(key)
        code += (f"from pathlib import Path\n\n{inspect.getsource(read_table)}\n"
                 f"df = read_table(Path({str(path.resolve())!r}))\ndf.columns = df.columns.map(str)\n")
    return code


COMPARISON_CACHE_LIMIT = 3
RUN_CACHE_LIMIT = 8
pending_comparisons = OrderedDict()
pending_table = OrderedDict()
pending_classic = OrderedDict()


def _remember(cache, limit, run_id, artifact):
    cache.pop(run_id, None)
    cache[run_id] = artifact
    while len(cache) > limit:
        cache.popitem(last=False)


def remember_comparison(artifact):
    run_id = artifact["report"]["run_id"]
    _remember(pending_comparisons, COMPARISON_CACHE_LIMIT, run_id, artifact)


def remember_plain(artifact):
    global pending_table
    if not isinstance(pending_table, OrderedDict):
        pending_table = OrderedDict()
    run_id = artifact["report"]["run_id"]
    _remember(pending_table, RUN_CACHE_LIMIT, run_id, artifact)


def remember_classic(artifact):
    run_id = artifact["report"]["run_id"]
    _remember(pending_classic, RUN_CACHE_LIMIT, run_id, artifact)


def find_pending(run_id):
    if not run_id:
        return None
    for cache in (pending_comparisons, pending_classic):
        if run_id in cache:
            return cache[run_id]
    if isinstance(pending_table, OrderedDict):
        if run_id in pending_table:
            return pending_table[run_id]
    elif isinstance(pending_table, dict):
        report = pending_table.get("report")
        if isinstance(report, dict) and report.get("run_id") == run_id:
            return pending_table
    return None


def save_run(req):
    # Save the fitted artifact without refitting. The artifact stays in its
    # bounded cache until natural eviction so a failed library write can be
    # retried; the API suppresses duplicates by looking up the saved run_id.
    run_id = req.get("run_id")
    artifact = find_pending(run_id)
    if artifact is None:
        raise ValueError("Этот запуск больше не в памяти: срок хранения истёк или сервер перезапущен. "
                         "Выполните обучение ещё раз.")
    config = artifact["config"]
    if req.get("config") != config:
        raise ValueError("Конфигурация не совпадает с параметрами исходного запуска.")
    report = artifact["report"]
    comparison = report.get("comparison")
    saved = artifact
    result = {}
    if comparison:
        winner = comparison["winner"]
        saved = {**artifact, "config": {**config, "estimator": winner}}
        result["winner"] = winner
    result["scores"] = report["scores"]
    if req.get("meta") or not comparison:
        data_hash = artifact.get("data_hash") or report.get("data_hash") or (
            report.get("comparison") or {}).get("data_hash")
        split_id = artifact.get("split_id") or report.get("split_id")
        if data_hash is not None:
            result["data_hash"] = data_hash
        if split_id is not None:
            result["split_id"] = split_id
    target = STORE / (req["save"] + ".joblib")
    try:
        joblib.dump(saved, target)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return result


def save_comparison(req):
    # Historical operation name for comparison saves; same exact, no-refit path.
    return save_run(req)


def get_run(req):
    run_id = req.get("run_id")
    artifact = find_pending(run_id)
    if artifact is None:
        raise ValueError("Временный результат не найден: срок хранения истёк или сервер перезапущен. "
                         "Запустите обучение ещё раз.")
    report = artifact.get("report")
    if not isinstance(report, dict):
        raise ValueError("Полный отчёт для этого запуска не сохранялся.")
    return dict(run_id=run_id, config=artifact.get("config"), report=report)


def train_table(req):
    cfg = req["config"]
    exercise = bool(req.get("exercise"))
    run_id = None if exercise else (req.get("run_id") or uuid4().hex)
    df = dataset(cfg["dataset"])
    split = practice.split_table(df, cfg)
    comparison = None
    if cfg.get("comparison"):
        model, scores, observed, pred, comparison = practice.compare_table(df, cfg, split)
        command = ("model, scores, _, _, comparison = compare_table(df, config)\n"
                   "for row in comparison['ranking']:\n"
                   "    print(row['estimator'], row['mean'], row['std'])\n"
                   "print(comparison['winner'], scores)")
    else:
        model, scores, observed, pred = practice.evaluate_table(split, cfg)
        command = "model, scores, *_ = fit_table(df, config)\nprint(scores)"
    artifact = dict(version=2, model=model, config=cfg, sample=practice.explanation_sample(split, cfg))
    if "save" in req:
        joblib.dump(artifact, STORE / (req["save"] + ".joblib"))
        return scores
    report = table_report(df, cfg, model, scores, observed, pred, command,
                          run_id=run_id, exercise=exercise)
    artifact["report"] = report
    if comparison:
        report["comparison"] = comparison
    if not exercise:
        artifact["data_hash"] = report["data_hash"]
        artifact["split_id"] = report["split_id"]
        if req.get("remember", True):
            if comparison:
                remember_comparison(artifact)
            else:
                remember_plain(artifact)
    return report


def table_report(df, cfg, model, scores, observed, pred, command, run_id=None, exercise=False):
    code = (inspect.getsource(practice) + "\n" + data_source(cfg["dataset"])
            + f"\nconfig = {cfg!r}\n{command}\n"
            + "# Для прогноза: predict_table(model, new_df, config)\n")
    count = len(observed)
    used = int(df[cfg["target"]].replace([np.inf, -np.inf], np.nan).notna().sum())
    names = model["prepare"].get_feature_names_out()
    selected = model["select"].get_support() if "select" in model.named_steps else np.ones(len(names), dtype=bool)
    report = dict(scores=scores, code=code, used=used, excluded=len(df)-used,
                  train=used-count, dimension=int(selected.sum()),
                  preview=[dict(row=int(i)+1, actual=a, prediction=p)
                           for i, a, p in zip(observed.index[:50], observed.iloc[:50].tolist(), pred[:50].tolist())])
    if cfg.get("interactions") or cfg.get("top_k"):
        report["prepared"] = len(names)
        report["selected"] = [s.split("__", 1)[1] for s in names[selected][:500]]
    if not exercise:
        data_hash = practice.table_hash(df)
        report["run_id"] = run_id or uuid4().hex
        report["data_hash"] = data_hash
        report["split_id"] = canonical_split_id(cfg, data_hash)
    return report


def explain(req):
    if req.get("model"):
        artifact = joblib.load(STORE / (req["model"] + ".joblib"))
    elif req.get("job"):
        artifact = joblib.load(STORE / "jobs" / req["job"] / "model.joblib")
    else:
        artifact = find_pending(req.get("run_id"))
    if not isinstance(artifact, dict):
        raise ValueError("Запуск недоступен. Откройте сохранённую модель или обучите её заново.")
    if artifact.get("algorithm") == "classic":
        raise ValueError("Объяснения SHAP доступны для табличных моделей практикума.")
    cfg = artifact["config"]
    sample = artifact.get("sample")
    if sample is None:  # Models saved before the SHAP preview was added.
        df = dataset(cfg["dataset"])
        digest = artifact.get("report", {}).get("comparison", {}).get("data_hash")
        if digest and digest != practice.table_hash(df):
            raise ValueError("Таблица изменилась с момента обучения. Повторите расчёт.")
        sample = practice.explanation_sample(practice.split_table(df, cfg), cfg)
    return practice.explain_row(artifact["model"], sample, req["row"], cfg["seed"])


def tree_nodes(model):
    t = model.tree_
    return [dict(axis=int(t.feature[i]), cut=float(t.threshold[i]),
                 left=int(t.children_left[i]), right=int(t.children_right[i]),
                 count=int(t.n_node_samples[i]), winner=int(t.value[i].argmax()))
            for i in range(t.node_count)]


def sample(points):
    if len(points) <= 1500:
        return points.tolist()
    return points[np.random.default_rng(42).choice(len(points), 1500, replace=False)].tolist()


def train(req):
    settings = req["config"]
    key = settings["dataset"]
    algorithm = settings.get("algorithm", "knn")
    if algorithm == "table":
        return train_table(req)
    exercise = bool(req.get("exercise"))
    run_id = None if exercise else (req.get("run_id") or uuid4().hex)
    regression = algorithm in ("linear", "gd")
    fields = {"knn": ["y", "metric", "k", "scale"], "tree": ["y", "depth", "leaf", "criterion"],
              "linear": [], "gd": ["rate", "steps"]}
    cfg = {n: settings[n] for n in ["x", "target", "test", *fields[algorithm]]}
    df = dataset(key)
    data_hash = None if exercise else practice.table_hash(df)
    cols = [cfg["x"], cfg["target"]] if regression else [cfg["x"], cfg["y"], cfg["target"]]
    if (len(set(cols)) != len(cols) or not set(cols).issubset(df) or
            not set(cols if regression else cols[:-1]).issubset(df.select_dtypes(include="number"))):
        raise ValueError("Выберите разные числовые признаки и отдельный столбец цели.")
    trainer = fit_line if regression else fit
    model, scores, train_x, train_y, test_x, test_y, pred = trainer(df, **cfg)
    if "save" in req:
        joblib.dump((model, cols), STORE / (req["save"] + ".joblib"))
        return scores
    if "point" in req:
        if algorithm != "knn":
            raise ValueError("Запрос соседей доступен для k-NN.")
        point = [req["point"]]
        idx = model[-1].kneighbors(model[:-1].transform(point) if cfg["scale"] else point,
                                  return_distance=False)[0]
        return dict(label=model.predict(point)[0], neighbors=train_x[idx].tolist())
    split_id = None if exercise else canonical_split_id(settings, data_hash)
    common = dict(scores=scores, code=source(key, cfg, trainer), used=len(train_x) + len(test_x))
    if regression:
        points = np.vstack((np.column_stack((train_x, train_y, np.zeros(len(train_y)))),
                            np.column_stack((test_x, test_y, np.ones(len(test_y))))))
        report = dict(**common, kind="regression", points=sample(points),
                      slope=model.coef_[0], bias=model.intercept_, history=getattr(model, "history", []))
    else:
        labels = model.classes_.tolist()
        both = np.vstack((train_x, test_x))
        pad = np.ptp(both, axis=0) * 0.08
        pad[pad == 0] = 1
        lo, hi = both.min(axis=0) - pad, both.max(axis=0) + pad
        xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 360), np.linspace(hi[1], lo[1], 220))
        classes = model.predict(np.column_stack([xx.ravel(), yy.ravel()]))
        grid = np.searchsorted(model.classes_, classes).astype(np.uint8)
        points = np.column_stack([both, np.searchsorted(model.classes_, np.r_[train_y, test_y])])
        report = dict(**common, kind="classification", matrix=confusion_matrix(test_y, pred, labels=labels).tolist(),
                      labels=labels, points=sample(points), bounds=[lo.tolist(), hi.tolist()],
                      grid="".join(map(str, grid.tolist())), width=xx.shape[1],
                      nodes=tree_nodes(model) if algorithm == "tree" else [])
    if not exercise:
        report["run_id"] = run_id
        report["data_hash"] = data_hash
        report["split_id"] = split_id
        if req.get("remember", True):
            artifact = dict(version=2, algorithm="classic", model=model, columns=cols,
                            config=settings, report=report, data_hash=data_hash, split_id=split_id)
            if algorithm == "knn":
                artifact["train_x"] = train_x
            remember_classic(artifact)
    return report


def predict_features(model, features, target, df):
    features = list(features)
    missing = [name for name in features if name not in df]
    present = [name for name in features if name in df]
    values = None
    invalid = []
    if present:
        raw = df[present]
        values = raw.apply(pd.to_numeric, errors="coerce")
        invalid = [name for name in present
                   if (values[name].isna() & raw[name].notna()).any()]
    errors = []
    if missing:
        errors.append("В таблице отсутствуют столбцы: " + ", ".join(missing))
    if invalid:
        errors.append("Столбцы должны содержать числа: " + ", ".join(invalid))
    if errors:
        raise ValueError(" ".join(errors))
    matrix = values.reindex(columns=features).to_numpy(dtype=float)
    nonfinite = [name for index, name in enumerate(features)
                 if not np.isfinite(matrix[:, index]).all()]
    if nonfinite:
        raise ValueError("Заполните пропуски и проверьте значения в столбцах: " + ", ".join(nonfinite))
    return target, model.predict(matrix)


def predict_legacy(artifact, df):
    model, (*features, target) = artifact
    return predict_features(model, features, target, df)


def predict(req):
    artifact = joblib.load(STORE / (req["model"] + ".joblib"))
    df = table(STORE / req["file"])
    if isinstance(artifact, dict) and artifact.get("algorithm") == "classic":
        columns = artifact["columns"]
        target, prediction = predict_features(artifact["model"], columns[:-1], columns[-1], df)
    elif isinstance(artifact, dict) and artifact.get("version") == 2:
        cfg = artifact["config"]
        target = cfg["target"]
        prediction = practice.predict_table(artifact["model"], df, cfg)
    else:
        target, prediction = predict_legacy(artifact, df)
    col = f"Прогноз: {target}"
    while col in df:
        col += "_"
    df[col] = prediction
    for name in df.select_dtypes(include="object"):
        df[name] = df[name].map(lambda v: "'" + v if isinstance(v, str) and v.startswith("=") else v)
    df.to_excel(STORE / (req["file"] + ".xlsx"), index=False)


def query_run(req):
    point = np.asarray([req["point"]], dtype=float)
    if req.get("model"):
        path = STORE / (req["model"] + ".joblib")
        if not path.is_file():
            raise ValueError("Сохранённая модель не найдена.")
        artifact = joblib.load(path)
    elif req.get("run_id"):
        artifact = find_pending(req.get("run_id"))
        if artifact is None:
            raise ValueError("Этот запуск больше не в памяти: срок хранения истёк или сервер перезапущен. "
                             "Выполните обучение ещё раз.")
    else:
        raise ValueError("Укажите run_id или model_id.")
    if isinstance(artifact, dict) and artifact.get("algorithm") == "classic":
        config = artifact["config"]
        if config.get("algorithm") != "knn":
            raise ValueError("Запрос соседей доступен для k-NN.")
        model = artifact["model"]
        train_x = artifact.get("train_x")
        if train_x is None:
            raise ValueError("В сохранённой модели нет обучающих соседей для просмотра.")
        transformed = model[:-1].transform(point) if config.get("scale") else point
        idx = model[-1].kneighbors(transformed, return_distance=False)[0]
        return dict(label=model.predict(point)[0], neighbors=np.asarray(train_x)[idx].tolist())
    if isinstance(artifact, dict) and artifact.get("version") == 2:
        raise ValueError("Запрос соседей доступен для k-NN.")
    model, (*features, target) = artifact
    config = req.get("config") or {}
    if config.get("algorithm", "knn") != "knn":
        raise ValueError("Запрос соседей доступен для k-NN.")
    train_x = None
    if config.get("dataset") and config.get("y"):
        try:
            data = dataset(config["dataset"])
            data = data[[config["x"], config["y"], config["target"]]].replace(
                [np.inf, -np.inf], np.nan).dropna()
            labels = data[config["target"]].astype(str)
            train_x, _, _, _ = train_test_split(
                data[[config["x"], config["y"]]].to_numpy(dtype=float), labels.to_numpy(),
                stratify=labels, test_size=config["test"] / 100, random_state=42)
        except Exception:
            train_x = None
    if train_x is None:
        raise ValueError("В сохранённой модели нет обучающих соседей для просмотра.")
    transformed = model[:-1].transform(point) if config.get("scale") else point
    idx = model[-1].kneighbors(transformed, return_distance=False)[0]
    return dict(label=model.predict(point)[0], neighbors=train_x[idx].tolist())


def run(req):
    match req["op"]:
        case "explore":
            cfg = req["config"]
            report = exploration.explore(dataset(cfg["dataset"]), cfg)
            report["code"] = (inspect.getsource(exploration) + "\n" + data_source(cfg["dataset"])
                              + f"\nconfig = {cfg!r}\nresult = explore(df, config)\nprint(result['metrics'])\n")
            return report
        case "explain":
            return explain(req)
        case "explainability_tabular":
            return explainability.tabular()
        case "explainability_perturbation":
            return explainability.perturbation(**req["config"])
        case "explainability_ice":
            return explainability.ice(req["feature"], req["example"])
        case "save_comparison":
            return save_comparison(req)
        case "save_run":
            return save_run(req)
        case "get_run":
            return get_run(req)
        case "query":
            return query_run(req)
        case "report":
            path = STORE / (req["model"] + ".joblib")
            if not path.is_file():
                raise ValueError("Файл сохранённой модели не найден. Отчёт недоступен.")
            artifact = joblib.load(path)
            if isinstance(artifact, dict) and "report" in artifact:
                return artifact["report"]
            raise ValueError("Полный отчёт для этой модели не сохранялся.")
        case "examples":
            return [describe(key, info[0]) for key, info in EXAMPLES.items()]
        case "describe":
            return describe(req["file"], req["name"])
        case "profile":
            return profile(req["dataset"], req["column"])
        case "train":
            return train(req)
        case "predict":
            return predict(req)


if __name__ == "__main__":
    for line in sys.stdin:
        try:
            response = json.dumps({"data": run(json.loads(line))}, allow_nan=False)
        except ValueError as exc:
            response = json.dumps({"error": str(exc)})
        except Exception:
            traceback.print_exc()
            response = json.dumps({"error": "Не удалось выполнить расчёт. Проверьте данные."})
        print(response, flush=True)
