"""Табличный практикум. Этот модуль также входит в экспортируемый скрипт."""
import hashlib
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def prepare(frame, config):
    """Apply the same input schema at training and prediction time."""
    names = config["features"]
    categories = set(config["categorical"])
    missing = [name for name in names if name not in frame]
    data = frame[[name for name in names if name in frame]].copy()
    incompatible = []
    for name in data.columns:
        column = data[name].replace([np.inf, -np.inf], np.nan)
        if name in categories:
            # CSV and Excel may load the same category as 1 or 1.0.
            def category(value):
                if pd.isna(value):
                    return np.nan
                if isinstance(value, float) and value.is_integer():
                    return str(int(value))
                return str(value)
            data[name] = column.astype(object).map(category).astype(object)
        else:
            values = pd.to_numeric(column, errors="coerce")
            if (values.isna() & column.notna()).any():
                incompatible.append(name)
            else:
                data[name] = values.astype(float).replace([np.inf, -np.inf], np.nan)
    errors = []
    if missing:
        errors.append("В таблице отсутствуют признаки: " + ", ".join(missing))
    if incompatible:
        errors.append("В таблице ожидаются числа в признаках: " + ", ".join(incompatible)
                      + ". Проверьте значения или выберите тип «Категория».")
    if errors:
        raise ValueError(" ".join(errors))
    return data


def split_table(df, config):
    features, target = config["features"], config["target"]
    categories = config["categorical"]
    if (not features or len(set(features)) != len(features) or target in features
            or target not in df or not set(categories).issubset(features)
            or len(set(categories)) != len(categories)):
        raise ValueError("Выберите отдельную цель и хотя бы один признак без повторений.")
    classification = config["task"] == "classification"
    labels = df[target].replace([np.inf, -np.inf], np.nan).dropna()
    if len(labels) < 4:
        raise ValueError("Слишком мало строк с известной целью. Нужно не менее четырёх.")
    if classification:
        labels = labels.astype(str)
        if labels.nunique() < 2 or labels.value_counts().min() < 2:
            raise ValueError("Нужно минимум два класса и не менее двух строк на класс.")
    else:
        labels = pd.to_numeric(labels, errors="coerce").astype(float)
        if not np.isfinite(labels).all() or labels.nunique() < 2:
            raise ValueError("Для регрессии нужна числовая цель с разными значениями.")
    data = prepare(df.loc[labels.index], config)
    seed = config["seed"]
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            data, labels, test_size=config["test"] / 100, random_state=seed,
            stratify=labels if classification else None,
        )
    except ValueError as error:
        raise ValueError("Недостаточно строк для разбиения по классам. Измените долю теста или цель.") from error
    if len(y_test) < 2:
        raise ValueError("Увеличьте долю теста: нужно не менее двух тестовых строк.")
    empty = X_train.columns[X_train.isna().all()].tolist()
    if empty:
        raise ValueError("В обучающей части нет значений. Исключите признаки: " + ", ".join(empty))
    return X_train, X_test, y_train, y_test


def build_pipeline(config):
    features = config["features"]
    categories = config["categorical"]
    classification = config["task"] == "classification"
    seed = config["seed"]

    # All statistics and the category vocabulary are fitted only on X_train.
    numeric = [c for c in features if c not in categories]
    transformers = []
    if config.get("interactions"):
        if len(numeric) < 2:
            raise ValueError("Для произведений нужны хотя бы два числовых признака.")
        # Bound the expansion to 15 extra columns, even on very wide tables.
        products = make_pipeline(SimpleImputer(strategy=config["impute"], keep_empty_features=True),
                                 PolynomialFeatures(interaction_only=True, include_bias=False),
                                 StandardScaler() if config["scale"] else "passthrough")
        transformers.append(("products", products, numeric[:6]))
        numeric = numeric[6:]
    if numeric:
        numbers = make_pipeline(SimpleImputer(strategy=config["impute"], keep_empty_features=True),
                                StandardScaler() if config["scale"] else "passthrough")
        transformers.append(("numbers", numbers, numeric))
    if categories:
        text = make_pipeline(SimpleImputer(strategy=config["category_impute"], fill_value="__missing__",
                                           keep_empty_features=True),
                             OneHotEncoder(handle_unknown="ignore", max_categories=128))
        transformers.append(("categories", text, categories))
    preprocessing = ColumnTransformer(transformers, sparse_threshold=1.0)
    if config["estimator"] == "baseline":
        estimator = (DummyClassifier(strategy="most_frequent") if classification
                     else DummyRegressor(strategy="mean"))
    elif config["estimator"] == "tree":
        tree = DecisionTreeClassifier if classification else DecisionTreeRegressor
        estimator = tree(max_depth=config["depth"], random_state=seed)
    elif config["estimator"] == "forest":
        forest = RandomForestClassifier if classification else RandomForestRegressor
        estimator = forest(n_estimators=100, max_depth=config["depth"], random_state=seed, n_jobs=2)
    elif config["estimator"] == "boost":
        boost = GradientBoostingClassifier if classification else GradientBoostingRegressor
        estimator = boost(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=seed)
    elif classification:
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
    else:
        estimator = LinearRegression()
    steps = [("prepare", preprocessing)]
    if config.get("top_k"):
        steps.append(("select", SelectKBest(f_classif if classification else f_regression, k=config["top_k"])))
    return Pipeline(steps + [("model", estimator)])


def evaluate_table(split, config, params=None):
    X_train, X_test, y_train, y_test = split
    model = build_pipeline(config).set_params(**(params or {})).fit(X_train, y_train)
    pred = model.predict(X_test)
    if config["task"] == "classification":
        scores = dict(accuracy=accuracy_score(y_test, pred), f1=f1_score(y_test, pred, average="macro"),
                      correct=int((pred == y_test).sum()), total=len(pred),
                      train_accuracy=model.score(X_train, y_train))
    else:
        scores = dict(r2=r2_score(y_test, pred) if y_test.nunique() > 1 else None,
                      mae=mean_absolute_error(y_test, pred),
                      rmse=float(np.sqrt(mean_squared_error(y_test, pred))), total=len(pred))
    return model, scores, y_test, pred


def fit_table(df, config):
    return evaluate_table(split_table(df, config), config)


def cv_plan(X, y, config, options):
    classification = config["task"] == "classification"
    folds, metric = options["folds"], options["metric"]
    metrics = ({"accuracy": "accuracy", "f1": "f1_macro"} if classification else
               {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"})
    if metric not in metrics:
        raise ValueError("Метрика не подходит для выбранной задачи.")
    if classification and y.value_counts().min() < folds:
        raise ValueError(f"Для {folds} разбиений в обучающей части нужно не менее {folds} строк "
                         "каждого класса. Уменьшите число разбиений или долю теста.")
    if len(y) < folds:
        raise ValueError("Строк обучения меньше, чем разбиений. Уменьшите их число.")
    splitter = StratifiedKFold if classification else KFold
    indices = list(splitter(folds, shuffle=True, random_state=config["seed"]).split(X, y))
    return indices, metrics[metric]


def rank_models(X, y, config):
    """Only training rows enter this function. Every fold fits a new pipeline."""
    indices, scorer = cv_plan(X, y, config, config["comparison"])
    classification = config["task"] == "classification"
    rows = []
    for name in ("baseline", "linear", "tree", "forest", "boost"):
        pipeline = build_pipeline({**config, "estimator": name})
        started = perf_counter()
        values = cross_val_score(pipeline, X, y, cv=indices, scoring=scorer, error_score="raise")
        if not classification:
            values = -values  # scikit-learn negates losses for maximization
        if not np.isfinite(values).all():
            raise ValueError("Не удалось вычислить метрику. Проверьте диапазон числовых значений.")
        rows.append(dict(estimator=name, mean=float(values.mean()), std=float(values.std()),
                         values=values.tolist(), seconds=perf_counter() - started,
                         params=pipeline[-1].get_params(deep=False)))
    rows.sort(key=lambda row: row["mean"], reverse=classification)
    return rows, scorer


def table_hash(df):
    digest = hashlib.sha256(repr(df.columns.tolist()).encode())
    digest.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return digest.hexdigest()


def compare_table(df, config, split=None):
    started = perf_counter()
    split = split or split_table(df, config)
    X_train, X_test, y_train, y_test = split
    ranking, scorer = rank_models(X_train, y_train, config)
    winner = ranking[0]["estimator"]
    model, scores, observed, pred = evaluate_table(split, {**config, "estimator": winner})

    # Shuffle one original column (before one-hot encoding), after selection only.
    subset = X_test.sample(n=min(len(X_test), 1000), random_state=config["seed"])
    importance = permutation_importance(model, subset, y_test.loc[subset.index], scoring=scorer,
                                        n_repeats=3, random_state=config["seed"])
    features = [dict(name=col, value=float(value), std=float(std))
                for col, value, std in zip(subset.columns, importance.importances_mean,
                                            importance.importances_std)]
    features.sort(key=lambda row: -row["value"])
    summary = dict(ranking=ranking, winner=winner, importance=features, sample=len(subset),
                   seconds=perf_counter() - started, data_hash=table_hash(df),
                   versions={"Python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "NumPy": np.__version__, "pandas": pd.__version__})
    return model, scores, observed, pred, summary


def predict_table(model, frame, config):
    return model.predict(prepare(frame, config))


def explanation_sample(split, config):
    train, test = split[:2]
    return train.sample(min(20, len(train)), random_state=config["seed"]), test.head(50)


def explain_row(model, sample, row, seed=42):
    """Permutation SHAP for the predicted class probability or regression output."""
    import shap
    background, preview = sample
    if row - 1 not in preview.index:
        raise ValueError("Выберите строку из тестового отчёта.")
    x = preview.loc[[row - 1]]
    label = model.predict(x).tolist()[0]
    classification = hasattr(model, "predict_proba")
    if classification:
        position = model.classes_.tolist().index(label)
    # SHAP masks integer row references, never strings or separate One-Hot columns.
    # Each cell is then read from its original column, preserving NaN and categories.
    source = pd.concat([background, x], ignore_index=True)
    n, width = background.shape
    refs = np.repeat(np.arange(n+1)[:, None], width, axis=1)

    def predict(indices):
        frame = pd.DataFrame({name: source[name].to_numpy()[indices[:, j].astype(int)]
                              for j, name in enumerate(source)})
        if classification:
            return model.predict_proba(frame)[:, position]
        return model.predict(frame)

    explainer = shap.PermutationExplainer(predict, refs[:-1], seed=seed)
    result = explainer(refs[-1:], max_evals=(2*width+1)*min(8, max(1, 128//width)),
                       batch_size=32, silent=True)
    factors = [dict(name=name, value=None if pd.isna(value) else str(value), effect=float(effect))
               for name, value, effect in zip(source, x.iloc[0], result.values[0])]
    return dict(row=row, label=label, probability=classification, base=float(result.base_values[0]),
                output=float(predict(refs[-1:])[0]), background=n,
                factors=sorted(factors, key=lambda f: -abs(f["effect"])))
