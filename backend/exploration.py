"""L04 experiments. Included verbatim in the standalone Python export."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def prepare(x, scale, train):
    if np.isnan(x[train]).all(axis=0).any():
        raise ValueError("Исключите признаки без чисел в обучающей выборке.")
    x = SimpleImputer(strategy="median").fit(x[train]).transform(x)
    if scale:
        x = StandardScaler().fit(x[train]).transform(x)
    return x


def compare(x, target, cfg):
    valid = target.notna().to_numpy()
    x, y = x[valid], target[valid].astype(str).to_numpy()
    labels, counts = np.unique(y, return_counts=True)
    if not 2 <= len(labels) <= 12 or counts.min() < 2 or np.ceil(len(y) * .2) < len(labels):
        raise ValueError("Нужно 2–12 классов, минимум по две строки и место для каждого класса в тесте.")
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    if len(np.unique(y[test])) != len(labels):
        raise ValueError("В тесте нет примеров одного из классов. Добавьте строки редкого класса.")
    x = prepare(x, False, train)

    def predict(values, idx, weights=None):
        z = StandardScaler().fit(values[train]).transform(values)
        model = LogisticRegression(max_iter=1000, class_weight=weights, random_state=42)
        return model.fit(z[idx], y[idx]).predict(z[test])

    baseline = predict(x, train)
    rows = []
    if cfg["method"] == "balance":
        method = cfg["sampling"]
        groups = [train[y[train] == label] for label in labels]
        low, high = min(map(len, groups)), max(map(len, groups))
        rng = np.random.default_rng(42)
        idx = train
        if method == "over":
            if high * len(groups) * x.shape[1] > 20_000_000:
                raise ValueError("Получится слишком большая выборка. Возьмите меньше признаков или взвесьте классы.")
            idx = np.concatenate([np.r_[g, rng.choice(g, high-len(g))] for g in groups])
        elif method == "under":
            idx = np.concatenate([rng.choice(g, low, replace=False) for g in groups])
        prediction = predict(x, idx, "balanced" if method == "weights" else None)
        before, after = [recall_score(y[test], p, labels=labels, average=None, zero_division=0)
                         for p in (baseline, prediction)]
        for i, label in enumerate(labels):
            rows.append(dict(label=str(label), before=len(groups[i]), after=int((y[idx] == label).sum()),
                             test=int((y[test] == label).sum()), recall_before=before[i], recall_after=after[i]))
    else:
        names = list(cfg["features"])
        if cfg["generate"]:
            for a, b in combinations(range(min(6, len(names))), 2):
                name = f"{names[a]} × {names[b]}"
                while name in names:
                    name += "_"
                names.append(name)
                x = np.column_stack((x, x[:, a] * x[:, b]))
        if not 1 <= cfg["keep"] <= len(names):
            raise ValueError("Уменьшите число отбираемых признаков.")
        # Constant columns (e.g. border pixels) carry no class information.
        active = np.ptp(x[train], axis=0) > 0
        if not active.any():
            raise ValueError("Все признаки постоянны на обучении.")
        scores = np.zeros(len(names))
        with np.errstate(divide="ignore", invalid="ignore"):
            scores[active] = f_classif(x[train][:, active], y[train])[0]
        order = np.argsort(-np.nan_to_num(scores), kind="stable")
        prediction = predict(x[:, order[:cfg["keep"]]], train)
        rows = [dict(label=names[i], score=float(scores[i]) if np.isfinite(scores[i]) else None,
                     selected=k < cfg["keep"]) for k, i in enumerate(order)]
    f1 = [float(f1_score(y[test], p, average="macro")) for p in (baseline, prediction)]
    return dict(rows=rows, used=len(y), train=len(train), test=len(test),
                metrics={"F1 macro · до": f1[0], "F1 macro · после": f1[1], "Строк в тесте": len(test)})


def scatter(df, x, cfg):
    method = cfg["method"]
    special = method == "isolation" and cfg["dataset"] == "outliers"
    orig = np.arange(len(x))
    if len(x) > 2500:
        orig = np.sort(np.random.default_rng(42).choice(orig, 2500, replace=False))
        x = x[orig]
    fit = slice(0, 200) if special else slice(None)
    values = prepare(x, cfg["scale"], fit)
    if not np.ptp(values[fit], axis=0).any():
        raise ValueError("Для графика нужны меняющиеся признаки.")
    axes = cfg["features"][:2]
    xy = prepare(x[:, :2], False, fit)
    metrics, centers = {}, []
    if method in ("kmeans", "dbscan"):
        if method == "kmeans":
            if cfg["clusters"] > len(np.unique(values, axis=0)):
                raise ValueError("Число кластеров больше числа различных точек.")
            model = KMeans(n_clusters=cfg["clusters"], n_init=10, random_state=42)
        else:
            model = DBSCAN(eps=cfg["eps"], min_samples=cfg["minimum"])
        groups = model.fit_predict(values)
        mask = groups >= 0
        k = len(np.unique(groups[mask]))
        if method == "kmeans":
            centers = [xy[groups == i].mean(axis=0).tolist() for i in range(k)]
        silhouette = None
        if 1 < k < int(mask.sum()):
            silhouette = float(silhouette_score(values[mask], groups[mask]))
        metrics = {"Кластеров": k, "Шум": int((~mask).sum()), "Силуэт без шума": silhouette}
        colors = ["Шум" if g < 0 else f"Кластер {g+1}" for g in groups]
    elif method == "isolation":
        model = IsolationForest(contamination=cfg["contamination"]/100, random_state=42)
        flags = model.fit(values[fit]).predict(values) == -1
        colors = np.where(flags, "Аномалия", "Норма")
        if special:
            colors = colors.astype(object)
            colors[:200] = "Обучение"
            metrics = {"Обучение": 200, "Найдено из 20": int(flags[240:].sum()),
                       "Ложных из 40": int(flags[200:240].sum())}
        else:
            metrics = {"Объектов": len(x), "Аномалий": int(flags.sum()), "Доля, %": float(flags.mean()*100)}
    else:
        target = cfg["target"]
        colors = ["Все строки"] * len(x)
        if target:
            labels = df[target].iloc[orig].astype("string").fillna("Нет значения")
            if labels.nunique() > 12:
                raise ValueError("Для цвета выберите столбец с числом групп до 12.")
            colors = labels.tolist()
        axes = [f"{method.upper()} {i}" for i in (1, 2)]
        metrics = {"Строк": len(x), "Признаков": values.shape[1]}
        if method == "pca":
            model = PCA(n_components=2, random_state=42)
            xy = model.fit_transform(values)
            ratios = model.explained_variance_ratio_ * 100
            metrics = {"PC1, %": ratios[0], "PC2, %": ratios[1], "Дисперсия, %": float(ratios.sum())}
        elif method == "tsne":
            if cfg["perplexity"] >= len(x):
                raise ValueError("Перплексия должна быть меньше числа строк.")
            xy = TSNE(perplexity=cfg["perplexity"], random_state=42).fit_transform(values)
            metrics["Перплексия"] = cfg["perplexity"]
        else:
            if not cfg["neighbors"] < len(x):
                raise ValueError("Соседей должно быть меньше числа строк.")
            from umap import UMAP
            xy = UMAP(n_neighbors=cfg["neighbors"], min_dist=cfg["distance"], random_state=42,
                      n_jobs=1, init="random").fit_transform(values)
            metrics["Соседей"] = cfg["neighbors"]
    if not np.isfinite(xy).all():
        raise ValueError("Проверьте диапазон признаков и параметры проекции.")
    points = [[float(a), float(b), str(label), int(i)+1] for (a, b), label, i in zip(xy, colors, orig)]
    return dict(axes=axes, points=points, centers=centers, used=len(x), metrics=metrics)


def explore(df, cfg):
    features, target = cfg["features"], cfg["target"]
    if (len(df) < 5 or not 2 <= len(features) <= 128 or len(set(features)) != len(features)
            or not set(features) <= set(df.select_dtypes(include="number"))
            or (target and (target not in df or target in features))):
        raise ValueError("Нужно от 5 строк, 2–128 разных числовых признаков и отдельная цель или метка.")
    x = df[features].to_numpy(dtype=float, na_value=np.nan)
    x[~np.isfinite(x)] = np.nan
    with threadpool_limits(limits=1):
        if cfg["method"] in ("balance", "selection"):
            if not target:
                raise ValueError("Выберите столбец с классами.")
            return compare(x, df[target], cfg)
        return scatter(df, x, cfg)
