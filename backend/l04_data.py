"""Local dataset registry shared by FastAPI and the ML process."""
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "storage" / "datasets"
NAMES = {
    "blobs": "Три облака",
    "moons04": "Две луны · L04",
    "circles": "Кольца",
    "outliers": "Два облака и выбросы",
    "wine_skew": "Wine · дисбаланс",
    "digits": "Рукописные цифры",
    "wine_quality": "Качество вина",
    "customers": "Сегменты клиентов",
    "titanic_noise": "Titanic · шумовые признаки",
}


def processed(key):
    return DATA / key / "processed" / "table.parquet"


def examples():
    """Reproduce the notebook's local examples without network access."""
    import numpy as np
    import pandas as pd
    from sklearn.datasets import load_digits, load_wine, make_blobs, make_moons, make_circles

    for key, (x, y) in {
        "blobs": make_blobs(600, centers=3, random_state=42),
        "moons04": make_moons(600, noise=.05, random_state=42),
        "circles": make_circles(400, factor=.3, noise=.05, random_state=42),
    }.items():
        yield key, pd.DataFrame(x, columns=["x", "y"]).assign(target=y)
    rng = np.random.RandomState(42)
    a, b = .3 * rng.randn(100, 2), .3 * rng.randn(20, 2)
    x = np.r_[a+2, a-2, b+2, b-2, rng.uniform(-4, 4, (20, 2))]
    yield "outliers", pd.DataFrame(x, columns=["x", "y"]).assign(target=[0]*240 + [1]*20)
    wine = load_wine(as_frame=True).frame
    rng = np.random.RandomState(42)
    yield "wine_skew", pd.concat([wine.loc[rng.choice(wine.index[wine.target == i], n, replace=False)]
                                 for i, n in enumerate([10, 70, 40])], ignore_index=True)
    yield "digits", load_digits(as_frame=True).frame
