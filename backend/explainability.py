"""L14 experiments executed in the classical ML environment."""
from functools import lru_cache

import numpy as np
from sklearn.datasets import load_diabetes, make_moons
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@lru_cache(maxsize=1)
def tabular_models():
    # Unscaled data; the linear model estimates preprocessing on train only.
    data = load_diabetes(scaled=False)
    train_x, test_x, train_y, test_y = train_test_split(data.data, data.target, test_size=.25, random_state=42)
    linear = make_pipeline(StandardScaler(), LinearRegression()).fit(train_x, train_y)
    forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42).fit(train_x, train_y)
    return data.feature_names, train_x, test_x, test_y, linear, forest


@lru_cache(maxsize=1)
def tabular():
    from shap import TreeExplainer

    names, _, test_x, test_y, linear, forest = tabular_models()
    permutation = permutation_importance(forest, test_x, test_y, scoring="r2", n_repeats=12, random_state=42)
    explanation = TreeExplainer(forest, feature_perturbation="tree_path_dependent")(test_x)
    shap_values = explanation.values
    features = [
        dict(name=name, coefficient=float(linear[-1].coef_[index]),
             impurity=float(forest.feature_importances_[index]),
             permutation=float(permutation.importances_mean[index]),
             shap=float(np.abs(shap_values[:, index]).mean()))
        for index, name in enumerate(names)
    ]
    predictions = forest.predict(test_x)
    examples = [
        dict(id=index + 1, values=test_x[index].tolist(), prediction=float(predictions[index]),
             base=float(explanation.base_values[index]), shap=shap_values[index].tolist())
        for index in range(len(test_x))
    ]
    return dict(features=features, score=dict(linear=linear.score(test_x, test_y), forest=forest.score(test_x, test_y)),
                examples=examples)


def ice(feature, example):
    names, train_x, test_x, _, _, forest = tabular_models()
    grid = np.unique(np.quantile(train_x[:, feature], np.linspace(.05, .95, 31)))
    background = test_x[np.random.default_rng(42).choice(len(test_x), 36, replace=False)]
    points = np.vstack((test_x[example - 1], background))
    grid_rows = np.repeat(points, len(grid), axis=0)
    grid_rows[:, feature] = np.tile(grid, len(points))
    predictions = forest.predict(grid_rows).reshape(len(points), len(grid))
    return dict(features=names, count=len(test_x), grid=grid.tolist(),
                individual=predictions[0].tolist(), others=predictions[1:9].tolist(),
                average=predictions[1:].mean(axis=0).tolist(),
                observed=dict(x=float(points[0, feature]), y=float(forest.predict(points[:1])[0])))


@lru_cache(maxsize=1)
def black_box():
    x, y = make_moons(n_samples=700, noise=.2, random_state=42)
    return make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=100, min_samples_leaf=6, random_state=42)).fit(x, y)


def perturbation(x, y, width, seed):
    """Local linear regression on black-box probabilities, weighted by distance."""
    model = black_box()
    target = np.array([x, y])
    rng = np.random.default_rng(seed)

    def sample(count):
        offsets = rng.normal(0, .75, (count, 2))
        points = target + offsets
        weights = np.exp(-np.square(offsets / width).sum(axis=1) / 2)
        probabilities = model.predict_proba(points)[:, 1]
        return points, weights, probabilities

    points, weights, probabilities = sample(400)
    surrogate = Ridge(alpha=.001).fit(points, probabilities, sample_weight=weights)
    validation, validation_weights, validation_probabilities = sample(300)
    fidelity = r2_score(validation_probabilities, surrogate.predict(validation), sample_weight=validation_weights)
    return dict(
        samples=[dict(x=point[0], y=point[1], p=p, weight=weight)
                 for point, p, weight in zip(points, probabilities, weights)],
        point=dict(x=x, y=y, p=float(model.predict_proba([target])[0, 1]), local=float(surrogate.predict([target])[0])),
        coefficients=surrogate.coef_.tolist(), intercept=float(surrogate.intercept_), fidelity=float(fidelity),
    )


if __name__ == "__main__":
    import json

    report = tabular()
    print(json.dumps({
        "scores": report["score"],
        "feature_importance": report["features"],
        "prediction_and_attributions": report["examples"][0],
        "curves": ice(feature=2, example=1),
        "local_surrogate": {key: value for key, value in perturbation(.6, .2, .65, 42).items() if key != "samples"},
    }, indent=2, allow_nan=False))
