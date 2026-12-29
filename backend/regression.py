"""One-dimensional linear regression and the L02 gradient experiment."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


class GradientLine:
    def __init__(self, rate, steps):
        self.rate = rate
        self.steps = steps

    def fit(self, X, y):
        # L02: gradient of MSE with a column of ones for the intercept.
        # Scale X on the training set only. Report coefficients in original units.
        center, scale = X.mean(), X.std()
        z = np.column_stack((np.ones(len(X)), (X - center) / scale))
        weights = np.array([y.mean(), 0.0])
        self.history = []
        for step in range(self.steps + 1):
            error = z @ weights - y
            slope = weights[1] / scale
            bias = weights[0] - slope * center
            self.history.append((slope, bias, np.mean(error ** 2)))
            if step < self.steps:
                gradient = 2 * (z.T @ error) / len(X)
                weights -= self.rate * gradient
        self.coef_ = np.array([slope])
        self.intercept_ = bias
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def fit_line(df, x, target, test, rate=None, steps=None):
    data = df[[x, target]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 4:
        raise ValueError("Для регрессии нужно хотя бы четыре полные строки.")
    X_train, X_test, y_train, y_test = train_test_split(
        data[[x]].to_numpy(dtype=float), data[target].to_numpy(dtype=float),
        test_size=test / 100, random_state=42
    )
    if len(y_test) < 2:
        raise ValueError("Увеличьте долю теста: для R² нужны хотя бы две строки.")
    if np.ptp(X_train) == 0:
        raise ValueError("У признака X нет разброса в обучающей выборке. Выберите другой столбец.")
    model = LinearRegression() if rate is None else GradientLine(rate, steps)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = dict(r2=r2_score(y_test, pred) if np.ptp(y_test) > 0 else None,
                  mae=mean_absolute_error(y_test, pred),
                  rmse=np.sqrt(mean_squared_error(y_test, pred)), total=len(pred))
    return model, scores, X_train, y_train, X_test, y_test, pred
