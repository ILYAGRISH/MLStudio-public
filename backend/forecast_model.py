"""Autonomous forecasting model for monthly airline passengers (RNN/LSTM/GRU).

This file intentionally has no relative imports and no dependency on the rest of
the project: it can be exported as a standalone source and executed by a caller.
It expects PyTorch and NumPy (CPU only).

Data contract: CSV with columns Month,Passengers containing 144 monthly values
(1949-01 .. 1960-12).  Split is strictly chronological: 84 train, 36 validation,
24 test.  The test part is never read by training/validation code.
"""
import csv
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAIN_SIZE = 84
VAL_SIZE = 36
TEST_SIZE = 24
KNOWN_SIZE = TRAIN_SIZE + VAL_SIZE
TOTAL_SIZE = KNOWN_SIZE + TEST_SIZE

CELLS = ("rnn", "lstm", "gru")
HIDDEN_SIZES = (4, 8, 16, 32, 64)
WINDOW_SIZES = (3, 6, 12, 18, 24)
RATE_MIN = 0.0001
RATE_MAX = 0.1
EPOCHS_MIN = 1
EPOCHS_MAX = 500
SEED_MAX = 1_000_000
CONFIG_FIELDS = ("architecture", "cell", "hidden", "window", "epochs",
                 "rate", "seed", "log", "detrend")


class ForecastError(Exception):
    """Expected user/data error (shown without a traceback by the worker)."""


def integer(raw, name, low, high):
    if name not in raw:
        raise ForecastError(f"В config.json нет поля {name}.")
    value = raw[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ForecastError(f"Поле {name} должно быть целым числом.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ForecastError(f"Поле {name} должно быть целым числом.")
        value = int(value)
    if not low <= value <= high:
        raise ForecastError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def boolean(raw, name):
    if name not in raw:
        raise ForecastError(f"В config.json нет поля {name}.")
    value = raw[name]
    if type(value) is not bool:
        raise ForecastError(f"Поле {name} должно быть true или false.")
    return value


def validate_config(raw):
    if not isinstance(raw, dict):
        raise ForecastError("config.json должен содержать объект с настройками.")
    missing = [name for name in CONFIG_FIELDS if name not in raw]
    if missing:
        raise ForecastError("В config.json нет полей: " + ", ".join(missing) + ".")

    architecture = raw["architecture"]
    if not isinstance(architecture, str) or architecture.strip().lower() != "forecast":
        raise ForecastError('Поле architecture должно быть "forecast".')

    cell = raw["cell"]
    if not isinstance(cell, str) or cell.strip().lower() not in CELLS:
        raise ForecastError('Поле cell должно быть "rnn", "lstm" или "gru".')

    hidden = integer(raw, "hidden", 1, 1_000_000)
    if hidden not in HIDDEN_SIZES:
        raise ForecastError("Поле hidden должно быть 4, 8, 16, 32 или 64.")
    window = integer(raw, "window", 1, 1_000_000)
    if window not in WINDOW_SIZES:
        raise ForecastError("Поле window должно быть 3, 6, 12, 18 или 24.")
    epochs = integer(raw, "epochs", EPOCHS_MIN, EPOCHS_MAX)

    rate_raw = raw["rate"]
    if isinstance(rate_raw, bool) or not isinstance(rate_raw, (int, float)):
        raise ForecastError("Поле rate должно быть числом.")
    rate = float(rate_raw)
    if not math.isfinite(rate) or not RATE_MIN <= rate <= RATE_MAX:
        raise ForecastError("Поле rate должно быть от 0.0001 до 0.1.")

    seed = integer(raw, "seed", 0, SEED_MAX)
    log = boolean(raw, "log")
    detrend = boolean(raw, "detrend")
    return dict(architecture="forecast", cell=cell.strip().lower(), hidden=hidden,
                window=window, epochs=epochs, rate=rate, seed=seed,
                log=log, detrend=detrend)


def configure_cpu(seed):
    """Single CPU thread and deterministic model initialisation."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(int(seed) % (2 ** 63 - 1))


def _parse_row(row, line_number, index):
    if len(row) < 2:
        raise ForecastError(f"Строка {line_number}: ожидались колонки Month,Passengers.")
    month = row[0].strip()
    expected = f"{1949 + index // 12}-{index % 12 + 1:02d}"
    if month != expected:
        raise ForecastError(f"Строка {line_number}: ожидался месяц {expected}, получен {month!r}.")
    text = row[1].strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ForecastError(f"Строка {line_number}: некорректное число пассажиров {text!r}.") from exc
    if not math.isfinite(value) or value <= 0:
        raise ForecastError(f"Строка {line_number}: пассажиры должны быть положительным числом.")
    return float(value)


def load_series(path, include_test=False):
    """Read the CSV.  Without include_test only the first 120 values are parsed.

    The remaining 24 rows are not touched in training mode, which makes it
    impossible for the future part of the series to influence training.
    """
    limit = TOTAL_SIZE if include_test else KNOWN_SIZE
    values = []
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ForecastError(f"Файл {path} пуст.") from exc
            if (len(header) < 2 or header[0].strip().lower() != "month"
                    or header[1].strip().lower() != "passengers"):
                raise ForecastError(f"{path}: ожидался заголовок Month,Passengers.")
            for line_number, row in enumerate(reader, start=2):
                if not row or all(not str(item).strip() for item in row):
                    continue
                if len(values) >= limit:
                    raise ForecastError(f"{path}: ожидалось ровно {TOTAL_SIZE} записей.")
                values.append(_parse_row(row, line_number, len(values)))
                if not include_test and len(values) == KNOWN_SIZE:
                    break
    except ForecastError:
        raise
    except OSError as exc:
        raise ForecastError(f"Не удалось прочитать {path}: {exc}.") from exc
    if len(values) != limit:
        expected = TOTAL_SIZE if include_test else KNOWN_SIZE
        raise ForecastError(f"{path}: ожидалось {expected} записей, найдено {len(values)}.")
    return np.asarray(values, dtype=np.float64)


def prepare_data(raw, cfg):
    """Fit log/detrend/standardisation coefficients on the 84 train points only."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (KNOWN_SIZE,):
        raise ForecastError("Для обучения и валидации нужно ровно 120 значений.")
    if not np.all(np.isfinite(raw)):
        raise ForecastError("В первых 120 значениях есть нечисловые значения.")

    values = np.log1p(raw) if cfg["log"] else raw.copy()
    time = np.arange(KNOWN_SIZE, dtype=np.float64)
    if cfg["detrend"]:
        train_t = time[:TRAIN_SIZE]
        train_y = values[:TRAIN_SIZE]
        t_mean = float(train_t.mean())
        y_mean = float(train_y.mean())
        denom = float(((train_t - t_mean) ** 2).sum())
        slope = float(((train_t - t_mean) * (train_y - y_mean)).sum() / denom)
        intercept = float(y_mean - slope * t_mean)
        trend = slope * time + intercept
    else:
        slope = 0.0
        intercept = 0.0
        trend = np.zeros(KNOWN_SIZE, dtype=np.float64)

    residual = values - trend
    train_residual = residual[:TRAIN_SIZE]
    mean = float(train_residual.mean())
    std = float(train_residual.std(ddof=0))
    scale = std if math.isfinite(std) and std > 1e-12 else 1.0
    z = (residual - mean) / scale
    if not np.all(np.isfinite(z)):
        raise ForecastError("Не удалось нормализовать ряд: проверьте данные.")

    window = cfg["window"]
    count = TRAIN_SIZE - window
    xs = np.empty((count, window, 1), dtype=np.float32)
    ys = np.empty((count,), dtype=np.float32)
    for index in range(count):
        xs[index, :, 0] = z[index:index + window].astype(np.float32)
        ys[index] = np.float32(z[index + window])
    data = dict(raw=raw, z=z, log=bool(cfg["log"]), detrend=bool(cfg["detrend"]),
                slope=slope, intercept=intercept, mean=mean, scale=scale,
                window=window,
                train_x=torch.from_numpy(xs), train_y=torch.from_numpy(ys))
    return data


def inverse_transform(data, z_values, times):
    values = np.asarray(z_values, dtype=np.float64)
    restored = values * data["scale"] + data["mean"]
    if data["detrend"]:
        restored = restored + data["slope"] * np.asarray(times, dtype=np.float64) + data["intercept"]
    if data["log"]:
        with np.errstate(over="ignore", invalid="ignore"):
            restored = np.expm1(restored)
    if not np.all(np.isfinite(restored)):
        raise ForecastError("Прогноз модели стал нечисловым. Уменьшите скорость обучения.")
    return restored


def seasonal_baseline(history_raw, steps):
    """Recursive seasonal naive: repeat the last 12 known months."""
    history = [float(value) for value in history_raw]
    if len(history) < 12:
        raise ForecastError("Для сезонного baseline нужно минимум 12 известных месяцев.")
    predictions = []
    for _ in range(steps):
        value = history[-12]
        predictions.append(value)
        history.append(value)
    return np.asarray(predictions, dtype=np.float64)


def rmse(actual, predicted):
    diff = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    value = math.sqrt(float(np.mean(diff ** 2)))
    if not math.isfinite(value):
        raise ForecastError("Метрика RMSE стала нечисловой.")
    return value


class ForecastNet(nn.Module):
    def __init__(self, cell, hidden):
        super().__init__()
        if cell == "rnn":
            layer = nn.RNN(input_size=1, hidden_size=hidden, batch_first=True)
        elif cell == "lstm":
            layer = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
        elif cell == "gru":
            layer = nn.GRU(input_size=1, hidden_size=hidden, batch_first=True)
        else:
            raise ForecastError(f"Неизвестная ячейка: {cell}.")
        self.rnn = layer
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :])


def build_model(cfg):
    return ForecastNet(cfg["cell"], cfg["hidden"])


def count_params(cfg):
    return int(sum(parameter.numel() for parameter in build_model(cfg).parameters()))


def train_step(model, optimizer, data):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(data["train_x"]).squeeze(1)
    loss = F.mse_loss(prediction, data["train_y"])
    loss_value = float(loss.detach().item())
    if not math.isfinite(loss_value):
        raise ForecastError("Обучение расходится. Уменьшите скорость обучения.")
    loss.backward()
    optimizer.step()
    return loss_value


def forced_forecast_z(model, data):
    z = data["z"]
    window = data["window"]
    inputs = np.empty((VAL_SIZE, window, 1), dtype=np.float32)
    for offset in range(VAL_SIZE):
        end = TRAIN_SIZE + offset
        inputs[offset, :, 0] = z[end - window:end].astype(np.float32)
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(inputs)).reshape(-1)
        result = prediction.detach().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ForecastError("Прогноз модели стал нечисловым.")
    return result


def rolling_forecast_z(model, known_z, start, window, steps):
    history = [float(value) for value in known_z[:start]]
    if len(history) < window:
        raise ForecastError("Недостаточно известных значений для стартового окна.")
    model.eval()
    outputs = []
    with torch.no_grad():
        for _ in range(steps):
            window_values = np.asarray(history[-window:], dtype=np.float32).reshape(1, window, 1)
            prediction = model(torch.from_numpy(window_values)).reshape(-1)
            value = float(prediction.detach().cpu().item())
            if not math.isfinite(value):
                raise ForecastError("Прогноз модели стал нечисловым. Уменьшите скорость обучения.")
            outputs.append(value)
            history.append(value)
    return np.asarray(outputs, dtype=np.float64)


def evaluate_validation(model, data):
    actual = data["raw"][TRAIN_SIZE:KNOWN_SIZE]
    times = np.arange(TRAIN_SIZE, KNOWN_SIZE, dtype=np.float64)

    forced_z = forced_forecast_z(model, data)
    forced_raw = inverse_transform(data, forced_z, times)

    rolling_z = rolling_forecast_z(model, data["z"], TRAIN_SIZE, data["window"], VAL_SIZE)
    rolling_raw = inverse_transform(data, rolling_z, times)

    seasonal_raw = seasonal_baseline(data["raw"][:TRAIN_SIZE], VAL_SIZE)
    return dict(actual=[float(v) for v in actual],
                forced=[float(v) for v in forced_raw],
                rolling=[float(v) for v in rolling_raw],
                seasonal=[float(v) for v in seasonal_raw],
                forced_rmse=float(rmse(actual, forced_raw)),
                rolling_rmse=float(rmse(actual, rolling_raw)),
                seasonal_rmse=float(rmse(actual, seasonal_raw)))


def evaluate_test(model, data, raw_full):
    raw_full = np.asarray(raw_full, dtype=np.float64)
    if raw_full.shape != (TOTAL_SIZE,):
        raise ForecastError("Для теста нужно ровно 144 значения.")
    actual = raw_full[KNOWN_SIZE:TOTAL_SIZE]
    times = np.arange(KNOWN_SIZE, TOTAL_SIZE, dtype=np.float64)
    rolling_z = rolling_forecast_z(model, data["z"], KNOWN_SIZE, data["window"], TEST_SIZE)
    rolling_raw = inverse_transform(data, rolling_z, times)
    seasonal_raw = seasonal_baseline(raw_full[:KNOWN_SIZE], TEST_SIZE)
    return dict(actual=[float(v) for v in actual],
                rolling=[float(v) for v in rolling_raw],
                seasonal=[float(v) for v in seasonal_raw],
                rolling_rmse=float(rmse(actual, rolling_raw)),
                seasonal_rmse=float(rmse(actual, seasonal_raw)))


def demo(cfg, path):
    """Run a local training/validation demo on the same CSV without test data."""
    merged = {"architecture": "forecast", **cfg} if isinstance(cfg, dict) else cfg
    normalized = validate_config(merged)
    raw = load_series(path, include_test=False)
    configure_cpu(normalized["seed"])
    data = prepare_data(raw, normalized)
    model = build_model(normalized)
    optimizer = torch.optim.Adam(model.parameters(), lr=normalized["rate"])

    history = []
    best_rmse = math.inf
    best_epoch = 0
    best_state = None
    for epoch in range(1, normalized["epochs"] + 1):
        train_loss = train_step(model, optimizer, data)
        validation = evaluate_validation(model, data)
        current_rmse = validation["rolling_rmse"]
        history.append(dict(epoch=epoch, train_loss=float(train_loss), val_rmse=float(current_rmse)))
        if current_rmse < best_rmse:
            best_rmse = current_rmse
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}

    best_model = build_model(normalized)
    best_model.load_state_dict(best_state)
    validation = evaluate_validation(best_model, data)
    params = int(sum(parameter.numel() for parameter in best_model.parameters()))
    print(f"best_epoch={best_epoch} params={params}")
    print(f"forced_rmse={validation['forced_rmse']:.4f} "
          f"rolling_rmse={validation['rolling_rmse']:.4f} "
          f"seasonal_rmse={validation['seasonal_rmse']:.4f}")
    return dict(device="cpu", history=history, best_epoch=best_epoch,
                params=params, validation=validation, test=None)
