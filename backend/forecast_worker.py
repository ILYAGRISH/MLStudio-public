"""Forecast worker: CPU-only RNN/LSTM/GRU training on monthly airline passengers.

Run from the repository root:
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.forecast_worker storage/.../run [--resume | --test]

Training reads only the first 120 rows (84 train + 36 validation).  The final
24 rows are read only by --test, which can be executed once; after that both
--test and --resume are locked out through checkpoint.pt.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

from .neural_files import atomic_save

try:
    import torch
    from . import forecast_model as fm
except ModuleNotFoundError as exc:
    if exc.name in ("torch", "numpy"):
        print("Ошибка: для forecast_worker нужны PyTorch и NumPy. "
              "Запустите через .venv-nn или .venv-course.", file=sys.stderr)
        raise SystemExit(1) from exc
    raise

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "storage" / "datasets" / "airline" / "raw" / "airline-passengers.csv"
CHECKPOINT = "checkpoint.pt"
RESULT = "result.json"
VERSION = 1
SAVE_EVERY = 10

WorkerError = fm.ForecastError


def airline_path():
    override = os.environ.get("MLSTUDIO_AIRLINE_PATH")
    return Path(override) if override else DEFAULT_CSV


def load_config(folder):
    path = folder / "config.json"
    if not path.is_file():
        raise WorkerError(f"Не найден config.json в папке {folder}.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    return fm.validate_config(raw)


def model_config(cfg):
    # epochs controls only the current invocation, as in mnist_worker.
    return {name: value for name, value in cfg.items() if name != "epochs"}


def config_hash(cfg):
    text = json.dumps(model_config(cfg), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def dataset_info(raw):
    canonical = json.dumps([float(value) for value in raw], separators=(",", ":"))
    return dict(rows=int(len(raw)), train=fm.TRAIN_SIZE, validation=fm.VAL_SIZE,
                sha256=hashlib.sha256(canonical.encode("utf8")).hexdigest())


def verify_config(state, cfg):
    saved = state.get("config")
    if not isinstance(saved, dict):
        raise WorkerError("checkpoint.pt не содержит конфигурацию обучения.")
    saved_model = model_config(saved)
    current = model_config(cfg)
    changed = sorted(name for name in set(saved_model) | set(current)
                     if saved_model.get(name) != current.get(name))
    if changed:
        raise WorkerError("Конфигурация изменилась после создания checkpoint.pt: "
                          + ", ".join(changed)
                          + ". Верните прежние значения или начните обучение заново.")
    if state.get("config_hash") != config_hash(cfg):
        raise WorkerError("checkpoint.pt повреждён: контрольная сумма конфигурации не совпадает.")


def verify_dataset(state, info):
    if state.get("dataset") != info:
        raise WorkerError("Набор данных изменился с момента создания checkpoint.pt. "
                          "Начните обучение заново.")


def load_checkpoint(folder):
    path = folder / CHECKPOINT
    if not path.is_file():
        raise WorkerError(f"Контрольная точка не найдена: {path}. Сначала обучите модель.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    if not isinstance(state, dict) or "model" not in state or "best_model" not in state:
        raise WorkerError(f"{path}: неизвестный формат контрольной точки.")
    epoch = state.get("epoch")
    history = state.get("history")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise WorkerError(f"{path}: повреждён номер эпохи.")
    if not isinstance(history, list) or len(history) != epoch:
        raise WorkerError(f"{path}: повреждена история обучения.")
    best_epoch = state.get("best_epoch")
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch < 1:
        raise WorkerError(f"{path}: повреждены лучшие веса.")
    if "optimizer" not in state or not isinstance(state.get("config"), dict):
        raise WorkerError(f"{path}: повреждена контрольная точка.")
    return state


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {name: cpu_copy(item) for name, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def state_copy(state_dict):
    return {name: value.detach().cpu().clone() for name, value in state_dict.items()}


def clean_history(history):
    return [dict(epoch=int(entry["epoch"]), train_loss=float(entry["train_loss"]),
                 val_rmse=float(entry["val_rmse"])) for entry in history]


def save_checkpoint(folder, cfg, info, epoch, history, model, optimizer,
                    best_state, best_epoch, best_rmse, test_done=False, test_report=None):
    payload = dict(version=VERSION, config=dict(cfg), config_hash=config_hash(cfg),
                   dataset=info, epoch=int(epoch), history=clean_history(history),
                   device="cpu", model=state_copy(model.state_dict()),
                   optimizer=cpu_copy(optimizer.state_dict()),
                   best_model=state_copy(best_state), best_epoch=int(best_epoch),
                   best_rmse=float(best_rmse), test_done=bool(test_done),
                   test=test_report)
    atomic_save(folder / CHECKPOINT, lambda stream: torch.save(payload, stream))


def finite_payload(value, where="result.json"):
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise WorkerError(f"{where}: обнаружено нечисловое значение.")
        return value
    if isinstance(value, list):
        return [finite_payload(item, where) for item in value]
    if isinstance(value, dict):
        return {name: finite_payload(item, where) for name, item in value.items()}
    raise WorkerError(f"{where}: неподдерживаемый тип значения.")


def write_result(folder, cfg, data, best_state, best_epoch, history, params, test_report):
    model = fm.build_model(cfg)
    model.load_state_dict(best_state)
    validation = fm.evaluate_validation(model, data)
    payload = dict(device="cpu", history=clean_history(history), best_epoch=int(best_epoch),
                   params=int(params), validation=validation, test=test_report)
    payload = finite_payload(payload)
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    except ValueError as exc:
        raise WorkerError(f"Не удалось записать result.json: {exc}.") from exc
    atomic_save(folder / RESULT, lambda stream: stream.write(text.encode("utf8")))


def build_optimizer(model, cfg):
    return torch.optim.Adam(model.parameters(), lr=cfg["rate"])


def train(folder, cfg, csv_path, resume):
    if resume:
        state = load_checkpoint(folder)
        if state.get("test_done"):
            raise WorkerError("Тест уже выполнен: --resume и повторный --test заблокированы.")
        verify_config(state, cfg)
        raw = fm.load_series(csv_path, include_test=False)
        info = dataset_info(raw)
        verify_dataset(state, info)
        fm.configure_cpu(cfg["seed"])
        model = fm.build_model(cfg)
        model.load_state_dict(state["model"])
        optimizer = build_optimizer(model, cfg)
        optimizer.load_state_dict(state["optimizer"])
        epoch = int(state["epoch"])
        history = clean_history(state["history"])
        best_epoch = int(state["best_epoch"])
        best_rmse = float(state["best_rmse"])
        best_state = state_copy(state["best_model"])
    else:
        raw = fm.load_series(csv_path, include_test=False)
        info = dataset_info(raw)
        for name in (CHECKPOINT, RESULT):
            path = folder / name
            if path.exists():
                path.unlink()
        fm.configure_cpu(cfg["seed"])
        model = fm.build_model(cfg)
        optimizer = build_optimizer(model, cfg)
        epoch = 0
        history = []
        best_epoch = 0
        best_rmse = math.inf
        best_state = None

    data = fm.prepare_data(raw, cfg)
    params = int(sum(parameter.numel() for parameter in model.parameters()))
    target = epoch + cfg["epochs"]
    while epoch < target:
        epoch += 1
        train_loss = fm.train_step(model, optimizer, data)
        validation = fm.evaluate_validation(model, data)
        val_rmse = float(validation["rolling_rmse"])
        history.append(dict(epoch=epoch, train_loss=float(train_loss), val_rmse=val_rmse))
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = state_copy(model.state_dict())
        if epoch % SAVE_EVERY == 0 or epoch == target:
            save_checkpoint(folder, cfg, info, epoch, history, model, optimizer,
                            best_state, best_epoch, best_rmse)
            write_result(folder, cfg, data, best_state, best_epoch, history, params, None)


def test(folder, cfg, csv_path):
    state = load_checkpoint(folder)
    if state.get("test_done"):
        raise WorkerError("Тест уже выполнялся: повторный --test и --resume заблокированы.")
    verify_config(state, cfg)
    raw_known = fm.load_series(csv_path, include_test=False)
    info = dataset_info(raw_known)
    verify_dataset(state, info)
    raw_full = fm.load_series(csv_path, include_test=True)
    if dataset_info(raw_full[:fm.KNOWN_SIZE]) != info:
        raise WorkerError("Первые 120 значений изменились с момента обучения.")
    fm.configure_cpu(cfg["seed"])
    data = fm.prepare_data(raw_known, cfg)
    model = fm.build_model(cfg)
    model.load_state_dict(state["best_model"])
    report = fm.evaluate_test(model, data, raw_full)
    report = finite_payload(report, "checkpoint.pt")
    locked = dict(state)
    locked["test_done"] = True
    locked["test"] = report
    atomic_save(folder / CHECKPOINT, lambda stream: torch.save(locked, stream))
    params = fm.count_params(cfg)
    write_result(folder, cfg, data, state["best_model"], int(state["best_epoch"]),
                 state["history"], params, report)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Обучение RNN/LSTM/GRU на месячном ряде авиапассажиров с продолжением из checkpoint.pt.")
    parser.add_argument("folder", type=Path, help="папка запуска с config.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="продолжить с последнего checkpoint.pt")
    group.add_argument("--test", action="store_true", help="однократный рекурсивный прогноз на 24 тестовых месяца")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    folder = args.folder
    try:
        if not folder.is_dir():
            raise WorkerError(f"Папка запуска не найдена: {folder}.")
        cfg = load_config(folder)
        fm.configure_cpu(cfg["seed"])
        path = airline_path()
        if args.test:
            test(folder, cfg, path)
        else:
            train(folder, cfg, path, args.resume)
    except WorkerError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Ошибка: обучение прервано пользователем.", file=sys.stderr)
        return 130
    except Exception as exc:
        traceback.print_exc()
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
