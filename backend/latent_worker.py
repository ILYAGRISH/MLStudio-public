"""L12: обучение AE/VAE/CVAE на MNIST, проверка теста и работа с латентным пространством."""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

from . import latent_model as model
from .neural_files import atomic_save


def write_result(folder, result):
    content = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf8")
    atomic_save(folder / "result.json", lambda stream: stream.write(content))


def save(folder, state):
    # Сначала сохраняем согласованную пару весов и метрик, затем публикуем отчёт для UI.
    atomic_save(folder / "checkpoint.pt", lambda stream: torch.save(state, stream))
    write_result(folder, state["result"])


def restore(folder, cfg):
    path = folder / "checkpoint.pt"
    if not path.is_file():
        raise ValueError(f"Контрольная точка не найдена: {path}. Сначала обучите модель.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Не удалось прочитать {path}: {exc}.") from exc
    if not isinstance(state, dict) or state.get("version") != 1:
        raise ValueError("checkpoint.pt: неизвестный формат контрольной точки.")
    if state.get("config") != cfg:
        raise ValueError("Настройки запуска отличаются от сохранённых в контрольной точке.")
    for name in ("best", "latest", "optimizer", "result"):
        if name not in state:
            raise ValueError(f"checkpoint.pt повреждён: нет поля {name}.")
    return state


def read_config(folder):
    path = folder / "config.json"
    if not path.is_file():
        raise ValueError(f"Не найден config.json в папке {folder}.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать {path}: {exc}.") from exc
    if not isinstance(raw, dict):
        raise ValueError("config.json должен содержать объект с настройками.")
    return model.validate_config(raw)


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


def cpu_state(net):
    return {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}


def restore_optimizer_device(optimizer, device):
    for parameter, state in optimizer.state.items():
        for key, value in list(state.items()):
            if torch.is_tensor(value) and value.ndim > 0:
                state[key] = value.to(device)


def load_weights(net, state, key):
    try:
        net.load_state_dict(state[key])
    except Exception as exc:
        raise ValueError(f"Не удалось загрузить веса {key} из checkpoint.pt: {exc}.") from exc


def run(folder, args):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Папка запуска не найдена: {folder}.")
    cfg = read_config(folder)
    state = None
    if args.resume or args.test or args.predict:
        state = restore(folder, cfg)
        if not args.predict and state["result"].get("test") is not None:
            # Возможен перезапуск между публикацией checkpoint.pt и result.json.
            report = folder / "result.json"
            if not report.exists() or json.loads(report.read_text(encoding="utf8")) != state["result"]:
                write_result(folder, state["result"])
            raise ValueError("Тест уже выполнен. Продолжение и повторный тест недоступны.")
    elif (folder / "checkpoint.pt").exists() or (folder / "result.json").exists():
        raise ValueError("Этот запуск уже существует. Используйте --resume.")

    model.configure_cpu(cfg["seed"])
    device = model.resolve_device(cfg["device"])
    if args.predict:
        net = model.build_model(cfg).to(device)
        load_weights(net, state, "best")
        net.eval()
        data = model.prepare(cfg, model.dataset_dir())
        if state.get("dataset") != data["info"]:
            raise ValueError("Набор данных MNIST изменился с момента создания checkpoint.pt.")
        request = json.load(sys.stdin)
        response = (model.arithmetic(net, data) if request == {"task": "arithmetic"}
                    else model.predict(net, data, cfg, request))
        print(json.dumps(response, ensure_ascii=False, allow_nan=False))
        return

    data = model.prepare(cfg, model.dataset_dir())
    if state is not None:
        if state.get("dataset") != data["info"]:
            raise ValueError("Набор данных MNIST изменился с момента создания checkpoint.pt.")
        net = model.build_model(cfg).to(device)
        if args.test:
            load_weights(net, state, "best")
            net.eval()
            test_data = model.load_test(cfg, model.dataset_dir())
            metrics = model.evaluate(net, test_data, cfg, "test", device=device)
            state["result"]["test"] = metrics
            state["result"]["sizes"]["test"] = int(test_data["test_y"].shape[0])
            save(folder, state)
            return
        load_weights(net, state, "latest")
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg["rate"])
        try:
            optimizer.load_state_dict(state["optimizer"])
        except Exception as exc:
            raise ValueError(f"Не удалось загрузить состояние оптимизатора: {exc}.") from exc
        restore_optimizer_device(optimizer, device)
    else:
        net = model.build_model(cfg).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg["rate"])
        state = {
            "version": 1,
            "config": cfg,
            "dataset": data["info"],
            "result": {
                "params": model.count_parameters(net),
                "device": str(device),
                "sizes": dict(data["sizes"]),
                "history": [],
                "best_epoch": 0,
                "validation": None,
                "test": None,
                "preview": [],
            },
        }

    result = state["result"]
    start = len(result["history"]) + 1
    for epoch in range(start, start + cfg["epochs"]):
        loss = model.train_epoch(net, optimizer, data, cfg, epoch, device=device)
        validation = model.evaluate(net, data, cfg, "validation", device=device)
        result["history"].append(dict(
            epoch=int(epoch),
            loss=float(loss),
            validation=float(validation["loss"]),
            bce=float(validation["bce"]),
            kl=float(validation["kl"]),
            mse=float(validation["mse"]),
        ))
        state["latest"] = cpu_state(net)
        state["optimizer"] = cpu_copy(optimizer.state_dict())
        if (result["validation"] is None
                or validation["loss"] < result["validation"]["loss"]):
            state["best"] = copy.deepcopy(state["latest"])
            result["best_epoch"] = int(epoch)
            result["validation"] = {name: float(value) for name, value in validation.items()}
            result["preview"] = model.preview(net, data, cfg, device=device)
        save(folder, state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("resume", "test", "predict"):
        modes.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    try:
        run(args.folder, args)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Ошибка: обучение прервано пользователем.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
