"""L09 char-level GRU worker: resumable CPU training and JSON generation.

Run from the repository root:
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.char_worker <folder> [--resume]
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.char_worker <folder> --generate

Training reads config.json from <folder> and trains on its text only (no
holdout).  checkpoint.pt and result.json are written atomically every 5 epochs
and at the end.  --generate reads a UTF-8 JSON request from stdin and writes
only UTF-8 JSON to stdout without modifying any files.
"""
import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

from .neural_files import atomic_save

try:
    import torch
    from . import char_model as cm
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        print("Ошибка: для char_worker нужен PyTorch. "
              "Запустите через .venv-nn или .venv-course.", file=sys.stderr)
        raise SystemExit(1) from exc
    raise

CHECKPOINT = "checkpoint.pt"
RESULT = "result.json"
VERSION = 1
SAVE_EVERY = 5

WorkerError = cm.CharError


def load_config(folder):
    path = folder / "config.json"
    if not path.is_file():
        raise WorkerError(f"Нет файла config.json в папке {folder}.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}.") from exc
    return cm.validate_config(raw)


def model_config(cfg):
    # epochs controls only the current invocation, as in mnist_worker.
    return {name: value for name, value in cfg.items() if name != "epochs"}


def config_hash(cfg):
    text = json.dumps(model_config(cfg), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def dataset_info(cfg):
    text = cfg["text"]
    return dict(chars=len(text), alphabet=cm.alphabet_of(text),
                sha256=hashlib.sha256(text.encode("utf8")).hexdigest())


def clean_history(history):
    return [dict(epoch=int(entry["epoch"]), loss=float(entry["loss"])) for entry in history]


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


def validate_checkpoint(state, path):
    if not isinstance(state, dict):
        raise WorkerError(f"{path}: повреждён формат контрольной точки.")
    if state.get("version") != VERSION:
        raise WorkerError(f"{path}: неподдерживаемая версия контрольной точки.")
    saved_cfg = state.get("config")
    if not isinstance(saved_cfg, dict):
        raise WorkerError(f"{path}: не сохранена конфигурация обучения.")
    try:
        saved_cfg = cm.validate_config(saved_cfg)
    except WorkerError as exc:
        raise WorkerError(f"{path}: повреждена конфигурация в контрольной точке ({exc}).") from exc
    if state.get("config_hash") != config_hash(saved_cfg):
        raise WorkerError(f"{path}: нарушена целостность контрольной точки "
                          "(контрольная сумма конфигурации не совпадает).")
    expected_dataset = dataset_info(saved_cfg)
    if state.get("dataset") != expected_dataset:
        raise WorkerError(f"{path}: нарушена целостность контрольной точки "
                          "(данные корпуса не совпадают с сохранёнными).")
    model_state = state.get("model")
    if not isinstance(model_state, dict) or not model_state:
        raise WorkerError(f"{path}: не сохранены веса модели.")
    if not all(torch.is_tensor(value) for value in model_state.values()):
        raise WorkerError(f"{path}: повреждены веса модели.")
    try:
        digest = cm.state_digest(model_state)
    except Exception as exc:
        raise WorkerError(f"{path}: не удалось проверить целостность весов: {exc}.") from exc
    if state.get("model_hash") != digest:
        raise WorkerError(f"{path}: нарушена целостность контрольной точки "
                          "(контрольная сумма весов не совпадает).")
    optimizer = state.get("optimizer")
    if not isinstance(optimizer, dict) or "state" not in optimizer or "param_groups" not in optimizer:
        raise WorkerError(f"{path}: не сохранено состояние оптимизатора.")
    epoch = state.get("epoch")
    history = state.get("history")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise WorkerError(f"{path}: повреждён номер эпохи.")
    if not isinstance(history, list) or len(history) != epoch:
        raise WorkerError(f"{path}: повреждена история обучения.")
    for index, entry in enumerate(history, start=1):
        if not isinstance(entry, dict) or entry.get("epoch") != index:
            raise WorkerError(f"{path}: повреждена история обучения.")
        loss = entry.get("loss")
        if (isinstance(loss, bool) or not isinstance(loss, (int, float))
                or not math.isfinite(loss)):
            raise WorkerError(f"{path}: повреждена история обучения.")
    return state


def load_checkpoint(folder):
    path = folder / CHECKPOINT
    if not path.is_file():
        raise WorkerError(f"Контрольная точка не найдена: {path}. Сначала выполните обучение.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise WorkerError(f"Не удалось прочитать {path}: {exc}. "
                          "Файл повреждён или не является контрольной точкой.") from exc
    return validate_checkpoint(state, path)


def verify_config(state, cfg):
    saved = state["config"]
    if saved.get("text") != cfg["text"]:
        raise WorkerError("Текст корпуса в config.json не совпадает с текстом, сохранённым "
                          "в checkpoint.pt. Другой корпус при продолжении обучения недопустим: "
                          "начните обучение в новой папке.")
    if state["dataset"].get("sha256") != dataset_info(cfg)["sha256"]:
        raise WorkerError("Данные корпуса не совпадают с сохранёнными в checkpoint.pt. "
                          "Другой корпус при продолжении обучения недопустим.")
    saved_model = model_config(saved)
    current = model_config(cfg)
    changed = sorted(name for name in set(saved_model) | set(current)
                     if saved_model.get(name) != current.get(name))
    if changed:
        raise WorkerError("Конфигурация изменилась после создания checkpoint.pt: "
                          + ", ".join(changed)
                          + ". Верните параметры или начните обучение заново.")
    if state.get("config_hash") != config_hash(cfg):
        raise WorkerError("checkpoint.pt повреждён: контрольная сумма конфигурации не совпадает.")


def build_model(cfg, state=None):
    alphabet = cm.alphabet_of(cfg["text"])
    model = cm.build_model(len(alphabet), cfg["hidden"])
    if state is not None:
        try:
            model.load_state_dict(state["model"])
        except Exception as exc:
            raise WorkerError(f"Не удалось загрузить веса из checkpoint.pt: {exc}.") from exc
    return model, alphabet


def build_optimizer(model, cfg, state=None):
    optimizer = cm.build_optimizer(model, cfg)
    if state is not None:
        try:
            optimizer.load_state_dict(state["optimizer"])
        except Exception as exc:
            raise WorkerError(f"Не удалось загрузить состояние оптимизатора: {exc}.") from exc
    return optimizer


def save_checkpoint(folder, cfg, epoch, history, model, optimizer):
    model_state = state_copy(model.state_dict())
    payload = dict(version=VERSION, config=dict(cfg), config_hash=config_hash(cfg),
                   dataset=dataset_info(cfg), epoch=int(epoch),
                   history=clean_history(history), device="cpu",
                   model=model_state, model_hash=cm.state_digest(model_state),
                   optimizer=cpu_copy(optimizer.state_dict()))
    atomic_save(folder / CHECKPOINT, lambda stream: torch.save(payload, stream))


def write_result(folder, history, params, alphabet, example):
    payload = dict(device="cpu", history=clean_history(history), params=int(params),
                   alphabet=alphabet, example=example)
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise WorkerError(f"Не удалось сформировать result.json: {exc}.") from exc
    atomic_save(folder / RESULT, lambda stream: stream.write(text.encode("utf8")))


def train(folder, cfg, resume):
    if resume:
        state = load_checkpoint(folder)
        verify_config(state, cfg)
        cm.configure_cpu(cfg["seed"])
        model, alphabet = build_model(cfg, state)
        optimizer = build_optimizer(model, cfg, state)
        epoch = int(state["epoch"])
        history = clean_history(state["history"])
    else:
        for name in (CHECKPOINT, RESULT):
            path = folder / name
            if path.exists():
                try:
                    path.unlink()
                except OSError as exc:
                    raise WorkerError(f"Не удалось удалить старый {path}: {exc}.") from exc
        cm.configure_cpu(cfg["seed"])
        model, alphabet = build_model(cfg)
        optimizer = build_optimizer(model, cfg)
        epoch = 0
        history = []

    windows = cm.make_windows(cfg["text"], cfg["context"])
    if not windows:
        raise WorkerError("Текст слишком короткий: не удалось построить обучающие окна.")
    vocab_size = len(alphabet)
    params = cm.count_parameters(model)
    target = epoch + cfg["epochs"]
    while epoch < target:
        epoch += 1
        loss = cm.train_epoch(model, optimizer, windows, cfg, epoch, vocab_size)
        history.append(dict(epoch=int(epoch), loss=float(loss)))
        if epoch % SAVE_EVERY == 0 or epoch == target:
            save_checkpoint(folder, cfg, epoch, history, model, optimizer)
            example = cm.example_for(model, cfg, alphabet)
            write_result(folder, history, params, alphabet, example)


def read_request():
    raw_bytes = sys.stdin.buffer.read()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise WorkerError(f"Входные данные должны быть в кодировке UTF-8: {exc}.") from exc
    if not text.strip():
        raise WorkerError("Пустой ввод: ожидался JSON с параметрами генерации.")
    try:
        return json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"недопустимое число {value}")))
    except ValueError as exc:
        raise WorkerError(f"Некорректный JSON во входных данных: {exc}.") from exc


def generate_command(folder, cfg):
    state = load_checkpoint(folder)
    verify_config(state, cfg)
    cm.configure_cpu(cfg["seed"])
    model, alphabet = build_model(cfg, state)
    request = cm.validate_generation(alphabet, read_request())
    continuation, top = cm.generate_text(model, alphabet, request["prompt"],
                                         request["temperature"], request["length"],
                                         request["seed"], cfg["context"])
    payload = dict(continuation=continuation, top=top)
    try:
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise WorkerError(f"Не удалось сформировать ответ: {exc}.") from exc
    sys.stdout.buffer.write(text.encode("utf8"))
    sys.stdout.buffer.flush()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Обучение посимвольной GRU-модели и генерация текста из checkpoint.pt.")
    parser.add_argument("folder", type=Path, help="папка запуска с config.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true",
                       help="продолжить обучение из сохранённого checkpoint.pt")
    group.add_argument("--generate", action="store_true",
                       help="сгенерировать продолжение по JSON-запросу из stdin")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    folder = args.folder
    try:
        if not folder.is_dir():
            raise WorkerError(f"Папка запуска не найдена: {folder}.")
        cfg = load_config(folder)
        if args.generate:
            generate_command(folder, cfg)
        else:
            train(folder, cfg, args.resume)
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
