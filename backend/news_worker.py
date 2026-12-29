"""L10: обучение на BBC, однократная проверка и классификация нового текста."""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

from tools.download_bbc import DATASET_DIR, RAW, SHA256, validate
from . import news_model as model
from .neural_files import atomic_save


def write_result(folder, result):
    content = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf8")
    atomic_save(folder / "result.json", lambda stream: stream.write(content))


def save(folder, state):
    # Сначала сохраняем согласованную пару весов и метрик, затем публикуем отчёт для UI.
    atomic_save(folder / "checkpoint.pt", lambda stream: torch.save(state, stream))
    write_result(folder, state["result"])


def restore(folder, cfg):
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    if state.get("version") != 1 or state.get("config") != cfg:
        raise ValueError("Настройки запуска отличаются от сохранённых в контрольной точке.")
    if state.get("source") != SHA256:
        raise ValueError("Для этой модели использована другая версия BBC.")
    return state


def predict(cfg, state, request):
    text = request.get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= 10_000:
        raise ValueError("Введите новость длиной от 1 до 10 000 символов.")
    net = model.build_model(cfg, len(state["vocab"]))
    net.load_state_dict(state["best"])
    net.eval()
    with torch.inference_mode():
        return model.predict(net, state["vocab"], state["baseline"], cfg, text)


def run(folder, args):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if cfg.get("architecture") != "news":
        raise ValueError("Ожидается конфигурация классификатора новостей.")
    state = None
    if args.resume or args.test or args.predict:
        state = restore(folder, cfg)
        if not args.predict and state["result"]["test"] is not None:
            # Возможен перезапуск между публикацией checkpoint.pt и result.json.
            report = folder / "result.json"
            if not report.exists() or json.loads(report.read_text(encoding="utf8")) != state["result"]:
                write_result(folder, state["result"])
            raise ValueError("Тест уже выполнен. Продолжение и повторный тест недоступны.")
    elif (folder / "checkpoint.pt").exists() or (folder / "result.json").exists():
        raise ValueError("Этот запуск уже существует. Используйте --resume.")

    model.configure_cpu(cfg["seed"])
    if args.predict:
        response = predict(cfg, state, json.load(sys.stdin))
        print(json.dumps(response, ensure_ascii=False, allow_nan=False))
        return

    path = DATASET_DIR / RAW
    validate(path.read_bytes())
    data = model.prepare(cfg, path)
    vocab = data["vocab"]
    net = model.build_model(cfg, len(vocab))
    if state is not None:
        if vocab != state["vocab"] or data["classes"] != state["result"]["classes"]:
            raise ValueError("Словарь или классы изменились. Начните новый запуск.")
        if args.test:
            net.load_state_dict(state["best"])
            state["result"]["test"] = model.evaluate(net, data, cfg, "test")
            save(folder, state)
            return
        net.load_state_dict(state["latest"])
    else:
        state = {
            "version": 1, "config": cfg, "source": SHA256,
            "vocab": vocab, "baseline": data["baseline"],
            "result": {
                "classes": data["classes"], "sizes": data["sizes"], "vocab_size": len(vocab),
                "params": sum(p.numel() for p in net.parameters()), "history": [],
                "best_epoch": 0, "validation": None, "test": None,
            },
        }

    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["rate"])
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
    result = state["result"]
    start = len(result["history"]) + 1
    for epoch in range(start, start + cfg["epochs"]):
        loss = model.train_epoch(net, optimizer, data, cfg, epoch)
        validation = model.evaluate(net, data, cfg, "validation")
        scores = validation["transformer"]
        result["history"].append(dict(epoch=epoch, loss=float(loss), accuracy=scores["accuracy"],
                                      macro_f1=scores["macro_f1"]))
        state["latest"] = net.state_dict()
        state["optimizer"] = optimizer.state_dict()
        if not result["validation"] or scores["macro_f1"] > result["validation"]["transformer"]["macro_f1"]:
            state["best"] = copy.deepcopy(state["latest"])
            result.update(best_epoch=epoch, validation=validation)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
