"""L05 MNIST exercises over a fixed offline snapshot of a real GPU run.

The snapshot lives next to this module and is never read from storage/neural,
so user launches cannot change the answer keys. Every report has the same
shape: kind, task, hidden, history, sample and code.
"""
import json
from functools import lru_cache
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("mnist_example.json")
TASKS = ("parameters", "validation", "digit")
HISTORY_FIELDS = ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "seconds")


def _num(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


@lru_cache(maxsize=1)
def _example():
    data = json.loads(SNAPSHOT.read_text(encoding="utf8"))
    config = data.get("config") if isinstance(data, dict) else None
    history = data.get("history") if isinstance(data, dict) else None
    sample = data.get("sample") if isinstance(data, dict) else None
    if not isinstance(config, dict) or not isinstance(history, list) or not isinstance(sample, dict):
        raise ValueError("Некорректный снимок MNIST.")
    hidden = int(config.get("hidden", 0))
    if hidden <= 0 or not history or not sample.get("probabilities"):
        raise ValueError("Некорректный снимок MNIST.")
    return dict(hidden=hidden, history=history[:3], sample=sample)


def _code(key, hidden, history, sample):
    """Short standalone Python that reproduces the answer for this task."""
    if key == "parameters":
        return ("hidden = %d\n"
                "weights = 28 * 28 * hidden + hidden * 10\n"
                "biases = hidden + 10\n"
                "print(weights + biases)" % hidden)
    if key == "validation":
        values = ", ".join(f"{float(row['val_accuracy']):.4f}" for row in history)
        return (f"accuracy = [{values}]\n"
                "print(next(epoch for epoch, value in enumerate(accuracy, 1) if value >= .95))")
    probabilities = ", ".join(repr(round(float(value), 4)) for value in sample["probabilities"])
    return (f"probabilities = [{probabilities}]\n"
            "print(max(range(10), key=probabilities.__getitem__))")


def report(key):
    """Build a deterministic L05 report from the bundled example."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    example = _example()
    history = [{name: int(row[name]) if name == "epoch" else float(row[name])
                for name in HISTORY_FIELDS} for row in example["history"]]
    sample = dict(pixels=str(example["sample"]["pixels"]),
                  actual=int(example["sample"]["actual"]),
                  probabilities=[float(value) for value in example["sample"]["probabilities"]])
    return dict(kind="mnist", task=key, hidden=example["hidden"], history=history,
                sample=sample, code=_code(key, example["hidden"], history, sample))


def _answer(key, report):
    if key == "parameters":
        hidden = int(report["hidden"])
        first = 28 * 28 * hidden + hidden
        second = hidden * 10 + 10
        why = (f"Первый слой: 784·{hidden} весов + {hidden} смещений = {first}. "
               f"Второй слой: {hidden}·10 весов + 10 смещений = {second}. "
               f"Всего {first} + {second} = {first + second}.")
        return first + second, why
    if key == "validation":
        steps = ", ".join(f"{int(row['epoch'])}: {_num(100 * float(row['val_accuracy']))}%"
                          for row in report["history"])
        for row in report["history"]:
            if float(row["val_accuracy"]) >= .95:
                epoch = int(row["epoch"])
                return epoch, (f"val_accuracy по эпохам: {steps}. "
                               f"Первая эпоха, где точность не ниже 95%, — {epoch}.")
        return None, f"val_accuracy по эпохам: {steps}. Ни одна эпоха не достигла 95%."
    probabilities = [float(value) for value in report["sample"]["probabilities"]]
    expected = max(range(10), key=probabilities.__getitem__)
    actual = int(report["sample"]["actual"])
    why = (f"На картинке цифра {actual}. Наибольшая вероятность "
           f"{_num(100 * probabilities[expected])}% у класса {expected}, поэтому сеть предсказала "
           f"{expected}. Метка {actual} — правильный ответ, но не прогноз модели.")
    return expected, why


def grade(exercise_id, reports, answer, hint=""):
    """Compare an integer answer with a key derived from the passed report."""
    if exercise_id not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, hint
    report = reports[0] if isinstance(reports, (list, tuple)) else reports
    expected, why = _answer(exercise_id, report)
    if expected is not None and value == expected:
        return True, why
    return False, hint
