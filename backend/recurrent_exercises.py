"""L09 recurrent exercises over small sequences, LSTM cells and Russian text.

Reports carry only task inputs: the monthly sequence and window parameters,
the LSTM gate values, and the text with its prefix and next character.
Answer keys are derived from the passed report at grading time and are never
included in the payload sent to the client. No PyTorch, datasets or files are
involved.
"""

from decimal import Decimal, ROUND_HALF_UP
import json

TASKS = ("windows", "memory", "next-char")

# windows: 12 monthly passenger values, sliding window of 3, stride 1
SEQUENCE = [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118]
WINDOW = 3
STRIDE = 1

# memory: c_t = f * c_prev + i * g, answer as an integer number of hundredths
FORGET = 0.8
PREVIOUS = 0.6
INPUT_GATE = 0.25
CANDIDATE = 0.8

# next-char: count how often "с" follows prefix "ана", including overlaps
TEXT = ("на юге растут ананасы. ананас — сочный тропический фрукт: "
        "ананасы любят все, а ананасовый сок освежает.")
PREFIX = "ана"
CHAR = "с"


def _windows_code():
    return ("sequence = %s\n"
            "window, stride = %d, %d\n"
            "pairs = 0\n"
            "for start in range(0, len(sequence) - window, stride):\n"
            "    pairs += 1\n"
            "print(pairs)\n"
            % (json.dumps(SEQUENCE), WINDOW, STRIDE))


def _memory_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n"
            "f, c_prev, i, g = Decimal(\"%s\"), Decimal(\"%s\"), Decimal(\"%s\"), Decimal(\"%s\")\n"
            "c_t = f * c_prev + i * g\n"
            "print(int((c_t * 100).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP)))\n"
            % (FORGET, PREVIOUS, INPUT_GATE, CANDIDATE))


def _next_char_code():
    return ("text = %s\n"
            "prefix = %s\n"
            "target = %s\n"
            "count = 0\n"
            "for start in range(len(text) - len(prefix)):\n"
            "    if text.startswith(prefix, start) and text[start + len(prefix)] == target:\n"
            "        count += 1\n"
            "print(count)\n"
            % (json.dumps(TEXT, ensure_ascii=False), json.dumps(PREFIX, ensure_ascii=False),
               json.dumps(CHAR, ensure_ascii=False)))


def report(key):
    """Build a deterministic L09 report with no answer key."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "windows":
        return dict(kind="recurrent", task=key, sequence=list(SEQUENCE),
                    window=WINDOW, stride=STRIDE, code=_windows_code())
    if key == "memory":
        return dict(kind="recurrent", task=key, f=FORGET, c_prev=PREVIOUS,
                    i=INPUT_GATE, g=CANDIDATE, code=_memory_code())
    return dict(kind="recurrent", task=key, text=TEXT, prefix=PREFIX,
                char=CHAR, code=_next_char_code())


def _ru(value):
    return format(value, "f").replace(".", ",")


def _windows_answer(report):
    n = len(report["sequence"])
    window = int(report["window"])
    stride = int(report.get("stride", 1))
    last = n - window - 1
    expected = 0 if last < 0 else last // stride + 1
    why = (f"В последовательности {n} значений, окно занимает {window} месяца и должно оставить после "
           f"себя следующий месяц. При шаге {stride} допустимые старты идут от 0 до {last} "
           f"с шагом {stride}: всего {expected} пар «окно → следующий месяц». Соседние окна "
           "перекрываются, поэтому один и тот же месяц может входить в несколько окон.")
    if n - window <= 0:
        why = (f"В последовательности {n} значений, а окно занимает {window} месяца — после окна не "
               "остаётся следующего месяца, поэтому пар нет: 0.")
    return expected, why


def _memory_answer(report):
    f = Decimal(str(report["f"]))
    c_prev = Decimal(str(report["c_prev"]))
    i = Decimal(str(report["i"]))
    g = Decimal(str(report["g"]))
    forgotten = f * c_prev
    added = i * g
    c_t = forgotten + added
    expected = int((c_t * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    two = Decimal("0.01")
    why = (f"Подставляем значения в c_t = f·c_prev + i·g: f·c_prev = {_ru(f)}·{_ru(c_prev)} = "
           f"{_ru(forgotten.quantize(two, rounding=ROUND_HALF_UP))}; i·g = {_ru(i)}·{_ru(g)} = "
           f"{_ru(added.quantize(two, rounding=ROUND_HALF_UP))}. Складываем: "
           f"{_ru(forgotten.quantize(two, rounding=ROUND_HALF_UP))} + "
           f"{_ru(added.quantize(two, rounding=ROUND_HALF_UP))} = "
           f"{_ru(c_t.quantize(two, rounding=ROUND_HALF_UP))}. В сотых долях это "
           f"{_ru(c_t.quantize(two, rounding=ROUND_HALF_UP))}·100 = {expected}.")
    return expected, why


def _next_char_answer(report):
    text = str(report["text"])
    prefix = str(report["prefix"])
    target = str(report["char"])
    matches = 0
    prefix_hits = 0
    for start in range(len(text)):
        if text.startswith(prefix, start) and start + len(prefix) < len(text):
            prefix_hits += 1
            if text[start + len(prefix)] == target:
                matches += 1
    why = (f"Идём по тексту слева направо и проверяем каждую позицию, где начинается префикс "
           f"«{prefix}», включая перекрывающиеся вхождения: после проверки цикл сдвигается на один "
           f"символ и не пропускает следующий старт. Вхождений с продолжением: {prefix_hits}. "
           f"Из них с символом «{target}» сразу после префикса: {matches}.")
    return matches, why


def _answer(key, report):
    if key == "windows":
        return _windows_answer(report)
    if key == "memory":
        return _memory_answer(report)
    return _next_char_answer(report)


def grade(exercise_id, reports, answer, hint=""):
    """Compare a non-negative integer answer with a key derived from the passed report."""
    if exercise_id not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, hint
    report = reports[0] if isinstance(reports, (list, tuple)) else reports
    expected, why = _answer(exercise_id, report)
    if value == expected:
        return True, why
    return False, hint
