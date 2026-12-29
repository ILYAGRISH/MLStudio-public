"""L10 transformer exercises over attention weights, padding masks, nucleus sampling and ViT patches.

Reports carry only task inputs: token scores and the highlighted target token,
a padding mask, sorted-capable token probabilities with a top-p threshold, and
the ViT image/patch sizes. Answer keys are derived from the passed report at
grading time and are never included in the payload sent to the client. No
PyTorch, datasets or files are involved.
"""

from decimal import Decimal, ROUND_HALF_UP
import json
import math

TASKS = ("attention-weights", "padding-mask", "nucleus", "patches")

# attention-weights: softmax over token scores, answer is the target weight in whole percent
ATTENTION_TOKENS = ["кот", "спит", "на", "коврике"]
ATTENTION_SCORES = [2.0, 1.0, 0.0, -1.0]
ATTENTION_TARGET = 0

# padding-mask: padded token scores are excluded before softmax
PADDING_TOKENS = ["кот", "спит", "<pad>", "<pad>"]
PADDING_SCORES = [1.0, 2.0, 3.0, 0.5]
PADDING_MASK = [True, True, False, False]
PADDING_TARGET = 0

# nucleus: minimal top-p set, answer is the number of tokens in it
NUCLEUS_TOKENS = ["кот", "спит", "на", "коврике", "тихо"]
NUCLEUS_PROBS = [0.07, 0.45, 0.15, 0.30, 0.03]
NUCLEUS_TOP_P = 0.85

# patches: number of ViT patch tokens plus the CLS token
IMAGE_SIZE = 224
PATCH_SIZE = 16
USE_CLS = True


def _percent(numerator, denominator):
    value = Decimal(str(numerator / denominator * 100))
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _attention_code():
    return ("import math\n"
            "from decimal import Decimal, ROUND_HALF_UP\n"
            "tokens = %s\n"
            "scores = %s\n"
            "target = %d\n"
            "exps = [math.exp(score) for score in scores]\n"
            "total = sum(exps)\n"
            "weight = exps[target] / total\n"
            "print(int(Decimal(str(weight * 100)).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP)))\n"
            % (json.dumps(ATTENTION_TOKENS, ensure_ascii=False),
               json.dumps(ATTENTION_SCORES), ATTENTION_TARGET))


def _padding_code():
    return ("import math\n"
            "from decimal import Decimal, ROUND_HALF_UP\n"
            "tokens = %s\n"
            "scores = %s\n"
            "mask = %s\n"
            "target = %d\n"
            "pairs = [(i, score) for i, (score, keep) in enumerate(zip(scores, mask)) if keep]\n"
            "exps = [math.exp(score) for _, score in pairs]\n"
            "position = [i for i, _ in pairs].index(target)\n"
            "weight = exps[position] / sum(exps)\n"
            "print(int(Decimal(str(weight * 100)).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP)))\n"
            % (json.dumps(PADDING_TOKENS, ensure_ascii=False),
               json.dumps(PADDING_SCORES), str([bool(keep) for keep in PADDING_MASK]),
               PADDING_TARGET))


def _nucleus_code():
    return ("from decimal import Decimal\n"
            "tokens = %s\n"
            "probs = [Decimal(str(p)) for p in %s]\n"
            "top_p = Decimal(\"%s\")\n"
            "order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)\n"
            "total = Decimal(0)\n"
            "count = 0\n"
            "for i in order:\n"
            "    total += probs[i]\n"
            "    count += 1\n"
            "    if total >= top_p:\n"
            "        break\n"
            "print(count)\n"
            % (json.dumps(NUCLEUS_TOKENS, ensure_ascii=False),
               json.dumps(NUCLEUS_PROBS), NUCLEUS_TOP_P))


def _patches_code():
    return ("image_size = %d\n"
            "patch_size = %d\n"
            "cls_token = %s\n"
            "grid = image_size // patch_size\n"
            "tokens = grid * grid + (1 if cls_token else 0)\n"
            "print(tokens)\n"
            % (IMAGE_SIZE, PATCH_SIZE, USE_CLS))


def report(key):
    """Build a deterministic L10 report with no answer key."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "attention-weights":
        return dict(kind="transformer", task=key, tokens=list(ATTENTION_TOKENS),
                    scores=list(ATTENTION_SCORES), target=ATTENTION_TARGET,
                    code=_attention_code())
    if key == "padding-mask":
        return dict(kind="transformer", task=key, tokens=list(PADDING_TOKENS),
                    scores=list(PADDING_SCORES), mask=list(PADDING_MASK),
                    target=PADDING_TARGET, code=_padding_code())
    if key == "nucleus":
        return dict(kind="transformer", task=key, tokens=list(NUCLEUS_TOKENS),
                    probabilities=list(NUCLEUS_PROBS), top_p=NUCLEUS_TOP_P,
                    code=_nucleus_code())
    return dict(kind="transformer", task=key, image_size=IMAGE_SIZE,
                patch_size=PATCH_SIZE, cls=USE_CLS, code=_patches_code())


def _ru(value):
    return format(value, "f").replace(".", ",")


def _attention_answer(report):
    scores = [float(score) for score in report["scores"]]
    target = int(report["target"])
    exps = [math.exp(score) for score in scores]
    total = sum(exps)
    expected = _percent(exps[target], total)
    tokens = list(report.get("tokens", []))
    token = tokens[target] if 0 <= target < len(tokens) else f"№{target + 1}"
    why = (f"Считаем softmax по логитам: exp({_ru(scores[target])}) = {exps[target]:.3f}, "
           f"сумма exp по всем {len(scores)} токенам = {total:.3f}. Вес токена «{token}»: "
           f"{exps[target]:.3f} / {total:.3f} = {exps[target] / total:.4f}, то есть "
           f"{_ru(Decimal(str(exps[target] / total * 100)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))}%. "
           f"В целых процентах: {expected}.")
    return expected, why


def _padding_answer(report):
    scores = [float(score) for score in report["scores"]]
    mask = [bool(keep) for keep in report["mask"]]
    target = int(report["target"])
    pairs = [(i, score) for i, (score, keep) in enumerate(zip(scores, mask)) if keep]
    if not pairs or target not in [i for i, _ in pairs]:
        expected = 0
        return expected, "После применения маски у целевого токена нет допустимых весов: 0."
    exps = [math.exp(score) for _, score in pairs]
    position = [i for i, _ in pairs].index(target)
    total = sum(exps)
    expected = _percent(exps[position], total)
    tokens = list(report.get("tokens", []))
    token = tokens[target] if 0 <= target < len(tokens) else f"№{target + 1}"
    skipped = len(scores) - len(pairs)
    why = (f"Маска исключает {skipped} паддинг-позиции ещё до softmax, поэтому их логиты не попадают "
           f"в знаменатель. Остаются {len(pairs)} реальных токенов: exp({_ru(scores[target])}) = "
           f"{exps[position]:.3f}, сумма exp по реальным токенам = {total:.3f}. Вес токена «{token}»: "
           f"{exps[position]:.3f} / {total:.3f} = {exps[position] / total:.4f}, то есть "
           f"{_ru(Decimal(str(exps[position] / total * 100)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))}%. "
           f"В целых процентах: {expected}.")
    return expected, why


def _nucleus_answer(report):
    probs = [Decimal(str(value)) for value in report["probabilities"]]
    top_p = Decimal(str(report["top_p"]))
    tokens = list(report.get("tokens", []))
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    total = Decimal(0)
    chosen = []
    for index in order:
        total += probs[index]
        chosen.append(index)
        if total >= top_p:
            break
    expected = len(chosen)
    if not probs:
        return 0, "Вероятности токенов не заданы: 0."
    listed = ", ".join(
        f"«{tokens[i] if i < len(tokens) else '?'}» {_ru(probs[i])}" for i in order)
    cumulative = []
    running = Decimal(0)
    for index in order[:expected]:
        running += probs[index]
        cumulative.append(_ru(running))
    why = (f"Сортируем токены по убыванию вероятности: {listed}. Накапливаем массу, пока сумма не "
           f"достигнет top-p = {_ru(top_p)}: {', '.join(cumulative)}. Минимальный набор включает "
           f"{expected} из {len(probs)} токенов; отбрасывать хвост можно только после того, как "
           "накопленная вероятность пересекла порог.")
    return expected, why


def _patches_answer(report):
    size = int(report["image_size"])
    patch = int(report["patch_size"])
    cls = bool(report.get("cls", True))
    grid = size // patch if patch > 0 else 0
    patches = grid * grid
    expected = patches + (1 if cls else 0)
    why = (f"Изображение {size}×{size} режется на патчи {patch}×{patch}: по каждой стороне "
           f"получается {size} / {patch} = {grid} патчей, всего {grid}·{grid} = {patches}. "
           f"К патчам добавляется {'один токен CLS' if cls else '0 токенов CLS'}, поэтому на вход "
           f"трансформеру подаётся {patches} + {1 if cls else 0} = {expected} токенов.")
    return expected, why


def _answer(key, report):
    if key == "attention-weights":
        return _attention_answer(report)
    if key == "padding-mask":
        return _padding_answer(report)
    if key == "nucleus":
        return _nucleus_answer(report)
    return _patches_answer(report)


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
