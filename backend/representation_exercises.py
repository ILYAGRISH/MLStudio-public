"""L12 representation learning exercises over triplets, CLIP cosine search, AE MSE and VAE reparameterization.

Reports carry only task inputs: embeddings for a triplet, image/text vectors,
an input grid with decoder logits, or VAE distribution parameters with noise.
Answer keys are derived from the passed report at grading time and are never
included in the payload sent to the client. No PyTorch, datasets or files are involved.
"""

from decimal import Decimal, ROUND_HALF_UP
import json
import math

TASKS = ("triplet-loss", "cosine-search", "reconstruction", "reparameterization")

# triplet-loss: cosine distance triplet with margin, answer is loss in hundredths
TRIPLET_ANCHOR = [0.8, 0.5, 0.3]
TRIPLET_POSITIVE = [0.7, 0.6, 0.2]
TRIPLET_NEGATIVE = [0.2, -0.4, 0.9]
TRIPLET_MARGIN = 1.0

# cosine-search: unnormalized CLIP-like image and text embeddings, answer is best cosine in hundredths
CLIP_IMAGE = [1.2, 0.4, -0.3, 0.5]
CLIP_TEXTS = (
    dict(label="кот", vector=[0.9, 0.5, -0.1, 0.4]),
    dict(label="собака", vector=[0.2, -0.7, 0.8, 0.1]),
    dict(label="птица", vector=[-0.5, 0.3, 0.6, 0.9]),
)

# reconstruction: 4x4 normalized image and decoder logits before sigmoid, answer is MSE in thousandths
AE_IMAGE = [
    [0.0, 0.2, 0.8, 0.9],
    [0.1, 0.3, 0.7, 0.6],
    [0.2, 0.1, 0.4, 0.3],
    [0.0, 0.0, 0.2, 0.1],
]
AE_LOGITS = [
    [0.0, 0.0, 1.0, 2.0],
    [-1.0, 0.0, 0.5, 0.0],
    [0.0, -1.0, 0.0, -1.0],
    [-2.0, -2.0, 0.0, -1.0],
]

# reparameterization: z = mu + exp(0.5 * log_var) * epsilon, answer is target coordinate in hundredths
VAE_MU = [0.6, -0.4, 1.0]
VAE_LOG_VAR = [0.4, -0.8, 0.2]
VAE_EPSILON = [1.2, 0.7, -0.5]
VAE_TARGET = 0


def _vector(values):
    return json.dumps([float(value) for value in values])


def _numbers(values):
    return json.dumps([float(value) for value in values])


def _grid_literal(grid):
    rows = ",\n".join("    " + json.dumps([float(value) for value in row]) for row in grid)
    return "[\n" + rows + ",\n]"


def _triplet_code():
    return ("import math\n"
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "anchor = %s\n"
            "positive = %s\n"
            "negative = %s\n"
            "margin = %s\n\n"
            "def cosine(a, b):\n"
            "    dot = sum(x * y for x, y in zip(a, b))\n"
            "    norm_a = math.sqrt(sum(x * x for x in a))\n"
            "    norm_b = math.sqrt(sum(y * y for y in b))\n"
            "    return dot / (norm_a * norm_b)\n\n"
            "d_pos = 1.0 - cosine(anchor, positive)\n"
            "d_neg = 1.0 - cosine(anchor, negative)\n"
            "loss = max(0.0, d_pos - d_neg + margin)\n"
            "answer = int((Decimal(str(loss)) * 100).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_vector(TRIPLET_ANCHOR), _vector(TRIPLET_POSITIVE), _vector(TRIPLET_NEGATIVE),
               TRIPLET_MARGIN))


def _cosine_code():
    lines = ",\n".join("    %s: %s" % (json.dumps(item["label"], ensure_ascii=False),
                                        _vector(item["vector"])) for item in CLIP_TEXTS)
    return ("import math\n"
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "image = %s\n"
            "texts = {\n%s,\n}\n\n"
            "def normalize(vector):\n"
            "    norm = math.sqrt(sum(x * x for x in vector))\n"
            "    return [x / norm for x in vector]\n\n"
            "u = normalize(image)\n"
            "scores = {}\n"
            "for label, vector in texts.items():\n"
            "    v = normalize(vector)\n"
            "    scores[label] = sum(a * b for a, b in zip(u, v))\n"
            "best = max(scores.values())\n"
            "answer = int((Decimal(str(best)) * 100).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_vector(CLIP_IMAGE), lines))


def _reconstruction_code():
    return ("import math\n"
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "image = %s\n"
            "logits = %s\n"
            "total = 0.0\n"
            "count = 0\n"
            "for row_x, row_r in zip(image, logits):\n"
            "    for x, r in zip(row_x, row_r):\n"
            "        recon = 1.0 / (1.0 + math.exp(-r))\n"
            "        total += (recon - x) ** 2\n"
            "        count += 1\n"
            "mse = total / count\n"
            "answer = int((Decimal(str(mse)) * 1000).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_grid_literal(AE_IMAGE), _grid_literal(AE_LOGITS)))


def _reparameterization_code():
    return ("import math\n"
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "mu = %s\n"
            "log_var = %s\n"
            "epsilon = %s\n"
            "target = %d\n"
            "sigma = math.exp(0.5 * log_var[target])\n"
            "z = mu[target] + sigma * epsilon[target]\n"
            "answer = int((Decimal(str(z)) * 100).quantize(Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_numbers(VAE_MU), _numbers(VAE_LOG_VAR), _numbers(VAE_EPSILON), VAE_TARGET))


def report(key):
    """Build a deterministic L12 report with no answer key."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "triplet-loss":
        return dict(kind="representation", task=key,
                    anchor=list(TRIPLET_ANCHOR), positive=list(TRIPLET_POSITIVE),
                    negative=list(TRIPLET_NEGATIVE), margin=TRIPLET_MARGIN,
                    code=_triplet_code())
    if key == "cosine-search":
        return dict(kind="representation", task=key, image=list(CLIP_IMAGE),
                    texts=[dict(label=item["label"], vector=list(item["vector"])) for item in CLIP_TEXTS],
                    code=_cosine_code())
    if key == "reconstruction":
        return dict(kind="representation", task=key, height=len(AE_IMAGE), width=len(AE_IMAGE[0]),
                    image=[list(row) for row in AE_IMAGE],
                    logits=[list(row) for row in AE_LOGITS], code=_reconstruction_code())
    return dict(kind="representation", task=key, mu=list(VAE_MU), log_var=list(VAE_LOG_VAR),
                epsilon=list(VAE_EPSILON), target=VAE_TARGET, code=_reparameterization_code())


def _scaled(value, scale):
    return int((Decimal(str(float(value))) * Decimal(scale)).quantize(Decimal("1"),
                                                                     rounding=ROUND_HALF_UP))


def _decimal(value, digits=4):
    return format(Decimal(str(float(value))), f".{digits}f").replace(".", ",")


def _cosine(a, b):
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = math.sqrt(sum(float(x) ** 2 for x in a))
    norm_b = math.sqrt(sum(float(y) ** 2 for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _triplet_answer(report):
    anchor = list(report.get("anchor", []))
    positive = list(report.get("positive", []))
    negative = list(report.get("negative", []))
    margin = float(report.get("margin", 1.0))
    cos_pos = _cosine(anchor, positive)
    cos_neg = _cosine(anchor, negative)
    d_pos = 1.0 - cos_pos
    d_neg = 1.0 - cos_neg
    loss = max(0.0, d_pos - d_neg + margin)
    expected = _scaled(loss, 100)
    why = (f"cos(a, p) = {_decimal(cos_pos)}, cos(a, n) = {_decimal(cos_neg)}. "
           f"Тогда d(a, p) = {_decimal(d_pos)}, d(a, n) = {_decimal(d_neg)}, "
           f"loss = max(0, {_decimal(d_pos)} − {_decimal(d_neg)} + {_decimal(margin)}) = "
           f"{_decimal(loss)}, в сотых: {expected}.")
    return expected, why


def _cosine_answer(report):
    image = list(report.get("image", []))
    texts = list(report.get("texts", []))
    if not texts:
        return 0, "Список текстов пуст: косинусная близость равна 0."
    scores = [(str(item.get("label", "")), _cosine(image, item.get("vector", []))) for item in texts]
    best_label, best_score = max(scores, key=lambda pair: pair[1])
    expected = _scaled(best_score, 100)
    trace = ", ".join(f"{label}: {_decimal(score)}" for label, score in scores)
    why = (f"Нормируем вектор изображения и векторы текстов, затем считаем скалярные произведения. "
           f"Косинусы: {trace}. Лучший текст — «{best_label}» с cos = {_decimal(best_score)}, "
           f"в сотых: {expected}.")
    return expected, why


def _sigmoid(value):
    value = float(value)
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _reconstruction_answer(report):
    image = list(report.get("image", []))
    logits = list(report.get("logits", []))
    total = 0.0
    count = 0
    for row_x, row_r in zip(image, logits):
        for x, r in zip(row_x, row_r):
            recon = _sigmoid(r)
            total += (recon - float(x)) ** 2
            count += 1
    mse = total / count if count else 0.0
    expected = _scaled(mse, 1000)
    why = (f"Применяем сигмоиду к логитам декодера и усредняем квадраты отклонений по {count} пикселям: "
           f"MSE = {_decimal(mse)}, в тысячных: {expected}.")
    return expected, why


def _reparameterization_answer(report):
    mu = list(report.get("mu", []))
    log_var = list(report.get("log_var", []))
    epsilon = list(report.get("epsilon", []))
    target = int(report.get("target", 0))
    if not mu or not (0 <= target < len(mu)):
        return 0, "Цель репараметризации не задана: z = 0."
    sigma = math.exp(0.5 * float(log_var[target]))
    z = float(mu[target]) + sigma * float(epsilon[target])
    expected = _scaled(z, 100)
    why = (f"Для координаты {target + 1}: σ = exp(0,5·{_decimal(log_var[target])}) = {_decimal(sigma)}, "
           f"z = μ + σ·ε = {_decimal(mu[target])} + {_decimal(sigma)}·{_decimal(epsilon[target])} = "
           f"{_decimal(z)}, в сотых: {expected}.")
    return expected, why


def _answer(key, report):
    if key == "triplet-loss":
        return _triplet_answer(report)
    if key == "cosine-search":
        return _cosine_answer(report)
    if key == "reconstruction":
        return _reconstruction_answer(report)
    return _reparameterization_answer(report)


def grade(exercise_id, reports, answer, hint=""):
    """Compare a non-negative integer answer with a key derived from the passed report."""
    if exercise_id not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, hint
    report_data = reports[0] if isinstance(reports, (list, tuple)) else reports
    expected, why = _answer(exercise_id, report_data)
    if value == expected:
        return True, why
    return False, hint
