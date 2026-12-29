"""Учебные расчёты L14 по интерпретации моделей.

Четыре детерминированных числовых задания: важность перестановкой,
восстановление предсказания по SHAP, взвешенная ошибка локального суррогата
LIME и остаток полноты Integrated Gradients. В интерфейс передаются только
данные и исполняемый Python-код; ответы вычисляются сервером по переданному
отчёту.
"""

from decimal import Decimal, ROUND_HALF_UP

TASKS = ("l14-permutation", "l14-shap", "l14-surrogate", "l14-ig")

# permutation: R² до и после перемешивания одного признака, ответ — ΔR² в сотых
PERMUTATION_R2 = (0.84, 0.61)

# shap: базовое значение и подписанные вклады трёх признаков, ответ — f(x) в сотых
SHAP_BASELINE = 21.5
SHAP_CONTRIBUTIONS = (3.2, -1.4, 0.8)

# surrogate: нормированные веса соседей, прогнозы модели и суррогата,
# ответ — взвешенная квадратичная ошибка в тысячных
SURROGATE_WEIGHTS = (0.5, 0.3, 0.2)
SURROGATE_MODEL = (0.90, 0.35, 0.72)
SURROGATE_LOCAL = (0.82, 0.55, 0.60)

# integrated gradients: прогнозы на объекте и базовом входе и атрибуции,
# ответ — остаток полноты в сотых
IG_PREDICTIONS = (0.86, 0.32)
IG_ATTRIBUTIONS = (0.21, 0.18, 0.12)


def task(key, title, chapter, question, hint, formula):
    return dict(id=key, title=title, lecture=14, chapter=chapter, question=question,
                hint=hint, options=[], runs=[dict(title=formula, config=dict(method="explainability"))])


EXERCISES = [
    task("l14-permutation", "Важность перестановкой", 2,
         "Модель без перемешивания даёт R² = 0,84, а после случайной перестановки одного признака — R² = 0,61. "
         "Найдите падение качества ΔR² в сотых, округлив до целого.",
         "Перестановка разрушает связь признака с целью, поэтому R² падает. Вычтите R² после перемешивания "
         "из исходного R² и умножьте на 100.",
         "ΔR² = R²_исх − R²_перест"),
    task("l14-shap", "Предсказание по SHAP", 3,
         "Базовое значение SHAP φ₀ = 21,5. Вклады трёх признаков: +3,2, −1,4 и +0,8. "
         "Восстановите предсказание модели f(x) в сотых, округлив до целого.",
         "Свойство локальной точности SHAP: предсказание равно базовому значению плюс сумма всех вкладов. "
         "Учитывайте знаки вкладов и умножьте результат на 100.",
         "f(x) = φ₀ + Σφᵢ"),
    task("l14-surrogate", "Ошибка локального суррогата", 3,
         "LIME обучил линейный суррогат g рядом с объектом. Веса соседей πᵢ уже нормированы (их сумма равна 1), "
         "прогнозы чёрного ящика fᵢ и суррогата gᵢ даны в таблице. Найдите взвешенную квадратичную ошибку "
         "L = Σ πᵢ(fᵢ − gᵢ)² в тысячных, округлив до целого.",
         "Для каждого соседа возведите разность fᵢ − gᵢ в квадрат, умножьте на вес πᵢ и сложите три слагаемых. "
         "Дополнительно делить на сумму весов не нужно — она равна 1.",
         "L = Σ πᵢ(fᵢ − gᵢ)²"),
    task("l14-ig", "Полнота Integrated Gradients", 4,
         "Для объекта модель дала f(x) = 0,86, а на базовом входе f(x′) = 0,32. Атрибуции трёх признаков "
         "по Integrated Gradients равны 0,21; 0,18 и 0,12. Найдите остаток полноты (f(x) − f(x′)) − Σ IGᵢ "
         "в сотых, округлив до целого.",
         "Аксиома полноты требует, чтобы сумма атрибуций равнялась разности прогнозов модели на объекте и на "
         "базовом входе. Вычтите сумму атрибуций из f(x) − f(x′) и умножьте на 100.",
         "Остаток = (f(x) − f(x′)) − Σ IGᵢ"),
]


def _dec_value(value):
    return "Decimal(%r)" % str(value)


def _dec_list(values):
    return "[" + ", ".join(_dec_value(value) for value in values) + "]"


def _permutation_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "r2 = %s\n"
            "drop = r2[0] - r2[1]\n"
            "answer = int((drop * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % _dec_list(PERMUTATION_R2))


def _shap_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "base = %s\n"
            "contributions = %s\n"
            "prediction = base + sum(contributions, Decimal('0'))\n"
            "answer = int((prediction * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_dec_value(SHAP_BASELINE), _dec_list(SHAP_CONTRIBUTIONS)))


def _surrogate_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "weights = %s\n"
            "black_box = %s\n"
            "surrogate = %s\n"
            "loss = sum((w * (f - g) * (f - g) for w, f, g in zip(weights, black_box, surrogate)), Decimal('0'))\n"
            "answer = int((loss * 1000).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_dec_list(SURROGATE_WEIGHTS), _dec_list(SURROGATE_MODEL), _dec_list(SURROGATE_LOCAL)))


def _ig_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "f_x = %s\n"
            "f_baseline = %s\n"
            "attributions = %s\n"
            "residual = (f_x - f_baseline) - sum(attributions, Decimal('0'))\n"
            "answer = int((residual * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_dec_value(IG_PREDICTIONS[0]), _dec_value(IG_PREDICTIONS[1]), _dec_list(IG_ATTRIBUTIONS)))


def report(key):
    """Вернуть детерминированный отчёт L14 без ответа."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "l14-permutation":
        return dict(kind="generative",
                    labels=["R² исходная", "R² после перестановки"],
                    values=list(PERMUTATION_R2),
                    code=_permutation_code())
    if key == "l14-shap":
        return dict(kind="generative",
                    labels=["φ₀ — базовое значение",
                            "φ₁ — вклад признака 1",
                            "φ₂ — вклад признака 2",
                            "φ₃ — вклад признака 3"],
                    values=[SHAP_BASELINE] + list(SHAP_CONTRIBUTIONS),
                    code=_shap_code())
    if key == "l14-surrogate":
        return dict(kind="generative",
                    labels=["π₁ — вес соседа 1", "π₂ — вес соседа 2", "π₃ — вес соседа 3",
                            "f₁ — прогноз модели", "f₂ — прогноз модели", "f₃ — прогноз модели",
                            "g₁ — прогноз суррогата", "g₂ — прогноз суррогата", "g₃ — прогноз суррогата"],
                    values=list(SURROGATE_WEIGHTS) + list(SURROGATE_MODEL) + list(SURROGATE_LOCAL),
                    code=_surrogate_code())
    return dict(kind="generative",
                labels=["f(x) — прогноз на объекте", "f(x′) — прогноз на базовом входе",
                        "IG₁ — атрибуция признака 1",
                        "IG₂ — атрибуция признака 2",
                        "IG₃ — атрибуция признака 3"],
                values=list(IG_PREDICTIONS) + list(IG_ATTRIBUTIONS),
                code=_ig_code())


def _scaled(value, scale):
    value = Decimal(str(value))
    return int((value * Decimal(scale)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _dec(value, digits=2):
    return format(Decimal(str(value)), ".%df" % digits).replace(".", ",")


def _signed(value):
    return ("+ " if value >= 0 else "− ") + _dec(abs(value))


def _permutation_answer(report_data):
    values = list(report_data.get("values", []))
    baseline, permuted = Decimal(str(values[0])), Decimal(str(values[1]))
    drop = baseline - permuted
    expected = _scaled(drop, 100)
    why = (f"ΔR² = R²_исх − R²_перест = {_dec(baseline)} − {_dec(permuted)} = {_dec(drop)}. "
           f"В сотых: {expected}. Чем сильнее перестановка признака снижает R², тем важнее признак для модели.")
    return expected, why


def _shap_answer(report_data):
    values = list(report_data.get("values", []))
    base = Decimal(str(values[0]))
    contributions = [Decimal(str(value)) for value in values[1:]]
    total = sum(contributions, Decimal("0"))
    prediction = base + total
    expected = _scaled(prediction, 100)
    terms = " ".join(_signed(value) for value in contributions)
    why = (f"Сумма вкладов: {terms} = {_dec(total)} (знаки учтены). "
           f"Локальная точность SHAP: f(x) = φ₀ + Σφᵢ = {_dec(base)} + ({_dec(total)}) = "
           f"{_dec(prediction)}. В сотых: {expected}.")
    return expected, why


def _surrogate_answer(report_data):
    values = list(report_data.get("values", []))
    weights = [Decimal(str(value)) for value in values[:3]]
    model = [Decimal(str(value)) for value in values[3:6]]
    local = [Decimal(str(value)) for value in values[6:9]]
    total = Decimal("0")
    terms = []
    pieces = []
    for weight, f_value, g_value in zip(weights, model, local):
        difference = f_value - g_value
        term = weight * difference * difference
        total += term
        terms.append(f"{_dec(weight)}·({_dec(f_value)} − {_dec(g_value)})²")
        pieces.append(_dec(term, 5))
    expected = _scaled(total, 1000)
    why = (f"L = {' + '.join(terms)} = {' + '.join(pieces)} = {_dec(total, 5)}. "
           f"В тысячных: {_dec(total * 1000)}, после округления до целого: {expected}. "
           f"Веса уже нормированы, поэтому дополнительное деление на их сумму не требуется.")
    return expected, why


def _ig_answer(report_data):
    values = list(report_data.get("values", []))
    f_x, f_baseline = Decimal(str(values[0])), Decimal(str(values[1]))
    attributions = [Decimal(str(value)) for value in values[2:]]
    gap = f_x - f_baseline
    attributed = sum(attributions, Decimal("0"))
    residual = gap - attributed
    expected = _scaled(residual, 100)
    terms = " + ".join(_dec(value) for value in attributions)
    why = (f"Разность прогнозов f(x) − f(x′) = {_dec(f_x)} − {_dec(f_baseline)} = {_dec(gap)}. "
           f"Сумма атрибуций ΣIGᵢ = {terms} = {_dec(attributed)}. "
           f"Остаток полноты = {_dec(gap)} − {_dec(attributed)} = {_dec(residual)}, в сотых: {expected}. "
           f"В идеале остаток равен нулю; ненулевое значение говорит об ошибке численного интегрирования "
           f"или о неполном наборе признаков.")
    return expected, why


def _answer(key, report_data):
    if key == "l14-permutation":
        return _permutation_answer(report_data)
    if key == "l14-shap":
        return _shap_answer(report_data)
    if key == "l14-surrogate":
        return _surrogate_answer(report_data)
    return _ig_answer(report_data)


def grade(key, reports, answer, hint=""):
    """Сравнить неотрицательный целый ответ с ключом, вычисленным по отчёту."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, hint
    report_data = reports[0] if isinstance(reports, (list, tuple)) else reports
    expected, why = _answer(key, report_data)
    if value == expected:
        return True, why
    return False, hint
