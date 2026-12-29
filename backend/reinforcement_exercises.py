"""Учебные расчёты L15 по обучению с подкреплением.

Четыре детерминированных числовых задания: вероятность выбора жадного
действия в ε-жадной стратегии, дисконтированная доходность эпизода,
ожидание Беллмана для стохастического перехода и шаг обновления
Q-learning. В интерфейс передаются только данные и исполняемый Python-код;
ответы вычисляются сервером по переданному отчёту.
"""

from decimal import Decimal, ROUND_HALF_UP

TASKS = ("l15-epsilon-greedy", "l15-return", "l15-bellman", "l15-q-learning")

# epsilon-greedy: K действий и вероятность случайного выбора ε,
# ответ — вероятность выбрать единственное жадное действие в целых процентах
BANDIT_ARMS = 4
BANDIT_EPSILON = 0.2

# discounted return: γ и награды шагов, ответ — доходность в сотых
DISCOUNT_GAMMA = 0.9
DISCOUNT_REWARDS = (2, 4, 6, 8)

# Bellman expectation: γ, вероятности переходов, награды и ценности s′,
# ответ — Q(s, a) в сотых
BELLMAN_GAMMA = 0.9
BELLMAN_PROBS = (0.6, 0.4)
BELLMAN_REWARDS = (2, 0)
BELLMAN_VALUES = (10, 4)

# Q-learning: старая оценка, награда, γ, α и оценки действий в s′,
# ответ — обновлённая Q-оценка в сотых
Q_VALUE = 1.2
Q_REWARD = 2
Q_GAMMA = 0.9
Q_ALPHA = 0.5
Q_NEXT = (1.5, 3.2, 2.0)


def task(key, title, chapter, question, hint, formula):
    return dict(id=key, title=title, lecture=15, chapter=chapter, question=question,
                hint=hint, options=[], runs=[dict(title=formula, config=dict(method="reinforcement"))])


EXERCISES = [
    task("l15-epsilon-greedy", "ε-жадная стратегия", 2,
         "У агента 4 действия, и ровно одно из них имеет максимальную оценку Q. При ε = 0,2 агент "
         "выбирает случайное действие равновероятно с вероятностью ε, а иначе — жадное. Какова "
         "вероятность в процентах, что на очередном шаге будет выбрано именно жадное действие? "
         "Округлите до целого.",
         "Жадное действие выбирается в двух непересекающихся случаях: случайная ветвь не сработала "
         "(вероятность 1 − ε) или она сработала (ε), но равномерный выбор среди K действий всё равно "
         "указал на жадное (вероятность 1/K). Сложите (1 − ε) + ε/K, умножьте на 100 и округлите.",
         "P(жадное) = (1 − ε) + ε / K"),
    task("l15-return", "Дисконтированная доходность", 4,
         "Агент получил последовательность наград r₁ = 2, r₂ = 4, r₃ = 6, r₄ = 8 при коэффициенте "
         "дисконтирования γ = 0,9. Найдите дисконтированную доходность G₀ = r₁ + γr₂ + γ²r₃ + γ³r₄ "
         "в сотых, округлив до целого.",
         "Награда первого шага входит без дисконта, а каждая следующая умножается ещё на один γ. "
         "Возведите γ в нужные степени, сложите r₁ + γ·r₂ + γ²·r₃ + γ³·r₄, умножьте на 100 и округлите.",
         "G₀ = Σ γᵏ rₖ₊₁"),
    task("l15-bellman", "Ожидание Беллмана", 4,
         "В состоянии s агент выбирает действие a. С вероятностью 0,6 среда переходит в s₁ с наградой 2 "
         "и ценностью V(s₁) = 10, а с вероятностью 0,4 — в s₂ с наградой 0 и V(s₂) = 4. При γ = 0,9 "
         "найдите ожидаемое значение Беллмана Q(s, a) = Σ P(s′|s, a)·[R(s, a, s′) + γV(s′)] в сотых, "
         "округлив до целого.",
         "Для каждого следующего состояния сложите его награду с дисконтированной ценностью γV(s′), "
         "умножьте на вероятность перехода и сложите вклады обоих состояний. Умножьте результат на 100 "
         "и округлите до целого. Вероятности переходов уже даны и в сумме равны 1.",
         "Q(s, a) = Σ P(s′|s, a)·[R + γV(s′)]"),
    task("l15-q-learning", "Обновление Q-learning", 5,
         "В состоянии s, выбрав действие a, агент получил награду r = 2 и перешёл в нетерминальное "
         "состояние s′. Известны Q(s, a) = 1,2; γ = 0,9; шаг обучения α = 0,5 и оценки действий в s′: "
         "Q(s′, a₁) = 1,5, Q(s′, a₂) = 3,2, Q(s′, a₃) = 2,0. Найдите новое значение Q(s, a) после "
         "обновления Q-learning в сотых, округлив до целого.",
         "Сначала выберите максимум Q(s′, a′) среди действий в следующем состоянии — именно он входит "
         "в цель r + γ·max Q(s′, a′). Если бы s′ было терминальным, будущей ценности нет и максимум "
         "равен 0. Затем сдвиньте старую оценку к цели: Q + α·(цель − Q), умножьте на 100 и округлите.",
         "Q(s, a) ← Q(s, a) + α·(r + γ·max Q(s′, a′) − Q(s, a))"),
]


def _dec_literal(value):
    return "Decimal('%s')" % Decimal(str(value))


def _dec_list(values):
    return "[" + ", ".join(_dec_literal(value) for value in values) + "]"


def _epsilon_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "arms = %d\n"
            "epsilon = %s\n"
            "p_greedy = (1 - epsilon) + epsilon / arms\n"
            "answer = int((p_greedy * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (BANDIT_ARMS, _dec_literal(BANDIT_EPSILON)))


def _return_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "gamma = %s\n"
            "rewards = %s\n"
            "total = Decimal(0)\n"
            "discount = Decimal(1)\n"
            "for reward in rewards:\n"
            "    total += discount * reward\n"
            "    discount *= gamma\n"
            "answer = int((total * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_dec_literal(DISCOUNT_GAMMA), _dec_list(DISCOUNT_REWARDS)))


def _bellman_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "gamma = %s\n"
            "probabilities = %s\n"
            "rewards = %s\n"
            "values = %s\n"
            "q = sum((p * (r + gamma * v) for p, r, v in zip(probabilities, rewards, values)), Decimal(0))\n"
            "answer = int((q * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_dec_literal(BELLMAN_GAMMA), _dec_list(BELLMAN_PROBS),
               _dec_list(BELLMAN_REWARDS), _dec_list(BELLMAN_VALUES)))


def _q_learning_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "q = %s\n"
            "reward = %s\n"
            "gamma = %s\n"
            "alpha = %s\n"
            "next_q = %s\n"
            "target = reward + gamma * max(next_q)\n"
            "new_q = q + alpha * (target - q)\n"
            "answer = int((new_q * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_dec_literal(Q_VALUE), _dec_literal(Q_REWARD), _dec_literal(Q_GAMMA),
               _dec_literal(Q_ALPHA), _dec_list(Q_NEXT)))


def report(key):
    """Вернуть детерминированный отчёт L15 без ответа."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "l15-epsilon-greedy":
        return dict(kind="generative",
                    labels=["K — число действий", "ε — вероятность случайного выбора"],
                    values=[BANDIT_ARMS, BANDIT_EPSILON],
                    code=_epsilon_code())
    if key == "l15-return":
        return dict(kind="generative",
                    labels=["γ — коэффициент дисконтирования",
                            "r₁ — награда шага 1", "r₂ — награда шага 2",
                            "r₃ — награда шага 3", "r₄ — награда шага 4"],
                    values=[DISCOUNT_GAMMA] + list(DISCOUNT_REWARDS),
                    code=_return_code())
    if key == "l15-bellman":
        return dict(kind="generative",
                    labels=["γ — коэффициент дисконтирования",
                            "P(s₁ | s, a) — вероятность перехода в s₁",
                            "P(s₂ | s, a) — вероятность перехода в s₂",
                            "R₁ — награда за переход в s₁", "R₂ — награда за переход в s₂",
                            "V(s₁) — ценность состояния s₁", "V(s₂) — ценность состояния s₂"],
                    values=[BELLMAN_GAMMA] + list(BELLMAN_PROBS) + list(BELLMAN_REWARDS)
                    + list(BELLMAN_VALUES),
                    code=_bellman_code())
    return dict(kind="generative",
                labels=["Q(s, a) — старая оценка", "r — полученная награда",
                        "γ — коэффициент дисконтирования", "α — шаг обучения",
                        "Q(s′, a₁) — оценка действия 1 в s′",
                        "Q(s′, a₂) — оценка действия 2 в s′",
                        "Q(s′, a₃) — оценка действия 3 в s′"],
                values=[Q_VALUE, Q_REWARD, Q_GAMMA, Q_ALPHA] + list(Q_NEXT),
                code=_q_learning_code())


def _decimal(value):
    return Decimal(str(value))


def _scaled(value, scale):
    value = _decimal(value)
    return int((value * Decimal(scale)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _ru(value):
    text = format(_decimal(value), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _epsilon_answer(report_data):
    values = list(report_data.get("values", []))
    arms = int(values[0])
    epsilon = _decimal(values[1])
    greedy = 1 - epsilon
    random_greedy = epsilon / arms
    probability = greedy + random_greedy
    expected = _scaled(probability, 100)
    why = (f"Без случайной ветви жадное действие выбирается с вероятностью 1 − ε = {_ru(greedy)}. "
           f"При случайном выборе оно совпадает с жадным с вероятностью ε/K = {_ru(epsilon)}/{arms} = "
           f"{_ru(random_greedy)}. События не пересекаются, поэтому P = {_ru(greedy)} + "
           f"{_ru(random_greedy)} = {_ru(probability)}, то есть {expected}%.")
    return expected, why


def _return_answer(report_data):
    values = list(report_data.get("values", []))
    gamma = _decimal(values[0])
    rewards = [_decimal(value) for value in values[1:]]
    total = Decimal(0)
    discount = Decimal(1)
    terms = []
    pieces = []
    for reward in rewards:
        term = discount * reward
        total += term
        terms.append(f"{_ru(discount)}·{_ru(reward)}" if discount != 1 else _ru(reward))
        pieces.append(_ru(term))
        discount *= gamma
    expected = _scaled(total, 100)
    why = (f"G₀ = {' + '.join(terms)} = {' + '.join(pieces)} = {_ru(total)}. "
           f"В сотых: {_ru(total * 100)}, после округления до целого: {expected}.")
    return expected, why


def _bellman_answer(report_data):
    values = list(report_data.get("values", []))
    gamma = _decimal(values[0])
    probabilities = [_decimal(value) for value in values[1:3]]
    rewards = [_decimal(value) for value in values[3:5]]
    state_values = [_decimal(value) for value in values[5:7]]
    total = Decimal(0)
    terms = []
    pieces = []
    for probability, reward, state_value in zip(probabilities, rewards, state_values):
        term = probability * (reward + gamma * state_value)
        total += term
        terms.append(f"{_ru(probability)}·({_ru(reward)} + {_ru(gamma)}·{_ru(state_value)})")
        pieces.append(_ru(term))
    expected = _scaled(total, 100)
    why = (f"Q(s, a) = {' + '.join(terms)} = {' + '.join(pieces)} = {_ru(total)}. "
           f"В сотых: {_ru(total * 100)}, после округления до целого: {expected}.")
    return expected, why


def _q_learning_answer(report_data):
    values = list(report_data.get("values", []))
    q_value = _decimal(values[0])
    reward = _decimal(values[1])
    gamma = _decimal(values[2])
    alpha = _decimal(values[3])
    next_q = [_decimal(value) for value in values[4:]]
    terminal = bool(report_data.get("terminal", False))
    best_next = Decimal(0) if terminal or not next_q else max(next_q)
    target = reward + gamma * best_next
    updated = q_value + alpha * (target - q_value)
    expected = _scaled(updated, 100)
    why = (f"Цель Q-learning: r + γ·max Q(s′, a′) = {_ru(reward)} + {_ru(gamma)}·{_ru(best_next)} = "
           f"{_ru(target)} (для терминального s′ максимум равен 0). Обновление: Q + α·(цель − Q) = "
           f"{_ru(q_value)} + {_ru(alpha)}·({_ru(target)} − {_ru(q_value)}) = {_ru(updated)}. "
           f"В сотых: {_ru(updated * 100)}, после округления до целого: {expected}.")
    return expected, why


def _answer(key, report_data):
    if key == "l15-epsilon-greedy":
        return _epsilon_answer(report_data)
    if key == "l15-return":
        return _return_answer(report_data)
    if key == "l15-bellman":
        return _bellman_answer(report_data)
    return _q_learning_answer(report_data)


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
