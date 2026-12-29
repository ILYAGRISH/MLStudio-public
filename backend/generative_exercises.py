"""Учебные расчёты L13. В интерфейс передаём только данные и воспроизводимый код."""
import math


def task(key, title, chapter, question, hint, formula):
    return dict(id=key, title=title, lecture=13, chapter=chapter, question=question,
                hint=hint, options=[], runs=[dict(title=formula, config=dict(method="generative"))])


EXERCISES = [
    task("gan-loss", "Потеря генератора", 2,
         "Дискриминатор оценил две подделки. Найдите среднюю несатурирующую потерю G в сотых, округлив до целого.",
         "Возьмите натуральный логарифм каждой вероятности по отдельности, смените знак, усредните и умножьте на 100.",
         "L(G) = −½ · (ln p₁ + ln p₂)"),
    task("mode-coverage", "Покрытие мод", 2,
         "В реальных данных есть все пять мод. Какой процент из них представлен хотя бы одним объектом генератора?",
         "Считайте непустые группы, а не число объектов. Разделите на общее число мод и умножьте на 100.",
         "Количество сгенерированных объектов по модам"),
    task("frechet", "Расстояние Фреше", 2,
         "Сравните два нормальных распределения одного признака. Найдите FD в сотых, округлив до целого.",
         "Даны стандартные отклонения, а не дисперсии. Возведите каждую разность в квадрат, сложите и умножьте на 100.",
         "FD = (μ₁ − μ₂)² + (σ₁ − σ₂)²"),
    task("forward-noise", "Шаг диффузии", 3,
         "Какое значение примет пиксель после зашумления? Дайте ответ в сотых, округлив до целого.",
         "Для сигнала извлеките корень из накопленного ᾱ, для шума — из 1 − ᾱ. Учтите знак ε.",
         "xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε"),
]


def report(key):
    labels, values, formula = {
        "gan-loss": (["p₁", "p₂"], [.8, .2], "-sum(math.log(p) for p in v) / len(v)"),
        "mode-coverage": ([f"Мода {i+1}" for i in range(5)], [12, 0, 4, 0, 8],
                          "sum(n > 0 for n in v) / len(v)"),
        "frechet": (["μ₁", "μ₂", "σ₁", "σ₂"], [.2, .7, 1, .6], "(v[0]-v[1])**2 + (v[2]-v[3])**2"),
        "forward-noise": (["ᾱₜ", "x₀", "ε"], [.64, .75, -.3],
                          "math.sqrt(v[0])*v[1] + math.sqrt(1-v[0])*v[2]"),
    }[key]
    return dict(kind="generative", labels=labels, values=values,
                code=f"import math\nv = {values!r}\nvalue = {formula}\nprint(round(100*value))")


def grade(key, reports, answer, hint):
    values = reports[0]["values"]
    if key == "gan-loss":
        value = -sum(math.log(p) for p in values) / len(values)
        why = f"Среднее отрицательных логарифмов равно {value:.5f}. Уверенно отвергнутая подделка даёт больший вклад."
    elif key == "mode-coverage":
        n = sum(v > 0 for v in values)
        value = n / len(values)
        why = f"Непустых мод: {n} из {len(values)}. Повторы внутри одной группы не увеличивают покрытие."
    elif key == "frechet":
        a, b, s, t = values
        value = (a-b)**2 + (s-t)**2
        why = f"Вклад средних {(a-b)**2:.2f}, вклад разброса {(s-t)**2:.2f}. Сумма {value:.2f}."
    elif key == "forward-noise":
        alpha, x, eps = values
        value = math.sqrt(alpha)*x + math.sqrt(1-alpha)*eps
        why = f"Вклад исходного пикселя {math.sqrt(alpha)*x:.2f}, вклад шума {math.sqrt(1-alpha)*eps:.2f}."
    else:
        raise ValueError("Неизвестное упражнение.")
    expected = round(100*value)
    if str(answer).strip() != str(expected):
        return False, hint
    return True, f"{why} Ответ: {expected}."
