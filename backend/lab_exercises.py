"""Fixed L01–L03 exercises. Answer keys are derived from real train reports."""


def run(title, config, tab):
    return dict(title=title, config=config, tab=tab)


def wine_knn(k):
    return dict(dataset="wine", algorithm="knn", x="flavanoids", y="color_intensity",
                target="target", k=k, metric="euclidean", scale=True, test=20)


def wine_tree(depth):
    return dict(dataset="wine", algorithm="tree", x="flavanoids", y="color_intensity",
                target="target", depth=depth, leaf=1, criterion="gini", test=20)


def students(algorithm, **params):
    return dict(dataset="students", algorithm=algorithm, x="Hours", target="Scores",
                test=20, **params)


EXERCISES = [
    dict(id="errors", lecture=1, chapter=9, title="Ошибки k-NN",
         question="По матрице ошибок определите, сколько тестовых образцов вина модель k-NN при k = 5 отнесла не к тому классу.",
         hint="Ошибки — все числа вне главной диагонали матрицы. Сложите их или вычтите верные ответы из общего числа объектов теста.",
         options=[], runs=[run("Wine · k = 5", wine_knn(5), "matrix")]),
    dict(id="recall", lecture=1, chapter=9, title="Полнота класса",
         question="Какова полнота класса с меткой 1 на тесте в процентах? Округлите до целого.",
         hint="Вторая строка матрицы — истинный класс 1. Разделите число на её диагонали на сумму всей строки и умножьте на 100.",
         options=[], runs=[run("Wine · k = 5", wine_knn(5), "matrix")]),
    dict(id="neighbors", lecture=1, chapter=7, title="Сколько соседей",
         question="У какой модели больше верных ответов на одной и той же тестовой выборке?",
         hint="Посмотрите на accuracy или число верных в блоке метрик. Большее k сглаживает границы, но может потерять локальную структуру.",
         options=["k = 5", "k = 15", "Одинаково"],
         runs=[run("Wine · k = 5", wine_knn(5), "plot"),
               run("Wine · k = 15", wine_knn(15), "plot")]),
    dict(id="prediction", lecture=2, chapter=1, title="Прогноз по прямой",
         question="Линейная регрессия обучена по столбцу Hours. Какой балл она предскажет для 5 часов? Округлите до целого.",
         hint="В уравнении над графиком умножьте коэффициент при x на 5 и прибавьте свободный член.",
         options=[], runs=[run("Учёба и баллы · линейная регрессия", students("linear"), "plot")]),
    dict(id="residual", lecture=2, chapter=1, title="Знак остатка",
         question="Сколько положительных остатков у модели на тестовой выборке? Остаток — это факт минус прогноз.",
         hint="Положительный остаток означает, что фактический балл выше прогноза. Смотрите точки теста на вкладке остатков.",
         options=[], runs=[run("Учёба и баллы · линейная регрессия", students("linear"), "residuals")]),
    dict(id="descent", lecture=2, chapter=2, title="Спуск по MSE",
         question="Во сколько раз уменьшилась MSE на обучении за 20 шагов градиентного спуска? Ответ округлите до целого.",
         hint="Передвиньте ползунок в начало, запишите MSE на шаге 0, затем разделите это число на MSE на шаге 20.",
         options=[], runs=[run("Учёба и баллы · градиентный спуск · 20 шагов",
                               students("gd", rate=.1, steps=20), "loss")]),
    dict(id="branch", lecture=3, chapter=1, title="Путь по дереву",
         question="Какой класс предскажет дерево для образца вина, если флавоноиды (X) равны 2,5, а интенсивность цвета (Y) — 5?",
         hint="Начните с верхнего условия. Если значение признака не больше порога, идите по ветви «Да», иначе — по ветви «Нет». Повторите для следующего условия.",
         options=["Класс 0", "Класс 1", "Класс 2"],
         runs=[run("Wine · дерево · глубина 2", wine_tree(2), "tree")]),
    dict(id="leaves", lecture=3, chapter=1, title="Листья дерева",
         question="Раскройте ветви дерева глубины 3. Сколько у него листьев?",
         hint="Лист — узел, у которого нет потомков. Раскройте все ветви дерева и посчитайте конечные узлы.",
         options=[], runs=[run("Wine · дерево · глубина 3", wine_tree(3), "tree")]),
    dict(id="depth", lecture=3, chapter=1, title="Глубина и переобучение",
         question="Как изменилась accuracy на тесте при росте глубины дерева с 2 до 10?",
         hint="Сравните accuracy на тесте у двух запусков, а затем посмотрите на accuracy обучения: глубокое дерево может просто запомнить обучающие примеры.",
         options=["Выросла", "Не изменилась", "Снизилась"],
         runs=[run("Wine · дерево · глубина 2", wine_tree(2), "plot"),
               run("Wine · дерево · глубина 10", wine_tree(10), "plot")]),
]


def _num(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def _percent(value):
    return _num(100 * value, 1) + "%"


def _hint(exercise_id):
    return next(item["hint"] for item in EXERCISES if item["id"] == exercise_id)


def grade(exercise_id, reports, answer):
    """Compare a 0-based option index or an integer with a report-derived key."""
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, _hint(exercise_id)
    first = reports[0]
    if exercise_id == "errors":
        matrix = first["matrix"]
        total = sum(sum(row) for row in matrix)
        correct = sum(row[i] for i, row in enumerate(matrix))
        expected = total - correct
        why = (f"В тесте {total} объектов, верно предсказано {correct}. "
               f"Ошибки — это все клетки вне диагонали: {total} − {correct} = {expected}.")
    elif exercise_id == "recall":
        matrix, labels = first["matrix"], first["labels"]
        row = labels.index("1")
        hit, support = matrix[row][row], sum(matrix[row])
        expected = round(100 * hit / support)
        why = (f"У класса 1 верно найдено {hit} из {support} объектов. "
               f"Полнота = {hit} / {support} · 100% ≈ {_num(100 * hit / support, 1)}%, "
               f"после округления — {expected}%.")
    elif exercise_id == "neighbors":
        scores = first["scores"]
        other = reports[1]["scores"]
        c0, c1 = scores["correct"], other["correct"]
        expected = 0 if c0 > c1 else 1 if c1 > c0 else 2
        better = ("k = 5 точнее на тесте." if expected == 0 else
                  "k = 15 точнее на тесте." if expected == 1 else
                  "Оба варианта дали одинаковый результат на тесте.")
        why = (f"k = 5: верно {c0} из {scores['total']}; "
               f"k = 15: верно {c1} из {other['total']}. {better} "
               "При большем k в голосовании участвуют и более далёкие соседи. "
               "Для выбора k сравните модели на кросс-валидации внутри обучающей выборки.")
    elif exercise_id == "prediction":
        slope, bias = first["slope"], first["bias"]
        raw = slope * 5 + bias
        expected = round(raw)
        sign = "+" if bias >= 0 else "−"
        why = (f"Уравнение прямой: ŷ = {_num(slope)}·x {sign} {_num(abs(bias))}. "
               f"При x = 5: ŷ ≈ {_num(slope)}·5 {sign} {_num(abs(bias))} ≈ {_num(raw, 1)}. "
               f"После округления — {expected}.")
    elif exercise_id == "residual":
        slope, bias = first["slope"], first["bias"]
        test = [point for point in first["points"] if point[2] == 1]
        positive = sum(1 for x, y, _ in test if y - (slope * x + bias) > 0)
        expected = positive
        why = (f"На тесте {len(test)} точек. Положительный остаток означает, что факт больше прогноза; "
               f"таких точек {positive}. Остальные {len(test) - positive} имеют остаток не больше нуля.")
    elif exercise_id == "descent":
        history = first["history"]
        start, end = history[0][2], history[-1][2]
        ratio = start / end
        expected = round(ratio)
        why = (f"MSE на обучении: {_num(start, 1)} на шаге 0 и {_num(end, 1)} на шаге {len(history) - 1}. "
               f"Отношение {_num(start, 1)} / {_num(end, 1)} ≈ {_num(ratio, 1)}, "
               f"после округления — {expected}.")
    elif exercise_id == "branch":
        nodes, labels = first["nodes"], first["labels"]
        point = (2.5, 5.0)
        node, path = nodes[0], []
        while node["left"] != -1:
            name = "Флавоноиды" if node["axis"] == 0 else "Интенсивность цвета"
            left = point[node["axis"]] <= node["cut"]
            path.append(f"{name} {'≤' if left else '>'} {_num(node['cut'])}")
            node = nodes[node["left"] if left else node["right"]]
        label = labels[node["winner"]]
        expected = int(label)
        why = " → ".join([*path, f"Класс {label}"]) + "."
    elif exercise_id == "leaves":
        expected = sum(1 for node in first["nodes"] if node["left"] == -1)
        why = (f"В дереве глубины 3 листьев: {expected}. Это узлы без потомков; "
               "часть ветвей обрывается раньше максимальной глубины.")
    elif exercise_id == "depth":
        scores, other = first["scores"], reports[1]["scores"]
        acc0, acc1 = scores["accuracy"], other["accuracy"]
        train0, train1 = scores["train_accuracy"], other["train_accuracy"]
        expected = 0 if acc1 > acc0 else 2 if acc1 < acc0 else 1
        why = (f"Accuracy на тесте: {_percent(acc0)} → {_percent(acc1)}. "
               f"На обучении: {_percent(train0)} → {_percent(train1)}.")
        if acc1 <= acc0 and train1 > train0:
            why += " Глубокое дерево лучше запомнило обучение, но не улучшило результат на тесте. Это признак переобучения."
    else:
        raise ValueError("Неизвестное упражнение.")
    if value == expected:
        return True, why
    return False, _hint(exercise_id)
