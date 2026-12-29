"""Offline course exercises. Answer keys are derived from computed reports."""

from . import (architecture_exercises, convolution_exercises, lab_exercises, neural_exercises,
               optimization_exercises, recurrent_exercises, representation_exercises,
               segmentation_exercises, transformer_exercises, generative_exercises,
               explainability_exercises, reinforcement_exercises)


def run(title, method, dataset="moons04", features=None, target="", scale=False, **params):
    return dict(title=title, config=dict(method=method, dataset=dataset, features=features or ["x", "y"],
                                        target=target, scale=scale, **params))


def mnist(title):
    return dict(title=title, config=dict(method="mnist", dataset="mnist"))


def convolution(title):
    return dict(title=title, config=dict(method="convolution"))


def optimization(title):
    return dict(title=title, config=dict(method="optimization"))


def architecture(title):
    return dict(title=title, config=dict(method="architecture"))


def recurrent(title):
    return dict(title=title, config=dict(method="recurrent"))


def transformer(title):
    return dict(title=title, config=dict(method="transformer"))


def segmentation(title):
    return dict(title=title, config=dict(method="segmentation"))


def representation(title):
    return dict(title=title, config=dict(method="representation"))


L04 = [
    dict(id="moons", title="Две луны", chapter=1,
         question="Два алгоритма получили одни и те же 600 точек. Какой из них оставил часть точек вне кластеров?",
         hint="Сравните показатель «Шум». Это число точек, которые не вошли ни в один кластер.",
         options=["K-Means", "DBSCAN", "Оба алгоритма"],
         runs=[run("K-Means · k = 2", "kmeans", clusters=2),
               run("DBSCAN · ε = 0,15", "dbscan", eps=.15, minimum=5)]),
    dict(id="radius", title="Радиус DBSCAN", chapter=1,
         question="Уменьшили радиус с 0,15 до 0,03. Сколько точек теперь отнесено к шуму?",
         hint="Алгоритму нужны минимум 5 точек в окрестности, включая саму точку. Посмотрите на серые точки в легенде.",
         options=[], runs=[run("Две луны · ε = 0,03 · минимум 5 точек", "dbscan", eps=.03, minimum=5)]),
    dict(id="outliers", title="Аномалии", chapter=0,
         question="В тесте 40 обычных точек и 20 выбросов. Сколько настоящих выбросов пропустила модель?",
         hint="Вычтите число найденных выбросов из 20. Ложные срабатывания — это ошибки на обычных точках.",
         options=[], runs=[run("Isolation Forest · доля аномалий 5%", "isolation", "outliers", contamination=5)]),
    dict(id="balance", title="Редкий класс", chapter=0,
         question="Увеличили число примеров редких классов Wine только на обучении. Как изменилась полнота класса 0 на тесте?",
         hint="Сравните «До» и «После» в строке класса 0. Полнота — доля правильно найденных объектов этого класса.",
         options=["Выросла", "Не изменилась", "Снизилась"],
         runs=[run("Wine · логистическая регрессия", "balance", "wine_skew", ["alcohol", "malic_acid"],
                   target="target", scale=True, sampling="over")]),
    dict(id="pca", title="Дисперсия PCA", chapter=6,
         question="Заменили 64 пикселя двумя главными компонентами. Какой процент дисперсии они сохранили вместе? Округлите до целого.",
         hint="Сложите доли PC1 и PC2, затем округлите сумму. Метки цифр задают только цвет точек.",
         options=[], runs=[run("Рукописные цифры · PCA без стандартизации", "pca", "digits",
                               [f"pixel_{i}_{j}" for i in range(8) for j in range(8)], target="target")]),
]

L05 = [
    dict(id="parameters", title="Параметры сети", lecture=5, chapter=3,
         question="Сколько обучаемых параметров у всей сети — двух линейных слоёв с учётом смещений?",
         hint="У линейного слоя из n входов в m выходов n·m весов и m смещений. Сложите параметры обоих слоёв.",
         options=[], runs=[mnist("MNIST · скрытый слой 512")]),
    dict(id="validation", title="Порог 95%", lecture=5, chapter=3,
         question="После какой эпохи точность на валидации впервые достигла 95% или выше?",
         hint="Смотрите на точность на валидации, а не на обучении. Найдите первую строку со значением не меньше 95%.",
         options=[], runs=[mnist("MNIST · три эпохи обучения")]),
    dict(id="digit", title="Прогноз по вероятностям", lecture=5, chapter=3,
         question="На картинке написана пятёрка. Какую цифру предсказала сеть?",
         hint="Сеть выбирает класс с наибольшей вероятностью. Сравните все десять значений, а не фактическую метку.",
         options=[], runs=[mnist("MNIST · предсказание для пятёрки")]),
]

L06 = [
    dict(id="convsum", title="Свёртка вручную", lecture=6, chapter=1,
         question="Ядро 3×3 наложено на выделенную область матрицы 5×5. Чему равно значение свёртки "
                  "в этой позиции? PyTorch выполняет операцию без разворота ядра.",
         hint="Перемножьте числа выделенной области и ядра попарно: верхний левый элемент — с верхним "
              "левым, затем двигайтесь вправо и вниз. Сложите все девять произведений.",
         options=[], runs=[convolution("Свёртка · область 3×3 · ядро 3×3")]),
    dict(id="stride", title="Размер карты", lecture=6, chapter=2,
         question="Матрица 7×7 проходит через свёртку с ядром 3×3, шагом 2 и нулевым padding 1. "
                  "Какой будет ширина выходной карты?",
         hint="Сначала добавьте padding с обеих сторон: к ширине входа прибавляется 2·padding. Затем "
              "вычтите размер ядра, разделите на шаг нацело и прибавьте 1.",
         options=[], runs=[convolution("Свёртка · вход 7×7 · шаг 2 · padding 1")]),
    dict(id="pooling", title="Max-pooling", lecture=6, chapter=2,
         question="Для выделенного окна 2×2 выполняется max-pooling. Какое значение попадёт "
                  "в выходную карту?",
         hint="Max-pooling не усредняет и не складывает числа. Он оставляет только наибольшее "
              "значение внутри окна, остальные отбрасывает.",
         options=[], runs=[convolution("Max-pooling · окно 2×2")]),
]

L07 = [
    dict(id="inertia", title="Инерция и минимум", lecture=7, chapter=7,
         question="Momentum стартует из точки (3; 0) с lr = 0,2 и momentum = 0,9 на чаше "
                  "(x² + y²)/2. На каком шаге координата x впервые пересекает минимум x = 0?",
         hint="Смотрите на столбец x в таблице шагов или на график x(шаг). Шаг 0 — стартовая точка; "
              "найдите первый шаг, где x стало меньше нуля. Импульс накапливается: v = 0,9·v + x, "
              "затем x уменьшается на 0,2·v.",
         options=[], runs=[optimization("Чаша · momentum · lr = 0,2 · m = 0,9 · 10 шагов")]),
    dict(id="decay", title="Скорость обучения на эпохе", lecture=7, chapter=8,
         question="Планировщик StepLR стартует с lr = 0,1 и умножает скорость на gamma = 0,5 каждые "
                  "step_size = 3 эпохи. Чему равна скорость обучения на 8-й эпохе? Ответ укажите "
                  "целым числом в тысячных долях (например, 0,025 → 25).",
         hint="Номер блока считается как (epoch − 1) // step_size: эпохи 1–3 — блок 0, 4–6 — блок 1, "
              "7–9 — блок 2. Умножьте начальную скорость на gamma в степени номера блока, затем "
              "умножьте на 1000 и округлите до целого.",
         options=[], runs=[optimization("StepLR · lr₀ = 0,1 · gamma = 0,5 · step_size = 3")]),
    dict(id="stopping", title="Ранняя остановка", lecture=7, chapter=8,
         question="Обучение идёт по приведённой кривой val_loss, patience = 3. На какой эпохе "
                  "сработает ранняя остановка?",
         hint="Ищите лучшую (наименьшую) val_loss начиная с первой эпохи; при равенстве остаётся "
              "более ранняя эпоха. Остановка срабатывает, когда с лучшей эпохи прошло не меньше "
              "patience эпох без нового минимума.",
         options=[], runs=[optimization("Ранняя остановка · val_loss по эпохам · patience = 3")]),
]

L08 = [
    dict(id="concat", title="Склейка ветвей Inception", lecture=8, chapter=4,
         question="Четыре ветви модуля Inception выдали карты одинакового пространственного размера: "
                  "16, 24, 8 и 12 каналов. Модуль склеивает их по оси каналов. Сколько каналов будет "
                  "у выходной карты?",
         hint="При конкатенации по каналам высота и ширина не меняются, а число каналов складывается: "
              "сложите каналы всех четырёх ветвей.",
         options=[], runs=[architecture("Inception · конкатенация каналов четырёх ветвей")]),
    dict(id="residual-block", title="Остаточный блок", lecture=8, chapter=6,
         question="Для элемента в строке 2, столбце 2 (нумерация с 1) вычислите выход остаточного "
                  "блока y = ReLU(x + F(x)) по приведённым матрицам X и F(X).",
         hint="Сложите выделенные элементы матриц X и F(X), затем примените ReLU: отрицательные "
              "значения заменяются нулём, неотрицательные остаются как есть.",
         options=[], runs=[architecture("ResNet · блок y = ReLU(x + F(x)) · элемент 2×2")]),
    dict(id="groups", title="Веса одной группы", lecture=8, chapter=7,
         question="У свёрточного слоя Conv2d(in_channels=16, out_channels=16, kernel_size=3, "
                  "groups=4, bias=False). Сколько весов приходится только на одну из четырёх групп?",
         hint="При groups = 4 входные и выходные каналы делятся на 4 равные части. Каждая группа "
              "работает со своими 4 входными и 4 выходными каналами и ядром 3×3: перемножьте эти "
              "числа. Смещений нет.",
         options=[], runs=[architecture("Grouped Conv2d · 16→16 · ядро 3×3 · groups = 4 · без смещений")]),
]

L09 = [
    dict(id="windows", title="Скользящие окна", lecture=9, chapter=0,
         question="В последовательности из 12 месячных значений окно длины 3 сдвигается на 1 месяц "
                  "и предсказывает следующий месяц. Сколько всего пар «окно → следующий месяц» "
                  "получится?",
         hint="Окно должно целиком помещаться в последовательности и оставлять после себя хотя бы "
              "один следующий месяц. Первое окно занимает месяцы 1–3 и предсказывает 4-й, "
              "последнее — месяцы 9–11 и предсказывает 12-й. При шаге 1 соседние окна перекрываются; "
              "число пар равно N − W.",
         options=[], runs=[recurrent("Скользящее окно · 12 месяцев · окно 3 · шаг 1")]),
    dict(id="memory", title="Память LSTM", lecture=9, chapter=2,
         question="В ячейке LSTM забывание задано f = 0,8, прошлая память c_prev = 0,6, входной гейт "
                  "i = 0,25, кандидат g = 0,8. Чему равна новая память c_t = f·c_prev + i·g? "
                  "Ответ укажи целым числом в сотых долях (например, 0,68 → 68).",
         hint="Сначала умножьте гейт забывания f на прошлую память c_prev, затем входной гейт i на "
              "кандидата g. Сложите два произведения, округлите до сотых и умножьте на 100.",
         options=[], runs=[recurrent("LSTM · c_t = f·c_prev + i·g · ответ в сотых")]),
    dict(id="next-char", title="Следующий символ", lecture=9, chapter=4,
         question="В приведённом отрывке русского текста подсчитайте, сколько раз сразу за префиксом "
                  "«ана» следует символ «с». Учитывайте все вхождения префикса, включая "
                  "перекрывающиеся.",
         hint="Ищите каждую позицию, где начинается префикс «ана», даже если соседнее вхождение "
              "перекрывается с ней: цикл должен сдвигаться на один символ, а не перескакивать через "
              "найденное сочетание. Смотрите на символ сразу после префикса.",
         options=[], runs=[recurrent("Текст · префикс «ана» → следующий символ")]),
]

L10 = [
    dict(id="attention-weights", title="Веса внимания", lecture=10, chapter=2,
         question="Четыре токена получили логиты оценок 2; 1; 0; −1. После softmax найдите вес "
                  "токена «кот» (первый логит) в целых процентах, округлив до целого.",
         hint="Softmax возводит e в степень каждого логита и делит на сумму этих экспонент по всем "
              "токенам. Вычислите exp(логита) для нужного токена и для всех остальных, разделите "
              "одно на другое, умножьте на 100 и округлите до целого.",
         options=[], runs=[transformer("Attention · softmax весов · логиты 2; 1; 0; −1")]),
    dict(id="padding-mask", title="Маска паддинга", lecture=10, chapter=3,
         question="В последовательности четыре позиции, две последние — паддинг <pad>. Маска "
                  "исключает их из внимания. Чему равен вес токена «кот» после softmax в целых "
                  "процентах, округлённый до целого?",
         hint="Паддинги исключаются до softmax: их логиты не участвуют ни в числителе, ни в "
              "знаменателе. Возьмите только два реальных токена «кот» и «спит», посчитайте "
              "exp от их логитов и разделите exp(«кот») на сумму двух экспонент.",
         options=[], runs=[transformer("Self-attention · маска паддинга · вес токена «кот»")]),
    dict(id="nucleus", title="Top-p (nucleus)", lecture=10, chapter=4,
         question="Распределение следующего токена: «кот» 0,07; «спит» 0,45; «на» 0,15; «коврике» "
                  "0,30; «тихо» 0,03. При top-p = 0,85 сколько токенов войдёт в минимальный набор "
                  "nucleus-выборки?",
         hint="Отсортируйте токены по убыванию вероятности и складывайте их вероятности, пока "
              "накопленная сумма впервые не станет больше или равна top-p. Число сложенных токенов "
              "и есть минимальный набор.",
         options=[], runs=[transformer("Генерация · nucleus sampling · top-p = 0,85")]),
    dict(id="patches", title="Токены ViT", lecture=10, chapter=5,
         question="Изображение 224×224 подают в Vision Transformer с патчами 16×16. Сколько "
                  "токенов получит трансформер, если к патчам добавляется один токен CLS?",
         hint="Сначала узнайте, сколько патчей помещается по каждой стороне: разделите 224 на 16. "
              "Возведите это число в квадрат — получите число патчей. Не забудьте прибавить один "
              "токен CLS.",
         options=[], runs=[transformer("ViT · изображение 224×224 · патч 16×16 · токен CLS")]),
]

L11 = [
    dict(id="mask-iou", title="IoU маски", lecture=11, chapter=1,
         question="На сетке 6×6 голубая маска — истинная разметка, оранжевая — предсказание "
                  "модели. Чему равен IoU = |T ∩ P| / |T ∪ P| в целых процентах? Округлите "
                  "до целого.",
         hint="Посчитайте пиксели трёх типов: пересечение TP (клетки, отмеченные в обеих масках), "
              "FP (только прогноз) и FN (только истина). Объединение — это TP + FP + FN, или сумма "
              "площадей масок минус пересечение. Разделите TP на объединение, умножьте на 100 и "
              "округлите до целого.",
         options=[], runs=[segmentation("Сегментация · маска 6×6 · IoU в целых процентах")]),
    dict(id="dice", title="Коэффициент Dice", lecture=11, chapter=1,
         question="На сетке 6×6 голубая маска — истинная разметка, оранжевая — предсказание "
                  "модели. Чему равен коэффициент Dice = 2|A ∩ B| / (|A| + |B|) в целых "
                  "процентах? Округлите до целого.",
         hint="Dice — это F1-мера для пикселей: возьмите удвоенное пересечение масок и разделите "
              "на сумму числа пикселей истинной и предсказанной масок. Через ошибки это "
              "2·TP / (2·TP + FP + FN): ошибки FP и FN учитываются симметрично, а при том же "
              "пересечении Dice обычно больше IoU. Умножьте на 100 и округлите.",
         options=[], runs=[segmentation("Сегментация · маска 6×6 · Dice в целых процентах")]),
    dict(id="nms", title="Сколько рамок после NMS", lecture=11, chapter=2,
         question="Детектор одного класса вернул 6 рамок с разной уверенностью. Примените NMS с "
                  "порогом IoU = 0,5: на каждом шаге выбирается рамка с максимальной уверенностью, "
                  "добавляется в итог и удаляет оставшиеся рамки, у которых IoU с ней строго "
                  "больше 0,5. Сколько рамок останется?",
         hint="Сначала отсортируйте рамки по убыванию confidence. Возьмите самую уверенную, "
              "посчитайте её IoU с каждой оставшейся (пересечение / объединение) и вычеркните все, "
              "где IoU больше 0,5. Затем повторите с самой уверенной из оставшихся. Рамки, "
              "подавленные ранее выбранной, не участвуют в следующих шагах.",
         options=[], runs=[segmentation("Детекция · 6 рамок одного класса · NMS · IoU-порог 0,5")]),
    dict(id="detection-recall", title="Полнота детекции", lecture=11, chapter=2,
         question="На изображении 4 истинных объекта (GT) и 5 предсказанных рамок. При пороге "
                  "IoU ≥ 0,5 работает жадный матчинг: рамки перебирают по убыванию уверенности, "
                  "и каждая получает лучший ещё не сопоставленный GT с IoU не меньше порога. "
                  "Какова полнота (recall) детектора в целых процентах? Округлите до целого.",
         hint="Перебирайте рамки от самой уверенной к наименее уверенной. Каждый GT можно засчитать "
              "только один раз: повторная рамка на уже занятый объект становится FP. Если у рамки "
              "нет свободного GT с IoU ≥ 0,5, она тоже FP. Полнота = TP / (TP + FN), где TP — число "
              "уникально сопоставленных GT, а FN — число оставшихся без пары истинных объектов. "
              "Умножьте на 100 и округлите.",
         options=[], runs=[segmentation("Детекция · 4 GT и 5 рамок · жадный матчинг · IoU-порог 0,5")]),
]

L12 = [
    dict(id="triplet-loss", title="Triplet Loss", lecture=12, chapter=1,
         question="Для триплета эмбеддингов a, p, n и margin = 1 вычислите Triplet Loss с косинусным "
                  "расстоянием d(x, y) = 1 − cos(x, y): max(0, d(a, p) − d(a, n) + margin). "
                  "Ответ укажите целым числом в сотых (например, 0,25 → 25).",
         hint="Косинус угла — это скалярное произведение, делённое на произведение длин векторов. "
              "Посчитайте cos(a, p) и cos(a, n), затем расстояния d = 1 − cos. Вычтите из расстояния "
              "до позитива расстояние до негатива, прибавьте margin, обрежьте снизу нулём, умножьте "
              "на 100 и округлите до целого.",
         options=[], runs=[representation("Metric learning · косинусный Triplet Loss · margin = 1")]),
    dict(id="cosine-search", title="Поиск по CLIP", lecture=12, chapter=1,
         question="Эмбеддинги изображения и трёх текстов не нормированы. CLIP нормирует векторы и "
                  "выбирает текст с максимальным косинусным сходством. Чему равна косинусная близость "
                  "изображения с выбранным текстом в сотых, округлённая до целого?",
         hint="Для каждого текста разделите скалярное произведение векторов на произведение их длин — "
              "это и есть косинус сходства, он не зависит от масштаба векторов. Выберите максимум "
              "среди текстов, умножьте на 100 и округлите до целого.",
         options=[], runs=[representation("CLIP · косинусный поиск изображение → текст")]),
    dict(id="reconstruction", title="Ошибка автоэнкодера", lecture=12, chapter=2,
         question="Автоэнкодер восстанавливает изображение 4×4. Логиты декодера r проходят сигмоиду, "
                  "после чего считается MSE(x, σ(r)). Найдите MSE в тысячных, округлив до целого "
                  "(например, 0,0441 → 44).",
         hint="Сначала примените к каждому логиту сигмоиду σ(r) = 1 / (1 + e^(−r)). Затем для каждого "
              "из 16 пикселей найдите квадрат разности (σ(r) − x)², сложите их и разделите на 16. "
              "Умножьте MSE на 1000 и округлите до целого.",
         options=[], runs=[representation("Автоэнкодер · восстановление 4×4 · MSE до сигмоиды и после")]),
    dict(id="reparameterization", title="Репараметризация VAE", lecture=12, chapter=3,
         question="Энкодер VAE предсказал μ, log_var, а шум ε взят из N(0, 1). Для первой координаты "
                  "вычислите z = μ + σ·ε, где σ = exp(0,5·log_var). Ответ укажите целым числом в сотых "
                  "(например, 2,07 → 207).",
         hint="Репараметризация выносит случайность в отдельный шум ε. Для нужной координаты возьмите "
              "μ, log_var и ε, посчитайте σ = exp(0,5·log_var), затем z = μ + σ·ε. Умножьте z на 100 "
              "и округлите до целого.",
         options=[], runs=[representation("VAE · репараметризация z = μ + σ·ε · первая координата")]),
]

EXERCISES = (lab_exercises.EXERCISES + [dict(item, lecture=4) for item in L04] + L05 + L06 + L07
             + L08 + L09 + L10 + L11 + L12 + generative_exercises.EXERCISES
             + explainability_exercises.EXERCISES + reinforcement_exercises.EXERCISES)
BY_ID = {item["id"]: item for item in EXERCISES}


def grade(exercise_id, reports, answer):
    item = BY_ID.get(exercise_id)
    if not item:
        raise ValueError("Неизвестное упражнение.")
    if item["lecture"] == 15:
        return reinforcement_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 14:
        return explainability_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 13:
        return generative_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 12:
        return representation_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 11:
        return segmentation_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 10:
        return transformer_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 9:
        return recurrent_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 8:
        return architecture_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 7:
        return optimization_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 6:
        return convolution_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] == 5:
        return neural_exercises.grade(exercise_id, reports, answer, item["hint"])
    if item["lecture"] != 4:
        return lab_exercises.grade(exercise_id, reports, answer)
    metrics = reports[0]["metrics"]
    if exercise_id == "moons":
        first, second = metrics["Шум"], reports[1]["metrics"]["Шум"]
        expected = 2 if first and second else (0 if first else 1)
        why = (f"Вне кластеров у K-Means: {first}, у DBSCAN: {second}. "
               "K-Means назначает каждой точке ближайший центр. DBSCAN может пометить изолированную точку как шум.")
    elif exercise_id == "radius":
        expected = metrics["Шум"]
        why = (f"В шум попало {expected} из {reports[0]['used']} точек. При малом радиусе многим точкам "
               "не хватает соседей. Высокий силуэт остальных точек не означает, что разбиение стало лучше.")
    elif exercise_id == "outliers":
        found = metrics["Найдено из 20"]
        expected = 20 - found
        why = f"Пропущено: 20 − {found} = {expected}. Ложных срабатываний на обычных точках: {metrics['Ложных из 40']}."
    elif exercise_id == "balance":
        row = next(row for row in reports[0]["rows"] if row["label"] == "0")
        before, after = row["recall_before"], row["recall_after"]
        expected = 0 if after > before else 2 if after < before else 1
        why = (f"Полнота: {before:.0%} → {after:.0%}. В тесте всего {row['test']} объекта класса 0. "
               "Проверьте эффект на других разбиениях, прежде чем делать вывод.")
    elif exercise_id == "pca":
        expected = round(metrics["Дисперсия, %"])
        why = (f"Две компоненты объясняют {metrics['Дисперсия, %']:.2f}% дисперсии. "
               "Часть различий между цифрами на такой карте не видна.").replace(".", ",", 1)
    else:
        raise ValueError("Неизвестное упражнение.")
    if int(answer) == expected:
        return True, why
    return False, item["hint"]
