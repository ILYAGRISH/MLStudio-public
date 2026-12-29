"""Static explanations of the original Python in L02–L09. Never executes the code."""
import ast


CALLS = {
    "train_test_split": "Делит признаки и ответы на согласованные части. Одни и те же индексы используются для X и y.",
    "fit": "Обучает объект слева от точки на переданных данных. После вызова модель хранит найденные параметры.",
    "predict": "Вычисляет прогнозы обученной модели для переданных признаков.",
    "predict_proba": "Вычисляет вероятности классов. Строки результата соответствуют объектам, столбцы — классам.",
    "staged_predict": "Выдаёт прогноз после каждого шага бустинга, не переобучая модель.",
    "bootstrap_metric": "Повторно выбирает пары ответов и прогнозов с возвращением и пересчитывает метрику.",
    "train_and_test_regressor": "Обучает переданные модели, прогнозирует на отложенных данных и собирает бутстрэп-оценки MSE.",
    "mean_squared_error": "Считает средний квадрат разности истинных и предсказанных значений. Меньше — лучше.",
    "plot_decision_boundary": "Раскрашивает области признаков по классам, которые предсказывает модель.",
    "DecisionTreeClassifier": "Создаёт дерево для классификации. Вызов только задаёт настройки; обучение происходит в fit.",
    "DecisionTreeRegressor": "Создаёт дерево для предсказания чисел. Обучение происходит в fit.",
    "LinearRegression": "Создаёт линейную регрессию, которая подбирает коэффициенты методом наименьших квадратов.",
    "LogisticRegression": "Создаёт линейную модель для классификации, которая оценивает вероятности классов.",
    "Ridge": "Создаёт линейную регрессию с L2-штрафом: большие коэффициенты штрафуются пропорционально их квадратам.",
    "Lasso": "Создаёт линейную регрессию с L1-штрафом, который может обнулить часть коэффициентов.",
    "SVC": "Создаёт классификатор SVM. Ядро определяет, как модель сравнивает точки при выборе разделяющей границы.",
    "StandardScaler": "Создаёт преобразователь, который обычно вычитает среднее обучающего признака и делит на его стандартное отклонение.",
    "fit_transform": "Вычисляет параметры преобразования по переданным данным и сразу преобразует эти данные.",
    "transform": "Применяет уже настроенное преобразование. Параметры не оцениваются заново.",
    "make_pipeline": "Собирает последовательность преобразований и модель. При обучении выход каждого шага передаётся следующему.",
    "PolynomialFeatures": "Строит степени признаков и их произведения до указанной степени.",
    "mean_absolute_error": "Вычисляет среднее абсолютное отклонение прогноза от истинных ответов.",
    "r2_score": "Сравнивает ошибку модели с ошибкой прогноза средним. Идеальный результат равен 1; плохая модель может получить отрицательное значение.",
    "meshgrid": "Строит координатные массивы всех сочетаний значений осей для расчёта или рисования на сетке.",
    "RandomForestClassifier": "Создаёт ансамбль деревьев классификации, который объединяет вероятности от отдельных деревьев.",
    "RandomForestRegressor": "Создаёт случайный лес для регрессии. При прогнозе усредняются ответы деревьев.",
    "GradientBoostingRegressor": "Задаёт бустинг для регрессии: очередное дерево корректирует прогноз предыдущих.",
    "GradientBoostingClassifier": "Задаёт бустинг для классификации: деревья добавляются последовательно, уменьшая функцию потерь.",
    "BaggingClassifier": "Объединяет классификаторы, обученные на разных выборках объектов или признаков.",
    "GridSearchCV": "Перебирает заданные комбинации параметров и оценивает их кросс-валидацией на обучающих данных.",
    "XGBRegressor": "Создаёт бустинг XGBoost для предсказания чисел. Очередное дерево исправляет ошибки ансамбля.",
    "LGBMRegressor": "Создаёт регрессор LightGBM. Деревья по умолчанию добавляются последовательно.",
    "CatBoostRegressor": "Создаёт модель CatBoost для регрессии. Параметры глубины, числа итераций и регуляризации задаются до обучения.",
    "TabNetRegressor": "Создаёт нейросетевую модель для табличной регрессии. Перед fit веса ещё не обучены на текущих данных.",
    "average_precision_score": "Вычисляет average precision: суммирует точность с весами, равными изменениям полноты при проходе по порогам.",
    "quantile": "Находит значения, ниже которых лежат указанные доли отсортированных наблюдений.",
    "read_csv": "Загружает текстовую таблицу CSV в DataFrame. По умолчанию первая строка задаёт имена столбцов.",
    "melt": "Преобразует таблицу из широкого формата в длинный: прежние имена столбцов становятся значениями отдельного столбца.",
    "seed": "Задаёт начальное состояние генератора случайных чисел для повторяемости.",
    "make_moons": "Генерирует два класса точек в форме полумесяцев; шум делает границу менее очевидной.",
    "clear_output": "Очищает уже показанный вывод текущей ячейки, не сбрасывая переменные.",
    "figure": "Создаёт новый рисунок Matplotlib, на который добавятся следующие команды рисования.",
    "subplot": "Выбирает область рисунка по её позиции в сетке.",
    "subplots": "Создаёт рисунок и одну или несколько областей для графиков.",
    "scatter": "Добавляет точки: координаты первой и второй последовательности сопоставляются попарно.",
    "plot": "Добавляет на график линию или маркеры по заданным данным.",
    "boxplot": "Сравнивает медианы, квартили и разброс распределений с помощью диаграмм размаха.",
    "lineplot": "Строит линейный график по указанным столбцам таблицы.",
    "legend": "Настраивает легенду, которая связывает подписи с цветами и линиями.",
    "show": "Показывает готовый график под ячейкой.",
    "append": "Добавляет один элемент в конец списка, изменяя сам список.",
    "reshape": "Меняет форму массива, сохраняя его элементы и их порядок.",
    "concat": "Объединяет таблицы. Если axis не задан, добавляет строки друг под другом.",
    "DataFrame": "Создаёт таблицу pandas со строками и именованными столбцами.",
    "print": "Печатает значения под ячейкой.",
}

KEYWORDS = {
    "random_state": "Фиксирует источник случайности, чтобы повторить разбиение или обучение с теми же настройками.",
    "test_size": "Задаёт размер отложенной части: долю при дробном значении или число объектов при целом.",
    "max_depth": "Ограничивает глубину дерева; None означает отсутствие явного ограничения в моделях scikit-learn.",
    "n_estimators": "Задаёт количество базовых моделей. В бустинге это число последовательных шагов.",
    "learning_rate": "Задаёт масштаб поправки, которую добавляет каждый шаг бустинга.",
    "min_samples_leaf": "Задаёт минимум объектов в листе дерева и сдерживает слишком мелкие разбиения.",
    "num_leaves": "Задаёт верхнюю границу числа листьев дерева LightGBM.",
    "n_jobs": "Управляет числом параллельных задач. −1 обычно означает все доступные процессоры.",
    "cv": "Определяет разбиения кросс-валидации. Целое число задаёт число частей.",
    "axis": "Выбирает ось действия. В операции с таблицей 0 относится к строкам, 1 — к столбцам.",
    "replace": "Определяет, можно ли выбрать один и тот же элемент несколько раз.",
    "eval_set": "Передаёт данные для промежуточной оценки качества при обучении.",
    "max_epochs": "Задаёт верхний предел числа полных проходов обучения по данным.",
    "max_features": "Ограничивает число признаков, доступных базовой модели или разбиению дерева, в зависимости от модели.",
    "n_trials": "Ограничивает число испытаний Optuna; каждое проверяет один набор гиперпараметров.",
    "scoring": "Выбирает метрику проверки. Префикс `neg_` меняет знак ошибки, чтобы более высокий результат считался лучше.",
    "as_frame": "При True набор возвращает признаки и цели как объекты pandas.",
    "download_if_missing": "При False scikit-learn использует только данные из локального кэша.",
    "figsize": "Задаёт ширину и высоту рисунка в дюймах.",
    "label": "Задаёт имя элемента, которое можно вывести в легенде.",
    "fontsize": "Задаёт размер текста на графике.",
    "C": "В SVM и логистической регрессии scikit-learn рост C уменьшает силу регуляризации.",
    "kernel": "Выбирает ядро SVM. Линейное ядро даёт линейную границу в исходных признаках.",
}


def code(node):
    value = ast.unparse(node)
    return "`" + (value if len(value) <= 140 else value[:137] + "…").replace("`", "ʼ") + "`"


def call_name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def expression(node, calls=None):
    table = CALLS if calls is None else calls
    if isinstance(node, ast.Call):
        name = call_name(node.func)
        if name in table:
            return table[name]
        if name in ("xlabel", "ylabel", "title", "suptitle", "xticks", "yticks", "ylim", "xlim", "tick_params"):
            return f"Настраивает оформление графика командой {code(node.func)}."
        args = [code(arg) for arg in node.args[:3]]
        return f"Вызывает {code(node.func)}" + (f" с аргументами {', '.join(args)}." if args else ".")
    if isinstance(node, ast.Subscript):
        return f"Берёт элементы {code(node.value)} по ключу или индексу {code(node.slice)}."
    if isinstance(node, ast.Dict):
        return "Создаёт словарь для хранения значений по ключам."
    if isinstance(node, ast.List):
        return "Создаёт список, в котором элементы сохраняются по порядку."
    if isinstance(node, ast.Lambda):
        return f"Создаёт короткую функцию, возвращающую {code(node.body)}."
    if isinstance(node, ast.BinOp):
        return f"Вычисляет {code(node)}. Для массивов NumPy обычные арифметические операции выполняются поэлементно, а `@` — матричное умножение."
    return f"Вычисляет значение {code(node)}."


def describe(node, calls=None):
    if isinstance(node, ast.Assign):
        targets = ", ".join(code(target) for target in node.targets)
        return f"Записывает результат в {targets}. {expression(node.value, calls)}"
    if isinstance(node, ast.AnnAssign):
        target = code(node.target)
        annotation = code(node.annotation)
        if node.value is None:
            return f"Объявляет {target} с аннотацией типа {annotation} без присваивания значения."
        return f"Записывает результат в {target} с аннотацией типа {annotation}. {expression(node.value, calls)}"
    if isinstance(node, ast.AugAssign):
        return f"Обновляет прежнее значение {code(node.target)} составным присваиванием: `{ast.unparse(node)}`."
    if isinstance(node, ast.Expr):
        return expression(node.value, calls)
    if isinstance(node, ast.Import):
        return "Подключает модули " + ", ".join(f"`{a.name}`" + (f" под именем `{a.asname}`" if a.asname else "") for a in node.names) + "."
    if isinstance(node, ast.ImportFrom):
        names = ", ".join(f"`{a.asname or a.name}`" for a in node.names)
        return f"Импортирует {names} из модуля `{node.module}`; дальше эти имена можно использовать напрямую."
    if isinstance(node, ast.For):
        return f"Перебирает {code(node.iter)}: на каждой итерации присваивает очередной элемент {code(node.target)} и выполняет тело с отступом."
    if isinstance(node, ast.While):
        return f"Повторяет тело с отступом, пока условие {code(node.test)} остаётся истинным; условие проверяется перед каждой итерацией."
    if isinstance(node, ast.If):
        return f"Проверяет условие {code(node.test)}. Блок с отступом выполняется только при истинном условии."
    if isinstance(node, ast.Return):
        if node.value is None:
            return "Завершает выполнение функции досрочно и возвращает `None`."
        return f"Завершает текущий вызов функции и возвращает {code(node.value)}."
    if isinstance(node, ast.Delete):
        return f"Удаляет привязку имени выражением `del`: `{ast.unparse(node)}`. Объект становится недоступен по этому имени и может быть освобождён сборщиком мусора, если на него не осталось других ссылок."
    if isinstance(node, ast.Continue):
        return "Пропускает остаток тела цикла и переходит к следующей итерации."
    if isinstance(node, ast.Break):
        return "Немедленно прерывает выполнение ближайшего цикла и передаёт управление инструкции после него."
    if isinstance(node, ast.Assert):
        message = f" с сообщением {code(node.msg)}" if node.msg else ""
        return f"Проверяет условие {code(node.test)}{message}. Если оно ложно, выполнение останавливается с `AssertionError`."
    if isinstance(node, ast.Raise):
        if node.exc is None:
            return "Повторно выбрасывает текущее исключение (`raise` без выражения)."
        return f"Выбрасывает исключение {code(node.exc)}. Если его не перехватить, выполнение функции или ячейки остановится с этим исключением."
    if isinstance(node, ast.FunctionDef):
        decorators = "".join(f" с декоратором {code(d)}" for d in node.decorator_list)
        return f"Определяет функцию `{node.name}`{decorators}. Тело с отступом выполнится, когда функцию вызовут."
    if isinstance(node, ast.ClassDef):
        decorators = "".join(f" с декоратором {code(d)}" for d in node.decorator_list)
        return f"Определяет класс `{node.name}`{decorators} и его методы. Вызов класса создаёт отдельный экземпляр."
    if isinstance(node, ast.Pass):
        return "`pass` — пустая инструкция-заполнитель; она ничего не делает."
    if isinstance(node, ast.Try):
        return "Пытается выполнить блок с отступом. Если при выполнении возникает исключение, управление переходит к подходящей ветке `except`."
    if isinstance(node, ast.With):
        items = ", ".join(
            code(item.context_expr) + (f" как {code(item.optional_vars)}" if item.optional_vars else "")
            for item in node.items
        )
        return f"Выполняет блок с отступом в контексте {items}: контекстный менеджер включает временный режим и затем восстанавливает прежний."
    raise ValueError(f"Нет описания для {type(node).__name__}")


def details(node, keywords=None):
    table = KEYWORDS if keywords is None else keywords
    if isinstance(node, ast.For):
        roots = [node.iter]
    elif isinstance(node, ast.While):
        roots = [node.test]
    elif isinstance(node, ast.If):
        roots = [node.test]
    elif isinstance(node, ast.With):
        roots = [item.context_expr for item in node.items]
    elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Try)):
        return {}
    else:
        roots = [node]
    result = {}
    for root in roots:
        for part in ast.walk(root):
            text = None
            if isinstance(part, ast.Call) and call_name(part.func) == "train_test_split" and len(part.args) >= 2:
                for arg, role in zip(part.args[:2], ("признаки", "ответы")):
                    result.setdefault(arg.lineno - 1, []).append(f"{code(arg)} — {role}.")
            elif isinstance(part, ast.keyword) and part.arg:
                text = f"`{part.arg}` получает {code(part.value)}."
                if part.arg in table:
                    text += " " + table[part.arg]
            elif isinstance(part, ast.Slice):
                text = "Срез `начало:конец:шаг` выбирает диапазон. Правая граница не включается; пустые границы означают начало или конец оси."
            elif isinstance(part, ast.JoinedStr):
                text = "В f-строке выражения внутри фигурных скобок вычисляются и подставляются в текст."
            if text:
                notes = result.setdefault(part.lineno - 1, [])
                if text not in notes:
                    notes.append(text)
    return result


def explain_cell(source, curated, calls=None, keywords=None):
    lines = source.splitlines()
    # Магия оболочки Jupyter начинается с `!` или `%` в начале строки.
    # Отступной `%` может быть продолжением выражения (например, `% (a, b)`).
    magic = {i for i, line in enumerate(lines) if line.startswith(("!", "%"))}
    parsed = "\n".join(
        line[:len(line) - len(line.lstrip())] + "pass" if i in magic else line
        for i, line in enumerate(lines)
    )
    call_table = CALLS if calls is None else {**CALLS, **calls}
    keyword_table = KEYWORDS if keywords is None else {**KEYWORDS, **keywords}
    groups = []
    covered = set()
    for node in ast.walk(ast.parse(parsed)):
        if not isinstance(node, ast.stmt):
            continue
        start = node.lineno - 1
        decorators = getattr(node, "decorator_list", None)
        if decorators:
            start = min([start] + [d.lineno - 1 for d in decorators])
        body = getattr(node, "body", None)
        end = body[0].lineno - 2 if body and body[0].lineno > node.lineno else node.end_lineno - 1
        while end > start and (not lines[end].strip() or lines[end].lstrip().startswith("#")):
            end -= 1
        annotations = details(node, keyword_table)
        summary = describe(node, call_table)
        if start in magic:
            summary = "Команда оболочки ноутбука: строка с `!` или `%` выполняется оболочкой Jupyter, а не Python."
        for i in range(start, end + 1):
            hint = next((text for prefix, text in curated.items() if lines[i].strip().startswith(prefix)), None)
            if hint:
                if i == start:
                    summary = hint
                else:
                    annotations.setdefault(i, []).insert(0, hint)
        groups.append(dict(start=start, end=end, summary=summary, details=annotations))
        covered.update(range(start, end + 1))

    for i, line in enumerate(lines):
        value = line.strip()
        if i not in covered and value and not value.startswith("#"):
            hint = next((text for prefix, text in curated.items() if value.startswith(prefix)), None)
            if hint:
                summary = hint
            elif value.startswith("else:"):
                summary = "Ветка `else` выполняется, если условие предыдущего `if` ложно."
            elif value.startswith("elif "):
                summary = "Эта проверка выполняется, только если предыдущие условия цепочки оказались ложными."
            elif value.startswith("except") and value.endswith(":"):
                summary = "Ветка `except` выполняется, только если в блоке `try` возникло указанное исключение; имя после `as` хранит объект ошибки."
            elif value.startswith("finally:"):
                summary = "Блок `finally` выполняется всегда: и после успешного `try`, и после обработки исключения."
            else:
                raise ValueError(f"Нет пояснения для строки {i + 1}: {line}")
            groups.append(dict(start=i, end=i, summary=summary, details={}))
    return sorted(groups, key=lambda group: group["start"])
