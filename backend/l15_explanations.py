"""Построчные пояснения к исходному Python лекции L15 «Обучение с подкреплением».

Модуль только читает ноутбук L15_RL.ipynb (локальный оригинал или опубликованную
редакцию) и статически разбирает код через AST: ядро Jupyter, запуск ячеек и
изменения исходника здесь не используются. Покрыты все содержательные строки
52 ячеек кода в 6 главах (0 / 1 / 16 / 13 / 12 / 10 по главам 0–5; глава 0
«Обучение методом проб и ошибок» без кода, в главе 1 один код-блок — ячейка 20).
В локальном оригинале 758 содержательных строк и 736 активных авторских
подсказок; в опубликованной редакции — 745 строк и 723 активные подсказки.
Различие — 14 строк с `clear_output` (импорт в №69 и №277, вызовы в №69, 88,
101, 109, 113, 151, 202, 208, 211, 213, 277 и 280), которых нет в публичной
редакции, и одна новая строка `from IPython.display import clear_output`
в №279; подсказки привязаны к префиксам строк, поэтому каждая версия получает
свою нумерацию. Повторы строки внутри ячейки (например, тройные кавычки
docstring, `)` и `plt.xlabel("Training Steps")`) делят общую подсказку.
В markdown-ячейках L15
(230 из 282 ячеек ноутбука) fenced-блоков кода нет ни с меткой python/py/python3,
ни без метки; нет также `~~~`, `<pre>` и `<code>`. Поэтому
MARKDOWN_EXPLANATIONS = {}, markdown_sources() == {}, markdown_explanations()
и markdown_blocks() возвращают пустые словари; общий разборщик при этом
поддерживает и неразмеченные fenced-блоки.

В L15 намеренно соседствуют разные API: Gymnasium (reset -> (obs, info),
step -> 5 значений) в ячейках 47–62, 273–279; учебный MultiArmedBanditEnv
на старом gym со step -> (reward, done) в ячейке 65; старый gym (reset -> obs,
step -> 4 значения, видео через gym.wrappers.monitoring) в ячейках 99–113;
MDP из Practical_RL с 4-возвратным step в ячейках 150–213. Пояснения
фиксируют эти различия, а также расхождения подписей/комментариев с кодом
и сохранёнными выводами (например, «Необученная модель» после CEM,
число кадров в подписи «CartPole … episodes», `i_iteration - 100` и 5 итераций
CEM по умолчанию). Числа из сохранённых выводов (начальное наблюдение №62,
число эпизодов в №273/275, число кадров в №279/280) добавляются в пояснения
из вывода именно той версии ноутбука, которая сейчас открыта. Функции модуля
только читают данные и ничего не запускают.
"""
import re
import warnings

from .live_explanations import explain_cell

INDEX = 14

# Значения вызовов и параметров, специфичные для L15; дополняют/переопределяют общие.
CALLS = {
    'make': 'Создаёт среду Gymnasium или старого Gym по имени (`MountainCar-v0`, `MountainCarContinuous-v0`, `CartPole-v1`); возвращает объект среды.',
    'softmax': 'Вычисляет распределение softmax по массиву оценок: `exp(Q_i) / Σ exp(Q_j)`; в `SoftmaxAgent` температура равна 1.',
    'choice': 'Семплирует значение из массива с заданными вероятностями `p`; здесь выбирает одно действие из `0..3` с вероятностями `pi`.',
    'convolve': 'Считает свёртку массивов; с равномерным окном `np.ones(window)/window` и режимом `"valid"` при `len(values) >= window` даёт скользящее среднее длины `len(values)-window+1`; если ряд короче окна, NumPy не падает, а возвращает `window-len(values)+1` элементов (не среднее по исходному ряду).',
    'write_videofile': 'Записывает видеофайл в формате mp4; `codec="libx264"` задаёт кодек H.264.',
    'load_state_dict': 'Загружает веса из словаря `state_dict`; в DQN копирует веса `policy_net` в `target_net`, в видео — веса из `checkpoint.pth`.',
    'state_dict': 'Возвращает словарь тензоров с параметрами модуля (в `Agent` — веса `fc1`/`fc2`, в `policy_net`/`target_net` класса `QNet` — веса Q-сети).',
    'zero_grad': 'Обнуляет градиенты параметров `policy_net` перед новым шагом обратного распространения.',
    'backward': 'Выполняет обратное распространение ошибки MSE по параметрам `policy_net`.',
    'unsqueeze': 'Добавляет ось длины 1: наблюдение `(4,)` превращается в батч `(1, 4)`, действия `(64,)` — в `(64, 1)`; в №279 состояние уже `(1, 4)`, поэтому получается `(1, 1, 4)`.',
    'gather': 'Выбирает из Q-значений `(64, 2)` элемент по индексу выбранного действия вдоль оси 1.',
    'squeeze': 'Удаляет ось длины 1: `(64, 1)` превращается в `(64,)`.',
    'detach': 'Отсоединяет тензор от графа автограда, чтобы TD-цель не давала градиент в `target_net`.',
}

KEYWORDS = {
    'seed': 'Seed генератора. `env.reset(seed=42)` в №99 задаёт seed RNG среды для этого и последующих сбросов этой же среды; `env.action_space.seed(42)` в №275 задаёт seed только генератора `action_space`, который не управляет переходами среды и не фиксирует начальные состояния `env.reset()` в обучении.',
    'dtype': 'Тип данных тензора: `torch.float32` для наблюдений, наград, масок и `done`, `torch.long` (int64) для индексов действий.',
    'device': 'Устройство тензора: `cuda:0`/`cuda` при доступной CUDA или `cpu`; в сохранённом запуске CEM — `cuda:0`.',
    'axis': 'Номер оси массива для операции: `np.array(elite_weights).mean(axis=0)` усредняет 10 элитных векторов по строкам и даёт 65 параметров; в pandas 0 — строки, 1 — столбцы.',
    'gamma': 'Коэффициент дисконтирования будущих наград: в CEM по умолчанию 1.0, в DQN 0.99, в value iteration MDP 0.9.',
    'lr': 'Скорость обучения оптимизатора Adam: в DQN `1e-3` (0.001).',
    'batch_size': 'Размер мини-батча, извлекаемого из replay-буфера: 64 перехода.',
    'epsilon_decay': 'Множитель экспоненциального затухания ε за один шаг обучения DQN: 0.995.',
    'epsilon_min': 'Минимальная вероятность случайного действия ε: 0.01.',
    'target_update': 'Период жёсткой синхронизации `target_net` весами `policy_net`: каждые 10 шагов обучения (не эпизодов).',
    'maxlen': 'Максимальная длина `deque`: в replay-буфере 10000 переходов, в `scores_deque` — 100 последних оценок.',
    'p': 'Вектор вероятностей для `choice`: в softmax-агенте это нормированные вероятности действий `pi`.',
    'window': 'Размер окна скользящего среднего: 10 для длины эпизодов и loss, 100 для Q-значений.',
    'fps': 'Частота кадров собираемого видео: 30 кадров в секунду.',
    'codec': 'Кодек видеофайла: `libx264` (H.264).',
    'render_mode': 'Режим рендера Gymnasium: `"rgb_array"` возвращает RGB-массив кадра для записи видео.',
    'initial_state': 'Начальное состояние MDP: строка `"s0"`.',
    'figsize': 'Размер фигуры Matplotlib в дюймах: `(14, 6)` — 1400×600 px, `(16, 9)` — 1600×900 px.',
}

EXPLANATIONS = {
    20: {
        '!wget -qN https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L15/rl_control_system.mp4': 'Shell-команда Jupyter (`!`) скачивает mp4 по URL в текущий каталог; `-q` подавляет вывод wget, `-N` не перекачивает файл, если локальная копия не старее.',
        'HTML(f"<video width=1000 controls><source src={data_url} type=\'video/mp4\'></video>")': 'Создаёт объект IPython `HTML` с тегом `<video width=1000 controls>` и источником `data_url`; последнее выражение ячейки выводит его в Jupyter (сохранённый вывод — `<IPython.core.display.HTML object>`).',
        'data_url = f"data:video/mp4;base64,{b64encode(mp4).decode()}"': 'Кодирует байты `mp4` в Base64 и собирает data URL вида `data:video/mp4;base64,...`; `.decode()` превращает ASCII-байты в строку.',
        'mp4 = open("rl_control_system.mp4", "rb").read()': 'Читает скачанный файл `rl_control_system.mp4` целиком в бинарном режиме (`rb`) и сохраняет его байты в `mp4`.',
        'from IPython.display import HTML': 'Импортирует класс `HTML` из IPython, чтобы вывести HTML-разметку (видео) прямо в ячейке ноутбука.',
        'from base64 import b64encode': 'Импортирует `b64encode` из стандартного модуля base64 для кодирования байтов видео в Base64.',
    },
    46: {
        '!pip install -q gymnasium': 'Shell-команда Jupyter устанавливает пакет `gymnasium` через pip в тихом режиме (`-q`); выполняется оболочкой, а не Python.',
    },
    47: {
        'env = gym.make("MountainCar-v0")': 'Создаёт среду `MountainCar-v0`: дискретное пространство действий из 3 команд и 2-мерное наблюдение (позиция и скорость тележки); seed здесь не задаётся.',
        'import gymnasium as gym': 'Импортирует Gymnasium под привычным именем `gym`; именно этот пакет используется в ячейках 47–62.',
    },
    51: {
        'print(f"The observation space: {obs_space}")': 'Печатает пространство наблюдений; сохранённый вывод — `Box([-1.2  -0.07], [0.6  0.07], (2,), float32)`: нижние границы `[-1.2, -0.07]`, верхние `[0.6, 0.07]`, форма `(2,)`, тип `float32`.',
        'print(f"The action space: {action_space}")': 'Печатает строковое представление пространства действий; сохранённый вывод — `Discrete(3)`.',
        'obs_space = env.observation_space': 'Сохраняет `env.observation_space` — пространство `Box` с двумя непрерывными компонентами (позиция и скорость).',
        'action_space = env.action_space': 'Сохраняет `env.action_space` — пространство `Discrete(3)`: действия 0 (толкать влево), 1 (без ускорения), 2 (толкать вправо).',
    },
    54: {
        'print("Upper Bound for Env Observation", env.observation_space.high)': 'Печатает верхние границы `observation_space.high`: `[0.6  0.07]` (максимальные позиция и скорость).',
        'print("Lower Bound for Env Observation", env.observation_space.low)': 'Печатает нижние границы `observation_space.low`: `[-1.2  -0.07]` (минимальные позиция и скорость).',
    },
    56: {
        'print(type(env.observation_space))': "Печатает тип пространства наблюдений: `<class 'gymnasium.spaces.box.Box'>`.",
        'print(type(env.action_space))': "Печатает тип пространства действий: `<class 'gymnasium.spaces.discrete.Discrete'>`.",
    },
    59: {
        'random_action = env.action_space.sample()  # random number from 0 to 2': 'Сэмплирует случайное действие из `Discrete(3)` — целое 0, 1 или 2 (комментарий «random number from 0 to 2»); сохранённый вывод — `1`.',
        'print(random_action)': 'Печатает выбранное случайное действие (`1` в сохранённом выводе).',
    },
    62: {
        'new_obs, reward, done, truncated, info = env.step(random_action)': 'Делает шаг с действием `random_action`; Gymnasium возвращает 5 значений: `(observation, reward, terminated, truncated, info)`. Третье значение здесь названо `done`, но фактически это `terminated` — признак истинного завершения эпизода, а `truncated` — отдельный признак усечения по лимиту времени; reward/terminated/truncated/info далее не используются. В markdown-ячейке 48 ещё описана старая 4-возвратная схема с одним `done`.',
        'print(f"The initial observation is {obs}")': 'Печатает начальное наблюдение, полученное из `reset()`.',
        'print(f"The new observation is {new_obs}")': 'Печатает следующее наблюдение после шага: позиция и скорость немного изменились; конкретные числа зависят от версии ноутбука.',
        'obs, info = env.reset()': 'Сбрасывает среду; в Gymnasium `reset()` возвращает пару `(obs, info)`. В сохранённом выводе — начальное наблюдение (позиция и нулевая скорость) этой версии ноутбука.',
    },
    65: {
        'self.observation_space = spaces.Discrete(1)  # the reward of the last action': 'Объявляет `observation_space = Discrete(1)` с комментарием «награда последнего действия»; фактически `step` не возвращает наблюдение и это пространство нигде не используется.',
        'self.action_space = spaces.Discrete(self.num_bandits)': 'Задаёт пространство действий `Discrete(4)` — индексы рук 0, 1, 2, 3.',
        'if result_prob < self.bandit_success_prob[action]:': 'Проверяет успех: `result_prob < bandit_success_prob[action]`, то есть успех наступает с вероятностью `p[action]`.',
        'self.bandit_reward = np.array([2, 20, 1, 3])': 'Задаёт размеры выигрыша при успехе для рук 0–3: `[2, 20, 1, 3]`.',
        'self.bandit_success_prob = np.array(': 'Начинает создание массива вероятностей успеха `bandit_success_prob`.',
        'reward = self.bandit_reward[action]': 'При успехе награда равна выигрышу выбранной руки `bandit_reward[action]` (`2`, `20`, `1` или `3`).',
        'n - number of arms in the bandit': 'Docstring: `n` — число рук в бандите (`n - number of arms in the bandit`).',
        'result_prob = np.random.random()': 'Берёт случайное число `result_prob` равномерно из `[0, 1)` через `np.random.random()`.',
        'class MultiArmedBanditEnv(Env):': 'Объявляет класс среды `MultiArmedBanditEnv`, наследующий `Env`: модель многорукого бандита без состояния; метод `reset` в классе не определён, агенты вызывают только `step`.',
        'from gym import Env, spaces': 'Импортирует базовый класс `Env` и фабрику пространств `spaces` из старого пакета `gym` (не `gymnasium`); ниже используется упрощённый старый интерфейс.',
        ')  # success probabilities': 'Закрывает создание массива вероятностей; комментарий подтверждает, что это вероятности успеха.',
        'def __init__(self, n=4):': 'Конструктор среды; `n=4` — число рук (игровых автоматов).',
        'def step(self, action):': 'Метод шага среды: выполняет один розыгрыш выбранной руки `action` (среда stateless, состояние не хранится).',
        '[0.5, 0.1, 0.9, 0.2]': 'Вероятности успеха рук 0–3: `[0.5, 0.1, 0.9, 0.2]`. Вместе с выигрышами `[2, 20, 1, 3]` матожидания равны `[1.0, 2.0, 0.9, 0.6]`, поэтому лучшая рука — вторая (индекс 1, `p=0.1`, `r=20`).',
        'self.num_bandits = n': 'Сохраняет число рук в атрибут `self.num_bandits` (по умолчанию 4).',
        'return reward, done': 'Возвращает только пару `(reward, done)` — 2 значения, а не 5-кортеж Gymnasium; поэтому агенты ниже распаковывают `reward, done = env.step(act)`.',
        'import numpy as np': 'Импортирует NumPy под именем `np` для массивов и генератора случайных чисел.',
        'np.random.seed(42)': 'Фиксирует глобальный генератор `np.random` числом 42 (до вызовов `np.random.random` в среде и агентах).',
        'import random': 'Импортирует стандартный модуль `random` (в этом классе он не используется: случайность обеспечивает `np.random`).',
        'done = True': 'Флаг `done = True`: эпизод в этой среде всегда состоит из одного шага.',
        'reward = 0': 'При неудаче награда равна `0`.',
        'else:': 'Ветка неудачи (`else`).',
        '"""': 'Границы docstring конструктора (открывающая/закрывающая строка `"""`); текст внутри — документация, на выполнение не влияет.',
    },
    69: {
        'self.cache = 1000  # initial amount of coins agent possesses': 'Задаёт стартовый капитал `cache = 1000` монет; каждая попытка стоит 1 монету.',
        'This estimates will be updated incrementally after each': 'Docstring: оценки будут обновляться инкрементально после каждого...',
        'action = np.random.choice(len(self.reward_estimates))': 'Равновероятно выбирает руку из `0..3` через `np.random.choice(len(reward_estimates))`.',
        'Our agent initializes reward estimates as zeros.': 'Docstring: агент инициализирует оценки наград нулями (`Our agent initializes reward estimates as zeros.`).',
        'self.reward_estimates[action] += (1 / n) * error': 'Обновляет оценку инкрементально: `Q += (1/n) * (reward - Q)`, то есть после `n` выборов оценка равна среднему арифметическому наград этой руки.',
        'error = reward - self.reward_estimates[action]': 'Считает ошибку `error = reward - reward_estimates[action]` — разность полученной награды и текущей оценки.',
        'def update_estimates(self, reward, action):': 'Метод обновления оценок после получения награды.',
        'from IPython.display import clear_output': 'Импортирует `clear_output` из IPython, чтобы очищать ранее выведенный текст ячейки.',
        'self.reward_estimates = np.zeros(4)': 'Создаёт массив `reward_estimates` из 4 нулей — начальные оценки ценности рук `Q`.',
        'interaction with the environment.': '...взаимодействия со средой (`interaction with the environment.`).',
        'self.action_count = np.zeros(4)': 'Создаёт массив `action_count` из 4 нулей — счётчики выборов каждой руки.',
        'self.action_count[action] += 1': 'Увеличивает счётчик выбранной руки на 1; это происходит до `update_estimates`, чтобы `n` включало текущий выбор.',
        'n = self.action_count[action]': 'Берёт `n` — число выборов этой руки (уже с учётом текущего выбора).',
        'def get_action(self):': 'Метод выбора действия агентом.',
        'self.cache += reward': 'Зачисляет награду `reward` на капитал агента.',
        'def __init__(self):': 'Конструктор агента без аргументов.',
        'class RandomAgent:': 'Объявляет класс случайного агента `RandomAgent`.',
        'import numpy as np': 'Импортирует NumPy для массивов оценок и генератора случайных чисел.',
        'self.cache -= 1': 'Списывает 1 монету за попытку (`cache -= 1`).',
        'clear_output()': 'Очищает вывод предыдущих ячеек (`clear_output()`).',
        'return action': 'Возвращает индекс выбранной руки.',
        '"""': 'Границы docstring конструктора (открывающая/закрывающая `"""`); docstring описывает нулевую инициализацию оценок и их инкрементальное обновление.',
    },
    70: {
        'while (agent.cache > 0) and (len(mean_reward_random) != 10000):': 'Цикл работает, пока у агента есть монеты (`cache > 0`) и не набрано 10 000 шагов. Средняя награда случайного агента равна `(1+2+0.9+0.6)/4 = 1.125 > 1`, поэтому капитал в среднем растёт и цикл упирается в лимит 10 000 шагов.',
        'ax[1].bar(actions, agent.action_count, label="Random Agent")': 'На правом графике (`ax[1]`) строит столбцы числа выборов каждой руки (`agent.action_count`).',
        'mean_reward_random.append(sum(rewards) / (len(rewards)))': 'Считает среднюю награду нарастающим итогом `sum(rewards) / len(rewards)` и добавляет в `mean_reward_random`.',
        'ax[0].plot(mean_reward_random, label="Random Agent")': 'На левом графике (`ax[0]`) рисует кривую средней награды случайного агента с подписью `Random Agent`.',
        'print(f"Reward estimates: {agent.reward_estimates}")': 'Печатает оценки наград; сохранённый вывод — `[1.0086, 1.9785, 0.9026, 0.6223]`, что близко к истинным матожиданиям `[1.0, 2.0, 0.9, 0.6]`.',
        'ax[1].set_title("Action Selection Distribution")': 'Заголовок правого графика `Action Selection Distribution`.',
        'plt.setp(ax[1].get_xticklabels(), rotation=15)': 'Поворачивает подписи делений оси X на 15°, чтобы длинные подписи рук не перекрывались.',
        'fig, ax = plt.subplots(1, 2, figsize=(14, 6))': 'Создаёт фигуру с двумя осями в один ряд (`1, 2`), размером 14×6 дюймов (1400×600 px).',
        'print(f"Action counts: {agent.action_count}")': 'Печатает счётчики выборов; сохранённый вывод — `[2564. 2507. 2422. 2507.]` (сумма 10 000).',
        'ax[0].set_title("Average Reward over Time")': 'Заголовок левого графика `Average Reward over Time`.',
        'agent.update_estimates(reward, act)': 'Агент обновляет оценку выбранной руки по полученной награде.',
        'ax[0].set_ylabel("Average Reward")': 'Подпись оси Y `Average Reward` — средняя награда.',
        'import matplotlib.pyplot as plt': 'Импортирует `matplotlib.pyplot` под именем `plt` для построения графиков.',
        'reward, done = env.step(act)': 'Среда делает шаг; `env.step(act)` возвращает 2 значения `(reward, done)`; `done` всегда `True` и не используется.',
        'env = MultiArmedBanditEnv()': 'Создаёт новый экземпляр среды бандита; глобальный генератор NumPy при этом продолжает работу, seed не сбрасывается.',
        'ax[0].set_xlabel("Steps")': 'Подпись оси X `Steps` — число шагов.',
        'ax[1].set_ylabel("Count")': 'Подпись оси Y `Count` — число выборов.',
        'act = agent.get_action()': 'Агент выбирает очередную руку (`get_action`).',
        'mean_reward_random = []': 'Список для средней награды случайного агента по шагам.',
        '"Arm 2 (p=0.1, r=20)",': 'Подпись руки 2: `p=0.1`, `r=20` (матожидание 2.0 — лучшая рука, индекс 1).',
        'rewards.append(reward)': 'Добавляет награду в список `rewards`.',
        '"Arm 1 (p=0.5, r=2)",': 'Подпись руки 1: `p=0.5`, `r=2` (матожидание 1.0, индекс 0).',
        '"Arm 3 (p=0.9, r=1)",': 'Подпись руки 3: `p=0.9`, `r=1` (матожидание 0.9, индекс 2).',
        '"Arm 4 (p=0.2, r=3)",': 'Подпись руки 4: `p=0.2`, `r=3` (матожидание 0.6, индекс 3).',
        'agent = RandomAgent()': 'Создаёт нового случайного агента `RandomAgent()`.',
        'plt.tight_layout()': 'Автоматически подбирает отступы между графиками (`tight_layout`).',
        'ax[0].legend()': 'Показывает легенду левого графика.',
        'ax[1].legend()': 'Показывает легенду правого графика.',
        'rewards = []': 'Список всех полученных наград (для подсчёта нарастающего среднего).',
        'actions = [': 'Начинает список подписей рук для столбчатой диаграммы.',
        'plt.show()': 'Показывает готовую фигуру (`plt.show()`).',
        ']': 'Закрывает список подписей рук.',
    },
    75: {
        'self.cache = 1000  # initial amount of coins agent posesses': 'Стартовый капитал 1000 монет (одна попытка стоит 1 монету).',
        'This estimates will be updated incrementally after each': 'Docstring: оценки обновляются инкрементально после каждого...',
        'return np.random.choice(np.flatnonzero(x == x.max()))': 'Находит все индексы максимума `np.flatnonzero(x == x.max())` и равновероятно выбирает один через `np.random.choice`; при равенстве оценок (например, все нули) выбор случайный — это случайное разрешение ничьих.',
        'Our agent initializes reward estimates as zeros.': 'Docstring: агент инициализирует оценки наград нулями.',
        'self.reward_estimates[action] += (1 / n) * error': 'Обновляет оценку: `Q += (1/n) * (reward - Q)` — среднее наград по выборам руки.',
        'error = reward - self.reward_estimates[action]': 'Считает ошибку `reward - reward_estimates[action]`.',
        'def update_estimates(self, reward, action):': 'Метод инкрементального обновления оценок (унаследован и другими агентами).',
        'action = argmax(self.reward_estimates)': 'Выбирает действие с максимальной оценкой через `argmax(reward_estimates)`; при всех нулевых оценках выбор случайный среди всех рук.',
        'self.reward_estimates = np.zeros(4)': 'Начальные оценки ценности 4 рук — нули.',
        'interaction with the environment.': '...взаимодействия со средой.',
        'self.action_count = np.zeros(4)': 'Начальные счётчики выборов 4 рук — нули.',
        'self.action_count[action] += 1': 'Увеличивает счётчик выбранной руки на 1.',
        'n = self.action_count[action]': 'Берёт число выборов этой руки `n`.',
        'def get_action(self):': 'Метод выбора жадного действия.',
        'self.cache += reward': 'Зачисляет награду на капитал.',
        'def __init__(self):': 'Конструктор жадного агента.',
        'class GreedyAgent:': 'Объявляет класс жадного агента `GreedyAgent`.',
        'self.cache -= 1': 'Списывает 1 монету за попытку.',
        'def argmax(x):': 'Определяет функцию `argmax(x)` для жадного выбора индекса максимального элемента.',
        'return action': 'Возвращает индекс выбранной руки.',
        '"""': 'Границы docstring конструктора (открывающая/закрывающая `"""`); docstring описывает нулевую инициализацию оценок и их инкрементальное обновление.',
    },
    76: {
        'while (agent.cache > 0) and (len(mean_reward_greedy) != 10000):': 'Цикл работает, пока есть монеты и не набрано 10 000 шагов.',
        'ax[1].bar(actions, agent.action_count, label="Greedy Agent")': 'Столбчатая диаграмма числа выборов жадного агента по рукам.',
        'mean_reward_greedy.append(sum(rewards) / (len(rewards)))': 'Добавляет нарастающее среднее награды в `mean_reward_greedy`.',
        'ax[0].plot(mean_reward_greedy, label="Greedy Agent")': 'На левом графике рисует среднюю награду жадного агента (`Greedy Agent`).',
        'ax[0].plot(mean_reward_random, label="Random Agent")': 'На том же графике рисует среднюю награду случайного агента (`Random Agent`) для сравнения.',
        'print(f"Reward estimates: {agent.reward_estimates}")': 'Печатает оценки: `[0., 0., 0.8940939, 0.]`. Жадный агент застрял на руке 3 (индекс 2: `p=0.9`, `r=1`, матожидание 0.9) и ни разу не выбрал лучшую руку 2 (индекс 1, матожидание 2.0).',
        'ax[1].set_title("Action Selection Distribution")': 'Заголовок `Action Selection Distribution`.',
        'plt.setp(ax[1].get_xticklabels(), rotation=15)': 'Поворачивает подписи делений оси X на 15°.',
        'fig, ax = plt.subplots(1, 2, figsize=(14, 6))': 'Создаёт фигуру 14×6 дюймов (1400×600 px) с двумя графиками в ряд.',
        'print(f"Action counts: {agent.action_count}")': 'Печатает счётчики выборов; сохранённый вывод — `[0., 0., 9414., 3.]`. Сумма 9417 < 10 000: цикл остановился, когда капитал обнулился (всего 1000 неудач: 997 на руке 3 и 3 на руке 4, каждая списывает 1 монету), а не по лимиту шагов.',
        'ax[0].set_title("Average Reward over Time")': 'Заголовок `Average Reward over Time`.',
        'agent.update_estimates(reward, act)': 'Агент обновляет оценку выбранной руки.',
        'ax[0].set_ylabel("Average Reward")': 'Подпись оси Y `Average Reward`.',
        'import matplotlib.pyplot as plt': 'Импортирует `matplotlib.pyplot` для построения графиков.',
        'reward, done = env.step(act)': 'Среда возвращает `reward, done` (2 значения); `done` всегда `True` и не используется.',
        'env = MultiArmedBanditEnv()': 'Создаёт новую среду бандита; глобальный RNG NumPy продолжает последовательность после предыдущих ячеек.',
        'ax[0].set_xlabel("Steps")': 'Подпись оси X `Steps`.',
        'ax[1].set_ylabel("Count")': 'Подпись оси Y `Count`.',
        'act = agent.get_action()': 'Жадный агент выбирает руку.',
        'mean_reward_greedy = []': 'Список для средней награды жадного агента.',
        '"Arm 2 (p=0.1, r=20)",': 'Подпись руки 2: `p=0.1`, `r=20` (лучшая по матожиданию).',
        'rewards.append(reward)': 'Добавляет награду в `rewards`.',
        '"Arm 1 (p=0.5, r=2)",': 'Подпись руки 1: `p=0.5`, `r=2`.',
        '"Arm 3 (p=0.9, r=1)",': 'Подпись руки 3: `p=0.9`, `r=1`.',
        '"Arm 4 (p=0.2, r=3)",': 'Подпись руки 4: `p=0.2`, `r=3`.',
        'agent = GreedyAgent()': 'Создаёт нового жадного агента `GreedyAgent()`.',
        'plt.tight_layout()': 'Автоматически подбирает отступы (`tight_layout`).',
        'ax[0].legend()': 'Показывает легенду с двумя агентами.',
        'ax[1].legend()': 'Легенда правого графика.',
        'rewards = []': 'Список полученных наград.',
        'actions = [': 'Начинает список подписей рук.',
        'plt.show()': 'Показывает фигуру (`plt.show()`).',
        ']': 'Закрывает список подписей.',
    },
    81: {
        'action = greedy_action * action_type + exploratory_action * (1 - action_type)': 'Маска one-hot выбирает одно из двух действий: при `action_type=1` получается `greedy_action`, при `0` — `exploratory_action`.',
        'action_type = int(np.random.random() > self.epsilon)': 'Формирует one-hot признак: `int(np.random.random() > epsilon)` равен `1` с вероятностью `1 - epsilon` (жадный выбор) и `0` с вероятностью `epsilon` (исследование).',
        'greedy_action = argmax(self.reward_estimates)': 'Вычисляет жадное действие `argmax(reward_estimates)`; тоже вычисляется всегда (и может расходовать RNG при разрешении ничьих).',
        'exploratory_action = np.random.randint(4)': 'Генерирует случайное исследовательское действие `randint(4)` — равномерно из 0..3; вычисляется всегда, даже если в итоге выбирается жадное.',
        'class EpsilonGreedyAgent(GreedyAgent):': 'Объявляет класс `EpsilonGreedyAgent`, наследующий `GreedyAgent` (получает `reward_estimates`, `action_count`, `cache` и `update_estimates`).',
        'assert epsilon >= 0 and epsilon <= 1': 'Проверяет инвариант `0 <= epsilon <= 1` через `assert`; при нарушении будет `AssertionError`.',
        'self.action_count[action] += 1': 'Увеличивает счётчик итогового выбранного действия.',
        'def __init__(self, epsilon):': 'Конструктор принимает параметр `epsilon` — вероятность случайного исследования.',
        'GreedyAgent.__init__(self)': 'Вызывает конструктор родителя `GreedyAgent.__init__(self)`, инициализируя оценки, счётчики и капитал.',
        'self.epsilon = epsilon': 'Сохраняет `epsilon` в атрибут агента.',
        'def get_action(self):': 'Переопределяет метод выбора действия для ε-жадной стратегии.',
        'self.cache -= 1': 'Списывает 1 монету за попытку.',
        'return action': 'Возвращает выбранное действие.',
    },
    82: {
        'while (agent.cache > 0) and (len(mean_reward_e_greedy) != 10000):': 'Цикл до исчерпания монет или 10 000 шагов.',
        'ax[1].bar(actions, agent.action_count, label="e-Greedy Agent")': 'Столбчатая диаграмма числа выборов ε-жадного агента.',
        'ax[0].plot(mean_reward_e_greedy, label="e-Greedy Agent")': 'Рисует среднюю награду ε-жадного агента (`e-Greedy Agent`).',
        'mean_reward_e_greedy.append(sum(rewards) / len(rewards))': 'Добавляет нарастающее среднее награды в `mean_reward_e_greedy`.',
        'ax[0].plot(mean_reward_greedy, label="Greedy Agent")': 'Рисует среднюю награду жадного агента (`Greedy Agent`).',
        'ax[0].plot(mean_reward_random, label="Random Agent")': 'Рисует среднюю награду случайного агента (`Random Agent`).',
        'print(f"Reward estimates: {agent.reward_estimates}")': 'Печатает оценки: `[1.0108, 1.9603, 0.9022, 0.4286]`; агент в основном использует лучшую руку 2 (индекс 1), но продолжает исследовать остальные.',
        'ax[1].set_title("Action Selection Distribution")': 'Заголовок `Action Selection Distribution`.',
        'plt.setp(ax[1].get_xticklabels(), rotation=15)': 'Поворачивает подписи делений X на 15°.',
        'fig, ax = plt.subplots(1, 2, figsize=(14, 6))': 'Создаёт фигуру 14×6 дюймов с двумя графиками.',
        'print(f"Action counts: {agent.action_count}")': 'Печатает счётчики выборов: `[186., 9560., 184., 70.]` (сумма 10 000).',
        'ax[0].set_title("Average Reward over Time")': 'Заголовок `Average Reward over Time`.',
        'agent = EpsilonGreedyAgent(epsilon=0.25)': 'Создаёт ε-жадного агента с начальным `epsilon=0.25`.',
        'agent.update_estimates(reward, act)': 'Агент обновляет оценку выбранной руки.',
        'ax[0].set_ylabel("Average Reward")': 'Подпись оси Y `Average Reward`.',
        'reward, done = env.step(act)': 'Среда возвращает `reward, done` (2 значения); `done` всегда `True` и не используется.',
        'ax[0].set_xlabel("Steps")': 'Подпись оси X `Steps`.',
        'ax[1].set_ylabel("Count")': 'Подпись оси Y `Count`.',
        'mean_reward_e_greedy = []': 'Список для средней награды ε-жадного агента.',
        'act = agent.get_action()': 'Агент выбирает действие по ε-жадной стратегии.',
        'if agent.epsilon > 0.01:': 'Проверяет, что `epsilon` ещё больше нижней границы `0.01`.',
        'agent.epsilon -= 0.0001': 'Уменьшает `epsilon` на `0.0001` за шаг, пока выполняется `epsilon > 0.01`. Из-за накопления ошибки float после 2400 вычитаний `epsilon` равно `0.010000000000011212 > 0.01`, поэтому выполняется ещё одно, 2401-е, вычитание; итоговое значение — `0.009900000000011212` (не ровно `0.01`), далее условие ложно, и оно остаётся таким до конца цикла.',
        '"Arm 2 (p=0.1, r=20)",': 'Подпись руки 2: `p=0.1`, `r=20`.',
        'rewards.append(reward)': 'Добавляет награду в `rewards`.',
        '"Arm 1 (p=0.5, r=2)",': 'Подпись руки 1: `p=0.5`, `r=2`.',
        '"Arm 3 (p=0.9, r=1)",': 'Подпись руки 3: `p=0.9`, `r=1`.',
        '"Arm 4 (p=0.2, r=3)",': 'Подпись руки 4: `p=0.2`, `r=3`.',
        'plt.tight_layout()': 'Автоматическая компоновка `tight_layout()`.',
        'ax[0].legend()': 'Легенда левого графика.',
        'ax[1].legend()': 'Легенда правого графика.',
        'rewards = []': 'Список полученных наград.',
        'actions = [': 'Начинает список подписей рук.',
        'plt.show()': 'Показывает фигуру.',
        ']': 'Закрывает список подписей.',
    },
    87: {
        'action = choice(np.arange(0, 4, 1), 1, p=pi)[0]': 'Сэмплирует одно действие из `0..3` с вероятностями `pi` и берёт элемент `[0]`; возвращается целое число.',
        'pi = softmax(self.reward_estimates)': 'Вычисляет вероятности `π` через `softmax(self.reward_estimates)`; здесь используется температура по умолчанию `1` (в коде нет параметра температуры, поэтому мягкость фиксирована).',
        'from scipy.special import softmax': 'Импортирует `softmax` из `scipy.special` — численно устойчивое вычисление распределения Гиббса.',
        'class SoftmaxAgent(GreedyAgent):': 'Объявляет класс `SoftmaxAgent`, наследующий `GreedyAgent`.',
        'from numpy.random import choice': 'Импортирует `choice` из `numpy.random` для семплирования действия по заданным вероятностям.',
        'self.action_count[action] += 1': 'Увеличивает счётчик выбранной руки.',
        'GreedyAgent.__init__(self)': 'Вызывает конструктор родителя `GreedyAgent.__init__(self)`.',
        'def get_action(self):': "Переопределяет метод выбора действия: действие всегда семплируется из распределения. Вероятности `π(a|s) = softmax(Q(s,·)) = exp(Q(s,a)) / Σ exp(Q(s,a'))`.",
        'def __init__(self):': 'Конструктор без параметров.',
        'self.cache -= 1': 'Списывает 1 монету за попытку.',
        'return action': 'Возвращает выбранное действие.',
    },
    88: {
        'while (agent.cache > 0) and (len(mean_reward_softmax_agent) != 10000):': 'Цикл до исчерпания монет или 10 000 шагов.',
        'ax[1].bar(actions, agent.action_count, label="Softmax Agent")': 'Столбчатая диаграмма числа выборов softmax-агента.',
        'mean_reward_softmax_agent.append(sum(rewards) / len(rewards))': 'Добавляет нарастающее среднее награды в `mean_reward_softmax_agent`.',
        'ax[0].plot(mean_reward_softmax_agent, label="Softmax Agent")': 'Рисует среднюю награду softmax-агента (`Softmax Agent`).',
        'ax[0].plot(mean_reward_e_greedy, label="e-Greedy Agent")': 'Рисует среднюю награду ε-жадного агента (`e-Greedy Agent`).',
        'ax[0].plot(mean_reward_greedy, label="Greedy Agent")': 'Рисует среднюю награду жадного агента (`Greedy Agent`).',
        'ax[0].plot(mean_reward_random, label="Random Agent")': 'Рисует среднюю награду случайного агента (`Random Agent`).',
        'print(f"Reward estimates: {agent.reward_estimates}")': 'Печатает оценки: `[1.0071, 2.0767, 0.9043, 0.6481]` — близки к истинным матожиданиям `[1, 2, 0.9, 0.6]`.',
        'ax[1].set_title("Action Selection Distribution")': 'Заголовок `Action Selection Distribution`.',
        'plt.setp(ax[1].get_xticklabels(), rotation=15)': 'Поворачивает подписи делений X на 15°.',
        'fig, ax = plt.subplots(1, 2, figsize=(14, 6))': 'Создаёт фигуру 14×6 дюймов с двумя графиками.',
        'print(f"Action counts: {agent.action_count}")': 'Печатает счётчики: `[1841., 5056., 1807., 1296.]` (сумма 10 000); все руки остаются задействованными.',
        'ax[0].set_title("Average Reward over Time")': 'Заголовок `Average Reward over Time`.',
        'agent.update_estimates(reward, act)': 'Агент обновляет оценку выбранной руки.',
        'ax[0].set_ylabel("Average Reward")': 'Подпись оси Y `Average Reward`.',
        'mean_reward_softmax_agent = []': 'Список для средней награды softmax-агента.',
        'reward, done = env.step(act)': 'Среда возвращает `reward, done` (2 значения); `done` всегда `True` и не используется.',
        'ax[0].set_xlabel("Steps")': 'Подпись оси X `Steps`.',
        'ax[1].set_ylabel("Count")': 'Подпись оси Y `Count`.',
        'act = agent.get_action()': 'Агент семплирует действие по распределению softmax.',
        '"Arm 2 (p=0.1, r=20)",': 'Подпись руки 2: `p=0.1`, `r=20`.',
        'agent = SoftmaxAgent()': 'Создаёт нового softmax-агента `SoftmaxAgent()`.',
        'rewards.append(reward)': 'Добавляет награду в `rewards`.',
        '"Arm 1 (p=0.5, r=2)",': 'Подпись руки 1: `p=0.5`, `r=2`.',
        '"Arm 3 (p=0.9, r=1)",': 'Подпись руки 3: `p=0.9`, `r=1`.',
        '"Arm 4 (p=0.2, r=3)",': 'Подпись руки 4: `p=0.2`, `r=3`.',
        'plt.tight_layout()': 'Автоматическая компоновка `tight_layout()`.',
        'ax[0].legend()': 'Легенда левого графика с четырьмя агентами.',
        'ax[1].legend()': 'Легенда правого графика.',
        'clear_output()': 'Очищает предыдущий вывод ячейки (`clear_output()`).',
        'rewards = []': 'Список полученных наград.',
        'actions = [': 'Начинает список подписей рук.',
        'plt.show()': 'Показывает фигуру.',
        ']': 'Закрывает список подписей.',
    },
    96: {
        'device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")': 'Выбирает устройство `cuda:0`, если CUDA доступна, иначе `cpu`, и сохраняет его в `device`.',
        'import torch': 'Импортирует PyTorch для выбора устройства и дальнейшей работы с тензорами.',
        'device': "Последнее выражение ячейки выводит значение `device`; в сохранённом выводе — `device(type='cuda', index=0)`, то есть ноутбук запускался на GPU.",
    },
    99: {
        'print("observation space:", env.observation_space)': 'Печатает пространство наблюдений: `Box([-1.2  -0.07], [0.6  0.07], (2,), float32)`.',
        'env = gym.make("MountainCarContinuous-v0")': 'Создаёт непрерывную среду `MountainCarContinuous-v0` старого gym: наблюдение 2D (позиция, скорость), действие — сила из отрезка `[-1, 1]` размерности 1.',
        'print("  - high:", env.action_space.high)': 'Печатает верхнюю границу действия `action_space.high`: `[1.]`.',
        'from IPython.display import clear_output': 'Импортирует `clear_output` из IPython для очистки вывода.',
        'print("action space:", env.action_space)': 'Печатает пространство действий: `Box(-1.0, 1.0, (1,), float32)` — одно непрерывное действие-сила от -1 до 1.',
        'print("  - low:", env.action_space.low)': 'Печатает нижнюю границу действия `action_space.low`: `[-1.]`.',
        'env.reset(seed=42)': 'Сбрасывает среду с `seed=42`; результат старого `reset` (состояние) отбрасывается. Seed задаёт RNG среды для этого сброса и последующих вызовов `reset()` этой же среды; новые среды в `show_video_of_model` создаются через `gym.make` уже без этого seed.',
        'clear_output()': 'Очищает вывод предыдущих ячеек.',
        'import gym': 'Импортирует старый пакет `gym` (не `gymnasium`), хотя в ячейке 46 ставился `gymnasium`; дальнейший код в ячейках 99–113 рассчитан на старый API gym: `reset()` возвращает одно состояние, `step()` — 4 значения.',
    },
    101: {
        'fc1_W = torch.from_numpy(weights[: s_size * h_size].reshape(s_size, h_size))': 'Берёт из `weights` первые 32 элемента, приводит их к форме `(2, 16)` и оборачивает в тензор `fc1_W`; последующий `view_as(fc1.weight)` переинтерпретирует тот же плоский порядок в форму `(16, 2)` без перестановки значений.',
        'return (self.s_size + 1) * self.h_size + (self.h_size + 1) * self.a_size': 'Возвращает `(s_size + 1) * h_size + (h_size + 1) * a_size = (2+1)*16 + (16+1)*1 = 48 + 17 = 65` параметров (с учётом смещений).',
        'weights[fc1_end : fc1_end + (h_size * a_size)].reshape(h_size, a_size)': 'Срез `weights[48:64]` (16 элементов) приводится к форме `(16, 1)`, затем `view_as(fc2.weight)` — к форме `(1, 16)`.',
        'fc2_b = torch.from_numpy(weights[fc1_end + (h_size * a_size) :])': 'Берёт оставшийся срез `weights[64:]` — одно значение смещения `fc2_b` выходного слоя.',
        'self.fc1.weight.data.copy_(fc1_W.view_as(self.fc1.weight.data))': 'Копирует веса `fc1_W` в параметр `self.fc1.weight` через `.data.copy_(...view_as(...))`; `.data` и `copy_` не создают граф автограда (CEM меняет веса напрямую).',
        'self.fc2.weight.data.copy_(fc2_W.view_as(self.fc2.weight.data))': 'Копирует веса `fc2_W` в `self.fc2.weight.data`.',
        'fc1_b = torch.from_numpy(weights[s_size * h_size : fc1_end])': 'Берёт срез `weights[32:48]` — 16 значений смещения `fc1_b` первого слоя.',
        'self.fc1.bias.data.copy_(fc1_b.view_as(self.fc1.bias.data))': 'Копирует смещение `fc1_b` в `self.fc1.bias.data`.',
        'self.fc2.bias.data.copy_(fc2_b.view_as(self.fc2.bias.data))': 'Копирует смещение `fc2_b` в `self.fc2.bias.data`.',
        'def evaluate(self, weights, gamma=1.0, max_t=5000):': 'Определяет метод `evaluate(weights, gamma=1.0, max_t=5000)`: оценивает кандидата весов, прогоняя один эпизод до `max_t` шагов или до `done`, и возвращает дисконтированную сумму награды.',
        'state = torch.from_numpy(state).float().to(device)': 'Переводит `state` из numpy-массива в `float32`-тензор на `device`; используется и в `act`, и в цикле `evaluate`.',
        'self.fc1 = nn.Linear(self.s_size, self.h_size)': 'Создаёт первый линейный слой `fc1` из `s_size=2` в `h_size=16` (матрица весов 16×2, смещение длины 16).',
        'self.fc2 = nn.Linear(self.h_size, self.a_size)': 'Создаёт выходной линейный слой `fc2` из `h_size=16` в `a_size=1` (матрица 1×16, смещение длины 1).',
        'state, reward, done, _ = self.env.step(action)': 'Делает шаг старой среды `gym`: `state, reward, done, _ = env.step(action)` — 4 значения `(obs, reward, done, info)`, без раздельных `terminated`/`truncated`; `action` — тензор формы `(1,)`.',
        'episode_return += reward * math.pow(gamma, t)': 'Добавляет к возврату `reward * gamma**t` (через `math.pow(gamma, t)`); при `gamma=1.0` это просто сумма наград эпизода.',
        'self.s_size = env.observation_space.shape[0]': 'Определяет `s_size = env.observation_space.shape[0]` — размерность наблюдения MountainCarContinuous, равную 2.',
        'self.a_size = env.action_space.shape[0]': 'Определяет `a_size = env.action_space.shape[0]` — размерность непрерывного действия, равную 1.',
        'fc1_end = (s_size * h_size) + h_size': 'Вычисляет `fc1_end = (2*16) + 16 = 48` — границу после весов и смещения первого слоя: первые 32 элемента — веса `fc1`, следующие 16 — смещение `fc1`.',
        'def __init__(self, env, h_size=16):': 'Конструктор агента: `env` — среда, `h_size=16` — число скрытых нейронов.',
        'def set_weights(self, weights):': 'Определяет метод `set_weights(weights)`: распаковывает плоский numpy-вектор параметров CEM длины 65 в слои `fc1` и `fc2`.',
        'import torch.nn.functional as F': 'Импортирует `torch.nn.functional` под именем `F` для активаций `relu`/`tanh`.',
        'super(Agent, self).__init__()': 'Инициализирует базовый класс `nn.Module` через `super(Agent, self).__init__()`.',
        'action = self.forward(state)': 'Вызывает `self.forward(state)` для получения действия: в `act` — под `no_grad`, в `evaluate` — на каждом шаге (результат `forward` отвязан через `.data`).',
        'x = torch.tanh(self.fc2(x))': 'Применяет `fc2` и `tanh`: выход ограничен интервалом `(-1, 1)`, что соответствует пространству действий `Box(-1, 1, (1,))`.',
        'def get_weights_dim(self):': 'Определяет метод `get_weights_dim()` — размерность плоского вектора всех параметров агента.',
        'fc2_W = torch.from_numpy(': 'Начинает формирование тензора весов второго слоя `fc2_W` из `torch.from_numpy`.',
        'self.set_weights(weights)': 'Устанавливает веса кандидата в сеть через `set_weights(weights)`.',
        'state = self.env.reset()': 'Сбрасывает среду старого gym; `reset()` возвращает только начальное состояние (numpy-массив формы `(2,)`), а не пару `(obs, info)`.',
        'class Agent(nn.Module):': 'Объявляет класс `Agent(nn.Module)` — небольшую нейросеть-политику для CEM; её параметры подбираются не градиентами, а эволюционно через плоский вектор весов.',
        'x = F.relu(self.fc1(x))': 'Применяет `fc1` и активацию ReLU: `x = F.relu(self.fc1(x))`.',
        'for t in range(max_t):': 'Запускает цикл по шагам `t = 0..max_t-1`; по умолчанию `max_t=5000`, а в `cem` кандидаты оцениваются с переданным `max_t=1000`.',
        'def act(self, state):': 'Определяет метод `act(state)` для получения действия без исследования (используется при записи видео).',
        'def forward(self, x):': 'Определяет прямой проход `forward(x)` сети-политики.',
        'import torch.nn as nn': 'Импортирует модуль `torch.nn` под именем `nn` для слоёв `Linear` и базового класса `Module`.',
        'return episode_return': 'Возвращает накопленный дисконтированный возврат `episode_return` — именно его максимизирует CEM.',
        'with torch.no_grad():': 'Отключает вычисление градиентов (`torch.no_grad()`) на время выбора действия в `act`.',
        'a_size = self.a_size': 'Локальная копия `a_size` (1).',
        'episode_return = 0.0': 'Инициализирует суммарный возврат `episode_return = 0.0`.',
        'h_size = self.h_size': 'Локальная копия `h_size` (16).',
        's_size = self.s_size': 'Локальная копия `s_size` (2) для нарезки вектора весов.',
        'self.h_size = h_size': 'Сохраняет размер скрытого слоя `h_size` (16).',
        'return x.cpu().data': 'Возвращает `x.cpu().data` — тензор на CPU, отвязанный от графа (`.data`); форма выхода `(..., 1)`.',
        'clear_output()': 'Очищает вывод предыдущих ячеек (`clear_output()`).',
        'self.env = env': 'Сохраняет ссылку на среду `env` (нужна в `evaluate`).',
        'return action': 'Возвращает действие-тензор из `act` (форма `(1,)` при одномерном состоянии).',
        'import math': 'Импортирует `math` для возведения `gamma` в степень `t` при подсчёте дисконтированного возврата.',
        'if done:': 'Проверяет флаг завершения эпизода `done` (в MountainCarContinuous старый gym выставляет его при достижении цели/лимите шагов среды).',
        'break': 'Прерывает цикл эпизода при `done=True`.',
        ')': 'Закрывает вызов `torch.from_numpy(...)` для `fc2_W`.',
    },
    103: {
        'print_every (int): how often to print average score (over last 100 episodes)': 'Docstring: `print_every (int): how often to print average score (over last 100 episodes)` — период печати среднего по последним 100 записям; фактически `scores_deque` хранит до 100 оценок итераций CEM, а не эпизодов.',
        '"\\nEnvironment solved in {:d} iterations!\\tAverage Score: {:.2f}".format(': 'Форматирует строку `\\nEnvironment solved in {:d} iterations!\\tAverage Score: {:.2f}`.',
        '[agent.evaluate(weights, gamma, max_t) for weights in weights_pop]': 'Для каждого кандидата вызывает `agent.evaluate(weights, gamma, max_t)`: один эпизод не более чем на 1000 шагов с дисконтом 1.0; `evaluate` вызывает `env.reset()` без нового seed, поэтому начальная позиция меняется от сброса к сбросу (продолжается RNG среды, засеянный в №99).',
        'elite_frac (float): percentage of top performers to use in update': 'Docstring: `elite_frac (float): percentage of top performers to use in update` — доля лучших кандидатов для обновления.',
        'best_weight + (sigma * np.random.randn(agent.get_weights_dim()))': 'Каждый кандидат — `best_weight + sigma * np.random.randn(65)`: поэлементный гауссов шум с фиксированным σ=0.5 вокруг текущего среднего.',
        'best_weight = sigma * np.random.randn(agent.get_weights_dim())': 'Инициализирует `best_weight` случайным вектором `sigma * np.random.randn(65)` — начальное среднее распределения поиска (65 параметров сети).',
        'n_iterations (int): maximum number of training iterations': 'Docstring: `n_iterations (int): maximum number of training iterations` — максимум итераций обучения.',
        '"""PyTorch implementation of the cross-entropy method.': 'Первая строка docstring: `"""PyTorch implementation of the cross-entropy method.` — описание функции как PyTorch-реализации CEM.',
        'elite_weights = [weights_pop[i] for i in elite_idxs]': 'Выбирает веса элитных кандидатов в список `elite_weights`.',
        'for i_iteration in tqdm(range(1, n_iterations + 1)):': 'Цикл по итерациям `1..n_iterations` (по умолчанию 1..5) с прогресс-баром `tqdm`.',
        'max_t (int): maximum number of timesteps per episode': 'Docstring: `max_t (int): maximum number of timesteps per episode` — максимум временных шагов на эпизод.',
        'pop_size (int): size of population at each iteration': 'Docstring: `pop_size (int): size of population at each iteration` — размер популяции на итерацию.',
        'sigma (float): standard deviation of additive noise': 'Docstring: `sigma (float): standard deviation of additive noise` — стандартное отклонение аддитивного шума.',
        'best_weight = np.array(elite_weights).mean(axis=0)': 'Обновляет среднее распределения `best_weight` как поэлементное среднее элитных весов (`axis=0`); это единственный обновляемый параметр, дисперсия/σ остаётся фиксированной 0.5.',
        'torch.save(agent.state_dict(), "checkpoint.pth")': 'Сохраняет `agent.state_dict()` в файл `checkpoint.pth` после оценки нового среднего; при этом `set_weights(best_weight)` уже записал веса среднего в сеть.',
        'reward = agent.evaluate(best_weight, gamma=1.0)': 'Оценивает новое среднее `best_weight` через `agent.evaluate(best_weight, gamma=1.0)`: используется `gamma=1.0` и `max_t` по умолчанию (5000), а не переданный `max_t=1000`.',
        '"Episode {}\\tAverage Score: {:.2f}".format(': 'Форматирует строку `Episode {}\\tAverage Score: {:.2f}`: номер итерации и среднее с двумя знаками после точки; слово Episode здесь условно — это итерация CEM.',
        'elite_idxs = rewards.argsort()[-n_elite:]': '`rewards.argsort()[-n_elite:]` — индексы 10 кандидатов с наибольшей наградой: `argsort` сортирует по возрастанию, последние 10 — лучшие.',
        'i_iteration - 100, np.mean(scores_deque)': 'Подставляет `i_iteration - 100` (наследие кода, рассчитанного на 100 предварительных итераций: при 5 итерациях число отрицательное) и среднее `np.mean(scores_deque)`.',
        'n_elite = int(pop_size * elite_frac)': 'Вычисляет `n_elite = int(50 * 0.2) = 10` — число элитных кандидатов на итерацию.',
        'i_iteration, np.mean(scores_deque)': 'Подставляет номер итерации `i_iteration` и среднее `np.mean(scores_deque)`.',
        'if i_iteration % print_every == 0:': 'Проверяет, нужно ли печатать прогресс: `i_iteration % print_every == 0` (каждые 10 итераций).',
        'if np.mean(scores_deque) >= 90.0:': 'Проверяет условие остановки: средняя оценка по последним ≤100 итерациям не меньше 90.0 (порог задачи MountainCarContinuous).',
        'scores_deque = deque(maxlen=100)': 'Создаёт `scores_deque` — окно последних 100 оценок лучшего среднего (в этом запуске в нём не больше 5 значений).',
        'Agent (object): agent instance': 'Docstring: `Agent (object): agent instance` — параметр `agent` является экземпляром агента.',
        'from tqdm.notebook import tqdm': 'Импортирует `tqdm` для ноутбука, чтобы показывать прогресс-бар итераций CEM.',
        'from collections import deque': 'Импортирует `deque` — двустороннюю очередь с ограничением длины для хранения последних 100 оценок.',
        'gamma (float): discount rate': 'Docstring: `gamma (float): discount rate` — ставка дисконтирования.',
        'scores_deque.append(reward)': 'Добавляет полученную оценку в окно `scores_deque` (не более 100 последних).',
        'for i in range(pop_size)': 'Генератор по `i in range(pop_size)` создаёт 50 кандидатов.',
        'scores.append(reward)': 'Добавляет ту же оценку в список `scores`.',
        'rewards = np.array(': 'Начинает массив `rewards` из наград кандидатов.',
        'import numpy as np': 'Импортирует NumPy для `randn`, `argsort`, `mean` и массива наград.',
        'np.random.seed(42)': 'Фиксирует глобальный генератор `np.random` сидом 42: от него зависят начальный шум `best_weight` и шум кандидатов; RNG среды от `np.random` не зависит (среда из №99 засеяна отдельно вызовом `env.reset(seed=42)`).',
        'elite_frac=0.2,': '`elite_frac=0.2` — доля элиты 20%, поэтому `n_elite = int(50 * 0.2) = 10`.',
        'n_iterations=5,': '`n_iterations=5` — число итераций CEM по умолчанию (именно 5 вызывает ячейка 104; это не 500 эпизодов из markdown-ячейки 110, относящихся к скачанному checkpoint).',
        'print_every=10,': '`print_every=10` — печатать среднее каждые 10 итераций; при 5 итерациях печать не срабатывает.',
        'weights_pop = [': 'Начинает список `weights_pop` из `pop_size=50` кандидатов.',
        'return scores': 'Возвращает список `scores` — оценки лучшего среднего по итерациям (в вызове по умолчанию длина 5).',
        'pop_size=50,': '`pop_size=50` — число кандидатов (популяция) на каждой итерации.',
        'max_t=1000,': '`max_t=1000` — максимум шагов на одного кандидата при вызове `agent.evaluate(weights, gamma, max_t)`.',
        'scores = []': 'Создаёт список `scores` для всех оценок лучшего среднего по итерациям (для графика).',
        'gamma=1.0,': '`gamma=1.0` — коэффициент дисконтирования при оценке кандидатов (без дисконта).',
        'sigma=0.5,': '`sigma=0.5` — стандартное отклонение гауссова шума, добавляемого к текущему среднему `best_weight`; в этом коде σ не адаптируется.',
        'def cem(': 'Объявляет функцию `cem(...)` — кросс-энтропийный метод оптимизации весов агента без градиентов.',
        '======': 'Docstring: подчёркивание заголовка `======`.',
        'Params': 'Docstring: заголовок раздела параметров `Params`.',
        'agent,': 'Параметр `agent` — экземпляр `Agent` с методами `get_weights_dim`, `evaluate` и `state_dict`/`load_state_dict`.',
        'print(': 'Начинает вызов `print(...)` (используется для печати прогресса каждые `print_every` и для сообщения о решении).',
        'break': 'Прерывает цикл CEM при выполнении условия остановки.',
        '"""': 'Закрывает docstring функции (`"""`).',
        '):': 'Закрывает список параметров функции.',
        ')': 'Закрывающая скобка соответствующего вызова (`np.array`, `format` или `print`); сама по себе новых действий не выполняет.',
        ']': 'Закрывает списочное выражение `weights_pop`.',
    },
    104: {
        'agent = Agent(env).to(device)': 'Создаёт `Agent(env).to(device)` (h_size=16) и переносит сеть на устройство `device` (в сохранённом запуске — `cuda:0`).',
        'np.bool8 = np.bool_': 'Создаёт алиас `np.bool8 = np.bool_` для совместимости старого `gym` с NumPy 2, где `np.bool8` удалён.',
        'scores = cem(agent)': 'Запускает `cem(agent)` с параметрами по умолчанию: 5 итераций, 50 кандидатов, 10 элит, σ=0.5, max_t=1000, γ=1.0; возвращает 5 оценок. В сохранённом выводе видна только стартовая строка tqdm `0/5`: печать каждые `print_every=10` итераций не срабатывает (5 < 10), а сообщения `Solved` нет, значит среднее за 5 итераций не достигло порога 90.',
    },
    105: {
        'plt.plot(np.arange(1, len(scores) + 1), scores)': 'Строит график `scores` по номерам итераций `1..len(scores)` (при 5 итерациях — 1..5).',
        'import matplotlib.pyplot as plt': 'Импортирует `matplotlib.pyplot` для графика оценок CEM.',
        'ax = fig.add_subplot(111)': 'Добавляет одну ось `ax` в сетке 1×1; далее `ax` не используется, график строится через `plt.plot`.',
        'plt.xlabel("Episode #")': 'Подпись оси X `Episode #`; фактически по оси отложены номера итераций CEM, а не эпизоды.',
        'plt.ylabel("Score")': 'Подпись оси Y `Score` — оценка возврата агентом.',
        'fig = plt.figure()': 'Создаёт новую фигуру `fig` размера по умолчанию (640×480 px).',
        'plt.show()': 'Показывает график (`plt.show()`).',
    },
    106: {
        '!mkdir -p video': 'Shell-команда `mkdir -p video` создаёт каталог `video` (флаг `-p` не выдаёт ошибку, если он уже существует); выполняется оболочкой Jupyter.',
    },
    107: {
        'vid = video_recorder.VideoRecorder(env, path="video/{}.mp4".format(env_name))': 'Создаёт `video_recorder.VideoRecorder(env, path="video/{env_name}.mp4")` для записи кадров.',
        '<source src="data:video/mp4;base64,{0}" type="video/mp4" />': 'Источник видео `<source src="data:video/mp4;base64,{0}" type="video/mp4" />` — data URL, куда подставится Base64.',
        'agent.load_state_dict(torch.load("checkpoint.pth"))': 'Загружает веса агента из `checkpoint.pth` через `torch.load` и `agent.load_state_dict(...)`; `map_location` не указан, поэтому на CPU-машине загрузка GPU-чекпоинта может не сработать.',
        'from gym.wrappers.monitoring import video_recorder': 'Импортирует `video_recorder` из старого пути `gym.wrappers.monitoring` (пакет `gym`, не `gymnasium`); в новых версиях путь может отсутствовать.',
        'next_state, reward, done, _ = env.step(action)': 'Делает шаг старой среды: `next_state, reward, done, _ = env.step(action)` — 4 значения `(obs, reward, done, info)`; `reward` не используется.',
        'def show_video_of_model(agent, env_name):': 'Определяет функцию `show_video_of_model(agent, env_name)` — создаёт среду, записывает эпизод с загрузкой весов из `checkpoint.pth` в mp4.',
        'loop controls style="height: 400px;">': 'Продолжение тега: `loop controls style="height: 400px;">` — зацикливание, элементы управления, высота 400 px.',
        'mp4 = "video/{}.mp4".format(env_name)': 'Строит путь `video/{env_name}.mp4` по имени среды; при этом не проверяется, что именно этот файл есть в `mp4list`.',
        'data="""<video alt="test" autoplay': 'Первая строка HTML-строки: тег `<video alt="test" autoplay` без закрывающей `>`.',
        'mp4list = glob.glob("video/*.mp4")': 'Ищет все файлы `video/*.mp4` через `glob.glob`.',
        'video = io.open(mp4, "r+b").read()': 'Читает файл видео целиком в бинарном режиме (`r+b`) через `io.open`.',
        'encoded = base64.b64encode(video)': 'Кодирует байты видео в Base64 (`base64.b64encode`).',
        'from IPython.display import HTML': 'Импортирует класс `HTML` из IPython для встраивания тега `<video>`.',
        'print("Could not find video")': 'Печатает `Could not find video`.',
        'from IPython import display': 'Импортирует модуль `display` из IPython для вывода объектов.',
        'action = agent.act(state)': 'Получает действие политики `agent.act(state)` (тензор формы `(1,)`, без ε-исследования).',
        'def show_video(env_name):': 'Определяет функцию `show_video(env_name)` — читает записанный mp4 и показывает его в ноутбуке.',
        'env = gym.make(env_name)': 'Создаёт среду `gym.make(env_name)` старого gym.',
        'encoded.decode("ascii")': 'Преобразует Base64-байты в ASCII-строку (`encoded.decode("ascii")`) как аргумент `{0}`.',
        'if len(mp4list) > 0:': 'Проверяет, что найден хотя бы один mp4 (`len(mp4list) > 0`).',
        '</video>""".format(': 'Закрывает тег `</video>` и строку, вызывает `.format(` для подстановки `{0}`.',
        'state = env.reset()': 'Сбрасывает среду старого gym: `state = env.reset()` возвращает только состояние.',
        'vid.capture_frame()': 'Захватывает текущий кадр через `vid.capture_frame()` (до выполнения действия).',
        'state = next_state': 'Переводит `state = next_state` для следующей итерации.',
        'import base64, io': 'Импортирует `base64` и `io` для чтения файла и кодирования видео в Base64.',
        'display.display(': 'Начинает вывод объекта через `display.display(...)`.',
        'while not done:': 'Цикл `while not done:` — пока эпизод не завершён.',
        'done = False': 'Инициализирует флаг завершения `done = False`.',
        'env.close()': 'Закрывает среду `env.close()`; явного вызова `vid.close()` в коде нет, поэтому финализация файла зависит от реализации VideoRecorder/закрытия среды.',
        'import glob': 'Импортирует `glob` для поиска mp4-файлов в каталоге `video`.',
        'if done:': 'Проверяет `if done:` — завершён ли эпизод.',
        'HTML(': 'Создаёт IPython-объект `HTML(...)`.',
        'break': 'Прерывает цикл при завершении эпизода.',
        'else:': 'Ветка `else`, если mp4-файлов не найдено.',
        ')': 'Закрывающая скобка вызова (`format`, `HTML` или `display.display`); сама по себе новых действий не выполняет.',
    },
    108: {
        'show_video_of_model(agent, "MountainCarContinuous-v0")': 'Записывает видео эпизода `MountainCarContinuous-v0` через `show_video_of_model`: функция загружает `checkpoint.pth`, который к этому моменту сохранён в ячейке 104 после 5 итераций `cem`, а не содержит случайные «необученные» веса.',
        'agent = Agent(env).to(device)': 'Создаёт новый экземпляр `Agent(env)` и переносит его на `device`.',
        'clear_output()': 'Очищает текст предыдущих выводов (`clear_output()`); сам HTML-объект видео выводится в ячейке 109.',
    },
    109: {
        'show_video("MountainCarContinuous-v0")': 'Показывает видео `video/MountainCarContinuous-v0.mp4` через `show_video`; сохранённый вывод — HTML-объект.',
        'print("Необученная модель:")': 'Печатает подпись `Необученная модель:`; фактически показывается видео с checkpoint после 5 итераций CEM, поэтому подпись условна и не соответствует коду.',
        'clear_output()': 'Очищает предыдущий вывод ячейки.',
    },
    111: {
        '!wget -qN https://edunet.kea.su/repo/EduNet-content/dev-2.4/L15/weights/checkpoint.pth': 'Shell-команда `wget -qN` скачивает предобученный авторами `checkpoint.pth` по URL курса (перезаписывая локальный, если серверная версия новее); `-q` — тихо, `-N` — не скачивать, если локальный файл не старше. По markdown-ячейке 110 веса обучены 500 эпизодов.',
    },
    112: {
        'show_video_of_model(agent, "MountainCarContinuous-v0")': 'Вызывает `show_video_of_model` для `MountainCarContinuous-v0`: загружает уже скачанный предобученный `checkpoint.pth` и записывает mp4.',
        'agent = Agent(env).to(device)': 'Создаёт новый экземпляр `Agent(env).to(device)`.',
        'clear_output()': 'Очищает текст предыдущего вывода (`clear_output()`).',
    },
    113: {
        'show_video("MountainCarContinuous-v0")': 'Показывает записанное видео через `show_video`; сохранённый вывод — HTML-объект.',
        'print("Обученная модель:")': 'Печатает подпись `Обученная модель:` перед видео с предобученными весами.',
        'clear_output()': 'Очищает предыдущий вывод ячейки.',
    },
    149: {
        '!wget -q https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L15/setup_colab.sh -O- | bash': 'Shell-команда скачивает `setup_colab.sh` и сразу передаёт его в `bash` (`wget ... -O- | bash`), то есть выполняет внешний скрипт настройки; комментарий ссылается на Practical_RL.',
        '!wget -q https://edunet.kea.su/repo/EduNet-web_dependencies/dev-2.4/L15/mdp.py': 'Shell-команда скачивает файл `mdp.py` в текущий каталог, чтобы ниже работал импорт `from mdp import MDP`.',
        'from IPython.display import clear_output': 'Импортирует `clear_output` из IPython для очистки вывода после настройки.',
        '!touch .setup_complete': 'Shell-команда `touch .setup_complete` создаёт пустой маркерный файл завершения настройки.',
        'clear_output()': 'Очищает вывод предыдущих ячеек (`clear_output()`).',
    },
    150: {
        'print("next_state = %s, reward = %s, done = %s" % (next_state, reward, done))': 'Печатает результат шага в формате `%s`: `next_state = s1, reward = -2, done = False`.',
        'mdp = MDP(transition_probs, rewards, initial_state="s0")': 'Создаёт объект `MDP(transition_probs, rewards, initial_state="s0")` с начальным состоянием `s0`; ключевой аргумент `initial_state` получает строку `"s0"`.',
        'next_state, reward, done, info = mdp.step("a0")': 'Делает шаг `mdp.step("a0")` из `s0`; MDP использует старый gym-подобный интерфейс и возвращает 4 значения `(next_state, reward, done, info)`. Первые три, как в сохранённом выводе, — `s1`, `-2`, `False`; `info` сохраняется в переменную `info`, но не печатается.',
        '"a1": {"s2": 0.6, "s4": 0.2, "s3": 0.2},': 'В `s1` действие `a1` ведёт в `s2` с вероятностью 0.6, в `s4` — 0.2, в `s3` — 0.2; сумма вероятностей равна 1.0.',
        '"s2": {"a0": {"s4": 0.2, "s3": 0.8}},': 'Из `s2` действие `a0` ведёт в `s4` с вероятностью 0.2 и в `s3` с вероятностью 0.8.',
        'print("initial state =", mdp.reset())': 'Сбрасывает MDP и печатает начальное состояние `mdp.reset()`; сохранённый вывод — `initial state = s0`.',
        '"a1": {"s2": -4, "s4": 0, "s3": 10},': 'Награды для `s1, a1`: переход в `s2` даёт `-4`, в `s4` — `0`, в `s3` — `10`.',
        '"s2": {"a0": {"s4": 0, "s3": 10}},': 'Награды для `s2, a0`: переход в `s4` даёт `0`, в `s3` — `10`.',
        '"a2": {"s2": 0.1, "s3": 0.9},': 'В `s1` действие `a2` ведёт в `s2` с вероятностью 0.1 и в `s3` с вероятностью 0.9; сумма 1.0.',
        '"a2": {"s2": -4, "s3": 10},': 'Награды для `s1, a2`: переход в `s2` даёт `-4`, в `s3` — `10`.',
        '"s0": {"a0": {"s1": -2}},': 'Награда перехода `s0, a0 -> s1` равна `-2`.',
        '"s0": {"a0": {"s1": 1}},': 'Из состояния `s0` действие `a0` детерминированно (вероятность 1) ведёт в `s1`.',
        '"s3": {"a0": {"s4": 1}},': 'Из `s3` действие `a0` с вероятностью 1 ведёт в `s4`.',
        '"s4": {"a0": {"s4": 1}},': 'Из `s4` действие `a0` с вероятностью 1 остаётся в `s4` (самопетля); `s4` — поглощающее состояние с нулевой наградой.',
        'transition_probs = {': 'Начинает словарь `transition_probs` вероятностей переходов: `state -> action -> {next_state: probability}`.',
        'from mdp import MDP': 'Импортирует класс `MDP` из скачанного модуля `mdp.py`.',
        '"a0": {"s4": 0},': 'Награда перехода `s1, a0 -> s4` равна `0`.',
        '"a0": {"s4": 1},': 'В `s1` действие `a0` с вероятностью 1 ведёт в `s4`.',
        'rewards = {': "Начинает словарь `rewards` наград переходов `R(s, a, s')`.",
        '"s1": {': 'Открывает вложенный словарь состояния `s1` (в `transition_probs` — действия `a0/a1/a2`, в `rewards` — награды переходов).',
        '},': 'Закрывает вложенный словарь состояния `s1` (в `transition_probs` — действия, в `rewards` — награды).',
        '}': 'Закрывает верхнеуровневый словарь (`transition_probs` или `rewards`).',
    },
    151: {
        'print("mdp.get_reward(\'s1\', \'a0\', \'s0\') = ", mdp.get_reward("s1", "a0", "s0"))': 'Печатает `mdp.get_reward("s1", "a0", "s0")`. Пары `s1 --a0--> s0` в модели нет (на деле `s1,a0` ведёт в `s4`), поэтому `get_reward` возвращает значение по умолчанию `0.0`, а не ошибку — это демонстрация поведения метода.',
        'print("mdp.get_next_states(\'s1\', \'a0\') = ", mdp.get_next_states("s1", "a0"))': 'Печатает `mdp.get_next_states("s1", "a0")` — словарь `{\'s4\': 1}` (переход детерминированный).',
        'print("mdp.get_possible_actions(\'s1\') = ", mdp.get_possible_actions("s1"))': 'Печатает `mdp.get_possible_actions("s1")` — доступные действия в `s1`: `(\'a0\', \'a1\', \'a2\')`.',
        'print("mdp.get_all_states =", mdp.get_all_states())': "Печатает `mdp.get_all_states()` — кортеж всех состояний `('s0', 's1', 's2', 's3', 's4')`.",
        '"mdp.get_transition_prob(\'s1\', \'a1\', \'s2\') = ",': "Строка-подпись `mdp.get_transition_prob('s1', 'a1', 's2') = `.",
        'mdp.get_transition_prob("s1", "a1", "s2"),': 'Второй аргумент `print` — `mdp.get_transition_prob("s1", "a1", "s2")`, вероятность перехода равна `0.6`.',
        'clear_output()': 'Очищает вывод предыдущих ячеек.',
        'print(': 'Начинает многострочный вызов `print(...)`.',
        ')': 'Закрывает многострочный `print(...)`.',
    },
    152: {
        'from IPython.display import display_jpeg': 'Импортирует `display_jpeg` из IPython для вывода JPEG-изображения.',
        'display_jpeg(MDP.plot_graph(mdp))': 'Вызывает `MDP.plot_graph(mdp)` и выводит граф MDP как JPEG; сохранённый вывод — изображение `image/jpeg`.',
        'import mdp as MDP': 'Импортирует модуль `mdp` под именем `MDP` (нужен для функции `plot_graph`).',
    },
    202: {
        'mdp.get_reward(state, action, next_state) + gamma * state_values[next_state]': 'Внутри скобок — `get_reward(state, action, next_state) + gamma * state_values[next_state]`: награда перехода плюс дисконтированная ценность следующего состояния.',
        'def get_action_value(mdp, state_values, state, action, gamma):': "Определяет функцию `get_action_value(mdp, state_values, state, action, gamma)`, вычисляющую Q-функцию по формуле `Q(s,a) = Σ_s' P(s'|s,a) * [R(s,a,s') + gamma * V(s')]`.",
        'next_states = mdp.get_next_states(state, action)': 'Получает `next_states = mdp.get_next_states(state, action)` — словарь `{следующее состояние: вероятность}` для пары `(state, action)`.',
        'state_values : dictionary of { state_i : V_i }': 'Docstring: `state_values : dictionary of { state_i : V_i }` — словарь оценок ценности состояний V.',
        'for next_state in next_states.keys():': 'Перебирает все возможные следующие состояния `next_state` в `next_states.keys()`.',
        'Computes Q(s,a) as in formula above': 'Docstring: `Computes Q(s,a) as in formula above` — вычисляет Q(s,a) по формуле выше.',
        'state: string id of current state': 'Docstring: `state: string id of current state` — строковый идентификатор текущего состояния.',
        'gamma: float discount coeff': 'Docstring: `gamma: float discount coeff` — коэффициент дисконтирования gamma.',
        'p = next_states[next_state]': 'Берёт вероятность `p = next_states[next_state]` (альтернативный способ из комментария — `mdp.get_transition_prob(state, action, next_state)`).',
        'mdp : MDP object': 'Docstring: `mdp : MDP object` — параметр `mdp` является объектом MDP.',
        'clear_output()': 'Очищает вывод предыдущих ячеек (`clear_output()`).',
        'Q += p * (': 'Начинает добавлять взвешенный по вероятности вклад `p * (...)`.',
        'return Q': 'Возвращает вычисленное значение `Q(s, a)`.',
        'Q = 0.0': 'Инициализирует аккумулятор `Q = 0.0`.',
        '"""': 'Границы docstring функции (`"""`): открывающая/закрывающая строка; docstring документирует расчёт Q(s,a) и не выполняется как код.',
        ')': 'Закрывает скобки и завершает добавление в `Q`.',
    },
    204: {
        '"""Computes next V(s) as in formula above. Please do not change state_values in process."""': 'Docstring: вычисляет новое V(s), как в формуле выше, и просит не изменять `state_values` в процессе (синхронное обновление по старому словарю).',
        'def get_new_state_value(mdp, state_values, state, gamma):': 'Определяет функцию `get_new_state_value(mdp, state_values, state, gamma)` — новое значение V(s) по уравнению оптимальности Беллмана `V_new(s) = max_a Q(s,a)`.',
        'q = get_action_value(mdp, state_values, state, a, gamma)': 'Вычисляет `q = get_action_value(mdp, state_values, state, a, gamma)` по старому словарю `state_values`.',
        'actions = mdp.get_possible_actions(state)': 'Получает список допустимых действий `actions = mdp.get_possible_actions(state)`.',
        'if mdp.is_terminal(state):': 'Проверяет терминальность состояния через `mdp.is_terminal(state)`.',
        'q_max = float("-inf")': 'Инициализирует максимум `q_max = float("-inf")` (минус бесконечность).',
        'q_max = max(q_max, q)': 'Обновляет максимум `q_max = max(q_max, q)`.',
        'return 0  # Game over': 'Для терминального состояния возвращает `0` — будущая ценность после конца эпизода равна нулю.',
        'for a in actions:': 'Перебирает действия `a` в `actions`.',
        'return q_max': 'Возвращает `q_max` — максимальное Q по действиям, то есть новое V(s).',
    },
    206: {
        'display_jpeg(MDP.plot_graph_with_state_values(mdp, state_values))': 'Показывает граф MDP с начальными нулевыми значениями V через `MDP.plot_graph_with_state_values`; сохранённый вывод — JPEG.',
        'num_iter = 100  # maximum iterations, excluding initialization': 'Задаёт максимум итераций value iteration `num_iter = 100` (не считая начальной инициализации).',
        'state_values = {s: 0 for s in mdp.get_all_states()}': 'Инициализирует `state_values = {s: 0 ...}` — нулевые V(s) для всех пяти состояний `mdp.get_all_states()`.',
        'gamma = 0.9  # discount for MDP': 'Задаёт коэффициент дисконтирования `gamma = 0.9` для MDP.',
        'min_difference = 0.001': 'Задаёт порог остановки `min_difference = 0.001`: если максимальное изменение V меньше порога, итерации прекращаются.',
    },
    208: {
        'diff = max(abs(new_state_values[s] - state_values[s]) for s in mdp.get_all_states())': 'Считает норму изменения `diff = max_s |V_new(s) - V_old(s)|` по всем состояниям.',
        'print("   ".join("V(%s) = %.3f" % (s, v) for s, v in state_values.items()))': 'Допечатывает значения `V(s)` из текущего (старого) словаря `state_values` с тремя знаками `%.3f`; поэтому в строке `iter i` показаны значения предыдущей итерации, ещё до присваивания `state_values = new_state_values`.',
        'new_state_values[s] = get_new_state_value(mdp, state_values, s, gamma)': 'Вычисляет `new_state_values[s] = get_new_state_value(mdp, state_values, s, gamma)` по старому словарю (синхронное обновление).',
        'print("iter %4i   |   diff: %6.5f   |   " % (i, diff), end="")': 'Печатает номер итерации `i` и `diff` в форматах `%4i` и `%6.5f` без перевода строки (`end=""`).',
        'state_values = new_state_values': 'Заменяет `state_values` на новые значения `new_state_values`.',
        'for s in state_values.keys():': 'Перебирает все состояния `s` из ключей текущего `state_values`.',
        'for i in range(num_iter):': 'Запускает цикл value iteration до `num_iter = 100` итераций (индекс `i` от 0).',
        'if diff < min_difference:': 'Проверяет условие сходимости `diff < min_difference` (строго меньше 0.001).',
        'new_state_values = {}': 'Создаёт пустой словарь `new_state_values` для синхронно вычисленных новых значений V.',
        'print("Terminated")': 'Печатает `Terminated` при достижении сходимости.',
        'clear_output()': 'Очищает предыдущий вывод ячейки (`clear_output()`).',
        'break': 'Прерывает цикл value iteration.',
    },
    209: {
        'display_jpeg(MDP.plot_graph_with_state_values(mdp, state_values))': 'Показывает граф MDP с финальными значениями `state_values` после остановки value iteration.',
    },
    211: {
        'def get_optimal_action(mdp, state_values, state, gamma=0.9):': 'Определяет функцию `get_optimal_action(mdp, state_values, state, gamma=0.9)` — жадное оптимальное действие по V-функции.',
        'q = get_action_value(mdp, state_values, state, a, gamma)': 'Считает `q = get_action_value(mdp, state_values, state, a, gamma)`.',
        '"""Finds optimal action using formula above."""': 'Docstring: `Finds optimal action using formula above.` — находит действие, максимизирующее Q(s,a).',
        'actions = mdp.get_possible_actions(state)': 'Получает список действий `actions = mdp.get_possible_actions(state)`.',
        'if mdp.is_terminal(state):': 'Проверяет терминальность состояния `mdp.is_terminal(state)`.',
        'q_max = float("-inf")': 'Инициализирует максимум `q_max = float("-inf")`.',
        'best_action = None': 'Инициализирует `best_action = None`.',
        'return best_action': 'Возвращает лучшее действие `best_action`.',
        'for a in actions:': 'Перебирает действия `a` в `actions`.',
        'best_action = a': 'Запоминает лучшее действие `best_action = a`.',
        'clear_output()': 'Очищает вывод предыдущих ячеек (`clear_output()`).',
        'if q > q_max:': 'Сравнивает `q` с текущим максимумом `if q > q_max:` (строгое `>`, поэтому при равенстве сохраняется более раннее действие).',
        'return None': 'Для терминального состояния возвращает `None` (действие не определено).',
        'q_max = q': 'Обновляет максимум `q_max = q`.',
    },
    212: {
        'MDP.plot_graph_optimal_strategy_and_state_values(': 'Вызывает `MDP.plot_graph_optimal_strategy_and_state_values(...)`: рисует граф с оптимальными действиями и значениями V.',
        'mdp, state_values, get_action_value': 'Передаёт аргументы: `mdp`, словарь `state_values` и функцию `get_action_value` для расчёта Q.',
        'display_jpeg(': 'Начинает вызов `display_jpeg(...)`.',
        ')': 'Закрывающая скобка вызова `plot_graph_optimal_strategy_and_state_values` или внешнего `display_jpeg`; новых действий не выполняет.',
    },
    213: {
        's, r, done, _ = mdp.step(get_optimal_action(mdp, state_values, s, gamma))': 'На каждом шаге выбирает `get_optimal_action(mdp, state_values, s, gamma)` (gamma=0.9 из ячейки 206) и делает шаг `mdp.step(...)`, получая `s, r, done, _`; `done` не используется, так как `s4` — поглощающее нетерминальное состояние с самопетлёй и нулевой наградой.',
        'print("average reward: ", np.mean(rewards))': 'Печатает среднее награды по 10 000 шагам; сохранённый вывод — `average reward:  0.0008`. Это среднее за 10 000 шагов (после перехода в поглощающее `s4` награда равна 0); суммарную награду по округлённому выводу не восстанавливаем.',
        'for _ in range(10000):': 'Запускает 10 000 шагов измерения (`for _ in range(10000)`).',
        'import numpy as np': 'Импортирует NumPy для усреднения наград.',
        'rewards.append(r)': 'Добавляет полученную награду `r` в список `rewards`.',
        's = mdp.reset()': 'Сбрасывает MDP в начальное состояние `s0` (`s = mdp.reset()`).',
        'clear_output()': 'Очищает предыдущий вывод ячейки.',
        'rewards = []': 'Создаёт пустой список `rewards`.',
    },
    263: {
        '!pip install -q gymnasium': 'Shell-команда повторно устанавливает `gymnasium` в тихом режиме (`-q`); выполняется оболочкой Jupyter, а не Python.',
    },
    265: {
        'torch.backends.cudnn.deterministic = True': 'Включает детерминированные алгоритмы cuDNN `torch.backends.cudnn.deterministic = True` (ценой возможной скорости).',
        'torch.cuda.manual_seed(seed)': 'Фиксирует seed CUDA-генератора `torch.cuda.manual_seed(seed)` (безопасно вызывать и на CPU-сборке).',
        'def set_random_seed(seed):': 'Определяет функцию `set_random_seed(seed)` для фиксации seed во всех используемых генераторах.',
        'torch.manual_seed(seed)': 'Фиксирует seed PyTorch `torch.manual_seed(seed)` (CPU и CUDA-генераторы PyTorch).',
        'np.random.seed(seed)': 'Фиксирует seed глобального генератора NumPy `np.random.seed(seed)`.',
        'set_random_seed(42)': 'Вызывает `set_random_seed(42)`. Важно: это не фиксирует начальные состояния Gymnasium-среды, потому что в `train_dqn` используется `env.reset()` без `seed`; также не задаются `torch.use_deterministic_algorithms(True)` и `cudnn.benchmark=False`.',
        'import numpy as np': 'Импортирует NumPy под именем `np` для `np.random` и массивов.',
        'random.seed(seed)': 'Фиксирует seed стандартного `random.seed(seed)`.',
        'import random': 'Импортирует стандартный `random` — его seed и генератор используются в `random.sample` буфера replay.',
        'import torch': 'Импортирует PyTorch для нейросети DQN, seed и выбора устройства.',
    },
    267: {
        'def __init__(self, input_dim, output_dim):': 'Конструктор `QNet(input_dim, output_dim)`: `input_dim` — размерность наблюдения, `output_dim` — число действий.',
        'self.fc3 = nn.Linear(128, output_dim)': 'Выходной слой `fc3`: `128 -> output_dim` (для CartPole `128 -> 2`, 258 параметров); всего для CartPole 17 410 параметров.',
        'self.fc1 = nn.Linear(input_dim, 128)': 'Первый линейный слой `fc1`: `input_dim -> 128` (для CartPole `4 -> 128`, 640 параметров с учётом смещения).',
        'import torch.nn.functional as F': 'Импортирует `torch.nn.functional` под именем `F` для `relu`.',
        'self.fc2 = nn.Linear(128, 128)': 'Второй линейный слой `fc2`: `128 -> 128` (16 512 параметров).',
        'x = F.relu(self.fc1(x))': 'Применяет линейный слой `fc1` и ReLU: `x = F.relu(self.fc1(x))`.',
        'x = F.relu(self.fc2(x))': 'Применяет линейный слой `fc2` и ReLU: `x = F.relu(self.fc2(x))`.',
        'class QNet(nn.Module):': 'Объявляет класс `QNet(nn.Module)` — аппроксиматор Q-функции: полносвязная сеть из двух скрытых слоёв по 128 нейронов и выходного слоя.',
        'def forward(self, x):': 'Определяет прямой проход `forward(x)` сети Q.',
        'import torch.nn as nn': 'Импортирует `torch.nn` под именем `nn` для слоёв `Linear` и базового класса `Module`.',
        'return self.fc3(x)': 'Возвращает выход `self.fc3(x)` — Q-значения формы `(..., output_dim)`: для каждого действия это оценка ожидаемого дисконтированного возврата `Q(s,a)`, а не логиты классов и не вероятности; softmax к выходу не применяется. Для батча из 64 наблюдений форма `(64, 2)`.',
        'super().__init__()': 'Инициализирует базовый класс `nn.Module` через `super().__init__()`.',
    },
    269: {
        'torch.tensor(np.array(next_states), dtype=torch.float32, device=device),': 'Следующие состояния: `torch.tensor(np.array(next_states), dtype=torch.float32, device=device)` формы `(batch_size, 4)`.',
        'torch.tensor(np.array(states), dtype=torch.float32, device=device),': 'Состояния: `torch.tensor(np.array(states), dtype=torch.float32, device=device)` формы `(batch_size, 4)` типа `float32` на `device`.',
        'self.buffer.append((state, action, reward, next_state, done))': 'Добавляет кортеж `(state, action, reward, next_state, done)` в конец очереди; здесь `done` — флаг окончания rollout из `train_dqn` (`terminated or truncated`), а не отдельный признак терминальности: для `truncated` он равен `True`, хотя состояние не терминально.',
        'torch.tensor(rewards, dtype=torch.float32, device=device),': 'Награды: `torch.tensor(rewards, dtype=torch.float32, device=device)` формы `(batch_size,)`.',
        'torch.tensor(dones, dtype=torch.float32, device=device),': 'Маски завершения: `torch.tensor(dones, dtype=torch.float32, device=device)` формы `(batch_size,)`: `True` превращается в `1.0`, `False` — в `0.0`; сюда попадает объединённый `done = terminated or truncated`, поэтому в `update_model` множитель `(1 - dones)` обнуляет bootstrap и для обычного усечения по лимиту времени.',
        'def add(self, state, action, reward, next_state, done):': 'Определяет метод `add(state, action, reward, next_state, done)` для добавления одного перехода.',
        'torch.tensor(actions, dtype=torch.long, device=device),': 'Действия: `torch.tensor(actions, dtype=torch.long, device=device)` формы `(batch_size,)` типа `int64` — индексы для `gather`.',
        'states, actions, rewards, next_states, dones = zip(': 'Начинает распаковку `zip(*random.sample(...))`: `random.sample` выбирает `batch_size` переходов без возвращения, `zip(*...)` транспонирует список кортежей в пять кортежей полей.',
        '*random.sample(self.buffer, batch_size)': 'Аргумент `random.sample(self.buffer, batch_size)` — равномерная выборка без повторений из `deque` (использует `random`, засеянный в ячейке 265).',
        'self.buffer = deque(maxlen=capacity)': 'Создаёт `self.buffer = deque(maxlen=capacity)`: при переполнении автоматически вытесняются самые старые переходы (для DQN capacity=10000).',
        'def __init__(self, capacity):': 'Конструктор принимает `capacity` — максимальное число хранимых переходов.',
        'def sample(self, batch_size):': 'Определяет метод `sample(batch_size)` для случайной выборки мини-батча.',
        'from collections import deque': 'Импортирует `deque` — двустороннюю очередь для буфера с ограничением длины.',
        'return len(self.buffer)': 'Возвращает `len(self.buffer)` — число сохранённых переходов (используется в проверке `len(buffer) < batch_size`).',
        'class ReplayBuffer:': 'Объявляет класс `ReplayBuffer` — буфер воспроизведения опыта для DQN.',
        'def __len__(self):': 'Определяет метод `__len__` для получения текущего размера буфера.',
        'return (': 'Начинает возвращать кортеж из пяти тензоров батча.',
        ')': 'Закрывающая скобка вызова (`zip(...)` или `return (...)`); новых действий не выполняет.',
    },
    271: {
        'current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)': 'Считает `current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)`: из Q-значений батча `(64, 2)` выбираются значения для фактически выбранных действий, результат формы `(64,)`.',
        'states, actions, rewards, next_states, dones = buffer.sample(self.batch_size)': 'Берёт случайный мини-батч `states, actions, rewards, next_states, dones = buffer.sample(self.batch_size)` (64 перехода).',
        'self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)': 'Затухание ε: `self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)`; происходит только при реальном обновлении модели (после первых 64 переходов), не ниже `epsilon_min=0.01`.',
        'self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)': 'Создаёт оптимизатор `Adam(self.policy_net.parameters(), lr=lr)` только для параметров `policy_net`; `target_net` не обучается.',
        'self.target_net.load_state_dict(self.policy_net.state_dict())': 'Копирует веса `policy_net` в `target_net` через `load_state_dict(state_dict())`: при инициализации — начальные веса, а в `update_model` — периодическая жёсткая синхронизация каждые `target_update` шагов обучения.',
        'next_q = self.target_net(next_states).max(1)[0].detach()': 'Считает `next_q = target_net(next_states).max(1)[0].detach()`: максимум Q-цели по действиям для следующих состояний, форма `(64,)`; `detach()` исключает градиент через цель.',
        'self.policy_net = QNet(input_dim, output_dim).to(device)': 'Создаёт обучаемую сеть `policy_net = QNet(input_dim, output_dim)` и переносит её на `device`.',
        'self.target_net = QNet(input_dim, output_dim).to(device)': 'Создаёт целевую сеть `target_net = QNet(input_dim, output_dim)` на `device`.',
        'target_q = rewards + self.gamma * next_q * (1 - dones)': 'Формирует TD-цель `target_q = rewards + gamma * next_q * (1 - dones)`. `dones` — объединённый флаг `terminated or truncated` из `train_dqn`: для истинно терминального `terminated` обнуление bootstrap корректно (будущего возврата нет), а для обычного time-limit усечения `truncated` код тоже обнуляет добавку, хотя состояние не терминально и по семантике Gymnasium `truncated` не означает конца MDP; это упрощение ноутбука, сохранённое как есть.',
        'self.actions_taken: defaultdict = defaultdict(int)': 'Создаёт `self.actions_taken = defaultdict(int)` — словарь-счётчик выбранных действий со значением по умолчанию 0.',
        'self.q_values.append(q_values.mean().item())': 'Логирует `q_values.mean().item()` в `self.q_values`; запись происходит только в жадной ветке (не при случайном исследовании).',
        'action = np.random.randint(self.output_dim)': 'Случайное действие `np.random.randint(self.output_dim)` — равномерно из `{0, ..., output_dim-1}` (для CartPole 0 или 1).',
        'state, dtype=torch.float32, device=device': 'Параметры тензора: `dtype=torch.float32`, `device=device`.',
        'if self.steps % self.target_update == 0:': 'Проверяет `if self.steps % self.target_update == 0:` — каждые 10 шагов обучения.',
        'loss = F.mse_loss(current_q, target_q)': 'Считает функцию потерь `loss = F.mse_loss(current_q, target_q)` — среднее по батчу квадратов TD-ошибки `(target_q - current_q)^2`.',
        'self.steps_per_episode: List[int] = []': 'Создаёт список `self.steps_per_episode` для длительностей эпизодов (заполняется в `train_dqn`).',
        'from collections import defaultdict': 'Импортирует `defaultdict` из `collections` для счётчика выбранных действий.',
        'if np.random.rand() < self.epsilon:': 'Проверяет `np.random.rand() < self.epsilon`: с вероятностью ε выполняется случайное исследование.',
        'self.epsilon_decay = epsilon_decay': 'Сохраняет множитель затухания `epsilon_decay`.',
        'self.target_update = target_update': 'Сохраняет период синхронизации `target_update`.',
        'action = q_values.argmax().item()': 'Выбирает действие `q_values.argmax().item()` — индекс максимального Q, приведённый к Python `int`.',
        'if len(buffer) < self.batch_size:': 'Проверяет `if len(buffer) < self.batch_size:` — пока в буфере меньше 64 переходов, обучение не выполняется.',
        'q_values = self.policy_net(state)': 'Выполняет прямой проход `self.policy_net(state)` и получает Q-значения формы `(1, 2)` — оценки ожидаемого дисконтированного возврата для действий 0 и 1.',
        'def choose_action(self, state):': 'Определяет метод `choose_action(state)` — ε-жадный выбор действия.',
        'def update_model(self, buffer):': 'Определяет метод `update_model(buffer)` — один шаг обучения DQN по мини-батчу из replay-буфера.',
        'self.actions_taken[action] += 1': 'Увеличивает счётчик `self.actions_taken[action] += 1` для выбранного действия (для обеих ветвей — и случайной, и жадной).',
        'self.losses.append(loss.item())': 'Логирует скаляр `loss.item()` в `self.losses`.',
        'self.q_values: List[float] = []': 'Создаёт список `self.q_values` для логирования среднего Q на жадных шагах (используется для графика).',
        'self.epsilon_min = epsilon_min': 'Сохраняет минимальное значение `epsilon_min`.',
        'self.losses: List[float] = []': 'Создаёт список `self.losses` для логирования MSE-loss; аннотация `List[float]` в теле метода не вычисляется во время выполнения, поэтому отсутствие `from typing import List` не мешает запуску (но статическим анализаторам имя `List` неизвестно).',
        'self.batch_size = batch_size': 'Сохраняет размер батча `batch_size`.',
        'self.output_dim = output_dim': 'Сохраняет число действий `output_dim` для случайного выбора в `choose_action`.',
        'import torch.optim as optim': 'Импортирует `torch.optim` под именем `optim` для оптимизатора Adam.',
        'self.optimizer.zero_grad()': 'Обнуляет градиенты параметров `policy_net` вызовом `self.optimizer.zero_grad()`.',
        'self.epsilon = epsilon': 'Сохраняет текущее значение `epsilon` в `self.epsilon` (изменяется в `update_model`).',
        'self.optimizer.step()': 'Делает шаг оптимизатора `self.optimizer.step()` — обновляет веса `policy_net` (Adam).',
        'state = torch.tensor(': 'Начинает преобразование наблюдения `state` в тензор PyTorch.',
        'with torch.no_grad():': 'Включает контекст `torch.no_grad()` — градиенты при выборе действия не считаются.',
        'epsilon_decay=0.995,': '`epsilon_decay=0.995` — множитель экспоненциального уменьшения ε за один шаг обучения.',
        'self.gamma = gamma': 'Сохраняет гиперпараметр `gamma` в `self.gamma`.',
        'epsilon_min=0.01,': '`epsilon_min=0.01` — нижняя граница ε (1% случайных действий).',
        'target_update=10,': '`target_update=10` — период жёсткой синхронизации `target_net` в шагах обучения (вызовах `update_model`), а не в эпизодах.',
        'class DQNAgent:': 'Объявляет класс `DQNAgent` — агент Deep Q-learning с replay-буфером (внешним) и target network.',
        'loss.backward()': 'Выполняет обратное распространение `loss.backward()`: градиенты считаются по `policy_net`, `target_q` отсоединён через `.detach()`.',
        'self.steps += 1': 'Увеличивает счётчик шагов обучения `self.steps += 1`.',
        ').unsqueeze(0)': 'Добавляет ось батча `.unsqueeze(0)`: наблюдение формы `(4,)` превращается в `(1, 4)`.',
        'batch_size=64,': '`batch_size=64` — размер мини-батча из replay-буфера.',
        'self.steps = 0': 'Инициализирует счётчик шагов обучения `self.steps = 0` (увеличивается на каждом градиентном обновлении).',
        'def __init__(': 'Начинает сигнатуру конструктора `DQNAgent.__init__(...)`.',
        'return action': 'Возвращает выбранное действие как Python `int`.',
        'epsilon=1.0,': '`epsilon=1.0` — начальная вероятность случайного действия (100% исследование).',
        'gamma=0.99,': '`gamma=0.99` — коэффициент дисконтирования будущих наград.',
        'output_dim,': '`output_dim` — число дискретных действий (для CartPole 2).',
        'input_dim,': '`input_dim` — размерность наблюдения (для CartPole 4).',
        'lr=1e-3,': '`lr=1e-3` — скорость обучения оптимизатора Adam по умолчанию 0.001.',
        'return': 'Ранний выход `return`: до заполнения буфера сети не обновляются, ε не затухает и цели не синхронизируются.',
        'else:': 'Ветка `else` — жадный выбор по нейросети `policy_net`.',
        'self,': 'Параметр `self` — экземпляр агента.',
        '):': 'Закрывает сигнатуру конструктора.',
    },
    273: {
        'def train_dqn(env, agent, buffer, episodes, target_episode_length=300):': 'Определяет функцию `train_dqn(env, agent, buffer, episodes, target_episode_length=300)`: максимум `episodes` эпизодов, порог решения 300 по среднему за последние 10 эпизодов.',
        'f"Episode {episode+1}/{episodes}, Avg Reward: {avg_reward:.2f}"': 'Формирует строку `Episode {episode+1}/{episodes}, Avg Reward: {avg_reward:.2f}` с номером эпизода с 1 и средним с двумя знаками.',
        'next_state, reward, terminated, truncated, _ = env.step(action)': 'Делает шаг Gymnasium: `next_state, reward, terminated, truncated, _ = env.step(action)` — 5 значений: наблюдение, награда, `terminated`, `truncated`, `info` (info отбрасывается).',
        'buffer.add(state, action, reward, next_state, done)': 'Добавляет переход `(state, action, reward, next_state, done)` в replay-буфер.',
        'agent.steps_per_episode.append(steps_per_episode)': 'Добавляет длину эпизода в `agent.steps_per_episode` (используется для графика).',
        'avg_reward = np.mean(rewards_history[-10:])': 'Считает среднее по последним 10 эпизодам `avg_reward = np.mean(rewards_history[-10:])` (на ранних эпизодах — по всем имеющимся).',
        'print(f"Solved in {episode+1} episodes!")': 'Печатает `Solved in {episode+1} episodes!`; в сохранённом выводе этой версии — фактический номер эпизода остановки, и он же определяет длину `rewards_history`.',
        'if avg_reward >= target_episode_length:': 'Проверяет условие остановки `if avg_reward >= target_episode_length:` — средний возврат за последние 10 эпизодов достиг 300 (порог этого кода; максимум эпизода CartPole-v1 — 500 шагов).',
        'rewards_history.append(total_reward)': 'Добавляет суммарную награду эпизода в `rewards_history`.',
        'action = agent.choose_action(state)': 'Выбирает действие `action = agent.choose_action(state)` по ε-жадной стратегии.',
        'done = terminated or truncated': '`done = terminated or truncated` — условие окончания rollout: эпизод останавливается и при истинном завершении (падение/выход за границы, `terminated`), и по лимиту 500 шагов CartPole-v1 (`truncated`). Для сбора опыта это правильно, но в буфер сохраняется то же объединённое `done`, поэтому `update_model` обнуляет bootstrap и при обычном усечении `truncated`, когда состояние не терминально (будущая ценность отбрасывается); фактическое поведение ноутбука сохранено.',
        'from tqdm.notebook import tqdm': 'Импортирует `tqdm` для ноутбука, чтобы показывать прогресс-бар обучения.',
        'pbar = tqdm(range(episodes))': 'Создаёт прогресс-бар `pbar = tqdm(range(episodes))` (для вызова 500 — 0..499).',
        'agent.update_model(buffer)': 'Вызывает `agent.update_model(buffer)`: при размере буфера ≥64 выполняется один шаг обучения DQN; до этого вызов сразу выходит.',
        'return rewards_history': 'Возвращает список `rewards_history` — награды по эпизодам; длина равна числу фактически пройденных эпизодов, а не максимуму 500.',
        'state, _ = env.reset()': 'Сбрасывает Gymnasium-среду: `state, _ = env.reset()` — кортеж `(obs, info)`, info отбрасывается; `seed` не передаётся, поэтому начальное состояние случайно.',
        'steps_per_episode += 1': 'Увеличивает счётчик шагов эпизода `steps_per_episode += 1`.',
        'total_reward += reward': 'Добавляет награду шага к суммарной награде эпизода `total_reward += reward` (в CartPole награда +1 за каждый шаг).',
        'pbar.set_description(': 'Начинает обновление описания прогресс-бара `pbar.set_description(...)`.',
        'steps_per_episode = 0': 'Обнуляет счётчик шагов эпизода `steps_per_episode = 0`.',
        'for episode in pbar:': 'Цикл по эпизодам `for episode in pbar:`; `episode` — индекс с 0.',
        'rewards_history = []': 'Создаёт список `rewards_history` для суммарных наград по эпизодам.',
        'state = next_state': 'Переходит к следующему наблюдению `state = next_state`.',
        'total_reward = 0': 'Обнуляет суммарную награду эпизода `total_reward = 0`.',
        'while not done:': 'Цикл шагов `while not done:` — пока эпизод не завершён (терминально или усечён).',
        'done = False': 'Инициализирует флаг завершения эпизода `done = False`.',
        'break': 'Досрочно прерывает цикл обучения `break`.',
        ')': 'Закрывает вызов `set_description(...)`.',
    },
    275: {
        'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")': 'Заново выбирает `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` (на одной GPU это `cuda`, иначе `cpu`).',
        'rewards = train_dqn(env, agent, buffer, episodes=500)': 'Запускает обучение `rewards = train_dqn(env, agent, buffer, episodes=500)`: максимум 500 эпизодов; в сохранённом выводе этой версии — фактический номер эпизода досрочной остановки по среднему ≥300.',
        'input_dim = env.observation_space.shape[0]': '`input_dim = env.observation_space.shape[0]` — размерность наблюдения равна 4.',
        'output_dim = env.action_space.n': '`output_dim = env.action_space.n` — число действий равно 2.',
        'env = gym.make("CartPole-v1")': 'Создаёт среду `CartPole-v1`: наблюдение из 4 чисел `(x, x_dot, theta, theta_dot)`, действия `Discrete(2)` (толкать влево/вправо), лимит эпизода 500 шагов (усечение).',
        'buffer = ReplayBuffer(10000)': 'Создаёт `buffer = ReplayBuffer(10000)` — буфер опыта ёмкостью 10 000 переходов.',
        'env.action_space.seed(42)': 'Задаёт seed только для `env.action_space.seed(42)`; этот генератор не используется при выборе действий агентом (действия даёт `DQNAgent`), а начальные состояния `env.reset()` не фиксируются.',
        'import gymnasium as gym': 'Импортирует `gymnasium` под именем `gym` для среды CartPole-v1.',
        'output_dim=output_dim,': '`output_dim=output_dim` — 2 выхода сети Q.',
        'epsilon_decay=0.995,': '`epsilon_decay=0.995` — множитель затухания ε; остальные параметры ε (`epsilon=1.0`, `epsilon_min=0.01`) берутся по умолчанию.',
        'input_dim=input_dim,': '`input_dim=input_dim` — 4 входа сети Q.',
        'agent = DQNAgent(': 'Создаёт `DQNAgent(...)` с параметрами ниже.',
        'target_update=10,': '`target_update=10` — синхронизация `target_net` каждые 10 шагов обучения.',
        'batch_size=64,': '`batch_size=64` — размер мини-батча 64.',
        'env.close()': 'Закрывает среду `env.close()` после обучения.',
        'gamma=0.99,': '`gamma=0.99` — дисконт будущих наград 0.99.',
        'lr=1e-3,': '`lr=1e-3` — скорость обучения Adam 0.001.',
        ')': 'Закрывает вызов конструктора `DQNAgent(...)`.',
    },
    277: {
        'plt.bar(list(agent.actions_taken.keys()), list(agent.actions_taken.values()))': 'Строит столбцы частот действий `plt.bar(list(agent.actions_taken.keys()), list(agent.actions_taken.values()))` (действия 0 и 1, счётчики из `choose_action`).',
        'return np.convolve(values, np.ones(window) / window, "valid")': 'Возвращает `np.convolve(values, np.ones(window) / window, "valid")`: при `len(values) >= window` свёртка с равномерным окном даёт скользящее среднее, режим `"valid"` — длину `len(values) - window + 1`. Если ряд короче окна, NumPy не падает: аргументы меняются местами, и возвращается `window - len(values) + 1` элементов, не являющихся скользящим средним исходного ряда; в ноутбуке ряды длиннее окон.',
        'plt.plot(moving_average(agent.steps_per_episode, window=10))': 'Строит сглаженную (окно 10) длину эпизодов `agent.steps_per_episode`; по оси X — индекс сглаженного значения (эпизоды 10..).',
        'plt.title("Average Q Value over Training Steps (smoothed)")': 'Заголовок `Average Q Value over Training Steps (smoothed)`.',
        'plt.plot(moving_average(agent.q_values, window=100))': 'Строит сглаженное (окно 100) среднее Q `agent.q_values`; `q_values` записываются только на жадных шагах, поэтому фактически по X отложен индекс жадного выбора, а не номер шага обучения.',
        'plt.plot(moving_average(agent.losses, window=10))': 'Строит сглаженный (окно 10) `agent.losses` — MSE-loss по шагам обучения (длина `len(losses)-9`).',
        'plt.title("Loss over Training Steps (smoothed)")': 'Заголовок `Loss over Training Steps (smoothed)`.',
        'plt.title("Steps per Episode (smoothed)")': 'Заголовок `Steps per Episode (smoothed)`.',
        'from IPython.display import clear_output': 'Импортирует `clear_output` из IPython для очистки промежуточного вывода.',
        'def moving_average(values, window):': 'Определяет функцию `moving_average(values, window)` — скользящее среднее по окну `window`.',
        'import matplotlib.pyplot as plt': 'Импортирует `matplotlib.pyplot` для построения четырёх графиков обучения.',
        'plt.title("Action Frequency")': 'Заголовок `Action Frequency`.',
        'plt.xlabel("Training Steps")': 'Подпись оси X `Training Steps` (используется для графиков loss и Q-значений; у Q-графика ось фактически считается по жадным шагам).',
        'plt.ylabel("Episode Length")': 'Подпись оси Y `Episode Length` — число шагов в эпизоде.',
        'plt.figure(figsize=(16, 9))': 'Создаёт фигуру `plt.figure(figsize=(16, 9))` размером 1600×900 px.',
        'plt.ylabel("Frequency")': 'Подпись оси Y `Frequency`.',
        'plt.xlabel("Episode")': 'Подпись оси X `Episode` для графика длины эпизодов.',
        'plt.ylabel("Q Value")': 'Подпись оси Y `Q Value`.',
        'plt.subplot(2, 2, 1)': 'Выбирает подграфик `plt.subplot(2, 2, 1)` — верхний-левый.',
        'plt.subplot(2, 2, 2)': 'Выбирает подграфик `plt.subplot(2, 2, 2)` — верхний-правый.',
        'plt.subplot(2, 2, 3)': 'Выбирает подграфик `plt.subplot(2, 2, 3)` — нижний-левый (нумерация по строкам: 1 верх-лево, 2 верх-право, 3 низ-лево, 4 низ-право).',
        'plt.subplot(2, 2, 4)': 'Выбирает подграфик `plt.subplot(2, 2, 4)` — нижний-правый.',
        'plt.xlabel("Action")': 'Подпись оси X `Action`.',
        'plt.tight_layout()': 'Автоматически подбирает отступы `plt.tight_layout()`.',
        'plt.ylabel("Loss")': 'Подпись оси Y `Loss`.',
        'clear_output()': 'Очищает предыдущий вывод ячейки (`clear_output()`).',
        'plt.show()': 'Показывает фигуру `plt.show()`; сохранённый вывод — `<Figure size 1600x900 with 4 Axes>`.',
    },
    279: {
        'from IPython.display import clear_output': 'Импортирует `clear_output` из IPython для очистки вывода после записи видео; в опубликованной версии ноутбука явный импорт перенесён в эту ячейку (в локальной версии он находится в ячейках 69 и 277).',
        'action = agent.choose_action(torch.tensor(state).to(device))': 'Выбирает действие `agent.choose_action(torch.tensor(state).to(device))`; `state` уже имеет форму `(1, 4)`, а `choose_action` внутри делает `torch.tensor(state)` (копирование уже тензора, возможно предупреждение) и добавляет ещё одну ось `unsqueeze(0)`, получая `(1, 1, 4)` — `Linear` и `argmax` это допускают, но форма отличается от обучающей; ε уже около 0.01, поэтому возможны редкие случайные действия.',
        'clip.write_videofile("cartpole_dqn.mp4", codec="libx264")': 'Записывает видео `cartpole_dqn.mp4` с кодеком `libx264` (в текущий каталог; в Colab — `/content`).',
        'env = gym.make("CartPole-v1", render_mode="rgb_array")': 'Создаёт среду `CartPole-v1` с `render_mode="rgb_array"`, чтобы `env.render()` возвращал RGB-массив кадра.',
        'next_state, reward, done, _, _ = env.step(action)': 'Делает шаг `next_state, reward, done, _, _ = env.step(action)`: Gymnasium возвращает 5 значений, но третье (`terminated`) записывается в `done`, а `truncated` отбрасывается; `if done: break` ниже реагирует только на `terminated` и не прерывает цикл при одном лишь усечении по 500 шагам (если `terminated` не наступит, условие `or len(frames) < 600` при `done=False` тоже остаётся истинным).',
        'state = np.reshape(next_state, [1, state_size])': 'Переводит следующее наблюдение к форме `(1, 4)`: `state = np.reshape(next_state, [1, state_size])`.',
        'from moviepy.editor import ImageSequenceClip': 'Импортирует `ImageSequenceClip` из `moviepy.editor` (API MoviePy 1.x; в MoviePy 2.x путь импорта другой) для сборки видео из кадров.',
        'state_size = env.observation_space.shape[0]': '`state_size = env.observation_space.shape[0]` — размер наблюдения 4.',
        'state = np.reshape(state, [1, state_size])': 'Приводит состояние к форме `(1, 4)` через `np.reshape(state, [1, state_size])`.',
        'clip = ImageSequenceClip(frames, fps=30)': 'Создаёт клип `ImageSequenceClip(frames, fps=30)` из кадров с частотой 30 кадров/с.',
        'while (not done) or len(frames) < 600:': 'Условие `while (not done) or len(frames) < 600:`. В `done` из присваивания `next_state, reward, done, _, _ = env.step(action)` попадает только `terminated` (см. ниже), поэтому `break` при `done` завершает цикл только по истинному завершению; при `done=False` выражение `not done` истинно независимо от `len(frames) < 600`, так что ограничение в 600 кадров запись не продлевает.',
        'frames.append(env.render())': 'Добавляет `env.render()` — RGB-кадр текущего состояния — в `frames` до выполнения шага.',
        'state = env.reset()[0]': 'Сбрасывает среду и берёт только наблюдение `env.reset()[0]` из пары `(obs, info)` Gymnasium.',
        'clear_output()': 'Очищает вывод ячейки после записи видео (`clear_output()`).',
        'done = False': 'Инициализирует флаг `done = False`.',
        'env.close()': 'Закрывает среду `env.close()`.',
        'frames = []': 'Создаёт пустой список `frames` для кадров видео.',
        'if done:': 'Проверяет `if done:` — сработала ли переменная `done` (фактически `terminated`).',
        'break': 'Прерывает цикл `break` при `done`.',
    },
    280: {
        '<source src="data:video/mp4;base64,{0}" type="video/mp4" />': 'Источник видео `<source src="data:video/mp4;base64,{0}" type="video/mp4" />`.',
        'video = io.open("/content/cartpole_dqn.mp4", "r+b").read()': 'Читает видео `io.open("/content/cartpole_dqn.mp4", "r+b").read()` по жёстко заданному пути Colab `/content/...`; в другой среде файл может отсутствовать (в ячейке 279 запись идёт в относительный `cartpole_dqn.mp4`).',
        'print(f"CartPole {len(frames)} episodes DQN:")': 'Печатает `CartPole {len(frames)} episodes DQN:`; фактически `len(frames)` — число кадров, а не эпизодов, поэтому подпись `episodes` неточна.',
        'loop controls style="height: 400px;">': 'Продолжение тега: `loop controls style="height: 400px;">`.',
        'data="""<video alt="test" autoplay': 'Первая строка HTML-строки: `<video alt="test" autoplay` (тег не закрыт).',
        'encoded = base64.b64encode(video)': 'Кодирует байты видео в Base64: `encoded = base64.b64encode(video)`.',
        'from IPython.display import HTML': 'Импортирует класс `HTML` из IPython.',
        'from IPython import display': 'Импортирует модуль `display` из IPython для вывода HTML.',
        'encoded.decode("ascii")': 'Преобразует Base64-байты в ASCII-строку `encoded.decode("ascii")` для аргумента `{0}`.',
        '</video>""".format(': 'Закрывает тег `</video>` и вызывает `.format(` для подстановки Base64.',
        'display.display(': 'Начинает вывод объекта через `display.display(...)`.',
        'clear_output()': 'Очищает предыдущий вывод ячейки.',
        'import base64': 'Импортирует `base64` для кодирования видео в Base64.',
        'import io': 'Импортирует `io` для чтения mp4-файла.',
        'HTML(': 'Создаёт IPython-объект `HTML(...)`.',
        ')': 'Закрывающая скобка вызова (`format`, `HTML` или `display.display`); сама по себе новых действий не выполняет.',
    },
}

# В markdown-ячейках L15 fenced-блоков нет (ни с меткой python, ни без метки).
MARKDOWN_EXPLANATIONS = {}


def _markdown_fenced_blocks():
    """Python- или неразмеченные fenced-блоки markdown-ячеек L15 (в L15 их нет)."""
    from .app import notebook, text
    from .markdown_code import block_id, fenced_blocks

    result = []
    for j, cell in enumerate(notebook(INDEX)):
        if cell["cell_type"] != "markdown":
            continue
        for block in fenced_blocks(text(cell)):
            if block.language in {"python", "py", "python3"} or not block.language:
                result.append((block_id(j, block.index), j, block.index, block))
    return result


def _line_groups(code: str, curated: dict[str, str]) -> list[dict]:
    """Построчные группы для блока Markdown: каждая содержательная строка получает подсказку."""
    items = sorted(curated.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    groups = []
    for i, line in enumerate(code.splitlines()):
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        hint = next((text for prefix, text in items if value.startswith(prefix)), None)
        if hint is None:
            raise ValueError(f"Нет пояснения для строки {i + 1}: {line}")
        groups.append(dict(start=i, end=i, summary=hint, details={}))
    return groups


def _explain_markdown_block(key: str, code: str, curated: dict[str, str]) -> list[dict]:
    if key in MARKDOWN_EXPLANATIONS:
        return _line_groups(code, curated)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return explain_cell(code, curated, calls=CALLS, keywords=KEYWORDS)


def markdown_sources() -> dict[str, str]:
    """Исходный код fenced-блоков Markdown L15: id блока → текст без изменений."""
    return {key: block.code for key, _j, _index, block in _markdown_fenced_blocks()}


def markdown_explanations() -> dict[str, list[dict]]:
    """Построчные пояснения к блокам Markdown L15; код не исполняется."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return {
            key: _explain_markdown_block(key, block.code, MARKDOWN_EXPLANATIONS.get(key, {}))
            for key, _j, _index, block in _markdown_fenced_blocks()
        }


def markdown_blocks() -> dict[str, dict]:
    """Блоки Markdown с устойчивыми id, исходным кодом и пояснениями для API."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        result: dict[str, dict] = {}
        for key, j, index, block in _markdown_fenced_blocks():
            result[key] = {
                "id": key,
                "cell": j,
                "block": index,
                "language": block.language,
                "code": block.code,
                "explanations": _explain_markdown_block(
                    key, block.code, MARKDOWN_EXPLANATIONS.get(key, {})
                ),
            }
        return result


def sources() -> dict[int, str]:
    """Исходный код ячеек L15: индекс ячейки → текст без изменений."""
    from .app import notebook, text

    return {
        j: text(cell)
        for j, cell in enumerate(notebook(INDEX))
        if cell["cell_type"] == "code"
    }


def _cell_output_text(cell: dict) -> str:
    """Текстовые авторские выводы ячейки без исполнения кода."""
    parts = []
    for output in cell.get("outputs", []) or []:
        if output.get("output_type") == "stream":
            value = output.get("text", "")
        else:
            value = (output.get("data") or {}).get("text/plain", "")
        if isinstance(value, list):
            parts.append("".join(str(item) for item in value))
        elif isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


def _saved_output_context() -> dict[str, str | int]:
    """Значения из сохранённых выводов текущей версии ноутбука L15."""
    from .app import notebook

    cells = notebook(INDEX)
    context: dict[str, str | int] = {}
    if len(cells) > 62:
        text62 = _cell_output_text(cells[62])
        initial = re.search(r"The initial observation is (\[[^\]]+\])", text62)
        if initial:
            context["initial_obs"] = initial.group(1)
        new = re.search(r"The new observation is (\[[^\]]+\])", text62)
        if new:
            context["new_obs"] = new.group(1)
    if len(cells) > 275:
        solved = re.search(r"Solved in (\d+) episodes!", _cell_output_text(cells[275]))
        if solved:
            context["solved_episodes"] = int(solved.group(1))
    if len(cells) > 280:
        frames = re.search(r"CartPole (\d+) episodes DQN:", _cell_output_text(cells[280]))
        if frames:
            context["cartpole_frames"] = int(frames.group(1))
    return context


def _saved_output_details(context: dict[str, str | int]) -> dict[int, dict[str, str]]:
    """Дополнения к пояснениям с числами из выводов именно этого оригинала."""
    details: dict[int, dict[str, str]] = {}

    def add(cell: int, prefix: str, text: str) -> None:
        details.setdefault(cell, {})[prefix] = text

    if "new_obs" in context:
        add(
            62, 'print(f"The new observation is {new_obs}")',
            f'В сохранённом выводе этой версии ноутбука — `{context["new_obs"]}`: позиция и скорость немного изменились после шага.',
        )
    if "initial_obs" in context:
        add(
            62, 'obs, info = env.reset()',
            f'В сохранённом выводе этой версии ноутбука — `{context["initial_obs"]}` (позиция и нулевая скорость).',
        )
    solved = context.get("solved_episodes")
    if isinstance(solved, int):
        add(
            273, 'print(f"Solved in {episode+1} episodes!")',
            f'В сохранённом выводе — `Solved in {solved} episodes!`; номер эпизода остановки — {solved}, индекс — {solved - 1}.',
        )
        add(
            273, 'return rewards_history',
            f'В сохранённом запуске длина {solved}, а не 500, из-за досрочной остановки.',
        )
        add(
            275, 'rewards = train_dqn(env, agent, buffer, episodes=500)',
            f'Сохранённый stdout — `Solved in {solved} episodes!`; номер эпизода досрочной остановки по среднему ≥300 — {solved}.',
        )
    frames = context.get("cartpole_frames")
    if isinstance(frames, int):
        add(
            279, 'while (not done) or len(frames) < 600:',
            f'Число записанных кадров в этом запуске — {frames}.',
        )
        add(
            279, 'break',
            f'Число записанных кадров в этом запуске — {frames}.',
        )
        add(
            280, 'print(f"CartPole {len(frames)} episodes DQN:")',
            f'В сохранённом выводе — `CartPole {frames} episodes DQN:`; `len(frames)` — это число кадров, а не эпизодов, поэтому подпись `episodes` неточна.',
        )
    return details


def explanations() -> dict[int, list[dict]]:
    """Построчные пояснения ко всем ячейкам кода L15; код не выполняется."""
    details = _saved_output_details(_saved_output_context())
    result: dict[int, list[dict]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for j, source in sources().items():
            groups = explain_cell(source, EXPLANATIONS.get(j, {}), calls=CALLS, keywords=KEYWORDS)
            lines = source.splitlines()
            for prefix, note in details.get(j, {}).items():
                line = next((i for i, value in enumerate(lines) if value.strip().startswith(prefix)), None)
                if line is None:
                    continue
                group = next((item for item in groups if item["start"] <= line <= item["end"]), None)
                if group is not None:
                    group["details"].setdefault(line, []).append(note)
            result[j] = groups
    return result
