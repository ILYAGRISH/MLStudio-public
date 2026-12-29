import ast
import importlib
import re
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import l15_explanations, live
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


def output_text(cell):
    """Текстовые авторские выводы ячейки (без исполнения кода)."""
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


class L15ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend.app import notebook

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l15_explanations.sources()
            cls.explanations = l15_explanations.explanations()
        cls.cells = notebook(14)
        cls.published_variant = any(
            line.strip().startswith("from IPython.display import clear_output")
            for line in cls.sources[279].splitlines()
        )

    def line_index(self, cell, prefix, occurrence=0):
        hits = [
            i + 1
            for i, line in enumerate(self.sources[cell].splitlines())
            if line.strip().startswith(prefix)
        ]
        self.assertGreater(len(hits), occurrence, f"cell-{cell}: нет строки с префиксом {prefix!r}")
        return hits[occurrence]

    def texts_for_line(self, cell, line):
        group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def texts_for_prefix(self, cell, prefix, occurrence=0):
        return self.texts_for_line(cell, self.line_index(cell, prefix, occurrence) - 1)

    def assertLine(self, cell, line, needle, label):
        line -= 1
        texts = self.texts_for_line(cell, line)
        self.assertTrue(
            any(needle in text for text in texts),
            f"{label}: не найдено {needle!r} в {texts!r}",
        )

    def assertPrefix(self, cell, prefix, needle, label, occurrence=0):
        line = self.line_index(cell, prefix, occurrence)
        self.assertLine(cell, line, needle, label)

    def saved_text(self, cell):
        return output_text(self.cells[cell])

    def saved_solved_episodes(self):
        match = re.search(r"Solved in (\d+) episodes!", self.saved_text(275))
        self.assertIsNotNone(match, "в авторском выводе №275 нет строки Solved")
        return match.group(1)

    def saved_cartpole_frames(self):
        match = re.search(r"CartPole (\d+) episodes DQN:", self.saved_text(280))
        self.assertIsNotNone(match, "в авторском выводе №280 нет строки CartPole")
        return match.group(1)

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 52)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[14]["chapters"]
        self.assertEqual([chapter["start"] for chapter in chapters], [2, 4, 36, 90, 114, 214])
        self.assertEqual(
            [chapter["title"] for chapter in chapters],
            [
                "Обучение методом проб и ошибок",
                "Мотивация использования обучения с подкреплением",
                "Stateless environment in RL",
                "Метаэвристики в обучении с подкреплением",
                "Марковский процесс принятия решений (Markov decision process, MDP)",
                "Temporal difference (TD)-обучение (TD-learning)",
            ],
        )
        cells = notebook(14)
        self.assertEqual(len(cells), 282)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 52)
        self.assertEqual(sum(cell["cell_type"] == "markdown" for cell in cells), 230)
        bounds = [chapter["start"] for chapter in chapters] + [len(cells)]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [0, 1, 16, 13, 12, 10])
        meaningful = 0
        for cell, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[cell]
            self.assertTrue(groups, f"cell-{cell}: нет пояснений")
            covered = set()
            previous_end = -1
            for group in groups:
                self.assertTrue(group["summary"].strip(), f"cell-{cell}: пустое описание")
                self.assertLessEqual(0, group["start"], f"cell-{cell}: start")
                self.assertLessEqual(group["start"], group["end"], f"cell-{cell}: end")
                self.assertLess(group["end"], len(lines), f"cell-{cell}: выход за границы")
                self.assertGreater(group["start"], previous_end, f"cell-{cell}: пересечение групп")
                previous_end = group["end"]
                for line in group["details"]:
                    self.assertTrue(group["start"] <= line <= group["end"], f"cell-{cell}: детали вне группы")
                for text in group_texts(group):
                    self.assertEqual(text.count("`") % 2, 0, f"cell-{cell}: непарные backticks: {text}")
                covered.update(range(group["start"], group["end"] + 1))
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    meaningful += 1
                    self.assertIn(i, covered, f"cell-{cell}, строка {i + 1}: {line}")
        # Локальный оригинал: 758 строк/609 групп; публичная редакция: 745/596.
        self.assertEqual(meaningful, 745 if self.published_variant else 758)
        self.assertEqual(
            sum(len(groups) for groups in self.explanations.values()),
            596 if self.published_variant else 609,
        )

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l15_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l15_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 737)
        tree = ast.parse(Path(l15_explanations.__file__).read_text(encoding="utf-8"))
        found = False
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "EXPLANATIONS"
            ):
                found = True
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в EXPLANATIONS")
        self.assertTrue(found)
        inactive = []
        for cell, curated in l15_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            groups = self.explanations[cell]
            for prefix, hint in curated.items():
                matches = [
                    i
                    for i, line in enumerate(lines)
                    if line.strip().startswith(prefix) and not line.strip().startswith("#")
                ]
                if not matches:
                    inactive.append((cell, prefix))
                    continue
                bound = False
                for i in matches:
                    for group in groups:
                        if not group["start"] <= i <= group["end"]:
                            continue
                        if i == group["start"] and group["summary"] == hint:
                            bound = True
                        if hint in group["details"].get(i, []):
                            bound = True
                self.assertTrue(bound, f"cell-{cell}: подсказка не привязана: {prefix!r}")
        # Неактивны только подсказки к строкам clear_output, которых нет в этой редакции:
        # в локальной — новый импорт №279; в публичной — 14 удалённых строк clear_output.
        clear_output_hints = {
            (69, "from IPython.display import clear_output"), (69, "clear_output()"),
            (88, "clear_output()"), (101, "clear_output()"), (109, "clear_output()"),
            (113, "clear_output()"), (151, "clear_output()"), (202, "clear_output()"),
            (208, "clear_output()"), (211, "clear_output()"), (213, "clear_output()"),
            (277, "from IPython.display import clear_output"), (277, "clear_output()"),
            (280, "clear_output()"), (279, "from IPython.display import clear_output"),
        }
        self.assertTrue(set(inactive) <= clear_output_hints, f"неожиданные неактивные подсказки: {inactive}")
        if self.published_variant:
            self.assertNotIn((279, "from IPython.display import clear_output"), inactive)
            self.assertEqual(len(inactive), 14)
        else:
            self.assertEqual(set(inactive), {(279, "from IPython.display import clear_output")})
        for cell, curated in l15_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            for i, line in enumerate(lines):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                self.assertIn(hint, self.texts_for_line(cell, i), f"cell-{cell}, строка {i + 1}")

    def test_original_code_text_is_preserved(self):
        self.assertIn('env = gym.make("MountainCar-v0")', self.sources[47])
        self.assertIn("new_obs, reward, done, truncated, info = env.step(random_action)", self.sources[62])
        self.assertIn("class MultiArmedBanditEnv(Env):", self.sources[65])
        self.assertIn("return reward, done", self.sources[65])
        self.assertIn("def argmax(x):", self.sources[75])
        self.assertIn("pi = softmax(self.reward_estimates)", self.sources[87])
        self.assertIn('env = gym.make("MountainCarContinuous-v0")', self.sources[99])
        self.assertIn("fc1_end = (s_size * h_size) + h_size", self.sources[101])
        self.assertIn("state, reward, done, _ = self.env.step(action)", self.sources[101])
        self.assertIn("def cem(", self.sources[103])
        self.assertIn("i_iteration - 100", self.sources[103])
        self.assertIn('from gym.wrappers.monitoring import video_recorder', self.sources[107])
        self.assertIn("mdp = MDP(transition_probs, rewards, initial_state=\"s0\")", self.sources[150])
        self.assertIn("def get_action_value(mdp, state_values, state, action, gamma):", self.sources[202])
        self.assertIn("if mdp.is_terminal(state):", self.sources[204])
        self.assertIn("min_difference = 0.001", self.sources[206])
        self.assertIn("state_values = new_state_values", self.sources[208])
        self.assertIn("done = terminated or truncated", self.sources[273])
        self.assertIn("env.action_space.seed(42)", self.sources[275])
        self.assertIn('np.convolve(values, np.ones(window) / window, "valid")', self.sources[277])
        self.assertIn("from moviepy.editor import ImageSequenceClip", self.sources[279])
        self.assertIn('io.open("/content/cartpole_dqn.mp4", "r+b").read()', self.sources[280])

    def test_gymnasium_old_gym_and_custom_environment_semantics(self):
        # Gymnasium: reset -> (obs, info), step -> 5-кортеж; старый gym и учебная среда — 4/2 значения.
        initial_obs = re.search(r"The initial observation is (\[[^\]]+\])", self.saved_text(62)).group(1)
        self.assertLine(47, 3, "MountainCar-v0", "cell-47 env")
        self.assertLine(51, 5, "Discrete(3)", "cell-51 action space")
        self.assertLine(51, 6, "Box([-1.2  -0.07]", "cell-51 obs space")
        self.assertLine(54, 1, "[0.6  0.07]", "cell-54 high")
        self.assertLine(54, 2, "[-1.2  -0.07]", "cell-54 low")
        self.assertLine(56, 1, "gymnasium.spaces.discrete.Discrete", "cell-56 action type")
        self.assertLine(56, 2, "gymnasium.spaces.box.Box", "cell-56 obs type")
        self.assertLine(59, 1, "`1`", "cell-59 saved action")
        self.assertLine(62, 2, "(obs, info)", "cell-62 reset tuple")
        self.assertLine(62, 2, initial_obs, "cell-62 initial obs")
        self.assertLine(62, 6, "5 значений", "cell-62 step 5-tuple")
        self.assertLine(62, 6, "terminated", "cell-62 terminated")
        self.assertLine(62, 6, "truncated", "cell-62 truncated")
        self.assertLine(62, 6, "markdown", "cell-62 outdated markdown caveat")
        self.assertLine(65, 3, "старого пакета `gym`", "cell-65 old gym import")
        self.assertLine(65, 12, "n", "cell-65 docstring")
        self.assertLine(65, 16, "observation_space", "cell-65 unused observation space")
        self.assertLine(65, 18, "2.0", "cell-65 expected values")
        self.assertLine(65, 18, "вторая", "cell-65 best arm index 1")
        self.assertLine(65, 29, "2 значения", "cell-65 two-value step")
        self.assertLine(99, 1, "старый пакет `gym`", "cell-99 legacy gym")
        self.assertLine(99, 5, "seed=42", "cell-99 reset seed")
        self.assertLine(99, 9, "Box(-1.0, 1.0, (1,), float32)", "cell-99 action space")
        self.assertLine(101, 37, "65", "cell-101 weights dim")
        self.assertLine(101, 41, "tanh", "cell-101 tanh action")
        self.assertLine(101, 57, "4 значения", "cell-101 old gym step")
        self.assertLine(103, 11, "5", "cell-103 default iterations")
        self.assertLine(103, 11, "500", "cell-103 markdown 500 caveat")
        self.assertLine(103, 32, "10", "cell-103 n_elite")
        self.assertLine(103, 52, "axis=0", "cell-103 elite mean")
        self.assertLine(103, 54, "max_t", "cell-103 best eval max_t")
        self.assertLine(103, 54, "5000", "cell-103 default max_t")
        self.assertLine(103, 70, "i_iteration - 100", "cell-103 negative solved number")
        self.assertLine(107, 5, "gym.wrappers.monitoring", "cell-107 legacy video recorder")
        self.assertLine(107, 31, "map_location", "cell-107 torch.load caveat")
        self.assertLine(107, 38, "4 значения", "cell-107 old gym step")
        self.assertLine(108, 2, "5 итераций", "cell-108 actually after CEM")
        self.assertPrefix(109, 'print("Необученная модель:")', "условна", "cell-109 misleading caption")
        self.assertLine(111, 1, "500 эпизодов", "cell-111 pretrained checkpoint")
        self.assertLine(150, 7, "0.6", "cell-150 transition probability")
        self.assertLine(150, 12, "поглощающее", "cell-150 absorbing s4")
        self.assertLine(150, 24, "initial_state", "cell-150 initial state kwarg")
        self.assertLine(150, 28, "4 значения", "cell-150 MDP step return")
        self.assertPrefix(151, 'print("mdp.get_reward', "0.0", "cell-151 default reward")
        self.assertPrefix(151, 'print("mdp.get_reward', "нет", "cell-151 nonexistent transition")
        self.assertLine(202, 1, "Q(s,a) =", "cell-202 Q formula")
        self.assertLine(204, 2, "не изменять", "cell-204 sync update docstring")
        self.assertLine(206, 2, "0.9", "cell-206 gamma")
        self.assertLine(206, 3, "100", "cell-206 iterations")
        self.assertLine(206, 8, "нулевые", "cell-206 init V")
        self.assertPrefix(208, "new_state_values[s] = get_new_state_value", "синхронное", "cell-208 sync update")
        self.assertPrefix(208, 'print("   ".join("V(%s) = %.3f"', "предыдущей итерации", "cell-208 prints old values")
        self.assertPrefix(208, "if diff < min_difference:", "0.001", "cell-208 convergence threshold")
        self.assertLine(211, 4, "None", "cell-211 terminal action")
        self.assertLine(211, 11, "строгое", "cell-211 tie rule")
        self.assertLine(213, 8, "поглощающее", "cell-213 absorbing s4")
        self.assertPrefix(213, 'print("average reward: "', "0.0008", "cell-213 saved average reward")

    def test_bandits_bandit_strategies_and_outputs(self):
        self.assertPrefix(69, "self.cache = 1000", "1000", "cell-69 cache")
        self.assertPrefix(69, "self.reward_estimates[action] += (1 / n) * error", "1/n", "cell-69 incremental mean")
        self.assertLine(70, 10, "10 000", "cell-70 loop cap")
        self.assertLine(70, 10, "1.125", "cell-70 random expected reward")
        self.assertLine(70, 17, "[2564. 2507. 2422. 2507.]", "cell-70 counts")
        self.assertLine(70, 18, "1.9785", "cell-70 arm2 estimate")
        self.assertLine(75, 2, "разрешение ничьих", "cell-75 tie break")
        self.assertLine(75, 21, "argmax", "cell-75 greedy choice")
        self.assertLine(76, 17, "9417", "cell-76 counts sum / cache stop")
        self.assertLine(76, 17, "капитал", "cell-76 cache exhaustion")
        self.assertLine(76, 18, "0.8940939", "cell-76 stuck arm")
        self.assertLine(76, 18, "2.0", "cell-76 missed best arm")
        self.assertLine(81, 5, "assert", "cell-81 epsilon invariant")
        self.assertLine(81, 14, "1 - epsilon", "cell-81 one-hot probability")
        self.assertLine(81, 19, "one-hot", "cell-81 action mask")
        self.assertLine(82, 1, "0.25", "cell-82 initial epsilon")
        self.assertLine(82, 14, "2400", "cell-82 float accumulation before 2401st step")
        self.assertLine(82, 14, "2401", "cell-82 actual decrements")
        self.assertLine(82, 14, "0.009900000000011212", "cell-82 actual final epsilon")
        self.assertLine(82, 14, "не ровно `0.01`", "cell-82 exact value caveat")
        self.assertLine(82, 16, "9560", "cell-82 counts")
        self.assertLine(82, 17, "1.9603", "cell-82 estimates")
        self.assertLine(87, 16, "температура", "cell-87 softmax temperature")
        self.assertLine(87, 16, "1", "cell-87 temperature default")
        self.assertLine(87, 18, "`p` получает", "cell-87 choice probability")
        self.assertPrefix(88, 'print(f"Action counts: {agent.action_count}")', "5056", "cell-88 counts")
        self.assertPrefix(88, 'print(f"Reward estimates: {agent.reward_estimates}")', "2.0767", "cell-88 estimates")

    def test_cem_dqn_terminated_truncated_and_saved_outputs(self):
        solved = self.saved_solved_episodes()
        frames = self.saved_cartpole_frames()
        self.assertLine(96, 4, "cuda", "cell-96 device output")
        self.assertLine(103, 19, "PyTorch", "cell-103 docstring")
        self.assertLine(104, 3, "5 итераций", "cell-104 params")
        self.assertLine(104, 3, "0/5", "cell-104 saved tqdm")
        self.assertLine(105, 8, "итераций CEM", "cell-105 x label caveat")
        self.assertLine(149, 6, "bash", "cell-149 remote setup script")
        self.assertPrefix(151, 'print("mdp.get_all_states =",', "s0", "cell-151 states")
        self.assertLine(152, 4, "JPEG", "cell-152 graph")
        self.assertLine(209, 1, "финальными", "cell-209 final graph")
        self.assertLine(212, 2, "оптимальными", "cell-212 optimal graph")
        self.assertLine(265, 14, "env.reset()", "cell-265 env seed caveat")
        self.assertLine(265, 14, "без `seed`", "cell-265 reset without seed")
        self.assertLine(267, 8, "640", "cell-267 fc1 params")
        self.assertLine(267, 10, "17 410", "cell-267 total params")
        self.assertLine(267, 15, "оценка ожидаемого дисконтированного возврата", "cell-267 Q-values")
        self.assertLine(267, 15, "не логиты", "cell-267 not logits")
        self.assertLine(267, 15, "не применяется", "cell-267 no softmax")
        self.assertLine(269, 9, "terminated or truncated", "cell-269 done meaning")
        self.assertLine(269, 13, "без возвращения", "cell-269 sample without replacement")
        self.assertLine(269, 16, "(batch_size, 4)", "cell-269 states shape")
        self.assertLine(269, 20, "float32", "cell-269 dones dtype")
        self.assertLine(271, 15, "не в эпизодах", "cell-271 target_update unit")
        self.assertLine(271, 20, "load_state_dict", "cell-271 init target copy")
        self.assertLine(271, 29, "шагов обучения", "cell-271 steps counter")
        self.assertLine(271, 33, "List", "cell-271 annotation caveat")
        self.assertLine(271, 45, "(1, 4)", "cell-271 batch unsqueeze")
        self.assertLine(271, 50, "только в жадной ветке", "cell-271 q_values logging")
        self.assertLine(271, 63, "gather", "cell-271 current_q gather")
        self.assertLine(271, 64, "detach", "cell-271 target detach")
        self.assertLine(271, 65, "truncated", "cell-271 truncated bootstrap cut")
        self.assertLine(271, 67, "mse_loss", "cell-271 loss")
        self.assertLine(271, 75, "0.01", "cell-271 epsilon floor")
        self.assertLine(271, 79, "синхронизация", "cell-271 sync period")
        self.assertLine(273, 8, "seed", "cell-273 reset unseeded")
        self.assertLine(273, 15, "5 значений", "cell-273 5-tuple")
        self.assertLine(273, 15, "terminated", "cell-273 terminated")
        self.assertLine(273, 16, "terminated or truncated", "cell-273 done union")
        self.assertLine(273, 34, "300", "cell-273 target length")
        self.assertPrefix(273, "return rewards_history", solved, "cell-273 saved solved output")
        self.assertLine(275, 7, "action_space", "cell-275 action space seed")
        self.assertLine(275, 7, "не фиксируются", "cell-275 reset seed caveat")
        self.assertLine(275, 9, "4", "cell-275 input_dim")
        self.assertLine(275, 10, "2", "cell-275 output_dim")
        self.assertPrefix(275, "rewards = train_dqn(env, agent, buffer, episodes=500)", solved, "cell-275 saved output")
        self.assertPrefix(277, "return np.convolve", "valid", "cell-277 moving average")
        self.assertPrefix(277, "plt.subplot(2, 2, 3)", "нижний-левый", "cell-277 subplot 3")
        self.assertPrefix(277, "plt.plot(moving_average(agent.q_values, window=100))", "только на жадных шагах", "cell-277 q_values x-axis caveat")
        self.assertPrefix(277, "plt.show()", "1600x900", "cell-277 figure size")
        self.assertPrefix(279, "from moviepy.editor import ImageSequenceClip", "MoviePy 1.x", "cell-279 moviepy version")
        self.assertPrefix(279, "while (not done) or len(frames) < 600:", "break", "cell-279 or condition dead")
        self.assertPrefix(279, "action = agent.choose_action(torch.tensor(state).to(device))", "(1, 1, 4)", "cell-279 extra axis")
        self.assertPrefix(279, "next_state, reward, done, _, _ = env.step(action)", "truncated", "cell-279 truncated discarded")
        self.assertPrefix(279, "break", frames, "cell-279 saved frames")
        self.assertPrefix(280, 'video = io.open("/content/cartpole_dqn.mp4"', "/content", "cell-280 hardcoded path")
        self.assertPrefix(280, 'print(f"CartPole {len(frames)} episodes DQN:")', frames, "cell-280 saved frames")
        self.assertPrefix(280, 'print(f"CartPole {len(frames)} episodes DQN:")', "не эпизодов", "cell-280 frames mislabeled")

    def test_audit_fixes_precision_truncation_and_shared_hints(self):
        # Второй этап L15: уточнения по выборке владельца и полному аудиту.
        # №76: жадный агент ни разу не выбрал лучшую руку; капитал обнулили 997+3=1000 неудач.
        self.assertLine(76, 17, "997", "cell-76 arm3 failures")
        self.assertLine(76, 17, "3 на руке 4", "cell-76 arm4 failures")
        self.assertLine(76, 18, "ни разу не выбрал", "cell-76 never tried best arm")
        # №82: float-вычитание даёт 2401 шаг и 0.009900000000011212, а не ровно 0.01.
        self.assertLine(82, 14, "0.010000000000011212", "cell-82 float > 0.01 after 2400")
        self.assertLine(82, 14, "2401-е", "cell-82 extra decrement")
        self.assertLine(82, 14, "0.009900000000011212", "cell-82 final float")
        # №213: не выводим суммарную награду 7.4 из округлённого average reward.
        self.assertPrefix(213, 'print("average reward: "', "0.0008", "cell-213 saved mean")
        self.assertPrefix(213, 'print("average reward: "', "не восстанавливаем", "cell-213 rounded mean caveat")
        texts_213 = " ".join(self.texts_for_prefix(213, 'print("average reward: "'))
        self.assertNotIn("7.4", texts_213, "cell-213 must not claim 7.4 from rounded 0.0008")
        # №267: выход сети — Q-оценки ожидаемого возврата, не логиты классов.
        self.assertLine(267, 15, "Q(s,a)", "cell-267 Q(s,a) meaning")
        self.assertLine(267, 15, "не логиты", "cell-267 not logits")
        self.assertNotIn("логиты) формы", " ".join(self.texts_for_line(267, 14)))
        # №271/273: rollout завершается по terminated или truncated, но маска bootstrap
        # обнуляет будущую ценность и для обычного time-limit усечения.
        self.assertLine(271, 65, "terminated", "cell-271 terminated")
        self.assertLine(271, 65, "truncated", "cell-271 truncated")
        self.assertLine(271, 65, "не означает конца MDP", "cell-271 truncated semantics")
        self.assertLine(271, 65, "упрощение ноутбука", "cell-271 actual behavior kept")
        self.assertLine(273, 16, "окончания rollout", "cell-273 rollout termination")
        self.assertLine(273, 16, "не терминально", "cell-273 truncated is not terminal")
        self.assertLine(273, 16, "обнуляет bootstrap", "cell-273 mask behavior")
        self.assertLine(269, 9, "rollout", "cell-269 stored done is rollout flag")
        self.assertLine(269, 20, "bootstrap", "cell-269 mask cuts truncated bootstrap")
        # №277/CALLS: np.convolve при коротком ряде не падает и не даёт среднее.
        self.assertPrefix(277, "return np.convolve", "не падает", "cell-277 convolve shorter array")
        self.assertPrefix(277, "return np.convolve", "window - len(values) + 1", "cell-277 shorter output length")
        self.assertIn("NumPy не падает", l15_explanations.CALLS["convolve"])
        # №103/KEYWORDS: RNG среды засеян в №99; axis=0 у numpy.mean — ось строк.
        self.assertLine(103, 6, "env.reset(seed=42)", "cell-103 env RNG seed note")
        self.assertLine(103, 46, "№99", "cell-103 env reset continues seeded RNG")
        self.assertIn("последующих сбросов", l15_explanations.KEYWORDS["seed"])
        self.assertIn("axis=0", l15_explanations.KEYWORDS["axis"])
        self.assertIn("65 параметров", l15_explanations.KEYWORDS["axis"])
        self.assertLine(103, 52, "65 параметров", "cell-103 visible axis hint")
        self.assertLine(103, 52, "в pandas", "cell-103 axis note")
        # №279: truncated отбрасывается, break только по terminated.
        self.assertPrefix(279, "next_state, reward, done, _, _ = env.step(action)", "terminated", "cell-279 third value is terminated")
        self.assertPrefix(279, "next_state, reward, done, _, _ = env.step(action)", "truncated", "cell-279 truncated discarded")

    def test_calls_and_keywords_match_context(self):
        calls = l15_explanations.CALLS
        keywords = l15_explanations.KEYWORDS
        self.assertIn("softmax", calls["softmax"])
        self.assertIn("exp(Q_i)", calls["softmax"])
        self.assertIn("скользящее среднее", calls["convolve"])
        self.assertIn("valid", calls["convolve"])
        self.assertIn("libx264", calls["write_videofile"])
        self.assertIn("target_net", calls["load_state_dict"])
        self.assertIn("policy_net", calls["zero_grad"])
        self.assertIn("TD-цель", calls["detach"])
        self.assertIn("(64, 2)", calls["gather"])
        self.assertIn("(1, 4)", calls["unsqueeze"])
        self.assertIn("env.reset(seed=42)", keywords["seed"])
        self.assertIn("action_space.seed(42)", keywords["seed"])
        self.assertIn("не фиксирует", keywords["seed"])
        self.assertIn("torch.long", keywords["dtype"])
        self.assertIn("cuda:0", keywords["device"])
        self.assertIn("0.99", keywords["gamma"])
        self.assertIn("1e-3", keywords["lr"])
        self.assertIn("64", keywords["batch_size"])
        self.assertIn("0.995", keywords["epsilon_decay"])
        self.assertIn("0.01", keywords["epsilon_min"])
        self.assertIn("10 шагов", keywords["target_update"])
        self.assertIn("10000", keywords["maxlen"])
        self.assertIn("choice", keywords["p"])
        self.assertIn("10", keywords["window"])
        self.assertIn("100", keywords["window"])
        self.assertIn("30", keywords["fps"])
        self.assertIn("libx264", keywords["codec"])
        self.assertIn("rgb_array", keywords["render_mode"])
        self.assertIn("s0", keywords["initial_state"])
        self.assertIn("1600×900", keywords["figsize"])

    def test_markdown_helpers_and_annassign_support(self):
        groups = l15_explanations._line_groups("a = 1\n\nb = 2\n", {"a = 1": "первая", "b = 2": "вторая"})
        self.assertEqual([(g["start"], g["end"], g["summary"]) for g in groups], [(0, 0, "первая"), (2, 2, "вторая")])
        with self.assertRaises(ValueError):
            l15_explanations._line_groups("a = 1\n", {})
        groups = explain_cell("x: int = 1\ny: str\n", {})
        self.assertEqual(len(groups), 2)
        self.assertIn("int", groups[0]["summary"])
        self.assertIn("str", groups[1]["summary"])

    def test_explanations_route_and_live_mode(self):
        self.assertEqual(l15_explanations.INDEX, 14)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(14)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 52)
        self.assertEqual(result["explanations"][271], self.explanations[271])
        blocks = module.course_markdown_explanations(14)
        self.assertEqual(set(blocks), {"blocks"})
        self.assertEqual(blocks["blocks"], {})
        for index in (1, 2, 15, 16):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_clear_output_layout_and_explanations_follow_current_edition(self):
        marker = "from IPython.display import clear_output"
        removed_cells = (88, 101, 109, 113, 151, 202, 208, 211, 213, 277, 280)
        if self.published_variant:
            self.assertEqual(self.line_index(279, marker), 2)
            self.assertNotIn("clear_output", self.sources[69])
            self.assertNotIn("clear_output", self.sources[277])
            for cell in removed_cells:
                self.assertNotIn("clear_output", self.sources[cell], f"cell-{cell}")
            self.assertIn("clear_output()", self.sources[279])
            self.assertEqual(self.line_index(280, 'video = io.open("/content/cartpole_dqn.mp4"'), 7)
            texts = self.texts_for_prefix(279, marker)
            self.assertTrue(any("IPython" in text and "clear_output" in text for text in texts))
            self.assertTrue(any("69" in text and "277" in text for text in texts))
        else:
            self.assertEqual(self.line_index(69, marker), 2)
            self.assertEqual(self.line_index(277, marker), 2)
            self.assertIn("clear_output()", self.sources[69])
            self.assertIn("clear_output()", self.sources[277])
            self.assertIn("clear_output()", self.sources[280])
            self.assertNotIn(marker, self.sources[279])
            self.assertEqual(self.line_index(280, 'video = io.open("/content/cartpole_dqn.mp4"'), 8)
        for cell, source in self.sources.items():
            for i, line in enumerate(source.splitlines()):
                if "clear_output" in line:
                    texts = self.texts_for_line(cell, i)
                    self.assertTrue(
                        any("clear_output" in text or "Очищает" in text for text in texts),
                        f"cell-{cell}, строка {i + 1}: нет пояснения clear_output",
                    )

    def test_saved_output_facts_use_current_notebook_outputs(self):
        text62 = self.saved_text(62)
        initial_obs = re.search(r"The initial observation is (\[[^\]]+\])", text62).group(1)
        new_obs = re.search(r"The new observation is (\[[^\]]+\])", text62).group(1)
        self.assertPrefix(62, "obs, info = env.reset()", initial_obs, "cell-62 initial obs")
        self.assertPrefix(62, 'print(f"The new observation is {new_obs}")', new_obs, "cell-62 new obs")

        solved = self.saved_solved_episodes()
        self.assertPrefix(273, 'print(f"Solved in {episode+1} episodes!")', f"Solved in {solved} episodes!", "cell-273 solved message")
        self.assertPrefix(273, "return rewards_history", solved, "cell-273 rewards length")
        self.assertPrefix(275, "rewards = train_dqn(env, agent, buffer, episodes=500)", f"Solved in {solved} episodes!", "cell-275 saved stdout")
        if solved in {"35", "80"}:
            stale = "80" if solved == "35" else "35"
            texts = " ".join(self.texts_for_prefix(275, "rewards = train_dqn(env, agent, buffer, episodes=500)"))
            self.assertNotIn(f"Solved in {stale} episodes!", texts, "в пояснении осталось число из другой редакции")

        frames = self.saved_cartpole_frames()
        self.assertPrefix(279, "while (not done) or len(frames) < 600:", frames, "cell-279 saved frames")
        self.assertPrefix(279, "break", frames, "cell-279 saved break frames")
        self.assertPrefix(280, 'print(f"CartPole {len(frames)} episodes DQN:")', f"CartPole {frames} episodes DQN:", "cell-280 saved stdout")
        if frames in {"257", "294"}:
            stale = "294" if frames == "257" else "257"
            texts = " ".join(self.texts_for_prefix(280, 'print(f"CartPole {len(frames)} episodes DQN:")'))
            self.assertNotIn(stale, texts, "в пояснении осталось число кадров из другой редакции")

    def test_saved_output_context_reads_exact_cells_275_and_280(self):
        context = l15_explanations._saved_output_context()
        self.assertEqual(context["solved_episodes"], int(self.saved_solved_episodes()))
        self.assertEqual(context["cartpole_frames"], int(self.saved_cartpole_frames()))
        solved_cells = [
            index for index, cell in enumerate(self.cells)
            if re.search(r"Solved in (\d+) episodes!", output_text(cell))
        ]
        frames_cells = [
            index for index, cell in enumerate(self.cells)
            if re.search(r"CartPole (\d+) episodes DQN:", output_text(cell))
        ]
        self.assertEqual(solved_cells, [275])
        self.assertEqual(frames_cells, [280])

    def test_previous_lectures_are_unchanged(self):
        from backend import (
            l04_explanations,
            l05_explanations,
            l06_explanations,
            l07_explanations,
            l08_explanations,
            l09_explanations,
            l10_explanations,
            l11_explanations,
            l12_explanations,
            l13_explanations,
            l14_explanations,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertEqual(sum(map(len, l04_explanations.explanations().values())), 864)
            self.assertEqual(sum(map(len, l05_explanations.explanations().values())), 529)
            self.assertEqual(sum(map(len, l06_explanations.explanations().values())), 781)
            self.assertEqual(sum(map(len, l07_explanations.explanations().values())), 744)
            self.assertEqual(sum(map(len, l08_explanations.explanations().values())), 336)
            self.assertEqual(sum(map(len, l09_explanations.explanations().values())), 811)
            self.assertEqual(sum(map(len, l10_explanations.explanations().values())), 616)
            self.assertEqual(sum(map(len, l11_explanations.explanations().values())), 725)
            self.assertEqual(sum(map(len, l12_explanations.explanations().values())), 687)
            self.assertEqual(sum(map(len, l13_explanations.explanations().values())), 674)
            self.assertEqual(sum(map(len, l14_explanations.explanations().values())), 468)
            self.assertEqual(len(l14_explanations.markdown_sources()), 2)
            self.assertEqual(l13_explanations.markdown_sources(), {})


if __name__ == "__main__":
    unittest.main()
