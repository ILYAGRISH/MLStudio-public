import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l04_explanations, live
from backend.live_explanations import explain_cell


class L04ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l04_explanations.sources()
            cls.explanations = l04_explanations.explanations()

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 153)
        self.assertEqual(set(self.explanations), set(self.sources))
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
                covered.update(range(group["start"], group["end"] + 1))
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    meaningful += 1
                    self.assertIn(i, covered, f"cell-{cell}, строка {i + 1}: {line}")
        self.assertEqual(meaningful, 1252)

    def test_every_curated_hint_is_bound(self):
        self.assertEqual(set(l04_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l04_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 727)
        for cell, curated in l04_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            groups = self.explanations[cell]
            for prefix, hint in curated.items():
                matches = [
                    i for i, line in enumerate(lines)
                    if line.strip().startswith(prefix) and not line.strip().startswith("#")
                ]
                self.assertTrue(matches, f"cell-{cell}: подсказка не найдена: {prefix!r}")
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

    def test_multiline_parameters_and_details(self):
        groups = {g["start"]: g for g in self.explanations[96]}
        group = groups[6]
        self.assertEqual((group["start"], group["end"]), (6, 8))
        self.assertIn("test_size", group["summary"])
        details = group["details"][7]
        self.assertTrue(any("`x` — признаки" in text for text in details))
        self.assertTrue(any("`y` — ответы" in text for text in details))
        self.assertTrue(any("`test_size`" in text for text in details))
        self.assertTrue(any("`random_state`" in text for text in details))
        cell53 = self.explanations[53]
        self.assertTrue(any("порога 0,05" in g["summary"] for g in cell53))
        self.assertTrue(any("порога 0,005" in g["summary"] for g in cell53))

    def test_shell_and_try_lines_explained(self):
        cell81 = {g["start"]: g for g in self.explanations[81]}
        self.assertIn("ValueError", cell81[9]["summary"])
        cell208 = self.explanations[208]
        self.assertEqual(len(cell208), 1)
        self.assertIn("phik", cell208[0]["summary"])
        self.assertIn("оболочки", cell208[0]["summary"].lower())
        cell528 = {g["start"]: g["summary"] for g in self.explanations[528]}
        self.assertIn("UMAP", cell528[2])
        self.assertIn("TBB", cell528[3])
        self.assertIn("Очищает вывод", cell528[4])
        cell507 = {g["start"]: g["summary"] for g in self.explanations[507]}
        self.assertIn("t-SNE", cell507[3])
        self.assertIn("HTML", cell507[5])

    def test_lecture_context_and_parameters(self):
        cell12 = self.explanations[12]
        self.assertTrue(any("10 объектов класса 0" in g["summary"] for g in cell12))
        cell72 = {g["start"]: g for g in self.explanations[72]}
        details = cell72[16]["details"][17]
        self.assertTrue(any("радиуса 0,5" in text for text in details))
        self.assertTrue(any("`eps`" in text for text in details))
        self.assertTrue(any("`min_samples`" in text for text in details))
        cell194 = {g["start"]: g["summary"] for g in self.explanations[194]}
        self.assertIn("0 — красное, 1 — белое", cell194[2])
        cell453 = {g["start"]: g["summary"] for g in self.explanations[453]}
        self.assertTrue(any("p-value" in text for text in cell453.values()))

    def test_l04_is_registered_as_live_lecture(self):
        self.assertEqual(l04_explanations.INDEX, 3)
        self.assertEqual(set(live.LECTURES), set(range(15)))

    def texts_for_line(self, cell, line):
        group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_audit_outputs_shapes_metrics_and_samples(self):
        cell10 = " ".join(g["summary"] for g in self.explanations[10])
        self.assertIn("59, 71 и 48", cell10)
        self.assertNotIn("59–71", cell10)
        cell35 = " ".join(g["summary"] for g in self.explanations[35])
        self.assertIn("класс 2 увеличивается с 40 до 70", cell35)
        cell41 = " ".join(g["summary"] for g in self.explanations[41])
        self.assertIn("40 нормальных тестовых точек", cell41)
        cell43 = " ".join(g["summary"] for g in self.explanations[43])
        self.assertIn("260 точек", cell43)
        self.assertIn("200 обучающих + 40 нормальных тестовых + 20 выбросов", cell43)
        for cell, expected in [
            (98, "0.676"), (178, "0.816"), (183, "0.821"), (187, "0.832"),
            (245, "0.966"), (245, "0.491"), (255, "0.494"), (260, "0.504"),
            (284, "0.486"), (363, "0.8868"), (377, "0.8702"),
            (423, "(8617, 976)"), (430, "0.46"), (430, "0.96"),
            (436, "(10, 976)"), (444, "724"), (459, "(358, 71586)"),
            (545, "(1797, 64)"),
        ]:
            text = " ".join(
                [g["summary"] for g in self.explanations[cell]]
                + [t for g in self.explanations[cell] for notes in g["details"].values() for t in notes]
            )
            self.assertIn(expected, text, f"cell-{cell}: {expected}")
        cell339 = " ".join(g["summary"] for g in self.explanations[339])
        self.assertIn("Cabin_Number", cell339)
        cell372 = " ".join(g["summary"] for g in self.explanations[372])
        self.assertIn("19 отброшенных", cell372)
        cell386 = " ".join(
            [g["summary"] for g in self.explanations[386]]
            + [t for g in self.explanations[386] for notes in g["details"].values() for t in notes]
        )
        self.assertIn("0.825864", cell386)
        cell279 = " ".join(
            [g["summary"] for g in self.explanations[279]]
            + [t for g in self.explanations[279] for notes in g["details"].values() for t in notes]
        )
        self.assertIn("(агрегация, Age, Var_1)", cell279)
        self.assertIn("Cat1_mean", cell279)
        cell453 = " ".join(g["summary"] for g in self.explanations[453])
        self.assertIn("между признаками", cell453)
        self.assertIn("целевого столбца", cell453)
        cell557 = " ".join(
            [g["summary"] for g in self.explanations[557]]
            + [t for g in self.explanations[557] for notes in g["details"].values() for t in notes]
        )
        self.assertIn("толщину столбцов", cell557)
        self.assertIn("отрицательные значения", cell557)

    def test_audit_shared_hints_and_context_overrides(self):
        cell150 = " ".join(self.texts_for_line(150, 5))
        self.assertIn("третий аргумент", cell150)
        self.assertIn("сам текст подписи", cell150)
        self.assertNotIn("Размер маркера", cell150)
        cell175 = " ".join(self.texts_for_line(175, 34))
        self.assertIn("Заголовок легенды", cell175)
        cell175_palette = " ".join(
            [g["summary"] for g in self.explanations[175]]
            + [t for g in self.explanations[175] for notes in g["details"].values() for t in notes]
        )
        self.assertIn("Ключ 10", cell175_palette)
        cell279_cols = " ".join(self.texts_for_line(279, 2))
        self.assertIn("новыми столбцами сводной таблицы", cell279_cols)
        cell41_size = " ".join(self.texts_for_line(41, 13))
        self.assertIn("форма массива", cell41_size)
        self.assertNotIn("Размер шрифта или маркера", cell41_size)
        cell449_size = " ".join(self.texts_for_line(449, 8))
        self.assertIn("размер шрифта", cell449_size)
        cell253_estimators = " ".join(self.texts_for_line(253, 5))
        self.assertIn("число деревьев", cell253_estimators)
        self.assertNotIn("бустинге", cell253_estimators)
        cell491_kernel = " ".join(self.texts_for_line(491, 2))
        self.assertIn("KernelPCA", cell491_kernel)
        self.assertNotIn("Линейное ядро даёт линейную границу", cell491_kernel)
        cell388_kind = " ".join(self.texts_for_line(388, 3))
        self.assertIn("plot_sfs", cell388_kind)
        cell305_align = " ".join(self.texts_for_line(305, 13))
        self.assertIn("barh", cell305_align)
        cell551 = " ".join(
            [g["summary"] for g in self.explanations[551]]
            + [t for g in self.explanations[551] for notes in g["details"].values() for t in notes]
        )
        self.assertIn("правый верхний угол", cell551)
        self.assertIn("два графика", cell551)
        self.assertIn("показывает стандартное отклонение", cell388_kind + " " + " ".join(
            g["summary"] for g in self.explanations[388]
        ))

    def test_course_explanations_route(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(3)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 153)
        with self.assertRaises(HTTPException) as error:
            module.course_explanations(1)
        self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
