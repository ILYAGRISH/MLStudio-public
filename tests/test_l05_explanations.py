import ast
import importlib
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import l04_explanations, l05_explanations, live
from backend.live_explanations import explain_cell


class L05ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l05_explanations.sources()
            cls.explanations = l05_explanations.explanations()

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 91)
        self.assertEqual(set(self.explanations), set(self.sources))
        by_chapter = [0, 0, 0, 0]
        for cell in self.sources:
            by_chapter[0 if cell < 29 else 1 if cell < 62 else 2 if cell < 305 else 3] += 1
        self.assertEqual(by_chapter, [3, 4, 46, 38])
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
        self.assertEqual(meaningful, 567)

    def test_every_curated_hint_is_bound(self):
        self.assertEqual(set(l05_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l05_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 556)
        for cell, curated in l05_explanations.EXPLANATIONS.items():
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

    def test_multiline_blocks_and_parameters(self):
        cell190 = {g["start"]: g for g in self.explanations[190]}
        group = cell190[4]
        self.assertEqual((group["start"], group["end"]), (4, 6))
        self.assertIn("логитов 3×3", group["summary"])
        self.assertTrue(any("класса 0 (9,5)" in text for text in group["details"][5]))
        self.assertTrue(any("правильный класс — 1" in text for text in group["details"][6]))
        self.assertIn("torch.long", cell190[11]["summary"])
        self.assertTrue(any("`dtype`" in text for text in cell190[11]["details"][11]))

        cell314 = {g["start"]: g for g in self.explanations[314]}
        group = cell314[7]
        self.assertEqual((group["start"], group["end"]), (7, 9))
        self.assertIn("60 000", group["summary"])
        details = group["details"][8]
        self.assertTrue(any("`train=True`" in text for text in details))
        self.assertTrue(any("`root`" in text and "`transform`" in text for text in details))

        cell361 = {g["start"]: g for g in self.explanations[361]}
        self.assertEqual((cell361[0]["start"], cell361[0]["end"]), (0, 2))
        self.assertIn("Normalize", cell361[0]["details"][1][0])
        cell319 = self.explanations[319][1]
        self.assertTrue(any("`lengths`" in text and "[50000, 10000]" in text for text in cell319["details"][2]))

        cell162 = {g["start"]: g for g in self.explanations[162]}
        details = cell162[22]["details"][22]
        self.assertTrue(any("`lr`" in text and "learning_rate" in text for text in details))
        cell440 = {g["start"]: g for g in self.explanations[440]}
        self.assertIn("истинная метка", cell440[5]["summary"])
        self.assertTrue(any("переносит строки" in text for text in cell440[5]["details"][6]))

    def test_shell_with_and_lecture_context(self):
        cell15 = self.explanations[15]
        self.assertEqual(len(cell15), 2)
        self.assertIn("MNIST", cell15[0]["summary"])
        self.assertIn("CIFAR-10", cell15[1]["summary"])
        self.assertIn("оболочки", cell15[0]["summary"].lower())
        cell137 = self.explanations[137]
        self.assertEqual(len(cell137), 1)
        self.assertIn("torchviz", cell137[0]["summary"])
        self.assertIn("оболочки", cell137[0]["summary"].lower())
        cell214 = self.explanations[214]
        self.assertEqual(len(cell214), 1)
        self.assertIn("FocalLoss", cell214[0]["summary"])

        cell160 = {g["start"]: g["summary"] for g in self.explanations[160]}
        self.assertIn("отключает построение графа", cell160[34])
        cell420 = {g["start"]: g["summary"] for g in self.explanations[420]}
        self.assertIn("Отключает автодиф", cell420[29])
        self.assertIn("argmax", cell420[36])
        with_group = next(g for g in self.explanations[420] if g["start"] == 29)
        self.assertEqual(with_group["details"], {})

        cell40 = self.explanations[40]
        self.assertTrue(any("self.W1" in g["summary"] for g in cell40))
        cell16 = self.explanations[16]
        self.assertTrue(any("784" in g["summary"] for g in cell16))
        cell355 = {g["start"]: g["summary"] for g in self.explanations[355]}
        self.assertIn("uint8", cell355[7])
        cell376 = self.explanations[376]
        self.assertTrue(any("Flatten" in g["summary"] for g in cell376))

    def test_l05_is_registered_as_live_lecture(self):
        self.assertEqual(l05_explanations.INDEX, 4)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        self.assertEqual(l04_explanations.INDEX, 3)

    def test_course_explanations_route(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(4)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 91)
        l04 = module.course_explanations(3)
        self.assertEqual(len(l04["explanations"]), 153)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_audit_fixes_and_shared_hints(self):
        # Ячейка 140: одинаковые строки print до и после backward не должны
        # перекрывать друг друга в словаре подсказок.
        cell140 = self.explanations[140]
        for line in (1, 2, 3):
            group = next(g for g in cell140 if g["start"] <= line <= g["end"])
            self.assertIn("до `backward` он `None`", group["summary"])
        source = Path(l05_explanations.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "EXPLANATIONS":
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)))

        def texts(cell, line):
            group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
            return " ".join([group["summary"]] + group["details"].get(line, []))

        self.assertIn("по общим минимуму и максимуму", self.explanations[16][8]["summary"])
        self.assertIn("плоский вектор", self.explanations[34][1]["summary"])
        self.assertIn("scores1", self.explanations[37][7]["summary"])
        self.assertIn("включая выход `f`", self.explanations[138][1]["summary"])
        by_start = lambda cell, line: next(
            g for g in self.explanations[cell] if g["start"] == line
        )
        self.assertIn("после шага обновления", by_start(160, 41)["summary"])
        self.assertIn("потери до этого шага", by_start(162, 41)["summary"])
        self.assertIn("в 5 раз", self.explanations[205][0]["summary"])
        self.assertIn("снова 22.40", self.explanations[205][1]["summary"])
        self.assertIn("ровно 100.0", self.explanations[231][5]["summary"])
        self.assertIn("0.0/1.0", self.explanations[244][5]["summary"])
        self.assertIn("correction=1", self.explanations[357][1]["summary"])
        self.assertIn("новый случайный батч", self.explanations[381][0]["summary"])
        self.assertIn("782", self.explanations[408][0]["summary"])
        self.assertIn("157", self.explanations[408][1]["summary"])
        # Фактически отображаемые общие подсказки параметров.
        self.assertIn("unsqueeze", texts(126, 9))
        self.assertIn("позиция новой оси", texts(126, 9))
        self.assertIn("классам", texts(437, 5))
        self.assertIn("сумма делится на сумму этих весов в батче", texts(203, 1))
        self.assertIn("включает и выход `f`", texts(138, 2))
        self.assertIn("переменная `device`", texts(378, 2))

    def test_live_explanations_still_support_previous_lectures(self):
        from backend import live_l02, live_l03
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            l02 = {key: explain_cell(source, live_l02.EXPLANATIONS.get(key, {})) for key, source in live_l02.sources().items()}
            l03 = {key: explain_cell(source, live_l03.EXPLANATIONS.get(key, {})) for key, source in live_l03.sources().items()}
            l04 = l04_explanations.explanations()
        self.assertEqual(len(l02), 115)
        self.assertEqual(len(l03), 140)
        self.assertEqual(len(l04), 153)
        self.assertEqual(sum(len(groups) for groups in l04.values()), 864)


if __name__ == "__main__":
    unittest.main()
