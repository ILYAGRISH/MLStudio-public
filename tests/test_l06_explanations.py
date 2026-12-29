import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l04_explanations, l05_explanations, l06_explanations, live
from backend.live_explanations import explain_cell


class L06ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l06_explanations.sources()
            cls.explanations = l06_explanations.explanations()

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 149)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[5]["chapters"]
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(5))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [15, 19, 11, 10, 24, 17, 53, 0, 0])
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
        self.assertEqual(meaningful, 1010)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 781)

    def test_every_curated_hint_is_bound(self):
        self.assertEqual(set(l06_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l06_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 983)
        for cell, curated in l06_explanations.EXPLANATIONS.items():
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

    def test_manual_convolution_and_multiline_kernels(self):
        cell37 = {g["start"]: g for g in self.explanations[37]}
        box = cell37[5]
        self.assertEqual((box["start"], box["end"]), (5, 7))
        self.assertIn("1/9", box["summary"])
        self.assertIn("3×3", box["summary"])
        self.assertTrue(any("Вторая строка" in text for text in box["details"][6]))
        self.assertIn("ручной свёртки", cell37[11]["summary"])
        self.assertIn("операция свёртки", cell37[21]["summary"])
        self.assertIn("внешняя переменная `out`", cell37[31]["summary"])
        self.assertIn("0.25", cell37[40]["summary"])

        cell59 = {g["start"]: g for g in self.explanations[59]}
        self.assertIn("9 входами и 1 выходом", cell59[0]["summary"])
        self.assertIn("Bad practice", cell59[2]["summary"])
        self.assertIn("вектор из 9 чисел", cell59[7]["summary"])

    def test_conv_layers_dimensions_and_parameters(self):
        cell65 = {g["start"]: g for g in self.explanations[65]}
        conv = cell65[2]
        self.assertEqual((conv["start"], conv["end"]), (2, 7))
        self.assertIn("Conv2d", conv["summary"])
        self.assertTrue(any("`in_channels=1`" in text for text in conv["details"][3]))
        self.assertTrue(any("`kernel_size=(3, 3)`" in text for text in conv["details"][5]))
        self.assertIn("[1, 1, 5, 5]", cell65[9]["summary"])
        self.assertTrue(any("unsqueeze" in text for text in cell65[9]["details"][10]))

        cell82 = {g["start"]: g for g in self.explanations[82]}
        to_dtype = cell82[4]
        self.assertEqual((to_dtype["start"], to_dtype["end"]), (4, 6))
        self.assertIn("float32", to_dtype["summary"])
        self.assertTrue(any("`scale=True`" in text for text in to_dtype["details"][5]))
        self.assertIn("torch.allclose", cell82[10]["summary"])
        self.assertTrue(any("to_dtype" in text for text in cell82[10]["details"][12]))

        cell139 = {g["start"]: g for g in self.explanations[139]}
        self.assertIn("7×7", cell139[2]["summary"])
        self.assertIn("99", cell139[2]["summary"])
        self.assertTrue(any("stride=3" in text for text in cell139[13]["details"][17]))
        self.assertTrue(any("torch.ones" in text for text in cell139[20]["details"][21]))
        self.assertIn("[1, 1, 2, 2]", cell139[25]["summary"])
        self.assertIn("9", cell139[26]["summary"])

    def test_cnn_lenet_and_conv3d_shapes(self):
        cell104 = {g["start"]: g for g in self.explanations[104]}
        self.assertIn("[6, 3, 5, 5]", cell104[2]["summary"])
        self.assertIn("[1, 6, 28, 28]", cell104[17]["summary"])
        self.assertIn("[1, 10, 24, 24]", cell104[20]["summary"])

        cell126 = {g["start"]: g for g in self.explanations[126]}
        self.assertIn("2904", cell126[6]["details"][15][0])
        self.assertIn("[10, 100]", cell126[6]["details"][18][0])

        cell184 = {g["start"]: g for g in self.explanations[184]}
        self.assertIn("LeNetFeatExtractor", cell184[5]["summary"])
        self.assertIn("прямого прохода", cell184[11]["summary"])
        self.assertIn("[batch, 16, 6, 6]", cell184[14]["summary"])
        self.assertIn("576", cell184[20]["summary"])

        cell217 = {g["start"]: g for g in self.explanations[217]}
        conv3d = cell217[6]
        self.assertEqual((conv3d["start"], conv3d["end"]), (6, 12))
        self.assertIn("Conv3d", conv3d["summary"])
        self.assertTrue(any("`kernel_size=(3, 5, 2)`" in text for text in conv3d["details"][9]))
        self.assertTrue(any("`padding=(4, 2, 0)`" in text for text in conv3d["details"][11]))
        self.assertIn("[20, 33, 8, 50, 99]", cell217[17]["summary"])

    def test_visualization_hooks_and_moveaxis(self):
        cell225 = {g["start"]: g for g in self.explanations[225]}
        self.assertIn("[1, 0, 2]", cell225[13]["summary"])
        self.assertIn("[1, 2, 0]", cell225[14]["summary"])
        self.assertIn("транспонирован", cell225[14]["summary"])

        cell266 = {g["start"]: g for g in self.explanations[266]}
        self.assertIn("[C, B, H, W]", cell266[1]["summary"])
        mosaic = cell266[2]
        self.assertEqual((mosaic["start"], mosaic["end"]), (2, 4))
        self.assertIn("256", mosaic["summary"])
        self.assertTrue(any("nrow=16" in text for text in mosaic["details"][3]))
        self.assertIn("uint8", cell266[6]["summary"])
        self.assertIn("features[12]", cell266[14]["summary"])

        cell287 = {g["start"]: g for g in self.explanations[287]}
        split = cell287[16]
        self.assertIn("512", split["summary"])
        self.assertIn("128", split["summary"])
        self.assertIn("drop_last=True", cell287[17]["summary"])
        cell289 = {g["start"]: g for g in self.explanations[289]}
        self.assertIn("4096", cell289[10]["summary"])
        self.assertIn("(512, 4096)", cell289[12]["summary"])

    def test_augmentations_custom_transform_and_shell(self):
        cell313 = {g["start"]: g for g in self.explanations[313]}
        self.assertIn("оболочки", cell313[6]["summary"].lower())
        self.assertIn("$URL", cell313[6]["summary"])

        cell339 = {g["start"]: g for g in self.explanations[339]}
        self.assertIn("RandomChoice", cell339[0]["summary"])
        self.assertTrue(any("0.2" in text and "0.6" in text for text in cell339[0]["details"][6]))

        cell342 = {g["start"]: g for g in self.explanations[342]}
        self.assertIn("SaltAndPepperNoise", cell342[4]["summary"])
        doc = cell342[5]
        self.assertEqual((doc["start"], doc["end"]), (5, 8))
        self.assertIn("документации", doc["summary"])
        self.assertTrue(any("__call__" in text for text in doc["details"][7]))
        self.assertIn("p=0.01", cell342[10]["summary"])
        self.assertIn("маску «соль»", cell342[17]["summary"])
        self.assertIn("H×W", cell342[17]["summary"])
        self.assertIn("255", cell342[25]["summary"])
        self.assertIn("PIL-изображение", cell342[28]["summary"])
        self.assertIn("вызываемым", cell342[13]["summary"])

    def test_graph_network_and_decorator(self):
        cell418 = {g["start"]: g for g in self.explanations[418]}
        self.assertIn("возвращает список", cell418[3]["summary"])
        self.assertIn("нулевой", cell418[12]["summary"])
        self.assertIn("Накапливает вклад", cell418[20]["summary"])
        self.assertTrue(any("sqrt(deg_i)" in text for text in cell418[20]["details"][21]))
        self.assertIn("совпадает", cell418[24]["summary"])

        cell466 = {g["start"]: g for g in self.explanations[466]}
        self.assertIn("7 цветов", cell466[3]["summary"])
        self.assertIn("node_size=5", cell466[21]["summary"])

        cell475 = {g["start"]: g for g in self.explanations[475]}
        decorator = cell475[13]
        self.assertEqual((decorator["start"], decorator["end"]), (13, 14))
        self.assertIn("Декоратор", decorator["summary"])
        self.assertIn("дифференцирование", decorator["summary"])
        self.assertTrue(any("оценки точности" in text for text in decorator["details"][14]))
        self.assertIn("обучающим", cell475[7]["summary"])
        self.assertIn("валидац", cell475[33]["summary"])
        self.assertIn("журнала", cell475[36]["summary"])

        cell478 = {g["start"]: g for g in self.explanations[478]}
        self.assertIn("Контекстный менеджер", cell478[3]["summary"])
        self.assertIn("валидации", cell478[12]["summary"])
        self.assertIn("тесту", cell478[13]["summary"])

        cell381 = {g["start"]: g for g in self.explanations[381]}
        self.assertIn("NetworkX", cell381[17]["summary"])
        self.assertTrue(any("Камады" in text for text in cell381[17]["details"][19]))

    def test_audited_general_and_curated_hints(self):
        def details(cell, line):
            return next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])["details"].get(line, [])

        self.assertTrue(any("четвёртом столбце" in text for text in details(47, 3)))
        self.assertTrue(any("ToDtype" in text and "масштабирование значений в 0–1" in text for text in details(82, 5)))
        self.assertTrue(any("после полносвязного слоя" in text and "Linear(2904, 100)" in text for text in details(126, 17)))
        cell184 = {g["start"]: g for g in self.explanations[184]}
        self.assertIn("LeNetFeatExtractor", cell184[14]["summary"])
        self.assertIn("[batch, 16, 6, 6]", cell184[14]["summary"])
        self.assertIn("[batch, 10]", cell184[14]["summary"])
        cell271 = {g["start"]: g for g in self.explanations[271]}
        self.assertIn("мозаику 16×16", cell271[12]["summary"])
        self.assertIn("15×15", cell271[12]["summary"])
        self.assertIn("каждый из трёх одинаковых вызовов", self.explanations[339][-1]["summary"])
        self.assertTrue(any("Граница многострочной строки документации" in text for text in details(342, 8)))
        self.assertTrue(any("размерность раскладки" in text for text in details(381, 20)))
        self.assertTrue(any("масштаб координат раскладки" in text for text in details(381, 20)))
        self.assertTrue(any("начало координат" in text and "среднее позиций" in text for text in details(381, 20)))
        self.assertNotIn("центр масс", " ".join(details(381, 20)))
        self.assertTrue(any("n_fft // 2" in text and "200" in text for text in details(197, 4)))
        self.assertNotIn("центр масс", l06_explanations.KEYWORDS["center"])
        cell461 = {g["start"]: g for g in self.explanations[461]}
        self.assertIn("не ниже порога", cell461[7]["summary"])
        self.assertIn("11-е значение и выше", cell461[9]["summary"])
        self.assertNotIn("топ-10", cell461[9]["summary"])
        self.assertTrue(any("тройка" in text for text in details(217, 9)))
        self.assertTrue(any("вокселей" in text for text in details(217, 11)))

    def test_l06_is_registered_as_live_lecture(self):
        self.assertEqual(l06_explanations.INDEX, 5)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        self.assertEqual(l04_explanations.INDEX, 3)
        self.assertEqual(l05_explanations.INDEX, 4)

    def test_course_explanations_route(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(5)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 149)
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_live_explanations_still_support_previous_lectures(self):
        from backend import live_l02, live_l03

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            l02 = {key: explain_cell(source, live_l02.EXPLANATIONS.get(key, {})) for key, source in live_l02.sources().items()}
            l03 = {key: explain_cell(source, live_l03.EXPLANATIONS.get(key, {})) for key, source in live_l03.sources().items()}
            l04 = l04_explanations.explanations()
            l05 = l05_explanations.explanations()
            l06 = l06_explanations.explanations()
        self.assertEqual(len(l02), 115)
        self.assertEqual(len(l03), 140)
        self.assertEqual(len(l04), 153)
        self.assertEqual(len(l05), 91)
        self.assertEqual(len(l06), 149)
        self.assertEqual(sum(len(groups) for groups in l02.values()), 808)
        self.assertEqual(sum(len(groups) for groups in l03.values()), 1146)
        self.assertEqual(sum(len(groups) for groups in l04.values()), 864)
        self.assertEqual(sum(len(groups) for groups in l05.values()), 529)
        self.assertEqual(sum(len(groups) for groups in l06.values()), 781)


if __name__ == "__main__":
    unittest.main()
