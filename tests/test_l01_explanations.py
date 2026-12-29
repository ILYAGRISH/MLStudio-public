import ast
import importlib
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import l01_explanations, live, markdown_code


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L01ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l01_explanations.sources()
            cls.explanations = l01_explanations.explanations()

    def texts_for_line(self, cell, line):
        group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def assertLine(self, cell, line, needle, label):
        line -= 1
        texts = self.texts_for_line(cell, line)
        self.assertTrue(
            any(needle in text for text in texts),
            f"{label}: не найдено {needle!r} в {texts!r}",
        )

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 58)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook, text

        cells = notebook(0)
        self.assertEqual(len(cells), 340)
        self.assertEqual(sum(c["cell_type"] == "code" for c in cells), 58)
        self.assertEqual(sum(c["cell_type"] == "markdown" for c in cells), 282)
        self.assertEqual(catalog()[0]["title"], "Введение в машинное обучение")
        self.assertEqual(catalog()[0]["code"], 58)
        meaningful = 0
        groups_count = 0
        for cell, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[cell]
            self.assertTrue(groups, f"cell-{cell}: нет пояснений")
            groups_count += len(groups)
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
        self.assertEqual(meaningful, 464)
        self.assertEqual(groups_count, 350)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l01_explanations.EXPLANATIONS), set(self.sources))
        self.assertEqual(sum(len(items) for items in l01_explanations.EXPLANATIONS.values()), 445)
        tree = ast.parse(Path(l01_explanations.__file__).read_text(encoding="utf-8"))
        found = False
        for node in tree.body:
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "EXPLANATIONS"
            ):
                found = True
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в EXPLANATIONS")
        self.assertTrue(found)
        for cell, curated in l01_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            groups = self.explanations[cell]
            for prefix, hint in curated.items():
                matches = [
                    i
                    for i, line in enumerate(lines)
                    if line.strip().startswith(prefix) and not line.strip().startswith("#")
                ]
                self.assertTrue(matches, f"cell-{cell}: подсказка не найдена: {prefix!r}")
                bound = any(
                    (i == group["start"] and group["summary"] == hint)
                    or hint in group["details"].get(i, [])
                    for i in matches
                    for group in groups
                    if group["start"] <= i <= group["end"]
                )
                self.assertTrue(bound, f"cell-{cell}: подсказка не привязана: {prefix!r}")
            for i, line in enumerate(lines):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next((text for prefix, text in curated.items() if value.startswith(prefix)), None)
                self.assertIsNotNone(hint, f"cell-{cell}, строка {i + 1}: нет авторской подсказки")
                self.assertIn(hint, self.texts_for_line(cell, i), f"cell-{cell}, строка {i + 1}")

    def test_original_code_text_is_preserved(self):
        self.assertIn("x, y = load_wine(return_X_y=True, as_frame=True)", self.sources[122])
        self.assertIn("pairwise_dist = pairwise_distances([obj_0, obj_1, obj_2], metric=\"manhattan\")", self.sources[142])
        self.assertIn("data = pd.concat([x, y], axis=1)", self.sources[144])
        self.assertIn("knn = KNeighborsClassifier(n_neighbors=6, metric=\"chebyshev\")", self.sources[149])
        self.assertIn("kf = KFold(n_splits=3, random_state=42, shuffle=True)", self.sources[191])
        self.assertIn("cv = StratifiedKFold(n_splits=5)", self.sources[199])
        self.assertIn("model = GridSearchCV(", self.sources[213])
        self.assertIn("model = RandomizedSearchCV(", self.sources[228])
        self.assertIn("y_pred = knn_regressor.predict(x_val)", self.sources[312])

    def test_loading_wine_and_distances(self):
        self.assertLine(122, 3, "178", "cell-122 wine size")
        self.assertLine(122, 3, "as_frame=True", "cell-122 frame option")
        self.assertLine(122, 5, "первые 3 строки", "cell-122 head(3)")
        self.assertLine(124, 1, "array([0, 1, 2])", "cell-124 unique classes")
        self.assertLine(126, 4, "59, 71 и 48", "cell-126 class balance")
        self.assertLine(138, 5, "iloc", "cell-138 iloc row")
        self.assertLine(138, 9, "[0, 1, 170]", "cell-138 multi row selection")
        self.assertLine(140, 1, "y[170]", "cell-140 labels")
        self.assertLine(142, 5, "3×3", "cell-142 pairwise matrix")
        self.assertLine(142, 5, "L1", "cell-142 manhattan")
        self.assertLine(144, 4, "target", "cell-144 concat target caveat")
        self.assertLine(144, 4, "нежелательно", "cell-144 target leakage caveat")
        self.assertLine(144, 4, "номинальн", "cell-144 nominal labels caveat")
        self.assertLine(144, 12, "делит на 2.0", "cell-144 division")
        self.assertLine(144, 12, "|i-j|/2", "cell-144 exact target contribution after /2")
        self.assertLine(144, 12, "0.5", "cell-144 adjacent class contribution")
        self.assertLine(144, 12, "номинальн", "cell-144 arbitrary label order caveat")
        self.assertNotIn("добавляется 1", " ".join(self.texts_for_line(144, 11)))

    def test_knn_accuracy_split_and_stratification(self):
        self.assertLine(149, 4, "Чебышёва", "cell-149 metric")
        self.assertLine(149, 4, "Чётное k=6", "cell-149 even k tie")
        self.assertLine(149, 6, "77.53%", "cell-149 saved accuracy")
        self.assertLine(149, 6, "тренировочная", "cell-149 train evaluation caveat")
        self.assertLine(154, 8, "100%", "cell-154 k=1 memorization")
        self.assertLine(154, 20, "обучающей выборке", "cell-154 biased evaluation caveat")
        self.assertLine(162, 4, "142", "cell-162 train size")
        self.assertLine(162, 6, "18", "cell-162 val/test size")
        self.assertLine(163, 4, "100.00%", "cell-163 train accuracy")
        self.assertLine(163, 5, "66.67%", "cell-163 val accuracy")
        self.assertLine(163, 6, "77.78%", "cell-163 test accuracy")
        self.assertLine(169, 11, "y_train", "cell-169 print_split_stat uses y labels")
        self.assertLine(171, 3, "(150, 4)", "cell-171 iris shape")
        self.assertLine(173, 2, "shuffle=False", "cell-173 ordered split")
        self.assertLine(173, 5, "класс 2", "cell-173 missing class")
        self.assertLine(175, 2, "стратификации", "cell-175 shuffle alone insufficient")
        self.assertLine(177, 2, "стратификац", "cell-177 stratify")
        self.assertLine(177, 5, "25", "cell-177 preserved proportions")

    def test_function_kfold_and_cross_validation(self):
        self.assertLine(182, 17, "train_test_split", "cell-182 split")
        self.assertLine(182, 19, "train_test_split", "cell-182 closing note")
        self.assertLine(182, 22, "30", "cell-182 arange")
        self.assertLine(182, 31, "k - 1", "cell-182 index shift")
        self.assertLine(182, 33, "accuracy_score", "cell-182 closing accuracy_score")
        self.assertLine(182, 45, "Выводит график", "cell-182 show plot")
        self.assertLine(183, 1, "seed 42", "cell-183 call")
        self.assertLine(184, 1, "seed 4", "cell-184 call")
        self.assertLine(191, 7, "shuffle", "cell-191 default false")
        self.assertLine(191, 8, "индексы", "cell-191 split returns indices")
        self.assertLine(191, 12, "random_state", "cell-191 shuffle seed required")
        self.assertLine(199, 16, "5 accuracy", "cell-199 cv scores")
        self.assertLine(199, 16, "Тест не используется", "cell-199 no test leakage")
        self.assertLine(200, 3, "ddof=0", "cell-200 population std")
        self.assertLine(201, 7, "set_axis", "cell-201 set_axis copy")
        self.assertLine(202, 1, "0.975", "cell-202 result table")

    def test_grid_and_randomized_search(self):
        self.assertLine(211, 2, "800", "cell-211 800/200 split")
        self.assertLine(213, 14, "KFold", "cell-213 cv")
        self.assertLine(213, 16, "30", "cell-213 neighbors grid")
        self.assertLine(213, 19, "120", "cell-213 combinations")
        self.assertLine(213, 23, "600", "cell-213 fits count")
        self.assertLine(213, 23, "Тестовые 200", "cell-213 test untouched")
        self.assertLine(215, 2, "30", "cell-215 boundary k")
        self.assertLine(217, 3, "95.5", "cell-217 test accuracy")
        self.assertLine(221, 3, "не число соседей", "cell-221 x axis caveat")
        self.assertLine(221, 9, "какая метрика", "cell-221 metric plot meaning")
        self.assertNotIn("чередуются", " ".join(self.texts_for_line(221, 8)))
        self.assertLine(225, 2, "последний проверенный", "cell-225 leaked params caveat")
        self.assertLine(225, 2, "manhattan", "cell-225 actual title mismatch")
        self.assertLine(228, 15, "100", "cell-228 n_iter")
        self.assertLine(228, 15, "120", "cell-228 discrete combinations")
        self.assertLine(228, 25, "random_state", "cell-228 reproducibility caveat")
        self.assertLine(230, 1, "manhattan", "cell-230 output")
        self.assertLine(233, 3, "95.0", "cell-233 test accuracy")

    def test_classification_metrics_and_plots(self):
        self.assertLine(249, 16, "430", "cell-249 balanced correct count")
        self.assertLine(249, 21, "450 нулей", "cell-249 all predicted class 0")
        self.assertLine(249, 42, "0.96", "cell-249 accuracy balanced")
        self.assertLine(249, 45, "0.96", "cell-249 accuracy unbalanced")
        self.assertLine(250, 2, "0.96", "cell-250 balanced balanced")
        self.assertLine(250, 5, "0.33", "cell-250 unbalanced balanced")
        self.assertLine(256, 6, "0.5", "cell-256 precision")
        self.assertLine(256, 7, "0.667", "cell-256 recall")
        self.assertLine(263, 5, "macro avg", "cell-263 report")
        self.assertLine(278, 5, "56 единиц и 44 нуля", "cell-278 synthetic labels")
        self.assertLine(278, 8, "0.84", "cell-278 expected AUC")
        self.assertLine(280, 3, "0.84", "cell-280 AUC")
        self.assertLine(280, 3, "ожидаемый уровень", "cell-280 AUC 0.5 baseline")
        self.assertLine(280, 11, "случайного ранжирования", "cell-280 diagonal baseline")
        self.assertIn("не обязательно означает", l01_explanations.CALLS["roc_auc_score"])
        self.assertLine(280, 7, "порогов", "cell-280 roc_curve arrays")
        self.assertLine(282, 1, "первого элемента", "cell-282 drop first point")
        self.assertLine(285, 4, "пороги", "cell-285 PR curve")
        self.assertLine(285, 5, "0.56", "cell-285 PR baseline")
        self.assertLine(285, 5, "ROC-AUC", "cell-285 ROC baseline contrast")
        self.assertLine(290, 7, "support", "cell-290 multiclass report")
        self.assertLine(298, 2, "[0, 1, 1, 1]", "cell-298 multilabel true")
        self.assertLine(300, 3, "4 матрицы", "cell-300 per-class matrices")
        self.assertLine(300, 3, "TN, FP", "cell-300 matrix order")

    def test_regression_metrics(self):
        self.assertLine(308, 7, "y = 2 + 3x", "cell-308 linear law")
        self.assertLine(308, 7, "−0.5 до 0.5", "cell-308 noise range")
        self.assertLine(310, 4, "random_state", "cell-310 reproducibility caveat")
        self.assertLine(312, 3, "k=3", "cell-312 neighbors")
        self.assertLine(312, 5, "усредняет", "cell-312 regression meaning")
        self.assertLine(316, 1, "0.326", "cell-316 manual MAE")
        self.assertLine(318, 5, "длина отрезка", "cell-318 residual segments")
        self.assertLine(321, 3, "0.326", "cell-321 sklearn MAE matches")
        self.assertLine(324, 3, "0.145", "cell-324 MSE")
        self.assertLine(324, 3, "квадратных", "cell-324 MSE units")
        self.assertLine(328, 3, "0.380", "cell-328 RMSE")
        self.assertLine(332, 3, "0.828", "cell-332 R2")
        self.assertLine(337, 9, "0.046", "cell-337 overprediction MSLE")
        self.assertLine(337, 9, "log1p", "cell-337 log1p")
        self.assertLine(337, 12, "0.100", "cell-337 underprediction MSLE")
        self.assertLine(337, 12, "недопустимы", "cell-337 nonnegative caveat")

    def test_markdown_empty_and_static_audit(self):
        from backend.app import notebook, text

        markdown = [text(c) for c in notebook(0) if c["cell_type"] == "markdown"]
        self.assertEqual(len(markdown), 282)
        self.assertEqual(
            [(j, b) for j, source in enumerate(markdown) for b in markdown_code.fenced_blocks(source)],
            [],
        )
        for source in markdown:
            self.assertNotIn("```", source)
            self.assertNotIn("~~~", source)
        self.assertEqual(l01_explanations.MARKDOWN_EXPLANATIONS, {})
        self.assertEqual(l01_explanations.markdown_sources(), {})
        self.assertEqual(l01_explanations.markdown_explanations(), {})
        self.assertEqual(l01_explanations.markdown_blocks(), {})
        module_source = Path(l01_explanations.__file__).read_text(encoding="utf-8")
        tree = ast.parse(module_source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        self.assertEqual(imported, {"warnings", "live_explanations", "app", "markdown_code"})
        self.assertNotIn("subprocess", module_source)
        self.assertNotIn("nbclient", module_source)

    def test_route_and_live_mode(self):
        self.assertEqual(l01_explanations.INDEX, 0)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(0)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 58)
        self.assertEqual(result["explanations"][142], self.explanations[142])
        blocks = module.course_markdown_explanations(0)
        self.assertEqual(blocks, {"blocks": {}})
        for index in (1, 2, 15, 16):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
