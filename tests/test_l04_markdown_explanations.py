import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l04_explanations, live
from backend.live_explanations import explain_cell


class L04MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l04_explanations.markdown_sources()
            cls.explanations = l04_explanations.markdown_explanations()
            cls.blocks = l04_explanations.markdown_blocks()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_all_markdown_python_blocks_covered(self):
        expected = ["md:277:0"]
        self.assertEqual(list(self.sources), expected)
        self.assertEqual(set(self.explanations), set(expected))
        self.assertEqual(set(self.blocks), set(expected))
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l04_explanations.sources()}))
        meaningful = 0
        for key, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[key]
            self.assertTrue(groups, f"{key}: нет пояснений")
            covered = set()
            previous_end = -1
            for group in groups:
                self.assertTrue(group["summary"].strip(), f"{key}: пустое описание")
                self.assertLessEqual(0, group["start"], f"{key}: start")
                self.assertLessEqual(group["start"], group["end"], f"{key}: end")
                self.assertLess(group["end"], len(lines), f"{key}: выход за границы")
                self.assertGreater(group["start"], previous_end, f"{key}: пересечение групп")
                previous_end = group["end"]
                for line in group["details"]:
                    self.assertTrue(group["start"] <= line <= group["end"], f"{key}: детали вне группы")
                covered.update(range(group["start"], group["end"] + 1))
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    meaningful += 1
                    self.assertIn(i, covered, f"{key}, строка {i + 1}: {line}")
            block = self.blocks[key]
            self.assertEqual(block["id"], key)
            self.assertEqual(block["code"], source)
            self.assertEqual(block["language"], "python")
            self.assertEqual(block["explanations"], groups)
            cell, index = key.split(":")[1:]
            self.assertEqual(str(block["cell"]), cell)
            self.assertEqual(str(block["block"]), index)
        self.assertEqual(meaningful, 6)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 1)

    def test_original_code_text_is_preserved(self):
        source = self.sources["md:277:0"]
        self.assertEqual(
            source,
            'data.pivot_table(\n'
            '    index="index",\n'
            '    columns=["columns"],  \n'
            '    values=["values"],  \n'
            '    aggfunc=["mean"],  \n'
            ')',
        )
        self.assertEqual(source.count("\n"), 5)
        self.assertTrue(source.endswith(")"))
        self.assertIn('columns=["columns"],  \n', source)
        self.assertIn('values=["values"],  \n', source)
        self.assertIn('aggfunc=["mean"],  \n', source)

    def test_every_markdown_curated_hint_is_bound(self):
        self.assertEqual(set(l04_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l04_explanations.MARKDOWN_EXPLANATIONS.values())
        self.assertEqual(hints, 6)
        for key, curated in l04_explanations.MARKDOWN_EXPLANATIONS.items():
            lines = self.sources[key].splitlines()
            groups = self.explanations[key]
            for prefix, hint in curated.items():
                matches = [
                    i for i, line in enumerate(lines)
                    if line.strip().startswith(prefix) and not line.strip().startswith("#")
                ]
                self.assertTrue(matches, f"{key}: подсказка не найдена: {prefix!r}")
                bound = False
                for i in matches:
                    for group in groups:
                        if not group["start"] <= i <= group["end"]:
                            continue
                        if i == group["start"] and group["summary"] == hint:
                            bound = True
                        if hint in group["details"].get(i, []):
                            bound = True
                self.assertTrue(bound, f"{key}: подсказка не привязана: {prefix!r}")

    def test_parameters_and_placeholder_names_explained(self):
        summary = " ".join(self.texts_for_line("md:277:0", 0))
        self.assertIn("pivot_table", summary)
        self.assertIn("условные", summary)
        self.assertIn("Family_Size", summary)
        index_line = " ".join(self.texts_for_line("md:277:0", 1))
        self.assertIn("строками сводной таблицы", index_line)
        columns_line = " ".join(self.texts_for_line("md:277:0", 2))
        self.assertIn("новыми столбцами", columns_line)
        self.assertIn("columns", columns_line)
        values_line = " ".join(self.texts_for_line("md:277:0", 3))
        self.assertIn("агрегация", values_line)
        agg_line = " ".join(self.texts_for_line("md:277:0", 4))
        self.assertIn("mean", agg_line)
        close_line = " ".join(self.texts_for_line("md:277:0", 5))
        self.assertIn("Закрывает вызов", close_line)

    def test_markdown_blocks_route_and_live_mode(self):
        self.assertEqual(l04_explanations.INDEX, 3)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(3)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 1)
        self.assertEqual(result["blocks"]["md:277:0"]["code"], self.sources["md:277:0"])
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_markdown_explanations(4)["blocks"]), 17)
        self.assertEqual(len(module.course_markdown_explanations(5)["blocks"]), 2)
        self.assertEqual(len(module.course_markdown_explanations(6)["blocks"]), 11)
        for index in (1, 2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
