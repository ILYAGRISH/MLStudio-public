import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l06_explanations, live, markdown_code
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L06MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l06_explanations.markdown_sources()
            cls.explanations = l06_explanations.markdown_explanations()
            cls.blocks = l06_explanations.markdown_blocks()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_all_markdown_python_blocks_covered(self):
        expected = ["md:194:0", "md:216:0"]
        self.assertEqual(list(self.sources), expected)
        self.assertEqual(set(self.explanations), set(expected))
        self.assertEqual(set(self.blocks), set(expected))
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l06_explanations.sources()}))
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
        self.assertEqual(meaningful, 10)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 2)

    def test_original_code_text_is_preserved(self):
        self.assertEqual(
            self.sources["md:194:0"],
            "torch.nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, ...)",
        )
        self.assertTrue(self.sources["md:216:0"].startswith(" torch.nn.Conv3d(in_channels,"))
        self.assertIn('padding_mode="zeros")\n', self.sources["md:216:0"])
        self.assertEqual(self.sources["md:216:0"].count("\n"), 9)

    def test_every_markdown_curated_hint_is_bound(self):
        self.assertEqual(set(l06_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l06_explanations.MARKDOWN_EXPLANATIONS.values())
        self.assertEqual(hints, 10)
        for key, curated in l06_explanations.MARKDOWN_EXPLANATIONS.items():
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

    def test_signatures_parameters_shapes_and_typo_preserved(self):
        conv1d = " ".join(group_texts(self.explanations["md:194:0"][0]))
        self.assertIn("torch.nn.Conv1d", conv1d)
        self.assertIn("(N, C_in, L)", conv1d)
        self.assertIn("(N, C_out, L_out)", conv1d)
        self.assertIn("dilation", conv1d)
        self.assertIn("padding_mode", conv1d)
        self.assertIn("nn.Conv1d(1, 16, 3, stride=2)", conv1d)

        # Многоточие — не исполняемый аргумент, а заполнитель сигнатуры;
        # для разбора используется безопасная копия, оригинал сохранён.
        self.assertIn("...", self.sources["md:194:0"])
        self.assertIn("...", conv1d)

        self.assertIn("torch.nn.Conv3d", self.texts_for_line("md:216:0", 0)[0])
        self.assertIn("(N, C_in, D, H, W)", self.texts_for_line("md:216:0", 0)[0])
        self.assertIn("(3, 5, 2)", " ".join(self.texts_for_line("md:216:0", 2)))
        self.assertIn("(2, 1, 1)", " ".join(self.texts_for_line("md:216:0", 3)))
        self.assertIn("(4, 2, 0)", " ".join(self.texts_for_line("md:216:0", 4)))
        self.assertIn("depthwise", " ".join(self.texts_for_line("md:216:0", 6)))
        self.assertIn("padding_mode", " ".join(self.texts_for_line("md:216:0", 8)))
        self.assertIn("reflect", " ".join(self.texts_for_line("md:216:0", 8)))

    def test_markdown_blocks_route_and_live_mode(self):
        self.assertEqual(l06_explanations.INDEX, 5)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(5)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual(result["blocks"]["md:194:0"]["code"], self.sources["md:194:0"])
        self.assertEqual(result["blocks"]["md:216:0"]["code"], self.sources["md:216:0"])
        self.assertEqual(len(module.course_explanations(5)["explanations"]), 149)
        self.assertEqual(len(module.course_markdown_explanations(6)["blocks"]), 11)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
