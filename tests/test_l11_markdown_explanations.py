import ast
import importlib
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import (
    l04_explanations,
    l05_explanations,
    l06_explanations,
    l07_explanations,
    l08_explanations,
    l09_explanations,
    l10_explanations,
    l11_explanations,
    live,
    markdown_code,
)


class L11MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l11_explanations.markdown_sources()
            cls.explanations = l11_explanations.markdown_explanations()
            cls.blocks = l11_explanations.markdown_blocks()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_five_python_fenced_blocks_and_no_unlabeled(self):
        from backend.app import notebook, text

        cells = notebook(10)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 535)
        self.assertEqual(len(markdown), 394)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 141)
        all_blocks = []
        for j, source in markdown:
            all_blocks.extend((j, block) for block in markdown_code.fenced_blocks(source))
        self.assertEqual(
            [(j, block.index, block.language) for j, block in all_blocks],
            [(121, 0, "python"), (126, 0, "python"), (197, 0, "python"), (246, 0, "python"), (255, 0, "python")],
        )
        self.assertTrue(all(block.language for _, block in all_blocks))
        self.assertFalse(any("~~~" in source or "<pre" in source or "<code" in source for _, source in markdown))
        self.assertEqual(
            list(self.sources),
            ["md:121:0", "md:126:0", "md:197:0", "md:246:0", "md:255:0"],
        )
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l11_explanations.sources()}))
        self.assertEqual(self.sources["md:121:0"], "kernel_size = 4\nstride = 2")
        self.assertEqual(
            self.sources["md:126:0"],
            "torch.nn.ConvTranspose2d(in_channels, out_channels, kernel_size,\n                         stride=1, padding=0, ...)",
        )
        self.assertEqual(
            self.sources["md:197:0"],
            "Input: Shape (C), (N,C) or (N,C,d1\u200b,d2\u200b,...,dK\u200b) with K≥1 in the case of K-dimensional loss.\n"
            "Target: If containing class indices, shape (), (N) or (N,d1,d2,...,dK)",
        )
        self.assertEqual(len(self.sources["md:246:0"].splitlines()), 26)
        self.assertIn("self.pool2(out3)", self.sources["md:246:0"])
        self.assertIn("padding=0, dilation=1, ...)", self.sources["md:255:0"])
        source_121 = next(src for j, src in markdown if j == 121)
        self.assertIn("```python", source_121)
        self.assertIn("padding = 1", source_121)
        source_197 = next(src for j, src in markdown if j == 197)
        self.assertIn("`nn.CrossEntropyLoss`", source_197)

    def test_all_markdown_lines_covered_and_hints_bound(self):
        self.assertEqual(set(self.explanations), set(self.sources))
        self.assertEqual(set(self.blocks), set(self.sources))
        total_lines = 0
        expected_groups = {
            "md:121:0": 2,
            "md:126:0": 1,
            "md:197:0": 2,
            "md:246:0": 18,
            "md:255:0": 1,
        }
        for key, code in self.sources.items():
            lines = code.splitlines()
            groups = self.explanations[key]
            block = self.blocks[key]
            self.assertEqual(block["id"], key)
            self.assertEqual(block["language"], "python")
            self.assertEqual(block["code"], code)
            self.assertEqual(block["explanations"], groups)
            covered = set()
            previous_end = -1
            for group in groups:
                self.assertTrue(group["summary"].strip())
                self.assertLessEqual(0, group["start"])
                self.assertLessEqual(group["start"], group["end"])
                self.assertLess(group["end"], len(lines))
                self.assertGreater(group["start"], previous_end)
                previous_end = group["end"]
                for text in [group["summary"]] + [t for notes in group["details"].values() for t in notes]:
                    self.assertEqual(text.count("`") % 2, 0, f"{key}: непарные backticks: {text}")
                covered.update(range(group["start"], group["end"] + 1))
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    total_lines += 1
                    self.assertIn(i, covered, f"{key}, строка {i + 1}: {line}")
            self.assertEqual(len(groups), expected_groups[key], key)
        self.assertEqual(total_lines, 26)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 24)
        self.assertEqual(set(l11_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        self.assertEqual(sum(len(items) for items in l11_explanations.MARKDOWN_EXPLANATIONS.values()), 26)

        for key, curated in l11_explanations.MARKDOWN_EXPLANATIONS.items():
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

    def test_markdown_hint_content(self):
        texts = lambda key, line: " ".join(self.texts_for_line(key, line))
        joined121_0 = texts("md:121:0", 0)
        self.assertIn("4", joined121_0)
        self.assertIn("padding=1", joined121_0)
        self.assertIn("2H", joined121_0)
        joined121_1 = texts("md:121:0", 1)
        self.assertIn("Шаг 2", joined121_1)
        joined126_0 = texts("md:126:0", 0)
        self.assertIn("ConvTranspose2d", joined126_0)
        self.assertIn("in_channels", joined126_0)
        joined126_1 = texts("md:126:0", 1)
        self.assertIn("stride=1", joined126_1)
        self.assertIn("padding=0", joined126_1)
        self.assertIn("...", joined126_1)
        self.assertIn("удаляет внешний край", joined126_1)
        joined197_0 = texts("md:197:0", 0)
        self.assertIn("документации", joined197_0)
        self.assertIn("не исполняемый Python", joined197_0)
        self.assertIn("[N,C,H,W]", joined197_0)
        joined197_1 = texts("md:197:0", 1)
        self.assertIn("[N,H,W]", joined197_1)
        self.assertIn("нулевой ширины", joined197_1)
        joined246_0 = texts("md:246:0", 0)
        self.assertIn("U-Net", joined246_0)
        joined246_1 = texts("md:246:0", 1)
        self.assertIn("out1", joined246_1)
        self.assertIn("skip", joined246_1)
        joined246_8 = texts("md:246:0", 8)
        self.assertIn("pool2", joined246_8)
        self.assertIn("опечатка", joined246_8)
        joined246_14 = texts("md:246:0", 14)
        self.assertIn("dim=1", joined246_14)
        self.assertIn("out3", joined246_14)
        self.assertIn("каналов", joined246_14)
        joined246_22 = texts("md:246:0", 22)
        self.assertIn("out1", joined246_22)
        self.assertIn("skip", joined246_22)
        joined246_25 = texts("md:246:0", 25)
        self.assertIn("ReLU", joined246_25)
        joined255_0 = texts("md:255:0", 0)
        self.assertIn("Conv2d", joined255_0)
        self.assertIn("stride=1", joined255_0)
        joined255_1 = texts("md:255:0", 1)
        self.assertIn("dilation=1", joined255_1)
        self.assertIn("...", joined255_1)
        self.assertIn("не исполняется", joined255_1)

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l11_explanations.INDEX, 10)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(10)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 5)
        self.assertEqual(result["blocks"]["md:246:0"]["explanations"], self.explanations["md:246:0"])
        self.assertEqual(result["blocks"]["md:126:0"]["code"], self.sources["md:126:0"])
        self.assertEqual(len(module.course_explanations(10)["explanations"]), 141)
        for index in (1, 2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
        tree = ast.parse(Path(l11_explanations.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "MARKDOWN_EXPLANATIONS":
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в MARKDOWN_EXPLANATIONS")

    def test_previous_markdown_lectures_are_unchanged(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertEqual(list(l04_explanations.markdown_sources()), ["md:277:0"])
            self.assertEqual(len(l05_explanations.markdown_sources()), 17)
            self.assertEqual(list(l06_explanations.markdown_sources()), ["md:194:0", "md:216:0"])
            self.assertEqual(len(l07_explanations.markdown_sources()), 11)
            self.assertEqual(l08_explanations.markdown_sources(), {})
            self.assertEqual(list(l09_explanations.markdown_sources()), ["md:263:0", "md:263:1"])
            self.assertEqual(list(l10_explanations.markdown_sources()), ["md:400:0"])
            self.assertEqual(len(l04_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l05_explanations.markdown_blocks()), 17)
            self.assertEqual(len(l06_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l07_explanations.markdown_blocks()), 11)
            self.assertEqual(l08_explanations.markdown_blocks(), {})
            self.assertEqual(len(l09_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l10_explanations.markdown_blocks()), 1)


if __name__ == "__main__":
    unittest.main()
