import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import (
    l04_explanations,
    l05_explanations,
    l06_explanations,
    l07_explanations,
    l08_explanations,
    l09_explanations,
    l10_explanations,
    live,
    markdown_code,
)


class L10MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l10_explanations.markdown_sources()
            cls.explanations = l10_explanations.markdown_explanations()
            cls.blocks = l10_explanations.markdown_blocks()

    def test_only_one_python_fenced_block_in_cell_400_and_no_unlabeled(self):
        from backend.app import notebook, text

        cells = notebook(9)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 420)
        self.assertEqual(len(markdown), 292)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 128)
        all_blocks = []
        for j, source in markdown:
            all_blocks.extend((j, block) for block in markdown_code.fenced_blocks(source))
        self.assertEqual([(j, block.index, block.language) for j, block in all_blocks], [(400, 0, "python")])
        self.assertTrue(all(block.language for _, block in all_blocks))
        self.assertFalse(any("~~~" in source or "<pre" in source or "<code" in source for _, source in markdown))
        self.assertEqual(list(self.sources), ["md:400:0"])
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l10_explanations.sources()}))
        self.assertEqual(
            self.sources["md:400:0"],
            'import torch\n\nmodel = torch.hub.load(\n    "facebookresearch/deit:main", "deit_base_patch16_384", pretrained=True\n)',
        )
        source = next(src for j, src in markdown if j == 400)
        self.assertIn("Также можно загрузить модель с [pytorch-hub", source)
        self.assertIn("```python", source)

    def test_all_markdown_lines_covered_and_hints_bound(self):
        self.assertEqual(set(self.explanations), set(self.sources))
        self.assertEqual(set(self.blocks), set(self.sources))
        total_lines = 0
        for key, code in self.sources.items():
            lines = code.splitlines()
            groups = self.explanations[key]
            block = self.blocks[key]
            self.assertEqual(block["id"], key)
            self.assertEqual(block["cell"], 400)
            self.assertEqual(block["block"], 0)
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
        self.assertEqual(total_lines, 4)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 2)
        self.assertEqual([len(self.explanations["md:400:0"])], [2])
        self.assertEqual(set(l10_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        self.assertEqual(sum(len(items) for items in l10_explanations.MARKDOWN_EXPLANATIONS.values()), 4)

        for key, curated in l10_explanations.MARKDOWN_EXPLANATIONS.items():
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
        texts = lambda key, line: [
            g["summary"] if line == g["start"] else ""
            for g in self.explanations[key]
            if g["start"] <= line <= g["end"]
        ] + next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])["details"].get(line, [])
        joined0 = " ".join(texts("md:400:0", 0))
        self.assertIn("PyTorch", joined0)
        self.assertIn("не исполняется", joined0)
        joined2 = " ".join(texts("md:400:0", 2))
        self.assertIn("torch.hub.load", joined2)
        self.assertIn("facebookresearch/deit:main", joined2)
        joined3 = " ".join(texts("md:400:0", 3))
        self.assertIn("deit_base_patch16_384", joined3)
        self.assertIn("384×384", joined3)
        self.assertIn("pretrained=True", joined3)
        self.assertIn("timm", joined3)
        joined4 = " ".join(texts("md:400:0", 4))
        self.assertIn("torch.hub.load", joined4)
        self.assertIn("PyTorch Hub", joined4)

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l10_explanations.INDEX, 9)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(9)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 1)
        self.assertEqual(result["blocks"]["md:400:0"]["explanations"], self.explanations["md:400:0"])
        self.assertEqual(len(module.course_explanations(9)["explanations"]), 128)
        for index in (1, 2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_previous_markdown_lectures_are_unchanged(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertEqual(list(l04_explanations.markdown_sources()), ["md:277:0"])
            self.assertEqual(len(l05_explanations.markdown_sources()), 17)
            self.assertEqual(list(l06_explanations.markdown_sources()), ["md:194:0", "md:216:0"])
            self.assertEqual(len(l07_explanations.markdown_sources()), 11)
            self.assertEqual(l08_explanations.markdown_sources(), {})
            self.assertEqual(list(l09_explanations.markdown_sources()), ["md:263:0", "md:263:1"])
            self.assertEqual(len(l04_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l05_explanations.markdown_blocks()), 17)
            self.assertEqual(len(l06_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l07_explanations.markdown_blocks()), 11)
            self.assertEqual(l08_explanations.markdown_blocks(), {})
            self.assertEqual(len(l09_explanations.markdown_blocks()), 2)


if __name__ == "__main__":
    unittest.main()
