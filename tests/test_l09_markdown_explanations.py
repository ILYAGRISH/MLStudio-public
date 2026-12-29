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
    live,
    markdown_code,
)


class L09MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l09_explanations.markdown_sources()
            cls.explanations = l09_explanations.markdown_explanations()
            cls.blocks = l09_explanations.markdown_blocks()

    def test_only_two_python_fenced_blocks_in_cell_263_and_no_unlabeled(self):
        from backend.app import notebook, text

        cells = notebook(8)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 418)
        self.assertEqual(len(markdown), 307)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 111)
        all_blocks = []
        for j, source in markdown:
            all_blocks.extend((j, block) for block in markdown_code.fenced_blocks(source))
        self.assertEqual([(j, block.index, block.language) for j, block in all_blocks], [(263, 0, "python"), (263, 1, "python")])
        self.assertTrue(all(block.language for _, block in all_blocks))
        self.assertEqual(list(self.sources), ["md:263:0", "md:263:1"])
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l09_explanations.sources()}))
        self.assertEqual(
            self.sources["md:263:0"],
            'import gensim.downloader as api\n\nglove = api.load(\n    "glove-wiki-gigaword-100"\n)  # lighter faster model, but working not so good ("glove-twitter-25")',
        )
        self.assertEqual(
            self.sources["md:263:1"],
            '# Result of woman + king - man:\nglove.most_similar(positive=["woman", "king"], negative=["man"])',
        )
        source = next(src for j, src in markdown if j == 263)
        self.assertIn("Так можно загрузить векторные представления с длиной 100:", source)
        self.assertIn("В библиотеке реализована функиця `most_similar()`", source)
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
            self.assertEqual(block["cell"], 263)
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
        self.assertEqual(total_lines, 5)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 3)
        self.assertEqual([len(self.explanations["md:263:0"]), len(self.explanations["md:263:1"])], [2, 1])
        self.assertEqual(set(l09_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        self.assertEqual(sum(len(items) for items in l09_explanations.MARKDOWN_EXPLANATIONS.values()), 5)

        for key, curated in l09_explanations.MARKDOWN_EXPLANATIONS.items():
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
        joined0 = " ".join(texts("md:263:0", 2))
        self.assertIn("api.load", joined0)
        self.assertIn("glove-wiki-gigaword-100", " ".join(texts("md:263:0", 3)))
        self.assertIn("100", " ".join(texts("md:263:0", 3)))
        self.assertIn("glove-twitter-25", " ".join(texts("md:263:0", 4)))
        self.assertIn("glove", " ".join(texts("md:263:0", 4)))
        joined1 = " ".join(texts("md:263:1", 1))
        self.assertIn("woman + king − man", joined1)
        self.assertIn("top-10", joined1)
        self.assertIn("most_similar", joined1)

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l09_explanations.INDEX, 8)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(8)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual(result["blocks"]["md:263:0"]["explanations"], self.explanations["md:263:0"])
        self.assertEqual(result["blocks"]["md:263:1"]["explanations"], self.explanations["md:263:1"])
        self.assertEqual(len(module.course_explanations(8)["explanations"]), 111)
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
            self.assertEqual(len(l04_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l05_explanations.markdown_blocks()), 17)
            self.assertEqual(len(l06_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l07_explanations.markdown_blocks()), 11)
            self.assertEqual(l08_explanations.markdown_blocks(), {})


if __name__ == "__main__":
    unittest.main()
