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
    l11_explanations,
    l12_explanations,
    l13_explanations,
    l14_explanations,
    l15_explanations,
    live,
    markdown_code,
)


class L15MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l15_explanations.markdown_sources()
            cls.explanations = l15_explanations.markdown_explanations()
            cls.blocks = l15_explanations.markdown_blocks()

    def test_l15_markdown_has_no_fenced_blocks_at_all(self):
        from backend.app import notebook, text

        cells = notebook(14)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 282)
        self.assertEqual(len(markdown), 230)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 52)
        blocked = []
        for j, source in markdown:
            for block in markdown_code.fenced_blocks(source):
                blocked.append((j, block.index, block.language))
            self.assertNotIn("```", source, f"markdown cell {j}")
            self.assertNotIn("~~~", source, f"markdown cell {j}")
            self.assertNotIn("<pre", source.lower(), f"markdown cell {j}")
            self.assertNotIn("<code", source.lower(), f"markdown cell {j}")
        self.assertEqual(blocked, [])
        self.assertEqual(l15_explanations.MARKDOWN_EXPLANATIONS, {})
        self.assertEqual(self.sources, {})
        self.assertEqual(self.explanations, {})
        self.assertEqual(self.blocks, {})
        self.assertEqual(l15_explanations._markdown_fenced_blocks(), [])

    def test_markdown_helpers_are_reused_and_unlabeled_blocks_supported(self):
        groups = l15_explanations._line_groups(
            "x = 1\n\n# comment\ny = 2\n",
            {"x = 1": "первая", "y = 2": "вторая"},
        )
        self.assertEqual(
            [(g["start"], g["end"], g["summary"], g["details"]) for g in groups],
            [(0, 0, "первая", {}), (3, 3, "вторая", {})],
        )
        with self.assertRaises(ValueError):
            l15_explanations._line_groups("x = 1\n", {})
        # Общий разборщик видит и блок без метки языка, и python-блок; L15 их не содержит.
        blocks = markdown_code.fenced_blocks("```\nx = 1\n```\n\n```python\ny = 2\n```\n")
        self.assertEqual([(b.language, b.code) for b in blocks], [("", "x = 1"), ("python", "y = 2")])

    def test_markdown_route_and_live_mode(self):
        self.assertEqual(l15_explanations.INDEX, 14)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(14)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(result["blocks"], {})
        self.assertEqual(len(module.course_explanations(14)["explanations"]), 52)
        for index in (1, 2, 15, 16):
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
            self.assertEqual(list(l10_explanations.markdown_sources()), ["md:400:0"])
            self.assertEqual(list(l11_explanations.markdown_sources()), ["md:121:0", "md:126:0", "md:197:0", "md:246:0", "md:255:0"])
            self.assertEqual(list(l12_explanations.markdown_sources()), ["md:70:0"])
            self.assertEqual(l13_explanations.markdown_sources(), {})
            self.assertEqual(list(l14_explanations.markdown_sources()), ["md:73:0", "md:87:0"])


if __name__ == "__main__":
    unittest.main()
