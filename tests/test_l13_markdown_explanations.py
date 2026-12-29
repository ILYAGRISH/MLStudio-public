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
    live,
    markdown_code,
)


class L13MarkdownExplanationsTests(unittest.TestCase):
    def test_l13_markdown_has_no_python_or_unlabeled_fenced_blocks(self):
        from backend.app import notebook, text

        cells = notebook(12)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 371)
        self.assertEqual(len(markdown), 278)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 93)
        all_blocks = []
        for j, source in markdown:
            all_blocks.extend((j, block) for block in markdown_code.fenced_blocks(source))
            self.assertNotIn("```", source, f"markdown cell {j}")
            self.assertNotIn("~~~", source, f"markdown cell {j}")
            self.assertNotIn("<pre", source.lower(), f"markdown cell {j}")
            self.assertNotIn("<code", source.lower(), f"markdown cell {j}")
        self.assertEqual(all_blocks, [])
        self.assertEqual(markdown_code.python_fenced_blocks("\n".join(s for _, s in markdown)), [])
        self.assertEqual(l13_explanations.markdown_sources(), {})
        self.assertEqual(l13_explanations.markdown_explanations(), {})
        self.assertEqual(l13_explanations.markdown_blocks(), {})
        self.assertEqual(l13_explanations.MARKDOWN_EXPLANATIONS, {})

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l13_explanations.INDEX, 12)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(12)
        self.assertEqual(result, {"blocks": {}})
        self.assertEqual(module.course_explanations(12)["explanations"], l13_explanations.explanations())
        for index in (2, 15, 16):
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
            self.assertEqual(
                list(l11_explanations.markdown_sources()),
                ["md:121:0", "md:126:0", "md:197:0", "md:246:0", "md:255:0"],
            )
            self.assertEqual(list(l12_explanations.markdown_sources()), ["md:70:0"])
            self.assertEqual(len(l12_explanations.markdown_sources()), 1)
            self.assertEqual(len(l12_explanations.MARKDOWN_EXPLANATIONS), 1)
            self.assertEqual(len(l12_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l05_explanations.markdown_blocks()), 17)
            self.assertEqual(len(l06_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l07_explanations.markdown_blocks()), 11)
            self.assertEqual(len(l09_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l10_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l11_explanations.markdown_blocks()), 5)


if __name__ == "__main__":
    unittest.main()
