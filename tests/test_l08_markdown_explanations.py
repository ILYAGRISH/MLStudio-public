import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l04_explanations, l05_explanations, l06_explanations, l07_explanations, l08_explanations, live, markdown_code


class L08MarkdownExplanationsTests(unittest.TestCase):
    def test_l08_markdown_has_no_python_or_unlabeled_fenced_blocks(self):
        from backend.app import notebook, text

        cells = notebook(7)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 310)
        self.assertEqual(len(markdown), 250)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 60)
        all_blocks = []
        for j, source in markdown:
            all_blocks.extend((j, block) for block in markdown_code.fenced_blocks(source))
            self.assertNotIn("```", source)
            self.assertNotIn("~~~", source)
            self.assertNotIn("<pre", source)
            self.assertNotIn("<code", source)
        self.assertEqual(all_blocks, [])
        self.assertEqual(l08_explanations.markdown_sources(), {})
        self.assertEqual(l08_explanations.markdown_explanations(), {})
        self.assertEqual(l08_explanations.markdown_blocks(), {})
        self.assertEqual(l08_explanations.MARKDOWN_EXPLANATIONS, {})

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l08_explanations.INDEX, 7)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(7)
        self.assertEqual(result, {"blocks": {}})
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_previous_markdown_lectures_are_unchanged(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertEqual(
                list(l04_explanations.markdown_sources()), ["md:277:0"]
            )
            self.assertEqual(len(l05_explanations.markdown_sources()), 17)
            self.assertEqual(
                list(l06_explanations.markdown_sources()), ["md:194:0", "md:216:0"]
            )
            self.assertEqual(len(l07_explanations.markdown_sources()), 11)
            self.assertEqual(
                len(l06_explanations.markdown_blocks()),
                2,
            )
            self.assertEqual(
                len(l07_explanations.markdown_blocks()),
                11,
            )


if __name__ == "__main__":
    unittest.main()
