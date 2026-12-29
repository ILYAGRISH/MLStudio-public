import ast
import importlib
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import l04_explanations, l05_explanations, l06_explanations, l07_explanations, l08_explanations, l09_explanations, l10_explanations, l11_explanations, l12_explanations, l13_explanations, l14_explanations, live, markdown_code


BLOCK_73 = """z′ = []
for i in range(N):
    z′[i] = sample_around(x′)
    y′[i] = f(z[i])
    pi_x′[i] = distance(x′, z′[i])

return K-Lasso(z′, y′, pi_x′)"""

BLOCK_87 = """explain_instance(
    text_instance,
    classifier_fn,
    labels=(1, ),
    top_labels=None,
    num_features=10,
    num_samples=5000,
    distance_metric="cosine",
    model_regressor=None)"""


class L14MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l14_explanations.markdown_sources()
            cls.explanations = l14_explanations.markdown_explanations()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_l14_markdown_has_two_python_blocks_and_no_unlabeled_blocks(self):
        from backend.app import notebook, text

        cells = notebook(13)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 305)
        self.assertEqual(len(markdown), 226)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 79)
        blocks = []
        for j, source in markdown:
            for block in markdown_code.fenced_blocks(source):
                blocks.append((j, block))
            self.assertNotIn("~~~", source, f"markdown cell {j}")
            self.assertNotIn("<pre", source.lower(), f"markdown cell {j}")
            self.assertNotIn("<code", source.lower(), f"markdown cell {j}")
        self.assertEqual([(j, b.index, b.language) for j, b in blocks], [(73, 0, "python"), (87, 0, "python")])
        self.assertEqual(sum(1 for j, b in blocks if not b.language), 0)
        # В ячейке 188 три обратных кавычки стоят внутри blockquote в одной строке — это inline code, не fence.
        cell_188 = "".join(cells[188]["source"])
        self.assertIn("> ```masked_args = masker(*model_args, mask=mask)```", cell_188)
        self.assertEqual(markdown_code.fenced_blocks(cell_188), [])
        self.assertEqual(
            list(self.sources),
            ["md:73:0", "md:87:0"],
        )
        self.assertEqual(self.sources["md:73:0"], BLOCK_73)
        self.assertEqual(self.sources["md:87:0"], BLOCK_87)
        self.assertEqual(len(self.sources["md:73:0"].splitlines()), 7)
        self.assertEqual(len(self.sources["md:87:0"].splitlines()), 9)
        self.assertEqual(list(self.explanations), ["md:73:0", "md:87:0"])
        self.assertEqual(list(l14_explanations.markdown_blocks()), ["md:73:0", "md:87:0"])
        self.assertEqual([b["language"] for b in l14_explanations.markdown_blocks().values()], ["python", "python"])

    def test_every_markdown_line_and_hint_is_covered(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            blocks = l14_explanations.markdown_blocks()
        self.assertEqual(set(l14_explanations.MARKDOWN_EXPLANATIONS), {"md:73:0", "md:87:0"})
        self.assertEqual([len(l14_explanations.MARKDOWN_EXPLANATIONS[k]) for k in ("md:73:0", "md:87:0")], [6, 9])
        self.assertEqual([len(self.explanations[k]) for k in ("md:73:0", "md:87:0")], [6, 9])
        self.assertEqual([g["start"] for g in self.explanations["md:73:0"]], [0, 1, 2, 3, 4, 6])
        self.assertEqual([g["start"] for g in self.explanations["md:87:0"]], list(range(9)))
        meaningful = 0
        for key, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[key]
            covered = set()
            previous = -1
            for group in groups:
                self.assertEqual(group["start"], group["end"], key)
                self.assertGreater(group["start"], previous, key)
                previous = group["end"]
                self.assertTrue(group["summary"].strip(), key)
                self.assertEqual(group["summary"].count("`") % 2, 0, key)
                self.assertEqual(group["details"], {}, key)
                covered.add(group["start"])
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    meaningful += 1
                    self.assertIn(i, covered, f"{key}, строка {i + 1}: {line}")
            for prefix, hint in l14_explanations.MARKDOWN_EXPLANATIONS[key].items():
                matches = [i for i, line in enumerate(lines) if line.strip().startswith(prefix)]
                self.assertTrue(matches, f"{key}: не найдена строка {prefix!r}")
                self.assertIn(hint, self.texts_for_line(key, matches[0]), f"{key}: {prefix!r}")
        self.assertEqual(meaningful, 15)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 15)
        self.assertEqual(blocks["md:73:0"]["code"], BLOCK_73)
        self.assertEqual(blocks["md:87:0"]["code"], BLOCK_87)
        self.assertEqual(blocks["md:73:0"]["cell"], 73)
        self.assertEqual(blocks["md:87:0"]["cell"], 87)
        self.assertEqual(blocks["md:73:0"]["explanations"], self.explanations["md:73:0"])
        self.assertEqual(blocks["md:87:0"]["explanations"], self.explanations["md:87:0"])
        tree = ast.parse(Path(l14_explanations.__file__).read_text(encoding="utf-8"))
        found = False
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "MARKDOWN_EXPLANATIONS"
            ):
                found = True
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в MARKDOWN_EXPLANATIONS")
        self.assertTrue(found)

    def test_markdown_pseudocode_and_signature_content(self):
        expected = {
            ("md:73:0", 1): ("пустой список", "псевдокод", "U+2032"),
            ("md:73:0", 2): ("N", "окрестности", "x′"),
            ("md:73:0", 3): ("z′[i]", "sample_around", "суперпиксели"),
            ("md:73:0", 4): ("y′[i]", "f(z[i])", "исходного объекта"),
            ("md:73:0", 5): ("π_x′", "расстояние", "взвешивает"),
            ("md:73:0", 7): ("K-Lasso", "K", "линейную модель", "ненулевыми", "return"),
            ("md:87:0", 1): ("explain_instance", "сигнатура", "ячейк"),
            ("md:87:0", 2): ("text_instance", "строка", "newsgroups_test.data[idx]"),
            ("md:87:0", 3): ("classifier_fn", "(d, k)", "predict_proba"),
            ("md:87:0", 4): ("labels", "(1,)", "labels=[0, 15]"),
            ("md:87:0", 5): ("top_labels", "K", "None"),
            ("md:87:0", 6): ("num_features", "10", "5"),
            ("md:87:0", 7): ("num_samples", "5000", "не переопределён"),
            ("md:87:0", 8): ('distance_metric="cosine"', "косинусное", "не переопределён"),
            ("md:87:0", 9): ("model_regressor", "Ridge", "None"),
        }
        # Блок 73 содержит 7 строк, из них строка 6 пустая; содержательный return имеет индекс 6.
        for (key, line), needles in expected.items():
            text = " ".join(self.texts_for_line(key, line - 1)).lower()
            for needle in needles:
                self.assertIn(needle.lower(), text, f"{key} строка {line}: {text}")

    def test_markdown_route_and_live_mode(self):
        self.assertEqual(l14_explanations.INDEX, 13)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(13)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual(result["blocks"]["md:73:0"]["explanations"], self.explanations["md:73:0"])
        self.assertEqual(len(module.course_explanations(13)["explanations"]), 79)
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
            self.assertEqual(len(l14_explanations.markdown_sources()), 2)


if __name__ == "__main__":
    unittest.main()
