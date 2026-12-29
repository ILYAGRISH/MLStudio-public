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
    l12_explanations,
    live,
    markdown_code,
)


TREE = (
    "faces/\n"
    "├── training/\n"
    "|   ├── s1/\n"
    "|   |   ├── 1.pgm\n"
    "|   |   ├ ...\n"
    "|   |   └── 10.pgm\n"
    "|   ├ ... (excluding 5...7)\n"
    "|   └── s40/\n"
    "|       ├── 1.pgm\n"
    "|       ├ ...\n"
    "|       └── 10.pgm\n"
    "└── testing/\n"
    "    ├── s5/\n"
    "    |   ├── 1.pgm\n"
    "    |   ├ ...\n"
    "    |   └── 10.pgm\n"
    "    ├ ...\n"
    "    └── s7/\n"
    "        ├── 1.pgm\n"
    "        ├ ...\n"
    "        └── 10.pgm\n"
)


class L12MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l12_explanations.markdown_sources()
            cls.explanations = l12_explanations.markdown_explanations()
            cls.blocks = l12_explanations.markdown_blocks()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_single_unlabeled_tree_block_and_no_python_blocks(self):
        from backend.app import notebook, text

        cells = notebook(11)
        markdown = [(j, text(cell)) for j, cell in enumerate(cells) if cell["cell_type"] == "markdown"]
        self.assertEqual(len(cells), 351)
        self.assertEqual(len(markdown), 253)
        self.assertEqual(sum(cell["cell_type"] == "code" for cell in cells), 98)
        all_blocks = []
        for j, source in markdown:
            all_blocks.extend((j, block) for block in markdown_code.fenced_blocks(source))
        self.assertEqual(
            [(j, block.index, block.language) for j, block in all_blocks],
            [(70, 0, "")],
        )
        self.assertTrue(all(not block.language for _, block in all_blocks))
        self.assertFalse(any("~~~" in source or "<pre" in source or "<code" in source for _, source in markdown))
        self.assertEqual(list(self.sources), ["md:70:0"])
        self.assertEqual(self.sources["md:70:0"], TREE)
        self.assertEqual(len(self.sources["md:70:0"].splitlines()), 21)
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l12_explanations.sources()}))
        source_70 = next(src for j, src in markdown if j == 70)
        self.assertIn("```\nfaces/", source_70)
        self.assertIn("(excluding 5...7)", source_70)
        self.assertIn("В каждой папке по 10 фото лица одного и того же человека.", source_70)

    def test_all_markdown_lines_covered_and_hints_bound(self):
        self.assertEqual(set(self.explanations), set(self.sources))
        self.assertEqual(set(self.blocks), set(self.sources))
        key = "md:70:0"
        block = self.blocks[key]
        self.assertEqual(block["id"], key)
        self.assertEqual(block["cell"], 70)
        self.assertEqual(block["block"], 0)
        self.assertEqual(block["language"], "")
        self.assertEqual(block["code"], self.sources[key])
        self.assertEqual(block["explanations"], self.explanations[key])
        lines = self.sources[key].splitlines()
        groups = self.explanations[key]
        self.assertEqual(len(groups), 21)
        self.assertEqual(sum(1 for line in lines if line.strip()), 21)
        covered = set()
        previous_end = -1
        for group in groups:
            self.assertTrue(group["summary"].strip())
            self.assertEqual(group["start"], group["end"])
            self.assertGreater(group["start"], previous_end)
            self.assertLess(group["start"], len(lines))
            previous_end = group["end"]
            for text in [group["summary"]] + [
                note for notes in group["details"].values() for note in notes
            ]:
                self.assertEqual(text.count("`") % 2, 0, f"{key}: непарные backticks: {text}")
            covered.add(group["start"])
        self.assertEqual(covered, set(range(21)))
        self.assertEqual(set(l12_explanations.MARKDOWN_EXPLANATIONS), {key})
        curated = l12_explanations.MARKDOWN_EXPLANATIONS[key]
        self.assertEqual(len(curated), 20)
        self.assertEqual(sum(1 for line in lines if line.strip() and line.strip() in curated), 21)
        for prefix, hint in curated.items():
            matches = [
                i
                for i, line in enumerate(lines)
                if line.strip().startswith(prefix) and line.strip()
            ]
            self.assertTrue(matches, f"{key}: подсказка не найдена: {prefix!r}")
            bound = False
            for i in matches:
                group = groups[i]
                if group["summary"] == hint:
                    bound = True
            self.assertTrue(bound, f"{key}: подсказка не привязана: {prefix!r}")

    def test_markdown_tree_content_and_shared_ellipsis_line(self):
        texts = lambda line: " ".join(self.texts_for_line("md:70:0", line))
        self.assertIn("AT&T", texts(0))
        self.assertIn("37 человек", texts(7))
        self.assertIn("s5", texts(6))
        self.assertIn("10 фото", texts(10))
        self.assertIn("3×10=30", texts(20))
        # Строки 17 и 20 (0-based 16 и 19) после снятия отступов совпадают
        # («├ ...»), поэтому используют одну общую подсказку про testing и s7.
        for line in (16, 19):
            text = texts(line)
            self.assertIn("s6", text)
            self.assertIn("s7", text)
            self.assertIn("2.pgm", text)
        self.assertIn("PGM", texts(3))

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l12_explanations.INDEX, 11)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(11)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 1)
        self.assertEqual(result["blocks"]["md:70:0"]["explanations"], self.explanations["md:70:0"])
        self.assertEqual(result["blocks"]["md:70:0"]["code"], self.sources["md:70:0"])
        self.assertEqual(len(module.course_explanations(11)["explanations"]), 98)
        for index in (1, 2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
        tree = ast.parse(Path(l12_explanations.__file__).read_text(encoding="utf-8"))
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
                    self.assertEqual(len(keys), 20)
        self.assertTrue(found)

    def test_every_tree_line_explanation_matches_its_path(self):
        expected = {
            1: ("faces/", "AT&T", "training/", "testing/"),
            2: ("training/", "обучающая", "s1/", "s2/"),
            3: ("s1/", "первого человека", "path2id"),
            4: ("1.pgm", "первое", "s1", "PGM"),
            5: ("2.pgm", "9.pgm", "того же человека"),
            6: ("10.pgm", "десятое", "10 фото"),
            7: ("s2", "s40", "s5", "s7", "testing/"),
            8: ("s40/", "последний", "37 человек"),
            9: ("первое", "s40"),
            10: ("2.pgm", "9.pgm", "s40"),
            11: ("десятое", "s40", "10 фото"),
            12: ("testing/", "s5", "s6", "s7", "faces/testing/"),
            13: ("s5/", "тестовой", "исключён"),
            14: ("первое", "s5"),
            15: ("s5", "2", "9"),
            16: ("десятое", "s5", "10 фото"),
            17: ("s6/", "s7/", "2.pgm", "9.pgm"),
            18: ("s7/", "последний"),
            19: ("первое", "s7"),
            20: ("s6/", "s7/", "2.pgm", "9.pgm"),
            21: ("десятое", "s7", "3×10=30"),
        }
        for line, needles in expected.items():
            text = " ".join(self.texts_for_line("md:70:0", line - 1)).lower()
            for needle in needles:
                self.assertIn(needle.lower(), text, f"md:70:0 строка {line}: {text}")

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
            self.assertEqual(len(l04_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l05_explanations.markdown_blocks()), 17)
            self.assertEqual(len(l06_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l07_explanations.markdown_blocks()), 11)
            self.assertEqual(l08_explanations.markdown_blocks(), {})
            self.assertEqual(len(l09_explanations.markdown_blocks()), 2)
            self.assertEqual(len(l10_explanations.markdown_blocks()), 1)
            self.assertEqual(len(l11_explanations.markdown_blocks()), 5)


if __name__ == "__main__":
    unittest.main()
