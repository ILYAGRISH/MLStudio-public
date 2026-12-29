import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l07_explanations, live, markdown_code
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L07MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l07_explanations.markdown_sources()
            cls.explanations = l07_explanations.markdown_explanations()
            cls.blocks = l07_explanations.markdown_blocks()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_all_markdown_python_blocks_covered(self):
        expected = [
            "md:172:0", "md:214:0", "md:239:0", "md:240:0",
            "md:291:0", "md:305:0", "md:326:0", "md:332:0",
            "md:338:0", "md:356:0", "md:375:0",
        ]
        self.assertEqual(list(self.sources), expected)
        self.assertEqual(set(self.explanations), set(expected))
        self.assertEqual(set(self.blocks), set(expected))
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l07_explanations.sources()}))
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
        self.assertEqual(meaningful, 113)

    def test_original_code_text_is_preserved(self):
        self.assertIn("self.weights -= self.lr*self.velocity", self.sources["md:305:0"])
        self.assertIn("torch.sign(carent)", self.sources["md:356:0"])
        self.assertIn("keep = keep.to(device)", self.sources["md:239:0"])
        self.assertIn("keep = keep.to(x)", self.sources["md:240:0"])
        self.assertIn("f\"Dropout probability has to be between 0 and 1, but got {p}\"", self.sources["md:239:0"])
        self.assertIn("class BadDropout(nn.Module):", self.sources["md:239:0"])
        self.assertIn("# Pseudocode for training a model in pure pytorch", self.sources["md:172:0"])
        self.assertIn("self.grad_squared = self.alpha*self.grad_squared + \\", self.sources["md:332:0"])
        self.assertIn("# in test time, expectation is calculated intrinsically - we just not divide weights", self.sources["md:240:0"])
        self.assertIn("loss = ...", self.sources["md:375:0"])

    def test_every_markdown_curated_hint_is_bound(self):
        self.assertEqual(set(l07_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l07_explanations.MARKDOWN_EXPLANATIONS.values())
        self.assertEqual(hints, 113)
        for key, curated in l07_explanations.MARKDOWN_EXPLANATIONS.items():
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

    def test_literal_educational_code_and_real_api_discrepancies(self):
        # SGD: буквальная формула и отличие настоящего torch.optim.SGD.
        sgd_update = " ".join(self.texts_for_line("md:291:0", 7))
        self.assertIn("θ ← θ − lr·g", sgd_update)
        self.assertIn("torch.no_grad", sgd_update)
        self.assertIn("param.add_", sgd_update)
        self.assertIn("momentum", sgd_update)

        # Momentum: self.weights не определён, должно быть self.parameters.
        momentum_update = " ".join(self.texts_for_line("md:305:0", 10))
        self.assertIn("self.weights", momentum_update)
        self.assertIn("AttributeError", momentum_update)
        self.assertIn("self.parameters", momentum_update)
        self.assertIn("torch.optim.SGD", momentum_update)

        # AdaGrad / RMSprop: eps и отличия реальных API.
        adagrad_update = " ".join(self.texts_for_line("md:326:0", 9))
        self.assertIn("1e-7", adagrad_update)
        self.assertIn("1e-10", adagrad_update)
        self.assertIn("torch.optim.Adagrad", adagrad_update)
        rmsprop_update = " ".join(self.texts_for_line("md:332:0", 12))
        self.assertIn("1e-7", rmsprop_update)
        self.assertIn("1e-8", rmsprop_update)
        self.assertIn("centered=True", rmsprop_update)

        # Adam: нет bias correction, другой lr по умолчанию.
        adam_init = " ".join(self.texts_for_line("md:338:0", 1))
        self.assertIn("1e-3", adam_init)
        self.assertIn("0.001", adam_init)
        self.assertIn("1e-8", adam_init)
        adam_update = " ".join(self.texts_for_line("md:338:0", 17))
        self.assertIn("bias correction", adam_update)
        self.assertIn("1-β1^t", adam_update)

        # Lion: опечатка carent вместо current и decoupled weight decay.
        lion_update = " ".join(self.texts_for_line("md:356:0", 15))
        self.assertIn("carent", lion_update)
        self.assertIn("NameError", lion_update)
        self.assertIn("current", lion_update)
        self.assertIn("decoupled", lion_update)
        self.assertIn("weight_decay", lion_update)

        # Dropout: неопределённый device в первой версии и исправление во второй.
        bad_dropout = " ".join(self.texts_for_line("md:239:0", 13))
        self.assertIn("device", bad_dropout)
        self.assertIn("NameError", bad_dropout)
        self.assertIn("x.device", bad_dropout)
        good_dropout = " ".join(self.texts_for_line("md:240:0", 13))
        self.assertIn("Tensor.to(x)", good_dropout)
        self.assertIn("device", good_dropout)

        # Ранняя остановка: пропущенные импорты и сокращённый пример.
        import_group = next(g for g in self.explanations["md:375:0"] if g["start"] == 3)
        self.assertIn("LightningModule", import_group["summary"])
        self.assertIn("Trainer", import_group["summary"])
        trainer_line = " ".join(self.texts_for_line("md:375:0", 10))
        self.assertIn("Trainer", trainer_line)
        self.assertIn("patience", trainer_line)

    def test_fence_scanner_is_not_global_split(self):
        source = (
            "Вступление\n\n"
            "```python\n"
            "x = '```'  # не закрывает блок\n"
            "```\n\n"
            "~~~python\n"
            "y = 1\n"
            "~~~\n\n"
            "```js\n"
            "z = 2\n"
            "```\n\n"
            "```python\n"
            "w = 3\n"
            "```\n"
        )
        blocks = markdown_code.fenced_blocks(source)
        self.assertEqual([(b.language, b.code) for b in blocks], [
            ("python", "x = '```'  # не закрывает блок"),
            ("python", "y = 1"),
            ("js", "z = 2"),
            ("python", "w = 3"),
        ])
        python = markdown_code.python_fenced_blocks(source)
        self.assertEqual([(b.index, b.code) for b in python], [
            (0, "x = '```'  # не закрывает блок"),
            (1, "y = 1"),
            (2, "w = 3"),
        ])
        self.assertEqual(markdown_code.block_id(291, 0), "md:291:0")
        self.assertNotIn(markdown_code.block_id(291, 0), {str(i) for i in range(1000)})

    def test_markdown_explanations_route_and_live_mode(self):
        self.assertEqual(l07_explanations.INDEX, 6)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(6)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 11)
        self.assertEqual(result["blocks"]["md:305:0"]["code"], self.sources["md:305:0"])
        self.assertEqual(len(module.course_explanations(6)["explanations"]), 95)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
