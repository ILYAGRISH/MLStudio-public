import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l05_explanations, live, markdown_code


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L05MarkdownExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l05_explanations.markdown_sources()
            cls.explanations = l05_explanations.markdown_explanations()
            cls.blocks = l05_explanations.markdown_blocks()

    def texts_for_line(self, key, line):
        group = next(g for g in self.explanations[key] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def test_all_markdown_python_blocks_covered(self):
        expected = [
            "md:156:0", "md:169:0", "md:175:0", "md:182:0", "md:188:0",
            "md:223:0", "md:227:0", "md:236:0", "md:268:0", "md:277:0",
            "md:286:0", "md:294:0", "md:300:0", "md:336:0", "md:338:0",
            "md:350:0", "md:432:0",
        ]
        self.assertEqual(list(self.sources), expected)
        self.assertEqual(set(self.explanations), set(expected))
        self.assertEqual(set(self.blocks), set(expected))
        self.assertTrue(set(self.sources).isdisjoint({str(cell) for cell in l05_explanations.sources()}))
        meaningful = 0
        groups_total = 0
        for key, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[key]
            groups_total += len(groups)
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
        self.assertEqual(meaningful, 28)
        self.assertEqual(groups_total, 23)

    def test_original_code_text_is_preserved(self):
        self.assertEqual(
            self.sources["md:156:0"],
            "MSE.backward() # Error on second backward call",
        )
        self.assertEqual(
            self.sources["md:169:0"], "torch.nn.MSELoss()"
        )
        self.assertEqual(
            self.sources["md:294:0"], "torch.nn.LeakyReLU()"
        )
        self.assertEqual(
            self.sources["md:336:0"],
            "_, classes_counts = torch.unique(y, return_counts=True)  # y — tensor of labels in train set\n"
            "weights_for_classes = classes_counts.max() / classes_counts",
        )
        self.assertTrue(self.sources["md:338:0"].startswith(
            "from torch.utils.data import WeightedRandomSampler\n\n"
        ))
        self.assertIn("\n\nsampler = WeightedRandomSampler(", self.sources["md:338:0"])
        self.assertEqual(len(self.sources["md:338:0"].splitlines()), 8)
        self.assertEqual(
            self.sources["md:350:0"],
            "transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])",
        )
        checkpoint = self.sources["md:432:0"]
        self.assertEqual(
            checkpoint,
            "torch.save({\n"
            '            "model_state_dict": model.state_dict(),\n'
            '            "optimizer_state_dict": optimizer.state_dict(),\n'
            '            "loss_history": loss_history,\n'
            "            ...\n"
            "            }, PATH)",
        )
        self.assertEqual(checkpoint.count("\n"), 5)
        self.assertIn("\n            ...\n", checkpoint)

    def test_every_markdown_curated_hint_is_bound(self):
        self.assertEqual(set(l05_explanations.MARKDOWN_EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l05_explanations.MARKDOWN_EXPLANATIONS.values())
        self.assertEqual(hints, 28)
        for key, curated in l05_explanations.MARKDOWN_EXPLANATIONS.items():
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

    def test_api_parameters_shapes_and_metrics(self):
        self.assertIn("reduction='mean'", self.explanations["md:169:0"][0]["summary"])
        self.assertIn("0.25", self.explanations["md:169:0"][0]["summary"])
        self.assertIn("reduction='mean'", self.explanations["md:175:0"][0]["summary"])
        self.assertIn("delta=1.0", self.explanations["md:182:0"][0]["summary"])
        self.assertIn("0.125", self.explanations["md:182:0"][0]["summary"])
        ce = self.explanations["md:188:0"][0]["summary"]
        self.assertIn("torch.long", ce)
        self.assertIn("log_softmax", ce)
        self.assertIn("soft targets", ce)
        self.assertIn("0.6015", ce)
        nll = self.explanations["md:223:0"][0]["summary"]
        self.assertIn("логарифмированные вероятности", nll)
        self.assertIn("log_softmax", nll)
        self.assertIn("не сырые логиты", nll)
        bce = self.explanations["md:227:0"][0]["summary"]
        self.assertIn("вероятностей в [0, 1]", bce)
        self.assertIn("0.4391", bce)
        bce_logits = self.explanations["md:236:0"][0]["summary"]
        self.assertIn("Sigmoid и BCELoss", bce_logits)
        self.assertIn("сырые логиты", bce_logits)
        self.assertIn("nn.BCELoss", bce_logits)
        self.assertIn("0.01", self.explanations["md:294:0"][0]["summary"])
        self.assertIn("−0.0035", self.explanations["md:294:0"][0]["summary"])
        self.assertIn("approximate='none'", self.explanations["md:300:0"][0]["summary"])
        self.assertIn("самый частый класс получает вес 1", self.explanations["md:336:0"][1]["summary"])
        self.assertIn("return_counts", self.texts_for_line("md:336:0", 0)[0])
        sampler = self.explanations["md:338:0"][4]["summary"]
        self.assertIn("num_samples=len(dataset)", sampler)
        self.assertIn("replacement=True", sampler)
        self.assertIn("shuffle=True", self.explanations["md:338:0"][5]["summary"])
        self.assertIn("sampler", self.explanations["md:338:0"][5]["summary"])
        transform = self.explanations["md:350:0"][0]["summary"]
        self.assertIn("ToImage", transform)
        self.assertIn("ToDtype", transform)
        self.assertIn("[0, 1]", transform)
        self.assertIn("ячейке 314", transform)
        checkpoint = self.explanations["md:432:0"][0]
        self.assertIn("model.state_dict()", checkpoint["details"][1][0])
        self.assertIn("optimizer.state_dict()", checkpoint["details"][2][0])
        self.assertIn("ячейке 422", checkpoint["details"][3][0])
        self.assertIn("Многоточие", checkpoint["details"][4][0])
        self.assertIn("PATH", checkpoint["details"][5][0])
        self.assertIn("weights_only=True", checkpoint["details"][5][0])
        self.assertIn("retain_graph=True", self.explanations["md:156:0"][0]["summary"])
        self.assertIn("ячейке 158", self.explanations["md:156:0"][0]["summary"])

    def test_markdown_blocks_route_and_live_mode(self):
        self.assertEqual(l05_explanations.INDEX, 4)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_markdown_explanations(4)
        self.assertEqual(set(result), {"blocks"})
        self.assertEqual(len(result["blocks"]), 17)
        self.assertEqual(result["blocks"]["md:432:0"]["code"], self.sources["md:432:0"])
        self.assertEqual(result["blocks"]["md:432:0"]["explanations"], self.explanations["md:432:0"])
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        self.assertEqual(len(module.course_markdown_explanations(5)["blocks"]), 2)
        self.assertEqual(len(module.course_markdown_explanations(6)["blocks"]), 11)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_safe_ast_copy_does_not_change_original(self):
        source = self.sources["md:432:0"]
        parsed = l05_explanations._markdown_parse_source(source)
        self.assertEqual(len(parsed.splitlines()), len(source.splitlines()))
        self.assertIn("            ...: None,\n", parsed)
        self.assertEqual(source.count("..."), 1)
        self.assertEqual(self.blocks["md:432:0"]["code"], source)
        self.assertTrue(markdown_code.block_id(432, 0) == "md:432:0")


if __name__ == "__main__":
    unittest.main()
