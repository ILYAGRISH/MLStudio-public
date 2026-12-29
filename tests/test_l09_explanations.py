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
    live,
)
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L09ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l09_explanations.sources()
            cls.explanations = l09_explanations.explanations()

    def assertText(self, group, needle, label):
        self.assertTrue(
            any(needle in text for text in group_texts(group)),
            f"{label}: не найдено {needle!r} в {group_texts(group)!r}",
        )

    def texts_for_line(self, cell, line):
        group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def assertLine(self, cell, line, needle, label):
        self.assertTrue(
            any(needle in text for text in self.texts_for_line(cell, line)),
            f"{label}: не найдено {needle!r} в {self.texts_for_line(cell, line)!r}",
        )

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 111)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[8]["chapters"]
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(8))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [12, 5, 35, 29, 12, 18])
        meaningful = 0
        for cell, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[cell]
            self.assertTrue(groups, f"cell-{cell}: нет пояснений")
            covered = set()
            previous_end = -1
            for group in groups:
                self.assertTrue(group["summary"].strip(), f"cell-{cell}: пустое описание")
                self.assertLessEqual(0, group["start"], f"cell-{cell}: start")
                self.assertLessEqual(group["start"], group["end"], f"cell-{cell}: end")
                self.assertLess(group["end"], len(lines), f"cell-{cell}: выход за границы")
                self.assertGreater(group["start"], previous_end, f"cell-{cell}: пересечение групп")
                previous_end = group["end"]
                for line in group["details"]:
                    self.assertTrue(group["start"] <= line <= group["end"], f"cell-{cell}: детали вне группы")
                for text in group_texts(group):
                    self.assertEqual(text.count("`") % 2, 0, f"cell-{cell}: непарные backticks: {text}")
                covered.update(range(group["start"], group["end"] + 1))
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    meaningful += 1
                    self.assertIn(i, covered, f"cell-{cell}, строка {i + 1}: {line}")
        self.assertEqual(meaningful, 899)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 811)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l09_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l09_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 878)
        self.assertEqual(sum(len(v) for v in l09_explanations.EXPLANATIONS.values()), 878)
        tree = ast.parse(Path(l09_explanations.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "EXPLANATIONS":
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в EXPLANATIONS")
        for cell, curated in l09_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            groups = self.explanations[cell]
            for prefix, hint in curated.items():
                matches = [
                    i for i, line in enumerate(lines)
                    if line.strip().startswith(prefix) and not line.strip().startswith("#")
                ]
                self.assertTrue(matches, f"cell-{cell}: подсказка не найдена: {prefix!r}")
                bound = False
                for i in matches:
                    for group in groups:
                        if not group["start"] <= i <= group["end"]:
                            continue
                        if i == group["start"] and group["summary"] == hint:
                            bound = True
                        if hint in group["details"].get(i, []):
                            bound = True
                self.assertTrue(bound, f"cell-{cell}: подсказка не привязана: {prefix!r}")
        for cell, curated in l09_explanations.EXPLANATIONS.items():
            for i, line in enumerate(self.sources[cell].splitlines()):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                texts = self.texts_for_line(cell, i)
                self.assertIn(hint, texts, f"cell-{cell}, строка {i + 1}")

    def test_original_code_text_is_preserved(self):
        self.assertIn('print("Out shape:".ljust(20), f"{out.shape}")', self.sources[93])
        self.assertIn("print(f\"Model output size: {out.shape} (bach_size x out_dim)\")", self.sources[135])
        self.assertIn("part_rmse = np.sqrt(", self.sources[145])
        self.assertIn("forecast_horizon=64", self.sources[163])
        self.assertIn("key_new = key.lstrip(\"model.\")", self.sources[156])
        self.assertIn("def on_training_epoch_end(self):", self.sources[149])
        self.assertIn("print(\"Loss: {:.4f}\".format(loss.item()))", self.sources[344])
        self.assertIn("%matplotlib inline", self.sources[381])
        self.assertIn("# Need Only if num_layers > 1", self.sources[342])

    def test_chapter0_decomposition_tests_trend_and_time_split(self):
        cell27 = {g["start"]: g for g in self.explanations[27]}
        self.assertText(cell27[0], "pandas", "cell-27 pandas")
        self.assertText(cell27[5], "112", "cell-27 head")
        self.assertText(cell27[5], "121", "cell-27 head")
        cell30 = {g["start"]: g for g in self.explanations[30]}
        self.assertText(cell30[2], "натуральным логарифмом", "cell-30 log")
        self.assertText(cell30[2], "144", "cell-30 log")
        cell32 = {g["start"]: g for g in self.explanations[32]}
        self.assertText(cell32[2], "additive", "cell-32 decompose")
        self.assertText(cell32[2], "period=12", "cell-32 decompose")
        self.assertText(cell32[2], "лог-ряд", "cell-32 log input")
        cell34 = {g["start"]: g for g in self.explanations[34]}
        self.assertText(cell34[6], "regression=\"c\"", "cell-34 kpss")
        self.assertText(cell34[6], "нулевая гипотеза", "cell-34 kpss null")
        self.assertText(cell34[8], "0.009541815606432177", "cell-34 stat")
        self.assertText(cell34[8], "0.009541815606432172", "cell-34 stat second run")
        self.assertText(cell34[8], "двух доступных выводах", "cell-34 stat two runs")
        self.assertText(cell34[9], "0.1", "cell-34 p")
        self.assertText(cell34[11], "0.1 > 0.05", "cell-34 condition")
        cell37 = {g["start"]: g for g in self.explanations[37]}
        self.assertText(cell37[2], "нулевая гипотеза ADF", "cell-37 adf null")
        self.assertText(cell37[4], "-4390278796124013.5", "cell-37 stat")
        self.assertText(cell37[4], "-4279375526324772.5", "cell-37 stat second run")
        self.assertText(cell37[4], "двух доступных выводах", "cell-37 stat two runs")
        self.assertText(cell37[5], "0.0", "cell-37 p")
        self.assertText(cell37[8], "5%", "cell-37 critical")
        cell40 = {g["start"]: g for g in self.explanations[40]}
        self.assertText(cell40[0], "132", "cell-40 trend length")
        cell41 = {g["start"]: g for g in self.explanations[41]}
        self.assertText(cell41[2], "y = k*x + b", "cell-41 polyfit")
        cell42 = {g["start"]: g for g in self.explanations[42]}
        self.assertText(cell42[0], "132", "cell-42 list broadcast")
        self.assertText(cell42[1], "циклическую", "cell-42 cycle")
        cell50 = {g["start"]: g for g in self.explanations[50]}
        self.assertText(cell50[2], "(17, 2)", "cell-50 x shape")
        self.assertText(cell50[2], "только на число объектов 17", "cell-50 x unused")
        self.assertText(cell50[4], "gap=3", "cell-50 gap")
        self.assertText(cell50[4], "n_splits=3", "cell-50 splits")
        self.assertText(cell50[4], "test_size=2", "cell-50 test_size")
        self.assertText(cell50[9], "[0..7]", "cell-50 fold0 train")
        self.assertText(cell50[9], "[0..11]", "cell-50 fold2 train")
        self.assertText(cell50[10], "[11, 12]", "cell-50 fold0 test")
        self.assertText(cell50[10], "[15, 16]", "cell-50 fold2 test")
        cell54 = {g["start"]: g for g in self.explanations[54]}
        self.assertText(cell54[0], "max_train_size=5", "cell-54 max_train_size")
        self.assertText(cell54[5], "[0..3]", "cell-54 first train")
        self.assertText(cell54[5], "[7..11]", "cell-54 last train")
        self.assertText(cell54[6], "[7, 8]", "cell-54 first test")
        self.assertText(cell54[6], "[15, 16]", "cell-54 last test")

    def test_chapter1_statsforecast_split_horizon_and_metrics(self):
        cell66 = self.explanations[66][0]
        self.assertText(cell66, "оболочки", "cell-66 shell")
        self.assertText(cell66, "statsforecast", "cell-66 package")
        cell68 = {g["start"]: g for g in self.explanations[68]}
        self.assertText(cell68[6], "datetime64", "cell-68 to_datetime")
        self.assertText(cell68[7], "ds", "cell-68 rename")
        self.assertText(cell68[10], "unique_id", "cell-68 unique_id")
        self.assertText(cell68[13], "129", "cell-68 train_size")
        self.assertText(cell68[14], "1949-01…1959-09", "cell-68 train range")
        self.assertText(cell68[14], "1959-10…1960-12", "cell-68 test range")
        self.assertText(cell68[14], "15", "cell-68 test size")
        cell69 = {g["start"]: g for g in self.explanations[69]}
        self.assertText(cell69[5], "season_length=12", "cell-69 season")
        self.assertText(cell69[5], "ME", "cell-69 freq")
        self.assertText(cell69[5], "n_jobs=-1", "cell-69 jobs")
        self.assertText(cell69[10], "129", "cell-69 fit rows")
        self.assertText(cell69[11], "30", "cell-69 predict horizon")
        cell70 = {g["start"]: g for g in self.explanations[70]}
        self.assertText(cell70[7], "30", "cell-70 forecast plot")
        cell71 = {g["start"]: g for g in self.explanations[71]}
        self.assertText(cell71[6], "15", "cell-71 y_pred length")
        self.assertText(cell71[6], "30", "cell-71 forecast length")
        self.assertText(cell71[6], "1959-10…1960-12", "cell-71 period")
        self.assertText(cell71[5], "15", "cell-71 y_true length")
        self.assertText(cell71[9], "328.78", "cell-71 mse")
        self.assertText(cell71[10], "13.99", "cell-71 mae")
        self.assertText(cell71[11], "18.13", "cell-71 rmse")
        self.assertText(cell71[11], "корректный", "cell-71 sqrt")

    def test_chapter2_rnn_lstm_gru_shapes_and_axes(self):
        cell93 = {g["start"]: g for g in self.explanations[93]}
        self.assertText(cell93[4], "input_size=3", "cell-93 input_size")
        self.assertText(cell93[4], "hidden_size=2", "cell-93 hidden_size")
        self.assertText(cell93[6], "[16, 57, 3]", "cell-93 input shape")
        self.assertText(cell93[7], "[16, 57, 2]", "cell-93 out shape")
        self.assertText(cell93[7], "[1, 16, 2]", "cell-93 h shape")
        cell95 = {g["start"]: g for g in self.explanations[95]}
        self.assertText(cell95[0], "[16, 1, 2]", "cell-95 permute")
        self.assertText(cell95[2], "True", "cell-95 equality")
        cell99 = {g["start"]: g for g in self.explanations[99]}
        self.assertText(cell99[1], "num_layers=2", "cell-99 layers")
        self.assertText(cell99[6], "[16, 6, 2]", "cell-99 out")
        self.assertText(cell99[7], "[2, 16, 2]", "cell-99 h")
        cell182 = {g["start"]: g for g in self.explanations[182]}
        self.assertText(cell182[5], "(h, c)", "cell-182 tuple")
        self.assertText(cell182[8], "[1, 16, 2]", "cell-182 h")
        self.assertText(cell182[9], "[1, 16, 2]", "cell-182 c")
        self.assertText(cell182[10], "[16, 57, 2]", "cell-182 out")
        cell186 = {g["start"]: g for g in self.explanations[186]}
        self.assertText(cell186[2], "без отдельного состояния памяти", "cell-186 gru")
        self.assertText(cell186[5], "[1, 16, 2]", "cell-186 h")
        cell199 = {g["start"]: g for g in self.explanations[199]}
        self.assertText(cell199[3], "bidirectional=True", "cell-199 bidirectional")
        self.assertText(cell199[8], "[16, 57, 4]", "cell-199 out")
        self.assertText(cell199[8], "2 направления", "cell-199 out explanation")
        self.assertText(cell199[10], "[2, 16, 2]", "cell-199 h")
        self.assertText(cell199[10], "num_layers * num_directions", "cell-199 h axes")

    def test_chapter2_split_transform_dataset_and_predictors(self):
        cell112 = {g["start"]: g for g in self.explanations[112]}
        self.assertText(cell112[2], "1949", "cell-112 train_start")
        self.assertText(cell112[3], "84", "cell-112 train length")
        self.assertText(cell112[6], "36", "cell-112 val length")
        self.assertText(cell112[9], "24", "cell-112 test length")
        self.assertText(cell112[11], "84", "cell-112 train query")
        self.assertText(cell112[12], "36", "cell-112 val query")
        self.assertText(cell112[13], "24", "cell-112 test query")
        self.assertText(cell112[16], "82, 83", "cell-112 train head/tail")
        cell119 = {g["start"]: g for g in self.explanations[119]}
        self.assertText(cell119[11], "log(data + 1)", "cell-119 log1p")
        self.assertText(cell119[18], "fit_intercept=False", "cell-119 regression")
        self.assertText(cell119[22], "(1,)", "cell-119 coef shape")
        self.assertText(cell119[37], "индексом 12", "cell-119 anchor index")
        self.assertText(cell119[37], "логарифмированном", "cell-119 anchor log scale")
        self.assertText(cell119[37], "утекает", "cell-119 anchor leakage")
        self.assertText(cell119[51], "ровно `anchor_value`", "cell-119 anchor override")
        self.assertText(cell119[51], "не зависит от первого выхода модели", "cell-119 first pred")
        self.assertText(cell119[51], "нулевая", "cell-119 first error zero")
        self.assertText(cell119[51], "не является полностью out-of-sample", "cell-119 leakage caveat")
        self.assertText(cell119[53], "exp(data) - 1", "cell-119 inverse exp")
        cell121 = {g["start"]: g for g in self.explanations[121]}
        self.assertText(cell121[0], "12", "cell-121 window")
        self.assertText(cell121[2], "apply_log=True", "cell-121 log flag")
        self.assertText(cell121[7], "наклоном из train", "cell-121 reuse slope")
        cell126 = {g["start"]: g for g in self.explanations[126]}
        self.assertText(cell126[12], "[12, 1]", "cell-126 x shape")
        self.assertText(cell126[14], "idx + seq_length", "cell-126 target")
        self.assertText(cell126[18], "72", "cell-126 train windows")
        self.assertText(cell126[18], "24", "cell-126 val windows")
        self.assertText(cell126[18], "12", "cell-126 test windows")
        cell128 = {g["start"]: g for g in self.explanations[128]}
        self.assertText(cell128[7], "только для обучения", "cell-128 shuffle")
        self.assertText(cell128[9], "batch_size=16", "cell-128 batch_size")
        self.assertText(cell128[9], "5 батчей", "cell-128 batches")
        cell130 = {g["start"]: g for g in self.explanations[130]}
        self.assertText(cell130[2], "[16, 12, 1]", "cell-130 x shape")
        self.assertText(cell130[3], "[16]", "cell-130 y shape")
        self.assertText(cell130[4], "5", "cell-130 batches")
        cell133 = {g["start"]: g for g in self.explanations[133]}
        self.assertText(cell133[11], "16", "cell-133 linear in")
        self.assertText(cell133[15], "[1, batch, 16]", "cell-133 h shape")
        self.assertText(cell133[16], "[1, batch, 1]", "cell-133 fc shape")
        self.assertText(cell133[17], "[batch]", "cell-133 flatten")
        cell138 = {g["start"]: g for g in self.explanations[138]}
        self.assertText(cell138[5], "no_grad", "cell-138 no_grad")
        self.assertText(cell138[7], "[12, 1]", "cell-138 unbatched")
        self.assertText(cell138[15], "совпадает с фактической первой целью", "cell-138 anchor effect")
        self.assertText(cell138[15], "равна нулю", "cell-138 first error zero")
        self.assertText(cell138[15], "не полностью out-of-sample", "cell-138 leakage caveat")
        cell139 = {g["start"]: g for g in self.explanations[139]}
        self.assertText(cell139[8], "[1, 1]", "cell-139 view")
        self.assertText(cell139[9], "детрендированном лог-масштабе", "cell-139 scale")
        self.assertText(cell139[12], "torch.cat", "cell-139 cat")
        self.assertText(cell139[16], "принудительно равен `anchor_value`", "cell-139 anchor")
        self.assertText(cell139[16], "нулевую ошибку", "cell-139 zero first error")
        self.assertText(cell139[16], "не является полностью out-of-sample", "cell-139 leakage caveat")
        cell141 = {g["start"]: g for g in self.explanations[141]}
        self.assertText(cell141[6], "12 шагов", "cell-141 horizon")
        self.assertText(cell141[6], "нулевая", "cell-141 zero first error")
        self.assertText(cell141[6], "не полностью out-of-sample", "cell-141 leakage caveat")
        cell143 = {g["start"]: g for g in self.explanations[143]}
        self.assertText(cell143[3], "1960-01…1960-12", "cell-143 timestamps")
        self.assertText(cell143[15], "1960-01", "cell-143 date range start")
        self.assertText(cell143[18], "1965-04", "cell-143 date range horizon 64")
        cell145 = {g["start"]: g for g in self.explanations[145]}
        self.assertText(cell145[3], "sqrt(RMSE)", "cell-145 double sqrt")
        self.assertText(cell145[3], "не RMSE", "cell-145 warning")
        self.assertText(cell145[9], "6.95", "cell-145 output train")
        self.assertText(cell145[9], "8.23", "cell-145 output val")
        self.assertText(cell145[9], "8.81", "cell-145 output test")
        self.assertText(cell145[9], "48.30", "cell-145 true RMSE train")

    def test_chapter2_lightning_checkpoint_metrics_and_rolling_horizon(self):
        cell149 = {g["start"]: g for g in self.explanations[149]}
        self.assertText(cell149[25], "training_step", "cell-149 training")
        self.assertText(cell149[35], "validation_step", "cell-149 validation")
        self.assertText(cell149[19], "MeanSquaredError/val", "cell-149 val metric")
        self.assertText(cell149[42], "on_train_epoch_end", "cell-149 hook correct name")
        self.assertText(cell149[42], "не вызывает", "cell-149 hook not called")
        self.assertText(cell149[43], "невызываемого", "cell-149 compute not called")
        self.assertText(cell149[48], "MeanSquaredError/val", "cell-149 val hook")
        cell151 = {g["start"]: g for g in self.explanations[151]}
        self.assertText(cell151[7], "MeanSquaredError/val", "cell-151 monitor")
        self.assertText(cell151[7], "mode=\"min\"", "cell-151 mode")
        self.assertText(cell151[12], "3000", "cell-151 max_epochs")
        self.assertText(cell151[12], "1679", "cell-151 best epoch")
        self.assertText(cell151[12], "baseline", "cell-151 logger")
        self.assertText(cell151[12], "num_sanity_val_steps=1", "cell-151 sanity")
        self.assertText(cell151[21], "321", "cell-151 params")
        self.assertText(cell151[28], "5 батчей", "cell-151 train loader")
        self.assertText(cell151[28], "2 батча", "cell-151 val loader")
        cell152 = {g["start"]: g for g in self.explanations[152]}
        self.assertText(cell152[9], "«Loss»", "cell-152 loss filter")
        self.assertText(cell152[11], "value", "cell-152 value")
        cell156 = {g["start"]: g for g in self.explanations[156]}
        self.assertText(cell156[1], "weights_only=True", "cell-156 weights_only")
        self.assertText(cell156[4], "1679", "cell-156 epoch")
        self.assertText(cell156[8], "lstrip", "cell-156 lstrip caveat")
        self.assertText(cell156[8], "removeprefix", "cell-156 lstrip caveat")
        self.assertText(cell156[13], "All keys matched", "cell-156 load")
        cell159 = {g["start"]: g for g in self.explanations[159]}
        self.assertText(cell159[6], "12", "cell-159 horizon")
        self.assertText(cell159[6], "нулевую ошибку", "cell-159 zero first error")
        self.assertText(cell159[6], "не полностью out-of-sample", "cell-159 leakage caveat")
        cell161 = {g["start"]: g for g in self.explanations[161]}
        self.assertText(cell161[1], "без лишнего `sqrt`", "cell-161 correct rmse")
        self.assertText(cell161[4], "5.79", "cell-161 train")
        self.assertText(cell161[4], "33.61", "cell-161 val")
        self.assertText(cell161[4], "18.41", "cell-161 test")
        self.assertText(cell161[4], "режимы", "cell-161 caveat")
        self.assertText(cell161[4], "нулевую ошибку", "cell-161 zero first error")
        self.assertText(cell161[4], "не полностью out-of-sample", "cell-161 leakage caveat")
        cell163 = {g["start"]: g for g in self.explanations[163]}
        self.assertText(cell163[7], "64", "cell-163 horizon")
        self.assertText(cell163[7], "1965-04", "cell-163 end date")
        self.assertText(cell163[7], "52 шага", "cell-163 extra steps")
        self.assertText(cell163[7], "нулевая ошибка", "cell-163 zero first error")
        self.assertText(cell163[12], "не считаются", "cell-163 no metrics")

    def test_chapter3_nlp_stemming_lemmatization_and_tag_map_bug(self):
        cell208 = {g["start"]: g for g in self.explanations[208]}
        self.assertText(cell208[9], "24", "cell-208 tokens")
        self.assertLine(208, 7, "'s", "cell-208 contractions")
        cell211 = {g["start"]: g for g in self.explanations[211]}
        self.assertText(cell211[0], "16", "cell-211 isalpha")
        self.assertText(cell211[0], "пунктуация", "cell-211 filter")
        cell215 = {g["start"]: g for g in self.explanations[215]}
        self.assertText(cell215[1], "8", "cell-215 stopwords")
        self.assertText(cell215[1], "hey", "cell-215 result")
        cell219 = {g["start"]: g for g in self.explanations[219]}
        self.assertText(cell219[7], "come", "cell-219 stem coming")
        self.assertText(cell219[7], "amaz", "cell-219 stem amazing")
        self.assertText(cell219[7], "day", "cell-219 stem days")
        cell223 = {g["start"]: g for g in self.explanations[223]}
        self.assertText(cell223[1], "VBG", "cell-223 tag")
        cell225 = {g["start"]: g for g in self.explanations[225]}
        self.assertText(cell225[0], "слово → тег", "cell-225 dict direction")
        self.assertText(cell225[2], "None", "cell-225 upenn returns None")
        cell227 = {g["start"]: g for g in self.explanations[227]}
        self.assertText(cell227[8], "полным тегом", "cell-227 tag_map key warning")
        cell228 = {g["start"]: g for g in self.explanations[228]}
        self.assertText(cell228[8], "всегда возвращает `wn.NOUN`", "cell-228 tag bug")
        self.assertText(cell228[8], "coming", "cell-228 output quirk")
        self.assertText(cell228[8], "days → day", "cell-228 only plural changes")
        cell243 = {g["start"]: g for g in self.explanations[243]}
        self.assertText(cell243[10], "(4, 9)", "cell-243 tfidf shape")
        self.assertText(cell243[13], "9", "cell-243 vocab size")
        self.assertText(cell243[14], "(4, 9)", "cell-243 shape print")

    def test_chapter3_glove_analogies_embeddings_and_model(self):
        cell265 = {g["start"]: g for g in self.explanations[265]}
        self.assertText(cell265[23], "1 − cos", "cell-265 cosine distance")
        self.assertLine(265, 24, "result_vec", "cell-265 cosine args")
        self.assertLine(265, 26, "6", "cell-265 rounding")
        self.assertText(cell265[30], "по убыванию", "cell-265 sorting")
        self.assertText(cell265[31], "topn", "cell-265 topn")
        self.assertLine(265, 14, "0", "cell-265 missing word")
        cell269 = {g["start"]: g for g in self.explanations[269]}
        self.assertText(cell269[13], "float32", "cell-269 dtype")
        self.assertText(cell269[17], "400000", "cell-269 words")
        cell272 = {g["start"]: g for g in self.explanations[272]}
        self.assertText(cell272[2], "woman", "cell-272 query")
        self.assertText(cell272[6], "queen", "cell-272 result")
        self.assertText(cell272[6], "0.783441", "cell-272 similarity")
        cell273 = {g["start"]: g for g in self.explanations[273]}
        self.assertText(cell273[6], "0.956055", "cell-273 mother")
        self.assertText(cell273[6], "0.913186", "cell-273 wife first run")
        self.assertText(cell273[6], "0.913185", "cell-273 wife second run")
        cell276 = {g["start"]: g for g in self.explanations[276]}
        self.assertText(cell276[6], "lowest", "cell-276 result")
        self.assertText(cell276[6], "high", "cell-276 second")
        cell282 = {g["start"]: g for g in self.explanations[282]}
        self.assertText(cell282[1], "одна строка", "cell-282 comment mismatch")
        self.assertText(cell282[7], "7", "cell-282 vocab size")
        self.assertText(cell282[14], "порядку", "cell-282 set order")
        self.assertText(cell282[10], "порядок", "cell-282 vocab order")
        self.assertText(cell282[14], "зависят от запуска", "cell-282 word2idx run dependent")
        self.assertText(cell282[18], "зависят от словаря", "cell-282 encoding run dependent")
        self.assertNotIn("am: 0, new: 1", " ".join(group_texts(cell282[14])), "cell-282 no fixed mapping")
        cell284 = {g["start"]: g for g in self.explanations[284]}
        self.assertText(cell284[5], "[7, 3]", "cell-284 weight shape")
        self.assertText(cell284[6], "[9, 3]", "cell-284 output shape")
        self.assertText(cell284[9], "[7, 3]", "cell-284 weight print")
        cell288 = self.explanations[288][0]
        self.assertText(cell288, "False", "cell-288 freeze")
        cell291 = {g["start"]: g for g in self.explanations[291]}
        self.assertText(cell291[2], "(400000, 100)", "cell-291 shape")
        self.assertText(cell291[5], "freeze=True", "cell-291 freeze")
        cell294 = {g["start"]: g for g in self.explanations[294]}
        self.assertText(cell294[3], "freeze=True", "cell-294 default freeze")
        self.assertText(cell294[13], "[B, 128]", "cell-294 last step")
        self.assertText(cell294[19], "[1, 9]", "cell-294 unsqueeze")
        self.assertText(cell294[20], "[1, 3]", "cell-294 logits")
        self.assertText(cell294[20], "зависят от запуска", "cell-294 random logits vary")
        self.assertNotIn("-0.1645", " ".join(group_texts(cell294[20])), "cell-294 no fixed tensor values")

    def test_chapter4_character_generation_dataset_model_and_sampling(self):
        cell320 = self.explanations[320][0]
        self.assertText(cell320, "оболочки", "cell-320 shell")
        self.assertText(cell320, "eng_sentences.txt", "cell-320 file")
        cell321 = {g["start"]: g for g in self.explanations[321]}
        self.assertText(cell321[3], "10000", "cell-321 sentences")
        self.assertText(cell321[3], "нижнему регистру", "cell-321 lower")
        cell322 = {g["start"]: g for g in self.explanations[322]}
        self.assertText(cell322[2], "50", "cell-322 chars")
        self.assertText(cell322[4], "порядок", "cell-322 set order")
        self.assertText(cell322[6], "символ → индекс", "cell-322 char2int")
        self.assertText(cell322[6], "зависят от запуска", "cell-322 char2int run dependent")
        self.assertNotIn("' ': 41", " ".join(group_texts(cell322[6])), "cell-322 no fixed char ids")
        cell326 = {g["start"]: g for g in self.explanations[326]}
        self.assertText(cell326[1], "69", "cell-326 maxlen")
        self.assertText(cell326[9], "maxlen", "cell-326 while")
        self.assertText(cell326[10], "пробел", "cell-326 pad")
        cell332 = {g["start"]: g for g in self.explanations[332]}
        self.assertText(cell332[6], "68", "cell-332 input length")
        self.assertText(cell332[9], "сдвинута на один", "cell-332 target shift")
        cell335 = {g["start"]: g for g in self.explanations[335]}
        self.assertText(cell335[5], "68", "cell-335 input length")
        self.assertText(cell335[5], "char2int", "cell-335 mapping")
        self.assertNotIn("`44`", " ".join(group_texts(cell335[5])), "cell-335 no fixed leading id")
        cell340 = {g["start"]: g for g in self.explanations[340]}
        self.assertText(cell340[3], "50", "cell-340 dict_size")
        self.assertText(cell340[4], "68", "cell-340 seq_len")
        self.assertText(cell340[8], "int32", "cell-340 input dtype")
        self.assertText(cell340[9], "float32", "cell-340 target dtype")
        self.assertText(cell340[16], "5", "cell-340 batches")
        self.assertText(cell340[16], "1808", "cell-340 last batch")
        cell342 = {g["start"]: g for g in self.explanations[342]}
        self.assertText(cell342[7], "[50, 32]", "cell-342 embedding")
        self.assertText(cell342[25], "неточен", "cell-342 comment bug")
        self.assertText(cell342[25], "при любом числе слоёв", "cell-342 view")
        self.assertText(cell342[26], "[B*T, 50]", "cell-342 logits")
        cell344 = {g["start"]: g for g in self.explanations[344]}
        self.assertText(cell344[3], "embedding_dim=32", "cell-344 config")
        self.assertText(cell344[3], "hidden_dim=128", "cell-344 config")
        self.assertText(cell344[12], "lr=0.01", "cell-344 lr")
        self.assertText(cell344[20], "B*68", "cell-344 flat targets")
        self.assertText(cell344[20], "float32", "cell-344 long cast")
        self.assertText(cell344[26], "0.8587", "cell-344 first loss")
        self.assertText(cell344[26], "0.7548", "cell-344 last loss")
        self.assertText(cell344[26], "0.8653", "cell-344 second run first loss")
        self.assertText(cell344[26], "0.7722", "cell-344 second run last loss")
        self.assertText(cell344[26], "двух доступных выводах", "cell-344 two runs")
        self.assertText(cell344[26], "последнего батча", "cell-344 loss caveat")
        cell346 = {g["start"]: g for g in self.explanations[346]}
        self.assertText(cell346[9], "[50]", "cell-346 logits")
        self.assertText(cell346[9], "dim=0", "cell-346 softmax")
        self.assertText(cell346[9], "no_grad", "cell-346 no_grad caveat")
        self.assertText(cell346[17], "равновероятно", "cell-346 top3 uniform")
        self.assertText(cell346[17], "без учёта их вероятностей", "cell-346 top3 caveat")
        self.assertText(cell346[27], "57", "cell-346 steps")
        self.assertText(cell346[37], "69", "cell-346 output length")
        self.assertText(cell346[37], "зависит от обученной модели", "cell-346 generated text varies")
        self.assertNotIn("you so here", " ".join(group_texts(cell346[37])), "cell-346 no fixed sample text")
        cell348 = self.explanations[348][1]
        self.assertText(cell348, "детерминирован", "cell-348 greedy")
        self.assertText(cell348, "между собой", "cell-348 identical outputs")
        self.assertText(cell348, "двух доступных выводах", "cell-348 text varies")
        cell350 = self.explanations[350][1]
        self.assertText(cell350, "топ-3", "cell-350 explore")

    def test_chapter5_seq2seq_models_and_bleu(self):
        cell373 = {g["start"]: g for g in self.explanations[373]}
        self.assertText(cell373[2], "496059", "cell-373 pairs")
        self.assertText(cell373[2], "30724", "cell-373 trimmed")
        self.assertText(cell373[2], "10510", "cell-373 eng vocab")
        self.assertText(cell373[2], "4349", "cell-373 rus vocab")
        self.assertText(cell373[2], "pair[0]", "cell-373 pair order")
        cell376 = {g["start"]: g for g in self.explanations[376]}
        self.assertText(cell376[8], "10510", "cell-376 embedding input")
        self.assertText(cell376[9], "batch_first=True", "cell-376 batch_first")
        self.assertText(cell376[14], "[B, L, 128]", "cell-376 output")
        self.assertText(cell376[14], "[1, B, 128]", "cell-376 hidden")
        cell378 = {g["start"]: g for g in self.explanations[378]}
        self.assertText(cell378[4], "10", "cell-378 max_length")
        self.assertText(cell378[16], "SOS_token", "cell-378 sos")
        self.assertText(cell378[22], "10", "cell-378 loop")
        self.assertText(cell378[30], "teacher forcing", "cell-378 teacher")
        self.assertText(cell378[33], "torch.long", "cell-378 topi dtype")
        self.assertText(cell378[33], "недифференцируемы", "cell-378 topi non-diff")
        self.assertText(cell378[35], "detach", "cell-378 detach")
        self.assertText(cell378[35], "избыточен", "cell-378 detach redundant")
        self.assertText(cell378[35], "не обрывает градиент", "cell-378 hidden grad")
        self.assertText(cell378[35], "decoder_hidden", "cell-378 hidden grad")
        self.assertText(cell378[37], "[B, 10, output_size]", "cell-378 cat")
        self.assertText(cell378[38], "log_softmax", "cell-378 log_softmax")
        self.assertText(cell378[47], "F.relu", "cell-378 relu")
        cell381 = {g["start"]: g for g in self.explanations[381]}
        self.assertText(cell381[3], "оболочки", "cell-381 magic")
        self.assertText(cell381[3], "%matplotlib inline", "cell-381 magic text")
        self.assertText(cell381[4], "agg", "cell-381 backend")
        cell383 = {g["start"]: g for g in self.explanations[383]}
        self.assertText(cell383[8], "496059", "cell-383 loader output")
        self.assertText(cell383[10], "10510", "cell-383 encoder vocab")
        self.assertText(cell383[11], "4349", "cell-383 decoder vocab")
        cell386 = {g["start"]: g for g in self.explanations[386]}
        self.assertText(cell386[0], "weights_only=True", "cell-386 weights_only")
        self.assertText(cell386[0], "map_location=device", "cell-386 map_location")
        cell389 = {g["start"]: g for g in self.explanations[389]}
        self.assertText(cell389[8], "RUS", "cell-389 input")
        self.assertText(cell389[12], "output_words[:-1]", "cell-389 slice")
        self.assertText(cell389[12], "<eos>", "cell-389 eos")
        cell403 = {g["start"]: g for g in self.explanations[403]}
        self.assertText(cell403[0], "одноэлементный список", "cell-403 wrap")
        self.assertText(cell403[1], "плоский список", "cell-403 flatten")
        cell405 = {g["start"]: g for g in self.explanations[405]}
        self.assertText(cell405[3], "n_gram=4", "cell-405 default")
        self.assertText(cell405[3], "максимальный порядок", "cell-405 max order")
        self.assertText(cell405[3], "1–4-граммы", "cell-405 orders 1-4")
        self.assertText(cell405[3], "0 до 1", "cell-405 scale")
        self.assertText(cell405[4], "0.64", "cell-405 bleu")
        self.assertText(cell405[4], "до порядка 4", "cell-405 wording")
        self.assertText(cell405[4], "1–4-граммы", "cell-405 orders 1-4 print")
        self.assertText(cell405[4], "№406", "cell-405 markdown note")
        cell407 = {g["start"]: g for g in self.explanations[407]}
        self.assertText(cell407[1], "n_gram=n", "cell-407 n_gram")
        self.assertText(cell407[1], "максимальный порядок", "cell-407 max order")
        self.assertText(cell407[1], "1–4-граммы", "cell-407 orders 1-4")
        self.assertText(cell407[2], "0.72", "cell-407 2gram")
        self.assertText(cell407[2], "0.68", "cell-407 3gram")
        self.assertText(cell407[2], "0.64", "cell-407 4gram")
        self.assertText(cell407[2], "до порядка", "cell-407 wording")
        self.assertText(cell407[2], "1–4-грамм", "cell-407 orders 1-4 print")

    def test_shared_call_and_keyword_hints_are_lecture_specific(self):
        calls = l09_explanations.CALLS
        keywords = l09_explanations.KEYWORDS
        self.assertIn("batch_first=True", calls["RNN"])
        self.assertIn("[num_layers*num_directions, B, hidden_size]", calls["RNN"])
        self.assertIn("(h, c)", calls["LSTM"])
        self.assertIn("одно скрытое состояние", calls["GRU"])
        self.assertIn("num_embeddings, embedding_dim", calls["Embedding"])
        self.assertIn("freeze=True", calls["from_pretrained"])
        self.assertIn("dim=0", calls["softmax"])
        self.assertIn("dim=-1", calls["log_softmax"])
        self.assertIn("MeanSquaredError/val", calls["ModelCheckpoint"])
        self.assertIn("log(x+1)", keywords["apply_log"])
        self.assertIn("нулевая гипотеза", calls["kpss"])
        self.assertIn("единичный корень", calls["adfuller"])
        self.assertIn("1 - u·v", calls["cosine"])
        self.assertIn("n_gram=4", calls["bleu_score"])
        self.assertIn("1–4-граммы", calls["bleu_score"])
        self.assertIn("недифференцируемые", calls["topk"])
        self.assertIn("избыточен", calls["detach"])
        self.assertIn("decoder_hidden", calls["detach"])
        self.assertIn("gap", calls["TimeSeriesSplit"])
        self.assertIn("StatsForecast", calls["StatsForecast"])
        self.assertIn("ME", keywords["freq"])
        self.assertIn("MS", keywords["freq"])
        self.assertIn("max_train_size", keywords["max_train_size"])
        self.assertIn("gap", keywords["gap"])
        self.assertIn("12", keywords["window_size"])
        self.assertIn("exp(x)-1", keywords["apply_log"])
        self.assertIn("12 для test", keywords["forecast_horizon"])
        self.assertIn("64", keywords["forecast_horizon"])
        self.assertIn("train_dataloaders", keywords)
        self.assertIn("val_dataloaders", keywords)
        self.assertIn("NOUN", keywords["pos"])
        self.assertIn("True` — случайный выбор из топ-3", keywords["explore"])
        self.assertIn("maxlen=69", keywords["out_len"])
        self.assertIn("ME", keywords["freq"])

    def test_l09_is_registered_as_live_lecture(self):
        self.assertEqual(l09_explanations.INDEX, 8)
        self.assertEqual(set(live.LECTURES), set(range(15)))

    def test_course_explanations_route_and_previous_lectures_regression(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(8)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 111)
        self.assertEqual(set(result["explanations"]), set(self.sources))
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        self.assertEqual(len(module.course_explanations(5)["explanations"]), 149)
        self.assertEqual(len(module.course_explanations(6)["explanations"]), 95)
        self.assertEqual(len(module.course_explanations(7)["explanations"]), 60)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertEqual(sum(map(len, l04_explanations.explanations().values())), 864)
            self.assertEqual(sum(map(len, l05_explanations.explanations().values())), 529)
            self.assertEqual(sum(map(len, l06_explanations.explanations().values())), 781)
            self.assertEqual(sum(map(len, l07_explanations.explanations().values())), 744)
            self.assertEqual(sum(map(len, l08_explanations.explanations().values())), 336)
        self.assertIn("Повторяет тело", explain_cell("while x < 3:\n    x += 1", {})[0]["summary"])


if __name__ == "__main__":
    unittest.main()
