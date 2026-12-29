import importlib
import unittest
import warnings

from fastapi import HTTPException

from backend import l04_explanations, l05_explanations, l06_explanations, l07_explanations, live
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L07ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l07_explanations.sources()
            cls.explanations = l07_explanations.explanations()

    def assertText(self, group, needle, label):
        self.assertTrue(
            any(needle in text for text in group_texts(group)),
            f"{label}: не найдено {needle!r} в {group_texts(group)!r}",
        )

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 95)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[6]["chapters"]
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(6))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [0, 18, 0, 10, 5, 12, 8, 12, 30])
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
                covered.update(range(group["start"], group["end"] + 1))
            for i, line in enumerate(lines):
                value = line.strip()
                if value and not value.startswith("#"):
                    meaningful += 1
                    self.assertIn(i, covered, f"cell-{cell}, строка {i + 1}: {line}")
        self.assertEqual(meaningful, 1043)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 744)

    def test_every_curated_hint_is_bound(self):
        self.assertEqual(set(l07_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l07_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 901)
        for cell, curated in l07_explanations.EXPLANATIONS.items():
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

    def test_multiline_percent_title_and_shell_lines(self):
        cell256 = {g["start"]: g for g in self.explanations[256]}
        title = cell256[56]
        self.assertEqual((title["start"], title["end"]), (56, 59))
        self.assertText(title, "заголовок", "cell-256 title")
        self.assertText(title, "оператор форматирования", "cell-256 title")
        self.assertText(title, "не является командой оболочки", "cell-256 title")
        self.assertText(cell256[21], "Dropout", "cell-256 eval")
        self.assertText(cell256[21], "детерминированными", "cell-256 eval")
        self.assertText(cell256[0], "full-batch", "cell-256 epochs")
        self.assertText(cell256[19], "5 снимков", "cell-256 snapshots")
        self.assertText(cell256[19], "300", "cell-256 snapshots")

        for cell in (5, 360, 422, 425, 430):
            self.assertTrue(
                any("Команда оболочки" in g["summary"] for g in self.explanations[cell]),
                f"cell-{cell}: команда оболочки без пояснения",
            )
        self.assertText(self.explanations[5][1], "Lightning 2.5.0", "cell-5 pip")
        self.assertText(self.explanations[360][0], "lion-pytorch", "cell-360 pip")

    def test_network_shapes_parameters_and_optimizers(self):
        cell12 = {g["start"]: g for g in self.explanations[12]}
        self.assertText(cell12[8], "784", "cell-12 input")
        self.assertText(cell12[8], "100", "cell-12 input")
        self.assertText(cell12[12], "10", "cell-12 output")
        self.assertText(cell12[9], "n_layers - 1", "cell-12 hidden blocks")
        self.assertText(cell12[16], "[batch, 784]", "cell-12 view")
        self.assertText(cell12[17], "[batch, 10]", "cell-12 logits")

        cell174 = {g["start"]: g for g in self.explanations[174]}
        self.assertText(cell174[4], "BatchNorm1d", "cell-174 layers")
        self.assertText(cell174[4], "bias", "cell-174 layers")
        self.assertText(cell174[4], "784→100", "cell-174 layers")
        self.assertText(cell174[4], "beta", "cell-174 layers")
        self.assertText(cell174[4], "сдвиг", "cell-174 layers")

        cell242 = {g["start"]: g for g in self.explanations[242]}
        self.assertText(cell242[8], "Dropout", "cell-242 dropout")
        self.assertText(cell242[8], "0.2", "cell-242 dropout")
        self.assertText(cell242[8], "1/0.8", "cell-242 dropout")

        cell335 = {g["start"]: g for g in self.explanations[335]}
        self.assertText(cell335[1], "RMSprop", "cell-335 alpha")
        self.assertText(cell335[1], "0.99", "cell-335 alpha")
        self.assertText(cell335[1], "не прозрачность", "cell-335 alpha")
        keyword_alpha = l07_explanations.KEYWORDS["alpha"]
        self.assertIn("RMSprop", keyword_alpha)
        self.assertIn("прозрачность", keyword_alpha)

        cell348 = {g["start"]: g for g in self.explanations[348]}
        self.assertText(cell348[1], "weight_decay=0.001", "cell-348")
        self.assertText(cell348[1], "L2", "cell-348")
        self.assertText(cell348[1], "alpha=0.99", "cell-348")

        cell97 = {g["start"]: g for g in self.explanations[97]}
        self.assertText(cell97[1], "возвращает 1", "cell-97 gain")
        self.assertText(cell97[6], "sqrt(2/(fan_in + fan_out))", "cell-97 xavier")
        self.assertText(cell97[6], "0.0476", "cell-97 xavier")
        self.assertText(cell97[8], "Обнуляет", "cell-97 bias")
        self.assertText(cell97[8], "in-place", "cell-97 bias")

        cell342 = {g["start"]: g for g in self.explanations[342]}
        self.assertText(cell342[0], "(10,)", "cell-342 parameters")
        self.assertText(cell342[0], "действительно передаётся", "cell-342 parameters")
        self.assertText(cell342[1], "(0.9, 0.999)", "cell-342 betas")

        cell380 = {g["start"]: g for g in self.explanations[380]}
        self.assertText(cell380[1], "num_bad_epochs > patience", "cell-380 scheduler")
        cell388 = {g["start"]: g for g in self.explanations[388]}
        self.assertText(cell388[27], "множество", "cell-388 return")
        self.assertText(cell388[27], "self.log", "cell-388 return")
        cell393 = {g["start"]: g for g in self.explanations[393]}
        self.assertText(cell393[0], "step_size=2", "cell-393 StepLR")
        self.assertText(cell393[0], "gamma=0.1", "cell-393 StepLR")

    def test_metrics_aggregation_and_cosine_schedule(self):
        cell7 = {g["start"]: g for g in self.explanations[7]}
        self.assertText(cell7[29], "epoch_len", "cell-7 epoch_len")
        self.assertText(cell7[62], "np.mean", "cell-7 mean")
        self.assertText(cell7[66], "Стандартное отклонение", "cell-7 std")
        self.assertText(cell7[66], "ddof=0", "cell-7 std")
        self.assertText(cell7[71], "idx/30", "cell-7 errorbar")
        self.assertText(cell7[18], "smooth_val=0.9", "cell-7 plot")
        self.assertIn("smooth_val", l07_explanations.KEYWORDS["weight"])

        cell128 = {g["start"]: g for g in self.explanations[128]}
        self.assertText(cell128[8], "2", "cell-128 negative binomial")
        self.assertText(cell128[8], "4", "cell-128 negative binomial")
        self.assertText(cell128[8], "n(1-p)/p", "cell-128 formula")
        cell130 = {g["start"]: g for g in self.explanations[130]}
        self.assertText(cell130[1], "0.99", "cell-130 EMA")
        self.assertText(cell130[1], "0.01", "cell-130 EMA")
        self.assertText(cell130[6], "O(1)", "cell-130 EMA")
        self.assertText(cell130[7], "копирует", "cell-130 append")
        self.assertText(self.explanations[132][1], "32 bytes", "cell-132 sizeof")
        self.assertText(self.explanations[134][0], "80112 bytes", "cell-134 sizeof")
        self.assertText(self.explanations[134][0], "80 000", "cell-134 sizeof")

        cell407 = {g["start"]: g for g in self.explanations[407]}
        self.assertText(cell407[11], "2400", "cell-407 total_iter")
        self.assertText(cell407[16], "400", "cell-407 lr_t")
        self.assertText(cell407[16], "lr_0/2", "cell-407 lr_t")
        cell409 = {g["start"]: g for g in self.explanations[409]}
        self.assertText(cell409[0], "400", "cell-409 T_0")
        self.assertText(cell409[0], "CosineAnnealingWarmRestarts", "cell-409 scheduler")

        cell383 = {g["start"]: g for g in self.explanations[383]}
        self.assertText(cell383[15], "среднее арифметическое", "cell-383 validate")
        self.assertText(cell383[14], "вес 1", "cell-383 cumloss")
        self.assertText(cell383[7], "Отключает построение графа", "cell-383 validate")
        cell384 = {g["start"]: g for g in self.explanations[384]}
        self.assertText(cell384[3], "scheduler.step(val_loss)", "cell-384 loop")
        self.assertText(cell384[21], "Передаёт планировщику", "cell-384 loop")
        self.assertText(cell384[21], "валидационные потери", "cell-384 loop")

    def test_cifar_architecture_and_weight_soup(self):
        cell417 = {g["start"]: g for g in self.explanations[417]}
        self.assertText(cell417[5], "[0.4914, 0.4822, 0.4465]", "cell-417 normalize")
        self.assertText(cell417[5], "0.247", "cell-417 normalize")
        self.assertText(cell417[13], "50 000", "cell-417 train set")
        self.assertText(cell417[18], "40 000", "cell-417 split")
        self.assertText(cell417[20], "313", "cell-417 loader")
        self.assertText(cell417[21], "40", "cell-417 loader")
        self.assertText(cell417[21], "256", "cell-417 loader")

        cell419 = {g["start"]: g for g in self.explanations[419]}
        self.assertText(cell419[7], "[B,6,30,30]", "cell-419 conv1")
        self.assertText(cell419[16], "[B,6,15,15]", "cell-419 block1")
        self.assertText(cell419[9], "[B,16,13,13]", "cell-419 conv2")
        self.assertText(cell419[17], "[B,16,6,6]", "cell-419 block2")
        self.assertText(cell419[10], "[B,32,4,4]", "cell-419 conv3")
        self.assertText(cell419[18], "[B,32,2,2]", "cell-419 block3")
        self.assertText(cell419[11], "128", "cell-419 fc1")
        self.assertText(cell419[19], "[B,128]", "cell-419 flatten")
        self.assertText(cell419[22], "[B, 10]", "cell-419 logits")

        cell426 = {g["start"]: g for g in self.explanations[426]}
        self.assertText(cell426[30], "MulticlassAccuracy", "cell-426 metrics")
        self.assertText(cell426[40], "/train", "cell-426 train metrics")
        self.assertText(cell426[41], "/val", "cell-426 val metrics")
        self.assertText(cell426[51], "T_0", "cell-426 scheduler")
        self.assertText(cell426[56], "step", "cell-426 scheduler config")
        self.assertText(cell426[70], "on_epoch=True", "cell-426 log train")
        self.assertText(cell426[70], "on_step=False", "cell-426 log train")
        self.assertText(cell426[85], "ckpt_path", "cell-426 ckpt condition")
        self.assertText(cell426[86], "MulticlassAccuracy/val", "cell-426 models_data")
        self.assertText(cell426[114], "argmax(dim=1)", "cell-426 predict")
        self.assertText(cell426[114], "[B]", "cell-426 predict")
        self.assertText(cell426[123], "reverse=True", "cell-426 sort")
        self.assertText(cell426[122], "1/n", "cell-426 uniform")
        self.assertText(cell426[137], "val/n", "cell-426 uniform")
        self.assertText(cell426[141], "(w1 + ... + wn) / n", "cell-426 uniform")
        self.assertText(cell426[199], "строгом", "cell-426 greedy")
        self.assertText(cell426[184], "n/(n+1)", "cell-426 greedy")
        self.assertText(cell426[184], "1/(n+1)", "cell-426 greedy")
        self.assertText(cell426[154], "val_loader", "cell-426 greedy")
        self.assertText(cell426[195], "test_step", "cell-426 greedy")

        cell428 = {g["start"]: g for g in self.explanations[428]}
        self.assertText(cell428[10], "6260", "cell-428 n_cycle_iter")
        self.assertText(cell428[15], "every_n_epochs", "cell-428 checkpoint")
        self.assertText(cell428[15], "save_top_k", "cell-428 checkpoint")
        self.assertText(cell428[15], "MulticlassAccuracy/val", "cell-428 checkpoint")
        self.assertText(cell428[24], "100 эпох", "cell-428 trainer")
        self.assertText(self.explanations[430][0], "model_soup_log.zip", "cell-430 archive")

        cell439 = {g["start"]: g for g in self.explanations[439]}
        self.assertText(cell439[3], "(5, 10000)", "cell-439 ans_statistic")
        self.assertText(cell439[14], "256", "cell-439 batch")
        cell441 = {g["start"]: g for g in self.explanations[441]}
        self.assertText(cell441[1], "[5, :100]", "cell-441 imshow")
        cell442 = {g["start"]: g for g in self.explanations[442]}
        self.assertText(cell442[3], "большинством", "cell-442 vote")
        self.assertText(cell442[3], "первый по возрастанию", "cell-442 tie")
        self.assertText(cell442[2], "return_counts=True", "cell-442 unique")
        cell443 = {g["start"]: g for g in self.explanations[443]}
        self.assertText(cell443[2], "10 000", "cell-443 accuracy")
        self.assertText(cell443[2], "accuracy", "cell-443 accuracy")

        cell446 = {g["start"]: g for g in self.explanations[446]}
        self.assertText(cell446[0], "1/5", "cell-446 uniform")
        cell448 = {g["start"]: g for g in self.explanations[448]}
        self.assertText(cell448[0], "4", "cell-448 skip_first")
        self.assertText(cell448[0], "исключая первый", "cell-448 skip_first")
        cell450 = {g["start"]: g for g in self.explanations[450]}
        self.assertText(cell450[0], "greedy", "cell-450 greedy")
        self.assertText(cell450[0], "val_loader", "cell-450 greedy")

    def group_with(self, cell, needle):
        return next(
            g for g in self.explanations[cell]
            if any(needle in text for text in group_texts(g))
        )

    def test_cosine_restarts_default_t_mult_and_step_schedule(self):
        self.assertIn("T_mult=1", l07_explanations.CALLS["CosineAnnealingWarmRestarts"])
        self.assertIn("все циклы остаются длиной `T_0`", l07_explanations.CALLS["CosineAnnealingWarmRestarts"])
        self.assertIn("T_mult=1", l07_explanations.KEYWORDS["T_0"])
        self.assertIn("периоды не растут", l07_explanations.KEYWORDS["T_0"])
        self.assertIn("одному шагу оптимизатора", l07_explanations.KEYWORDS["T_0"])
        cell407 = {g["start"]: g for g in self.explanations[407]}
        self.assertText(cell407[16], "T_mult=1", "cell-407 T_mult")
        self.assertText(cell407[16], "периоды не растут", "cell-407 T_mult")
        cell409 = {g["start"]: g for g in self.explanations[409]}
        self.assertText(cell409[0], "T_mult=1", "cell-409 T_mult")
        self.assertText(cell409[0], "период не растёт", "cell-409 T_mult")
        self.assertText(cell409[0], "один вызов на шаг оптимизатора", "cell-409 steps")
        cell426_t0 = self.group_with(426, "6260")
        self.assertText(cell426_t0, "T_mult=1", "cell-426 T_0")
        self.assertText(cell426_t0, "не растёт", "cell-426 T_0")
        self.assertText(cell426_t0, "один шаг оптимизатора на батч", "cell-426 T_0")
        cell426_freq = self.group_with(426, "каждый шаг оптимизатора")
        self.assertText(cell426_freq, "T_mult=1", "cell-426 frequency")
        self.assertText(cell426_freq, "6260", "cell-426 frequency")

    def test_multiclass_accuracy_macro_versus_sklearn_micro(self):
        macro = l07_explanations.CALLS["MulticlassAccuracy"]
        self.assertIn("average=\"macro\"", macro)
        self.assertIn("recall", macro)
        self.assertIn("TP_c/(TP_c+FN_c)", macro)
        self.assertIn("micro", macro)
        self.assertIn("(1/C)·Σ recall_c", macro)
        self.assertIn("macro", l07_explanations.KEYWORDS["num_classes"])
        self.assertIn("recall", l07_explanations.KEYWORDS["num_classes"])
        metrics_group = self.group_with(426, "Создаёт коллекцию метрик")
        self.assertText(metrics_group, "average=\"macro\"", "cell-426 metrics")
        self.assertText(metrics_group, "среднее recall по классам", "cell-426 metrics")
        init_group = self.group_with(426, "Создаёт `MulticlassAccuracy`")
        self.assertText(init_group, "по умолчанию", "cell-426 metric init")
        self.assertText(init_group, "macro", "cell-426 metric init")
        val_group = self.group_with(426, "Вычисляет `MulticlassAccuracy`")
        self.assertText(val_group, "среднее recall по 10 классам", "cell-426 validation metric")
        self.assertText(val_group, "не общая доля", "cell-426 validation metric")
        checkpoint_group = self.group_with(428, "Callback сохраняет чекпоинты")
        self.assertText(checkpoint_group, "macro recall по классам", "cell-428 monitor")
        cell443 = self.group_with(443, "sklearn")
        self.assertText(cell443, "macro", "cell-443 sklearn")
        self.assertText(cell443, "micro", "cell-443 sklearn")
        self.assertText(cell443, "recall", "cell-443 sklearn")
        self.assertText(cell443, "accuracy_score", "cell-443 sklearn")

    def test_greedy_soup_resets_metrics_and_inference_mode_is_not_eval(self):
        inference = self.group_with(426, "inference_mode")
        self.assertText(inference, "не переключает режим модуля", "cell-426 inference_mode")
        self.assertText(inference, "не вызывает `model.eval()`", "cell-426 inference_mode")
        self.assertText(inference, "Dropout/BatchNorm", "cell-426 inference_mode")
        self.assertText(inference, "SimpleNet_CIFAR", "cell-426 inference_mode")
        test_step = self.group_with(426, "Вызывает `test_step`")
        self.assertText(test_step, "без `model.eval()`", "cell-426 test_step")
        self.assertText(test_step, "self.metrics.update", "cell-426 test_step")
        metrics_reset = self.group_with(426, "общей коллекции `self.metrics`")
        self.assertText(metrics_reset, "в конце каждой итерации кандидата", "cell-426 metrics reset")
        self.assertText(metrics_reset, "без накопления предыдущих", "cell-426 metrics reset")
        val_reset = self.group_with(426, "Сбрасывает `self.val_metrics`")
        self.assertText(val_reset, "неиспользуемую там val-метрику", "cell-426 val reset")
        self.assertText(val_reset, "self.metrics.reset()", "cell-426 val reset")
        score_group = self.group_with(426, "Вычисляет метрику кандидата")
        self.assertText(score_group, "macro recall", "cell-426 score")
        self.assertText(score_group, "а не общая доля", "cell-426 score")

    def test_batches_last_batch_save_top_k_and_checkpoint_metadata(self):
        train_loader = self.group_with(417, "Train-загрузчик")
        self.assertText(train_loader, "313", "cell-417 train")
        self.assertText(train_loader, "312 полных по 128", "cell-417 train")
        self.assertText(train_loader, "последний из 64", "cell-417 train")
        val_loader = self.group_with(417, "Val-загрузчик")
        self.assertText(val_loader, "40", "cell-417 val")
        self.assertText(val_loader, "39 полных по 256", "cell-417 val")
        self.assertText(val_loader, "последний из 16", "cell-417 val")
        test_loader = self.group_with(417, "Test-загрузчик")
        self.assertText(test_loader, "40 батчей", "cell-417 test")
        self.assertText(test_loader, "39 по 256", "cell-417 test")
        self.assertText(test_loader, "последний из 16", "cell-417 test")

        cell428 = {g["start"]: g for g in self.explanations[428]}
        self.assertText(cell428[10], "6260", "cell-428 n_cycle_iter")
        self.assertText(cell428[10], "312 полных по 128", "cell-428 n_cycle_iter")
        self.assertText(cell428[10], "последний из 64", "cell-428 n_cycle_iter")
        checkpoint = self.group_with(428, "Callback сохраняет чекпоинты")
        self.assertText(checkpoint, "до 5 лучших", "cell-428 checkpoint")
        self.assertText(checkpoint, "save_top_k=5", "cell-428 checkpoint")
        self.assertText(checkpoint, "save_weights_only", "cell-428 checkpoint")
        self.assertText(checkpoint, "метаданные", "cell-428 checkpoint")
        self.assertText(checkpoint, "loops", "cell-428 checkpoint")
        self.assertText(checkpoint, "state_dict", "cell-428 checkpoint")
        self.assertText(checkpoint, "pytorch-lightning_version", "cell-428 checkpoint")
        self.assertIn("до 5", l07_explanations.KEYWORDS["save_top_k"])
        self.assertIn("метаданные", l07_explanations.KEYWORDS["save_weights_only"])
        self.assertIn("state_dict", l07_explanations.KEYWORDS["save_weights_only"])
        self.assertIn("epoch", l07_explanations.KEYWORDS["weights_only"])
        self.assertIn("loops", l07_explanations.KEYWORDS["weights_only"])
        self.assertIn("метаданные", l07_explanations.KEYWORDS["weights_only"])
        save_texts = [text for g in self.explanations[426] for text in group_texts(g)]
        self.assertTrue(any("save_weights_only=True" in text and "state_dict" in text and "loops" in text for text in save_texts), "cell-426 checkpoint metadata")
        self.assertText(cell428[24], "100 эпох", "cell-428 trainer")
        self.assertText(cell428[24], "T_mult=1", "cell-428 trainer")
        self.assertText(cell428[24], "не растут", "cell-428 trainer")

    def test_dropout_average_rate_and_five_snapshots(self):
        cell256 = {g["start"]: g for g in self.explanations[256]}
        self.assertText(cell256[19], "0, 300, 600, 900, 1200", "cell-256 snapshots")
        self.assertText(cell256[19], "5 снимков", "cell-256 snapshots")
        self.assertText(cell256[13], "в среднем", "cell-256 dropout")
        self.assertText(cell256[13], "не ровно", "cell-256 dropout")
        cell242 = self.group_with(242, "Dropout с вероятностью 0.2")
        self.assertText(cell242, "в среднем около 20%", "cell-242 dropout")
        self.assertText(cell242, "не ровно 20%", "cell-242 dropout")
        cell255 = self.group_with(255, "Dropout с вероятностью 0.5")
        self.assertText(cell255, "в среднем половину", "cell-255 dropout")
        self.assertText(cell255, "не ровно половину", "cell-255 dropout")
        self.assertIn("в среднем", l07_explanations.KEYWORDS["p"])
        self.assertIn("не ровно", l07_explanations.CALLS["Dropout"])

    def test_l07_is_registered_as_live_lecture(self):
        self.assertEqual(l07_explanations.INDEX, 6)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        self.assertEqual(l04_explanations.INDEX, 3)
        self.assertEqual(l05_explanations.INDEX, 4)
        self.assertEqual(l06_explanations.INDEX, 5)

    def test_course_explanations_route(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(6)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 95)
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        self.assertEqual(len(module.course_explanations(5)["explanations"]), 149)
        for index in (2, 15):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_live_explanations_still_support_previous_lectures(self):
        from backend import live_l02, live_l03

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            l02 = {key: explain_cell(source, live_l02.EXPLANATIONS.get(key, {})) for key, source in live_l02.sources().items()}
            l03 = {key: explain_cell(source, live_l03.EXPLANATIONS.get(key, {})) for key, source in live_l03.sources().items()}
            l04 = l04_explanations.explanations()
            l05 = l05_explanations.explanations()
            l06 = l06_explanations.explanations()
        self.assertEqual(len(l02), 115)
        self.assertEqual(len(l03), 140)
        self.assertEqual(len(l04), 153)
        self.assertEqual(len(l05), 91)
        self.assertEqual(len(l06), 149)
        self.assertEqual(sum(len(groups) for groups in l02.values()), 808)
        self.assertEqual(sum(len(groups) for groups in l03.values()), 1146)
        self.assertEqual(sum(len(groups) for groups in l04.values()), 864)
        self.assertEqual(sum(len(groups) for groups in l05.values()), 529)
        self.assertEqual(sum(len(groups) for groups in l06.values()), 781)


if __name__ == "__main__":
    unittest.main()
