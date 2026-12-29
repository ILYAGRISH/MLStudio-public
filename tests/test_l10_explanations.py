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
    live,
)
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L10ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l10_explanations.sources()
            cls.explanations = l10_explanations.explanations()

    def assertText(self, group, needle, label):
        self.assertTrue(
            any(needle in text for text in group_texts(group)),
            f"{label}: не найдено {needle!r} в {group_texts(group)!r}",
        )

    def texts_for_line(self, cell, line):
        group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def assertLine(self, cell, line, needle, label):
        line -= 1
        self.assertTrue(
            any(needle in text for text in self.texts_for_line(cell, line)),
            f"{label}: не найдено {needle!r} в {self.texts_for_line(cell, line)!r}",
        )

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 128)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[9]["chapters"]
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(9))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [0, 0, 17, 77, 18, 16])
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
        self.assertEqual(meaningful, 872)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 616)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l10_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l10_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 857)
        tree = ast.parse(Path(l10_explanations.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "EXPLANATIONS":
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в EXPLANATIONS")
        for cell, curated in l10_explanations.EXPLANATIONS.items():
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
        for cell, curated in l10_explanations.EXPLANATIONS.items():
            for i, line in enumerate(self.sources[cell].splitlines()):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                texts = self.texts_for_line(cell, i)
                self.assertIn(hint, texts, f"cell-{cell}, строка {i + 1}")

    def test_original_code_text_is_preserved(self):
        self.assertIn('print(random.choice(pairs))', self.sources[24])
        self.assertIn("scores = self.Va(torch.tanh(self.Wa(query) + self.Ua(keys)))", self.sources[36])
        self.assertIn("return context, scores", self.sources[36])
        self.assertIn("output_sentence = \" \".join(output_words)", self.sources[51])
        self.assertIn("training_args = TrainingArguments(", self.sources[162])
        self.assertIn("tokenized_datasets = tokenized_datasets.rename_column(\"label\", \"labels\")", self.sources[148])
        self.assertIn("truncation=False, max_length=64", self.sources[313])
        self.assertIn("gradient_accumulation_steps=16", self.sources[315])
        self.assertIn("def on_training_epoch_end(self):", self.sources[412])
        self.assertIn("optimizer_target=model.head.parameters(),", self.sources[414])
        self.assertIn("do_sample=True,", self.sources[318])
        self.assertIn("num_beams=3,", self.sources[318])

    def test_chapter2_attention_decoder_shapes_and_metrics(self):
        self.assertLine(24, 9, "зависит от запуска", "cell-24 random pair varies")
        self.assertLine(24, 9, "pair[0]", "cell-24 pair order")
        self.assertNotIn("ты больше не сумасшедшая", " ".join(self.texts_for_line(24, 8)), "cell-24 no fixed pair")
        self.assertLine(53, 3, "зависят от запуска", "cell-53 random examples vary")
        self.assertLine(53, 3, "RUS", "cell-53 translation labels")
        self.assertNotIn("i m a foreigner", " ".join(self.texts_for_line(53, 2)), "cell-53 no fixed example")
        self.assertLine(27, 12, "input_size, hidden_size", "cell-27 embedding")
        self.assertLine(27, 13, "batch_first=True", "cell-27 gru")
        self.assertLine(27, 17, "[B, L, H]", "cell-27 embedded")
        self.assertLine(27, 18, "[1, B, H]", "cell-27 hidden")
        self.assertLine(36, 11, "[B, L, 1]", "cell-36 scores")
        self.assertLine(36, 12, "[B, 1, L]", "cell-36 scores reshape")
        self.assertLine(36, 14, "dim=-1", "cell-36 softmax")
        self.assertLine(36, 15, "[B, 1, H]", "cell-36 context")
        self.assertLine(36, 17, "до softmax", "cell-36 raw scores")
        self.assertLine(36, 17, "не нормированные", "cell-36 raw scores caveat")
        self.assertLine(36, 25, "2 * hidden_size", "cell-36 decoder gru input")
        self.assertLine(36, 47, "target_tensor[:, i]", "cell-36 teacher forcing")
        self.assertLine(36, 50, "topk(1)", "cell-36 topk")
        self.assertLine(36, 53, "избыточен", "cell-36 detach caveat")
        self.assertLine(36, 55, "[B, 10, V]", "cell-36 cat outputs")
        self.assertLine(36, 56, "log_softmax", "cell-36 log_softmax")
        self.assertLine(36, 57, "[B, 10, L]", "cell-36 cat attentions")
        self.assertLine(36, 66, "[B,1,2H]", "cell-36 input_gru")
        self.assertLine(40, 3, "512", "cell-40 hidden")
        self.assertLine(40, 4, "256", "cell-40 batch")
        self.assertLine(40, 15, "10510", "cell-40 encoder vocab")
        self.assertLine(40, 16, "4349", "cell-40 decoder vocab")
        self.assertLine(42, 15, "80", "cell-42 max_epochs")
        self.assertLine(42, 11, "Loss/val", "cell-42 monitor")
        self.assertLine(42, 23, "закомментированы", "cell-42 fit commented")
        self.assertLine(48, 2, "weights_only=True", "cell-48 weights_only")
        self.assertLine(48, 2, "ограничивает unpickler", "cell-48 weights_only unpickler")
        self.assertLine(48, 2, "не даёт безусловной гарантии", "cell-48 weights_only caveat")
        self.assertLine(48, 5, "11-й", "cell-48 epoch index")
        self.assertLine(48, 11, "encoder.", "cell-48 prefix strip")
        self.assertLine(51, 13, "output_words[:-1]", "cell-51 eos slice")
        self.assertLine(51, 14, "дважды", "cell-51 duplicate line")
        self.assertLine(55, 25, "до softmax", "cell-55 raw attention caveat")
        self.assertLine(59, 4, "n_gram=4", "cell-59 bleu order")
        self.assertLine(59, 5, "0.8604", "cell-59 bleu value")
        self.assertLine(59, 5, "0.8875", "cell-59 bleu second run")
        self.assertLine(59, 5, "двух доступных выводах", "cell-59 bleu two runs")

    def test_chapter3_positional_encoding_gpt_and_mrpc(self):
        self.assertLine(95, 12, "[max_len, d_model]", "cell-95 pe shape")
        self.assertLine(95, 13, "[max_len, 1]", "cell-95 position")
        self.assertLine(95, 17, "0::2", "cell-95 sin")
        self.assertLine(95, 18, "1::2", "cell-95 cos")
        self.assertLine(95, 19, "[1, max_len, d_model]", "cell-95 pe batch")
        self.assertLine(95, 20, "register_buffer", "cell-95 buffer")
        self.assertLine(96, 2, "[1, 100, 20]", "cell-96 input")
        self.assertLine(117, 2, "add_special_tokens=False", "cell-117 encode")
        self.assertLine(117, 2, "12", "cell-117 tokens count")
        self.assertLine(121, 6, "GPT2Model", "cell-121 type")
        self.assertLine(122, 1, "50257", "cell-122 vocab")
        self.assertLine(122, 1, "24", "cell-122 layers")
        self.assertLine(122, 1, "1536", "cell-122 hidden")
        self.assertLine(123, 6, "n_head=16", "cell-123 heads")
        self.assertLine(123, 6, "n_layer=24", "cell-123 layers")
        self.assertLine(125, 2, "num_hidden_layers=5", "cell-125 override")
        self.assertLine(125, 2, "5 блоков вместо 24", "cell-125 depth")
        self.assertLine(125, 2, "n_embd=1536", "cell-125 width")
        self.assertLine(125, 2, "n_head=16", "cell-125 heads")
        self.assertLine(125, 2, "vocab_size=50257", "cell-125 vocab")
        self.assertLine(125, 2, "2048", "cell-125 positions")
        self.assertLine(125, 2, "6144", "cell-125 inner")
        self.assertLine(125, 4, "случайные", "cell-125 from_config")
        self.assertLine(125, 5, "5 x GPT2Block", "cell-125 output")
        self.assertLine(125, 5, "Embedding(50257,1536)", "cell-125 output vocab/width")
        self.assertLine(125, 5, "Embedding(2048,1536)", "cell-125 output positions")
        self.assertLine(125, 5, "головы 16", "cell-125 heads from config")
        self.assertLine(125, 5, "1536→6144→1536", "cell-125 MLP")
        self.assertLine(128, 3, "3668", "cell-128 train")
        self.assertLine(128, 3, "408", "cell-128 validation")
        self.assertLine(128, 3, "1725", "cell-128 test")
        self.assertLine(136, 5, "max_length", "cell-136 padding")
        self.assertLine(136, 7, "128", "cell-136 max_length")
        self.assertLine(139, 1, "128", "cell-139 length")
        self.assertLine(144, 6, "[16, 128]", "cell-144 batch shape")
        self.assertLine(148, 9, "labels", "cell-148 rename")
        self.assertLine(150, 5, "[52, 59, 47, 69, 60, 50, 66, 32]", "cell-150 lengths")
        self.assertLine(152, 2, "[8, 69]", "cell-152 padded shape")
        self.assertLine(154, 6, "[16, 79]", "cell-154 first batch")
        self.assertLine(154, 6, "[16, 80]", "cell-154 fourth batch")
        self.assertLine(159, 4, "num_labels=2", "cell-159 num_labels")
        self.assertLine(161, 8, "axis=-1", "cell-161 argmax")
        self.assertLine(162, 8, "по умолчанию", "cell-162 default batch 8")
        self.assertLine(162, 16, "tokenizer", "cell-162 tokenizer arg")
        self.assertLine(163, 1, "0.843137", "cell-163 eval accuracy")
        self.assertLine(163, 1, "0.889655", "cell-163 eval f1")
        self.assertLine(163, 1, "459", "cell-163 steps")
        self.assertLine(163, 1, "ceil(3668/8)", "cell-163 batch 8 note")
        self.assertLine(163, 1, "72.9195", "cell-163 train runtime second run")
        self.assertLine(163, 1, "2.5671", "cell-163 eval runtime second run")
        self.assertLine(163, 1, "двух доступных выводах", "cell-163 two runs")
        self.assertLine(165, 2, "(1725, 2)", "cell-165 logits shape")
        self.assertLine(165, 2, "(1725,)", "cell-165 labels shape")
        self.assertLine(166, 2, "0.830725", "cell-166 accuracy")
        self.assertLine(166, 2, "0.876793", "cell-166 f1")
        self.assertLine(166, 2, "бинарный F1", "cell-166 f1 kind")

    def test_chapter3_pipelines_embeddings_bbc_and_imdb(self):
        self.assertLine(175, 7, "0.409184", "cell-175 business")
        self.assertLine(175, 7, "0.407562", "cell-175 education")
        self.assertLine(177, 5, "max_length=30", "cell-177 max_length")
        self.assertLine(177, 5, "num_return_sequences=2", "cell-177 sequences")
        self.assertLine(177, 5, "разные", "cell-177 sampling")
        self.assertLine(180, 5, "mathematical", "cell-180 first mask")
        self.assertLine(180, 5, "reinforcement", "cell-180 second mask")
        self.assertLine(180, 5, "<mask>", "cell-180 other mask unchanged")
        self.assertLine(183, 4, "MSU", "cell-183 org")
        self.assertLine(183, 4, "11:20", "cell-183 span")
        self.assertLine(186, 7, "MSU.AI in Moscow", "cell-186 answer")
        self.assertLine(186, 7, "0.466901", "cell-186 score")
        self.assertLine(200, 14, "[1, 312]", "cell-200 cls")
        self.assertLine(200, 15, "normalize", "cell-200 normalize")
        self.assertLine(200, 16, "(312,)", "cell-200 numpy")
        self.assertLine(201, 1, "(312,)", "cell-201 shape")
        self.assertLine(204, 9, "(3, 312)", "cell-204 shape")
        self.assertLine(208, 1, "NEGATIVE", "cell-208 sentiment")
        self.assertLine(213, 3, "44100", "cell-213 sampling mismatch")
        self.assertLine(213, 3, "16000", "cell-213 audio rate")
        self.assertLine(215, 7, "0.767640", "cell-215 dog")
        self.assertLine(221, 19, "split(\"/\")", "cell-221 label")
        self.assertLine(221, 26, "title", "cell-221 title")
        self.assertLine(221, 29, "intext", "cell-221 text")
        self.assertLine(222, 8, "axis=1", "cell-222 filter axis")
        self.assertLine(222, 9, "зависят от случайной выборки", "cell-222 sample varies")
        self.assertLine(222, 9, "business", "cell-222 business run")
        self.assertLine(222, 9, "Предупреждение Colab", "cell-222 warning caveat")
        self.assertNotIn("все они из категории", " ".join(self.texts_for_line(222, 8)), "cell-222 no fixed category")
        self.assertLine(224, 4, "business", "cell-224 classes")
        self.assertLine(224, 4, "tech", "cell-224 classes")
        self.assertLine(226, 4, "tech→4", "cell-226 label mapping")
        self.assertLine(226, 5, "business", "cell-226 business run")
        self.assertLine(226, 5, "tech→4", "cell-226 head mapping")
        self.assertLine(228, 6, "model_max_length=312", "cell-228 max len")
        self.assertLine(228, 6, "не размерность", "cell-228 caveat")
        self.assertLine(230, 1, "2225", "cell-230 rows")
        self.assertLine(232, 1, "1112", "cell-232 half sample")
        self.assertLine(232, 1, "невоспроизводима", "cell-232 no seed")
        self.assertLine(234, 1, "890", "cell-234 train rows")
        self.assertLine(234, 2, "222", "cell-234 val rows")
        self.assertLine(235, 2, "padding=True", "cell-235 padding")
        self.assertLine(235, 5, "padding=True", "cell-235 val padding")
        self.assertLine(236, 4, "emb_dim", "cell-236 comment")
        self.assertLine(236, 8, "[890, 128]", "cell-236 cls train")
        self.assertLine(236, 9, "[222, 128]", "cell-236 cls val")
        self.assertLine(237, 7, "890", "cell-237 shapes")
        self.assertLine(237, 7, "222", "cell-237 shapes")
        self.assertLine(239, 3, "0.95", "cell-239 accuracy")
        self.assertLine(239, 3, "222", "cell-239 support")
        self.assertLine(239, 3, "том же порядке", "cell-239 values order")
        self.assertLine(239, 3, "выравнивания по индексам нет", "cell-239 values no alignment")
        self.assertNotIn("выровнять", " ".join(self.texts_for_line(239, 2)), "cell-239 no alignment claim")
        self.assertLine(239, 3, "49, 46, 40, 53, 34", "cell-239 public support")
        self.assertLine(239, 3, "0.93, 0.97, 0.89, 0.98, 0.96", "cell-239 public F1")
        self.assertLine(239, 3, "двух доступных выводах", "cell-239 two runs")
        self.assertLine(242, 1, "0.22", "cell-242 dummy accuracy")
        self.assertLine(242, 1, "0.18", "cell-242 dummy accuracy second run")
        self.assertLine(242, 1, "двух доступных выводах", "cell-242 two runs")
        self.assertLine(246, 1, "25000", "cell-246 train")
        self.assertLine(246, 1, "50000", "cell-246 unsupervised")
        self.assertLine(253, 1, "label", "cell-253 column name")
        self.assertLine(253, 1, "DataCollatorWithPadding", "cell-253 collator")
        self.assertLine(253, 1, "переименовывает `label` в `labels`", "cell-253 collator rename")
        self.assertLine(253, 1, "не мешает обучению", "cell-253 not impossible")
        self.assertNotIn("не смогло бы", " ".join(self.texts_for_line(253, 0)), "cell-253 no impossible claim")
        self.assertLine(255, 3, "переименовывает `label` в `labels`", "cell-255 collator rename")
        self.assertLine(255, 3, "Trainer", "cell-255 Trainer labels")
        self.assertLine(258, 6, "axis=1", "cell-258 argmax")
        self.assertLine(260, 7, "6 слоёв", "cell-260 layers")
        self.assertLine(260, 7, "768", "cell-260 hidden")
        self.assertLine(262, 6, "2e-5", "cell-262 lr")
        self.assertLine(262, 13, "save_strategy", "cell-262 best model")
        self.assertLine(262, 22, "test", "cell-262 test as eval")
        self.assertLine(262, 24, "переименовывает", "cell-262 collator rename")
        self.assertLine(262, 26, "label", "cell-262 label column note")
        self.assertLine(262, 26, "DataCollatorWithPadding", "cell-262 collator name")
        self.assertLine(262, 26, "не блокирует", "cell-262 training not blocked")
        self.assertLine(262, 26, "закомментирована", "cell-262 no training")
        self.assertNotIn("не получил бы", " ".join(self.texts_for_line(262, 25)), "cell-262 no missing labels claim")

    def test_chapter4_generation_finetune_and_bertscore(self):
        self.assertLine(284, 3, "do_sample=False", "cell-284 greedy")
        self.assertLine(284, 3, "max_length=20", "cell-284 max_length")
        self.assertLine(284, 5, "2+2=4", "cell-284 output")
        self.assertLine(295, 3, "num_beams=5", "cell-295 beams")
        self.assertLine(303, 6, "не меньше 0.8", "cell-303 top_p correct")
        self.assertLine(303, 6, "неточность", "cell-303 markdown caveat")
        self.assertLine(306, 10, "rugpt3small", "cell-306 small model")
        self.assertLine(310, 1, "Дым табачный", "cell-310 first line")
        self.assertLine(310, 19, "иссеча́сь", "cell-310 accented line")
        self.assertLine(310, 66, "шаг", "cell-310 closing quotes")
        self.assertLine(313, 7, "truncation=False", "cell-313 truncation")
        self.assertLine(313, 7, "не соответствует", "cell-313 crop caveat")
        self.assertLine(313, 11, "0/1", "cell-313 local progress")
        self.assertLine(313, 11, "0/66", "cell-313 public progress")
        self.assertLine(313, 12, "0/66", "cell-313 map progress")
        self.assertNotIn("один пример — весь текст", " ".join(self.texts_for_line(313, 10)), "cell-313 no fixed split count")
        self.assertLine(313, 15, "mlm=False", "cell-313 causal LM")
        self.assertLine(315, 6, "200", "cell-315 epochs")
        self.assertLine(315, 9, "None", "cell-315 warmup inactive")
        self.assertLine(315, 10, "один пример", "cell-315 accumulation caveat")
        self.assertLine(315, 21, "1e-5", "cell-315 lr")
        self.assertLine(315, 22, "None", "cell-315 no scheduler")
        self.assertLine(316, 1, "global_step=200", "cell-316 steps")
        self.assertLine(316, 1, "0.044671", "cell-316 loss")
        self.assertLine(316, 1, "epoch=178.0", "cell-316 second-run epoch")
        self.assertLine(316, 1, "0.618815", "cell-316 second-run loss")
        self.assertLine(316, 1, "не номер эпохи", "cell-316 step vs epoch")
        self.assertLine(318, 9, "num_beams=3", "cell-318 beams")
        self.assertLine(318, 10, "1.9", "cell-318 temperature")
        self.assertLine(318, 11, "не меньше 0.9", "cell-318 top_p")
        self.assertLine(318, 13, "512", "cell-318 pad id")
        self.assertLine(318, 18, "зависит от запуска", "cell-318 generated text varies")
        self.assertNotIn("Нейронная сеть может быть", " ".join(self.texts_for_line(318, 17)), "cell-318 no fixed generated text")
        self.assertLine(363, 12, "distilbert-base-uncased", "cell-363 model")
        self.assertLine(363, 3, "BERTScore", "cell-363 load")
        self.assertLine(364, 1, "0.6674250", "cell-364 precision")
        self.assertLine(364, 1, "0.6521937", "cell-364 recall")
        self.assertLine(364, 1, "0.6597214", "cell-364 f1")
        self.assertLine(364, 1, "L5", "cell-364 layer")
        self.assertLine(364, 1, "сходства", "cell-364 similarity not error")

    def test_chapter5_vit_deit_cifar_and_lightning(self):
        self.assertLine(383, 5, "vit_small_patch16_384", "cell-383 model name")
        self.assertLine(383, 5, "576", "cell-383 patches")
        self.assertLine(383, 5, "577", "cell-383 tokens with cls")
        self.assertLine(383, 8, "eval()", "cell-383 eval")
        self.assertLine(386, 10, "1000", "cell-386 classes")
        self.assertLine(386, 14, "tench", "cell-386 first class")
        self.assertLine(386, 14, "ostrich", "cell-386 tenth class")
        self.assertLine(389, 8, "384", "cell-389 resize")
        self.assertLine(389, 15, "[3, 384, 384]", "cell-389 shape")
        self.assertLine(389, 15, "не добавлена", "cell-389 comment mismatch")
        self.assertLine(389, 19, "[1, 1000]", "cell-389 logits")
        self.assertLine(391, 7, "337 beaver", "cell-391 beaver")
        self.assertLine(391, 7, "338 guinea_pig", "cell-391 guinea pig")
        self.assertLine(391, 7, "336 marmot", "cell-391 marmot")
        self.assertLine(391, 7, "нет", "cell-391 capybara absent")
        self.assertLine(401, 1, "deit_base_patch16_384.fb_in1k", "cell-401 model")
        self.assertLine(401, 1, "347M", "cell-401 weights size")
        self.assertLine(405, 19, "224", "cell-405 display resize")
        self.assertLine(405, 19, "384×384", "cell-405 model input")
        self.assertLine(407, 2, "num_classes=10", "cell-407 classes")
        self.assertLine(407, 3, "7690", "cell-407 head params")
        self.assertLine(409, 7, "4000", "cell-409 train split")
        self.assertLine(409, 7, "1000", "cell-409 val split")
        self.assertLine(409, 7, "45 000", "cell-409 discarded")
        self.assertLine(409, 8, "125", "cell-409 train batches")
        self.assertLine(409, 9, "32", "cell-409 val batches")
        self.assertLine(409, 12, "313", "cell-409 test batches")
        self.assertLine(412, 24, "average=\"macro\"", "cell-412 metric default")
        self.assertLine(412, 24, "macro recall", "cell-412 metric meaning")
        self.assertLine(412, 24, "top_k=1", "cell-412 top_k")
        self.assertLine(412, 24, "несбалансированном", "cell-412 balance caveat")
        self.assertLine(412, 39, "macro recall", "cell-412 train update")
        self.assertLine(412, 47, "macro recall", "cell-412 val update")
        self.assertLine(412, 52, "macro recall", "cell-412 test update")
        self.assertLine(412, 54, "on_train_epoch_end", "cell-412 hook name")
        self.assertLine(412, 54, "не вызывает", "cell-412 hook not called")
        self.assertLine(412, 54, "macro recall", "cell-412 train metric meaning")
        self.assertLine(412, 56, "невызываемого", "cell-412 log not called")
        self.assertLine(412, 61, "MulticlassAccuracy/val", "cell-412 val metric")
        self.assertLine(412, 61, "macro recall", "cell-412 val metric meaning")
        self.assertLine(412, 66, "MulticlassAccuracy/test", "cell-412 test metric")
        self.assertLine(412, 66, "macro recall", "cell-412 test metric meaning")
        self.assertLine(414, 8, "MulticlassAccuracy/val", "cell-414 monitor")
        self.assertLine(414, 8, "macro recall", "cell-414 monitor meaning")
        self.assertLine(414, 8, "mode=\"max\"", "cell-414 mode")
        self.assertLine(414, 13, "max_epochs=1", "cell-414 epochs")
        self.assertLine(414, 15, "num_sanity_val_steps=0", "cell-414 sanity")
        self.assertLine(414, 23, "model.head.parameters()", "cell-414 head only")
        self.assertLine(414, 23, "7690", "cell-414 head params")
        self.assertLine(414, 23, "86.1M", "cell-414 trainable summary")
        self.assertLine(414, 26, "86.1M", "cell-414 fit output")
        self.assertLine(416, 1, "ckpt_path=\"best\"", "cell-416 checkpoint")
        self.assertLine(416, 1, "macro recall", "cell-416 macro recall")
        self.assertLine(416, 1, "сбалансирован", "cell-416 balanced test")
        self.assertLine(416, 1, "1000 изображений на класс", "cell-416 class balance")
        self.assertLine(416, 1, "0.7562999725341797", "cell-416 test macro recall")
        self.assertLine(416, 1, "75,63", "cell-416 percent")
        self.assertLine(416, 1, "0.776199996471405", "cell-416 test macro recall second run")
        self.assertLine(416, 1, "77,62", "cell-416 second-run percent")
        self.assertLine(416, 1, "двух доступных выводах", "cell-416 two runs")

    def test_shared_call_and_keyword_hints_are_lecture_specific(self):
        calls = l10_explanations.CALLS
        keywords = l10_explanations.KEYWORDS
        self.assertIn("позициям источника", calls["softmax"])
        self.assertIn("не меньше `p`", keywords["top_p"])
        self.assertIn("неточна", keywords["top_p"])
        self.assertIn("по умолчанию 8", keywords["per_device_train_batch_size"])
        self.assertIn("2e-5", keywords["learning_rate"])
        self.assertNotIn("бустинга", keywords["learning_rate"])
        self.assertIn("не размерность", keywords["model_max_length"])
        self.assertIn("80", keywords["max_epochs"])
        self.assertIn("1", keywords["max_epochs"])
        self.assertIn("eval()", calls["no_grad"])
        self.assertIn("44100", keywords["rate"])
        self.assertIn("torch.hub", keywords["pretrained"])
        self.assertIn("timm", keywords["pretrained"])
        self.assertIn("ось", keywords["axis"])
        self.assertIn("столбцы", keywords["axis"])
        self.assertIn("L2", keywords["weight_decay"])
        self.assertIn("0.01", keywords["weight_decay"])
        self.assertIn("планировщик", keywords["warmup_steps"])
        self.assertIn("None", keywords["warmup_steps"])
        self.assertIn("один пример", keywords["gradient_accumulation_steps"])
        self.assertIn("тестирование", calls["test"])
        self.assertIn("чекпоинт", keywords["ckpt_path"])
        self.assertIn("конфигурации", calls["from_config"])
        self.assertIn("L2", calls["normalize"])
        self.assertIn("Nucleus", keywords["top_p"])
        self.assertIn("замороженным", calls["parameters"])
        self.assertIn("requires_grad=False", calls["parameters"])
        self.assertIn("label", calls["DataCollatorWithPadding"])
        self.assertIn("labels", calls["DataCollatorWithPadding"])
        self.assertIn("average=\"macro\"", calls["MulticlassAccuracy"])
        self.assertIn("macro recall", calls["MulticlassAccuracy"])
        self.assertIn("ограничивает unpickler", keywords["weights_only"])
        self.assertIn("не является безусловной гарантией", keywords["weights_only"])
        self.assertIn("macro recall", keywords["monitor"])
        self.assertIn("on_train_epoch_end", self.texts_for_line(412, 53)[0])

    def test_l10_is_registered_as_live_lecture(self):
        self.assertEqual(l10_explanations.INDEX, 9)
        self.assertEqual(set(live.LECTURES), set(range(15)))

    def test_course_explanations_route_and_previous_lectures_regression(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(9)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 128)
        self.assertEqual(set(result["explanations"]), set(self.sources))
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        self.assertEqual(len(module.course_explanations(5)["explanations"]), 149)
        self.assertEqual(len(module.course_explanations(6)["explanations"]), 95)
        self.assertEqual(len(module.course_explanations(7)["explanations"]), 60)
        self.assertEqual(len(module.course_explanations(8)["explanations"]), 111)
        for index in (1, 2, 15):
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
            self.assertEqual(sum(map(len, l09_explanations.explanations().values())), 811)
        self.assertIn("Повторяет тело", explain_cell("while x < 3:\n    x += 1", {})[0]["summary"])
        self.assertIn("прерывает", explain_cell("for x in range(3):\n    break", {})[1]["summary"].lower())


if __name__ == "__main__":
    unittest.main()
