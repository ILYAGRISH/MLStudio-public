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
    live,
)
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L08ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l08_explanations.sources()
            cls.explanations = l08_explanations.explanations()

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
        self.assertEqual(len(self.sources), 60)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[7]["chapters"]
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(7))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [0, 5, 3, 2, 3, 0, 2, 3, 0, 1, 1, 0, 0, 12, 24, 4])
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
        self.assertEqual(meaningful, 371)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 336)

    def test_every_curated_hint_is_bound(self):
        self.assertEqual(set(l08_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l08_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 366)
        for cell, curated in l08_explanations.EXPLANATIONS.items():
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
        # Каждая содержательная строка получает именно свою подсказку, а не более короткий префикс.
        for cell, curated in l08_explanations.EXPLANATIONS.items():
            for i, line in enumerate(self.sources[cell].splitlines()):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                texts = self.texts_for_line(cell, i)
                self.assertIn(hint, texts, f"cell-{cell}, строка {i + 1}")

    def test_original_code_text_is_preserved(self):
        self.assertIn("print(\"Memory reqired for %s: %.2f kb\"", self.sources[52])
        self.assertIn("print(\"Convolution size: %ix%i\" % (conv_size, conv_size))", self.sources[52])
        self.assertIn("titles.reverse()", self.sources[33])
        self.assertIn("name = path.split(\"_\")[2]  # Class name", self.sources[13])
        self.assertIn("id = path.split(\"_\")[0][7:]  # WorldNet based ID", self.sources[13])
        self.assertIn("## Custom SE block", self.sources[175])
        self.assertIn("weights=None", self.sources[43])
        self.assertIn("# Change on True if you want to use VGG to predict something", self.sources[43])
        self.assertIn("%%time", self.sources[237])
        self.assertIn("!pip install -q timm", self.sources[244])
        self.assertIn("print(f\"Normal convolution take  {tm} sec.\")", self.sources[135])
        self.assertIn("# Freeze model parameters", self.sources[236])
        self.assertIn("param.requires_grad = True", self.sources[236])
        self.assertIn("from copy import deepcopy", self.sources[261])
        self.assertIn("return x * y.expand_as(x)", self.sources[175])

    def test_imagenet_dataset_and_visualization(self):
        self.assertText(self.explanations[9][0], "PyTorch", "cell-9 imports")
        cell9 = {g["start"]: g for g in self.explanations[9]}
        self.assertText(cell9[5], "42", "cell-9 manual_seed")
        self.assertText(cell9[10], "cuda", "cell-9 device")
        self.assertText(cell9[10], "cpu", "cell-9 device")
        cell10 = {g["start"]: g for g in self.explanations[10]}
        self.assertText(cell10[2], "оболочки", "cell-10 wget json")
        self.assertText(cell10[2], "imagenet_class_index.json", "cell-10 wget json")
        self.assertText(cell10[5], "imagen.zip", "cell-10 wget zip")
        self.assertText(cell10[6], "unzip", "cell-10 unzip")
        cell12 = {g["start"]: g for g in self.explanations[12]}
        self.assertText(cell12[4], "41", "cell-12 PrettyPrinter")
        self.assertText(cell12[6], "with", "cell-12 json")
        self.assertText(cell12[6], "закрытие", "cell-12 json")
        self.assertText(cell12[7], "JSON", "cell-12 json")
        self.assertText(cell12[7], "imagenet_labels", "cell-12 json")
        self.assertText(cell12[9], "(1000, 2)", "cell-12 classes")
        self.assertText(cell12[9], "[:, 1]", "cell-12 classes")
        self.assertText(cell12[9], "(1000,)", "cell-12 classes")
        self.assertLine(12, 12, "первые 10", "cell-12 pprint")
        self.assertLine(12, 13, "pprint", "cell-12 pprint close")
        cell13 = {g["start"]: g for g in self.explanations[13]}
        self.assertText(cell13[5], "Dataset", "cell-13 class")
        self.assertText(cell13[9], "не используется", "cell-13 num2id")
        self.assertText(cell13[26], "[7:]", "cell-13 id parse")
        self.assertText(cell13[26], "imagen/", "cell-13 id parse")
        self.assertText(cell13[25], "armadillo.jpg", "cell-13 name parse")
        self.assertText(cell13[27], "w_net.get(id, None)", "cell-13 filter")
        self.assertText(cell13[32], "PIL", "cell-13 getitem")
        self.assertText(cell13[32], "лениво", "cell-13 getitem")
        self.assertText(cell13[34], "PIL", "cell-13 getitem return")
        self.assertText(cell13[40], "imagen/*.jpg", "cell-13 init instance")
        cell15 = {g["start"]: g for g in self.explanations[15]}
        self.assertText(cell15[2], "(15, 10)", "cell-15 figsize")
        self.assertText(cell15[5], "2×3", "cell-15 show")
        self.assertText(cell15[6], "num + 1", "cell-15 subplot")
        self.assertText(cell15[14], "36, 42, 48, 54, 60, 66", "cell-15 indices")

    def test_alexnet_transforms_and_top5_quirk(self):
        cell29 = {g["start"]: g for g in self.explanations[29]}
        self.assertText(cell29[2], "AlexNet_Weights", "cell-29 alexnet")
        self.assertText(cell29[2], "1000", "cell-29 alexnet")
        self.assertText(cell29[2], "224", "cell-29 alexnet")
        cell30 = {g["start"]: g for g in self.explanations[30]}
        self.assertText(cell30[3], "61 100 840", "cell-30 summary params")
        self.assertText(cell30[3], "None", "cell-30 summary returns None")
        self.assertText(cell30[3], "ось `-1`", "cell-30 summary batch")
        cell33 = {g["start"]: g for g in self.explanations[33]}
        self.assertLine(33, 7, "uint8", "cell-33 ToImage")
        self.assertLine(33, 8, "scale=True", "cell-33 ToDtype")
        self.assertLine(33, 9, "[0.485, 0.456, 0.406]", "cell-33 Normalize")
        self.assertLine(33, 9, "[0.229, 0.224, 0.225]", "cell-33 Normalize")
        self.assertText(cell33[13], "[3, H, W]", "cell-33 return shape")
        self.assertText(cell33[20], "titles.reverse()", "cell-33 reverse bug")
        self.assertText(cell33[20], "[4, 2, 0, 1, 3]", "cell-33 reverse order")
        self.assertText(cell33[20], "исходный порядок", "cell-33 nums order")
        self.assertText(cell33[20], "по возрастанию", "cell-33 nums ascending")
        self.assertText(cell33[20], "descending=True", "cell-33 proper order")
        self.assertText(cell33[27], "unsqueeze(0)", "cell-33 batching")
        self.assertText(cell33[27], "[1, 1000]", "cell-33 logits")
        self.assertText(cell33[27], "no_grad", "cell-33 no_grad")
        self.assertText(cell33[28], "argsort", "cell-33 argsort")
        self.assertText(cell33[28], "топ-5", "cell-33 top5")
        self.assertText(cell33[28], "возрастающий", "cell-33 top5 order")
        self.assertText(cell33[29], "не используется", "cell-33 unused weights")
        self.assertText(cell33[29], "логиты", "cell-33 raw logits")
        self.assertText(cell33[29], "995–999", "cell-33 weights slice")
        self.assertText(cell33[29], "не пять наибольших", "cell-33 weights slice")
        cell43 = {g["start"]: g for g in self.explanations[43]}
        self.assertText(cell43[2], "weights=None", "cell-43 vgg")
        self.assertText(cell43[2], "устарел", "cell-43 outdated comment")
        self.assertLine(43, 3, "VGG16_Weights.DEFAULT", "cell-43 weights API")
        self.assertText(cell43[5], "1000", "cell-43 output")

    def test_vgg_kernel_memory_and_gap_shapes(self):
        cell52 = {g["start"]: g for g in self.explanations[52]}
        self.assertText(cell52[5], "(64, 3, k, k)", "cell-52 weight shape")
        self.assertText(cell52[5], "H - k + 2 + 1", "cell-52 output formula")
        self.assertText(cell52[5], "padding=1", "cell-52 padding")
        self.assertText(cell52[8], "90.75", "cell-52 memory")
        self.assertText(cell52[8], "0.25", "cell-52 bias memory")
        self.assertText(cell52[8], "КиБ", "cell-52 units")
        self.assertText(cell52[8], "1024", "cell-52 units")
        self.assertText(cell52[8], "kb", "cell-52 label")
        self.assertText(cell52[8], "float32", "cell-52 float32")
        self.assertText(cell52[8], "reqired", "cell-52 typo")
        cell72 = {g["start"]: g for g in self.explanations[72]}
        self.assertText(cell72[3], "init_weights=True", "cell-72 init_weights")
        self.assertText(cell72[3], "aux_logits", "cell-72 aux logits")
        cell86 = {g["start"]: g for g in self.explanations[86]}
        self.assertText(cell86[0], "AdaptiveAvgPool2d", "cell-86 gap")
        self.assertText(cell86[2], "[1, 3, 1, 1]", "cell-86 shape raw")
        self.assertText(cell86[4], "[1, 3]", "cell-86 flatten shape")
        self.assertText(cell86[4], "start_dim=1", "cell-86 flatten dim")
        cell88 = {g["start"]: g for g in self.explanations[88]}
        self.assertText(cell88[23], "5×5", "cell-88 conv1")
        self.assertText(cell88[23], "padding 2", "cell-88 conv1")
        self.assertText(cell88[24], "[N, 16, H/2, W/2]", "cell-88 pool")
        self.assertText(cell88[25], "16→32", "cell-88 conv2")
        self.assertText(cell88[26], "[N, 32, 1, 1]", "cell-88 gap")
        self.assertText(cell88[27], "32→10", "cell-88 fc")
        self.assertText(cell88[35], "[N, 32, H/2, W/2] → [N, 32, 1, 1]", "cell-88 gap shape")
        self.assertText(cell88[36], "[N, 32, 1, 1] → [N, 32]", "cell-88 flatten")
        self.assertText(cell88[44], "[1,16,32,32]", "cell-88 first test")
        self.assertText(cell88[44], "[1,16,16,16]", "cell-88 first test")
        self.assertText(cell88[44], "[1,32,16,16]", "cell-88 first test")
        self.assertText(cell88[50], "независимо от размера изображения", "cell-88 arbitrary")
        self.assertText(cell88[50], "[1, 10]", "cell-88 arbitrary")
        self.assertText(cell88[34], "ошибочно", "cell-88 misplaced comment")

    def test_resnet_and_grouped_convolution(self):
        cell106 = {g["start"]: g for g in self.explanations[106]}
        self.assertText(cell106[4], "inspect.getsource", "cell-106 source")
        self.assertText(cell106[4], "BasicBlock", "cell-106 source")
        self.assertText(cell106[5], "identity", "cell-106 source")
        self.assertText(cell106[5], "downsample", "cell-106 source")
        self.assertText(cell106[5], "out += identity", "cell-106 source")
        cell110 = {g["start"]: g for g in self.explanations[110]}
        self.assertText(cell110[3], "BasicBlock", "cell-110 layer2")
        self.assertText(cell110[3], "stride 2", "cell-110 layer2")
        self.assertText(cell110[3], "56×56", "cell-110 layer2")
        self.assertText(cell110[3], "28×28", "cell-110 layer2")
        cell135 = {g["start"]: g for g in self.explanations[135]}
        self.assertText(cell135[13], "4 719 616", "cell-135 normal params")
        self.assertText(cell135[13], "[8, 1024, 110, 110]", "cell-135 output")
        self.assertText(cell135[19], "74 752", "cell-135 grouped params")
        self.assertText(cell135[19], "64", "cell-135 groups")
        self.assertText(cell135[19], "8 входных", "cell-135 channels per group")
        self.assertText(cell135[19], "16 выходных", "cell-135 channels per group")
        self.assertText(cell135[19], "73 728", "cell-135 weights")
        self.assertText(cell135[7], "torch.cuda.synchronize()", "cell-135 sync")
        self.assertText(cell135[16], "9,28", "cell-135 timing")
        self.assertText(cell135[22], "0,80", "cell-135 timing")
        cell137 = {g["start"]: g for g in self.explanations[137]}
        self.assertText(cell137[3], ".to(device)", "cell-137 gpu")
        self.assertText(cell137[4], "Переносит вход", "cell-137 gpu")
        self.assertText(cell137[12], "0,16", "cell-137 timing")
        self.assertText(cell137[12], "0,85", "cell-137 timing")
        cell143 = {g["start"]: g for g in self.explanations[143]}
        self.assertText(cell143[3], "groups=32", "cell-143 resnext")
        self.assertText(cell143[3], "25 млн", "cell-143 params")

    def test_se_block_efficientnet_and_attention_math(self):
        cell175 = {g["start"]: g for g in self.explanations[175]}
        self.assertText(cell175[8], "[B, C, 1, 1]", "cell-175 squeeze")
        self.assertLine(175, 10, "C → C/r", "cell-175 first linear")
        self.assertLine(175, 10, "256 → 16", "cell-175 first linear")
        self.assertLine(175, 12, "16 → 256", "cell-175 second linear")
        self.assertLine(175, 12, "8192", "cell-175 params")
        self.assertLine(175, 13, "Sigmoid", "cell-175 sigmoid")
        self.assertLine(175, 13, "(0, 1)", "cell-175 sigmoid")
        self.assertText(cell175[21], "expand_as", "cell-175 expand")
        self.assertText(cell175[27], "160 148,625", "cell-175 sum")
        self.assertText(cell175[29], "80 143,5", "cell-175 sum after")
        self.assertText(cell175[29], "около 0,5", "cell-175 initialization")
        cell187 = {g["start"]: g for g in self.explanations[187]}
        self.assertText(cell187[3], "weights=None", "cell-187 efficientnet_b0")
        self.assertText(cell187[3], "EfficientNet_B0_Weights.DEFAULT", "cell-187 pretrained")
        cell300 = {g["start"]: g for g in self.explanations[300]}
        self.assertText(cell300[2], "класса 3", "cell-300 logits")
        self.assertText(cell300[5], "не вероятности", "cell-300 bar")
        cell303 = {g["start"]: g for g in self.explanations[303]}
        self.assertText(cell303[3], "dim=0", "cell-303 softmax")
        self.assertText(cell303[3], "exp(z_i)", "cell-303 softmax formula")
        self.assertText(cell303[3], "0,830", "cell-303 probability")
        self.assertText(cell303[3], "0,112", "cell-303 probability")
        self.assertText(cell303[3], "dim=1", "cell-303 batch dim")
        cell305 = {g["start"]: g for g in self.explanations[305]}
        self.assertText(cell305[0], "несколько", "cell-305 tie")
        self.assertText(cell305[0], "argmax", "cell-305 argmax")
        self.assertText(cell305[1], "int32", "cell-305 dtype")
        self.assertText(cell305[1], "0,112", "cell-305 soft info")
        cell306 = {g["start"]: g for g in self.explanations[306]}
        self.assertText(cell306[2], "sharey=False", "cell-306 sharey")
        self.assertText(cell306[2], "своя", "cell-306 scale")
        self.assertText(cell306[12], "Logits", "cell-306 titles")
        self.assertText(cell306[13], "Probs", "cell-306 titles")
        self.assertText(cell306[14], "Label", "cell-306 titles")

    def test_transfer_learning_dataset_training_and_accuracy(self):
        cell216 = {g["start"]: g for g in self.explanations[216]}
        self.assertText(cell216[2], "requires_grad = False", "cell-216 freeze")
        cell221 = {g["start"]: g for g in self.explanations[221]}
        self.assertText(cell221[2], "40 970", "cell-221 head params")
        self.assertText(cell221[2], "requires_grad=True", "cell-221 new head")
        cell223 = {g["start"]: g for g in self.explanations[223]}
        self.assertText(cell223[1], "classifier.6", "cell-223 trainable flags")
        cell228 = {g["start"]: g for g in self.explanations[228]}
        self.assertLine(228, 8, "Resize(224)", "cell-228 transform")
        self.assertLine(228, 8, "антиалиасингом", "cell-228 resize")
        self.assertText(cell228[11], "train=False", "cell-228 cifar test split")
        self.assertText(cell228[11], "10 000", "cell-228 cifar test split")
        self.assertText(cell228[12], "512", "cell-228 split")
        self.assertText(cell228[12], "128", "cell-228 split")
        self.assertText(cell228[12], "9360", "cell-228 split")
        self.assertText(cell228[13], "4 батча", "cell-228 loader")
        self.assertText(cell228[13], "drop_last=True", "cell-228 loader")
        cell230 = {g["start"]: g for g in self.explanations[230]}
        self.assertText(cell230[6], "CrossEntropyLoss", "cell-230 criterion")
        self.assertText(cell230[8], "SGD", "cell-230 optimizer")
        self.assertText(cell230[8], "momentum=0.9", "cell-230 optimizer")
        self.assertText(cell230[8], "замороженные", "cell-230 frozen params")
        self.assertText(cell230[10], "4", "cell-230 batches")
        self.assertText(cell230[12], "train()", "cell-230 train mode")
        self.assertText(cell230[12], "Dropout", "cell-230 train mode")
        self.assertText(cell230[12], "classifier[0]", "cell-230 dropout location")
        self.assertText(cell230[12], "classifier[3]", "cell-230 dropout location")
        self.assertText(cell230[12], "нет BatchNorm", "cell-230 no batchnorm")
        self.assertText(cell230[12], "features", "cell-230 features deterministic")
        self.assertText(cell230[12], "батч 128", "cell-230 batch size")
        self.assertText(cell230[16], "последнего батча", "cell-230 loss print")
        self.assertText(cell230[16], "не среднее", "cell-230 loss print")
        self.assertText(self.explanations[231][0], "5 эпох", "cell-231 train")
        self.assertText(self.explanations[231][0], "20 шагов", "cell-231 train")
        cell236 = {g["start"]: g for g in self.explanations[236]}
        self.assertText(cell236[1], "вводит в заблуждение", "cell-236 comment")
        self.assertText(cell236[2], "requires_grad = True", "cell-236 unfreeze")
        self.assertText(cell236[2], "тонко настраивать", "cell-236 unfreeze")
        cell237 = {g["start"]: g for g in self.explanations[237]}
        self.assertText(cell237[0], "IPython", "cell-237 time magic")
        self.assertText(cell237[0], "первой строкой", "cell-237 time magic")
        self.assertText(cell237[1], "1e-5", "cell-237 lr")
        self.assertText(cell237[1], "12 шагов", "cell-237 steps")
        self.assertText(cell237[1], "128", "cell-237 batch")
        self.assertText(cell237[1], "train()", "cell-237 mode")
        self.assertText(cell237[1], "classifier[0]", "cell-237 dropout")
        self.assertText(cell237[1], "BatchNorm", "cell-237 no batchnorm")
        cell239 = {g["start"]: g for g in self.explanations[239]}
        self.assertText(cell239[0], "4 батча", "cell-239 loader")
        self.assertText(cell239[4], "eval()", "cell-239 missing eval")
        self.assertText(cell239[4], "Dropout", "cell-239 missing eval")
        self.assertText(cell239[4], "classifier[0]", "cell-239 dropout location")
        self.assertText(cell239[4], "BatchNorm", "cell-239 no batchnorm")
        self.assertText(cell239[4], "32", "cell-239 batch size")
        self.assertText(cell239[6], "dim=1", "cell-239 argmax")
        self.assertText(cell239[7], "detach().cpu().numpy()", "cell-239 prediction")
        cell240 = {g["start"]: g for g in self.explanations[240]}
        self.assertText(cell240[4], "(4, 32)", "cell-240 stack")
        self.assertText(cell240[4], "128", "cell-240 stack")
        self.assertText(cell240[7], "micro", "cell-240 accuracy")
        self.assertText(cell240[7], "macro", "cell-240 accuracy")
        self.assertText(cell240[7], "128", "cell-240 accuracy")
        self.assertText(cell240[8], "0.59", "cell-240 accuracy output")
        self.assertText(cell240[8], "59%", "cell-240 accuracy output")
        self.assertText(cell240[8], "classifier[0]", "cell-240 mode")
        self.assertText(cell240[8], "BatchNorm", "cell-240 no batchnorm")

    def test_timm_models_heads_and_feature_extraction(self):
        cell244 = {g["start"]: g for g in self.explanations[244]}
        self.assertText(cell244[0], "оболочки", "cell-244 pip")
        self.assertText(cell244[0], "timm", "cell-244 pip")
        cell245 = {g["start"]: g for g in self.explanations[245]}
        self.assertText(cell245[5], "42", "cell-245 seed")
        cell247 = {g["start"]: g for g in self.explanations[247]}
        self.assertText(cell247[2], "1200", "cell-247 list_models")
        cell249 = {g["start"]: g for g in self.explanations[249]}
        self.assertText(cell249[0], "20", "cell-249 filter")
        self.assertText(cell249[0], "efficientnet_lite0.ra_in1k", "cell-249 filter")
        cell252 = {g["start"]: g for g in self.explanations[252]}
        self.assertText(cell252[3], "1000", "cell-252 pretrained")
        self.assertText(cell252[3], "EfficientNet-Lite0", "cell-252 model")
        self.assertText(cell252[4], "переменные", "cell-252 clear_output")
        cell254 = {g["start"]: g for g in self.explanations[254]}
        self.assertText(cell254[0], "num_classes=10", "cell-254 head")
        self.assertText(cell254[0], "случайно", "cell-254 new head")
        self.assertText(cell254[1], "1280", "cell-254 classifier")
        self.assertText(cell254[1], "10", "cell-254 classifier")
        cell256 = {g["start"]: g for g in self.explanations[256]}
        self.assertText(cell256[2], "1280", "cell-256 manual head")
        self.assertText(cell256[2], "10", "cell-256 manual head")
        cell258 = {g["start"]: g for g in self.explanations[258]}
        self.assertText(cell258[0], "named_children", "cell-258 children")
        self.assertText(cell258[2], "conv_head", "cell-258 keys")
        self.assertText(cell258[2], "classifier", "cell-258 keys")
        cell259 = {g["start"]: g for g in self.explanations[259]}
        self.assertText(cell259[0], "1×1", "cell-259 conv_head")
        self.assertText(cell259[0], "320", "cell-259 conv_head")
        self.assertText(cell259[0], "1280", "cell-259 conv_head")
        cell261 = {g["start"]: g for g in self.explanations[261]}
        self.assertText(cell261[2], "deepcopy", "cell-261 copy")
        self.assertText(cell261[2], "не изменит", "cell-261 copy")
        for needle, label in [("3 686 400", "weights"), ("409 600", "weights"), ("7×7", "spatial"), ("5×5", "spatial")]:
            self.assertLine(261, 4, needle, f"cell-261 {label}")
        cell266 = {g["start"]: g for g in self.explanations[266]}
        self.assertText(cell266[1], "train()", "cell-266 model mode")
        self.assertText(cell266[2], "[1, 10]", "cell-266 output")
        self.assertText(cell266[2], "не означает", "cell-266 output shape caveat")
        cell268 = {g["start"]: g for g in self.explanations[268]}
        self.assertText(cell268[0], "1280", "cell-268 in_features")
        self.assertText(cell268[1], "1280", "cell-268 in_features")
        cell270 = {g["start"]: g for g in self.explanations[270]}
        for line, needle, label in [
            (1, "655 360", "first linear"),
            (3, "BatchNorm1d", "batchnorm"),
            (4, "0.4", "dropout"),
            (4, "1/0.6", "dropout"),
            (5, "5120", "last linear"),
            (5, "bias=False", "last linear"),
        ]:
            self.assertLine(270, line, needle, f"cell-270 {label}")
        cell273 = {g["start"]: g for g in self.explanations[273]}
        self.assertLine(273, 1, "in_chans=8", "cell-273 in_chans")
        self.assertLine(273, 1, "ceil(8/3) = 3", "cell-273 in_chans repeat")
        self.assertLine(273, 1, "repeat(1, 3, 1, 1)", "cell-273 in_chans repeat")
        self.assertLine(273, 1, "[:, :8]", "cell-273 in_chans crop")
        self.assertLine(273, 1, "3/8", "cell-273 in_chans scale")
        self.assertLine(273, 1, "усреднения «остатка» нет", "cell-273 no averaging")
        self.assertText(cell273[4], "[1, 10]", "cell-273 output")
        cell278 = {g["start"]: g for g in self.explanations[278]}
        self.assertText(cell278[2], "[0]", "cell-278 graph names")
        self.assertText(cell278[2], "train", "cell-278 graph names")
        cell280 = {g["start"]: g for g in self.explanations[280]}
        self.assertText(cell280[2], "classifier.0", "cell-280 return_nodes")
        self.assertText(cell280[2], "1280→512", "cell-280 return_nodes")
        self.assertText(cell280[3], "return_nodes", "cell-280 extractor")
        cell281 = {g["start"]: g for g in self.explanations[281]}
        self.assertText(cell281[1], "[1, 512]", "cell-281 feature shape")
        self.assertText(cell281[1], "1280→512", "cell-281 feature shape")
        cell283 = {g["start"]: g for g in self.explanations[283]}
        self.assertText(cell283[0], "features_only=True", "cell-283 features_only")
        cell285 = {g["start"]: g for g in self.explanations[285]}
        self.assertText(cell285[0], "reduction", "cell-285 feature_info")
        self.assertText(cell285[0], "16/24/40/112/320", "cell-285 feature_info")
        cell287 = {g["start"]: g for g in self.explanations[287]}
        self.assertText(cell287[2], "[1, 16, 112, 112]", "cell-287 shapes")
        self.assertText(cell287[2], "[1, 320, 7, 7]", "cell-287 shapes")
        cell289 = {g["start"]: g for g in self.explanations[289]}
        self.assertText(cell289[0], "crop_pct=0.875", "cell-289 cfg")
        self.assertText(cell289[0], "num_classes=1000", "cell-289 cfg")
        self.assertText(cell289[0], "не пересчитывается", "cell-289 cfg caveat")
        cell291 = {g["start"]: g for g in self.explanations[291]}
        self.assertLine(291, 4, "resolve_data_config", "cell-291 resolve")
        self.assertText(cell291[6], "Resize(256", "cell-291 transform")
        self.assertText(cell291[6], "CenterCrop(224, 224)", "cell-291 transform")
        self.assertText(cell291[6], "is_training=False", "cell-291 transform")

    def test_shared_call_and_keyword_hints_are_lecture_specific(self):
        calls = l08_explanations.CALLS
        self.assertIn("groups", calls["Conv2d"])
        self.assertIn("H + 2·padding", calls["Conv2d"])
        self.assertIn("groups=C", calls["Conv2d"])
        self.assertIn("weights=None", calls["alexnet"])
        self.assertIn("VGG16_Weights.DEFAULT", calls["vgg16"])
        self.assertIn("init_weights", calls["googlenet"])
        self.assertIn("in_chans", calls["create_model"])
        self.assertIn("ceil(in_chans/3)", calls["create_model"])
        self.assertIn("3/8", calls["create_model"])
        self.assertIn("features_only=True", calls["create_model"])
        self.assertIn("dim=0", calls["softmax"])
        self.assertIn("dim=1", calls["softmax"])
        self.assertIn("p_i = exp(z_i) / Σ_j exp(z_j)", calls["softmax"])
        self.assertIn("micro", calls["accuracy_score"])
        self.assertIn("macro", calls["accuracy_score"])
        self.assertIn("momentum", calls["SGD"])
        self.assertIn("log-softmax", calls["CrossEntropyLoss"])
        self.assertIn("start_dim=1", calls["Flatten"])
        self.assertIn("p", calls["Dropout"])
        self.assertIn("eval()", calls["Dropout"])
        self.assertIn("output_size=1", calls["AdaptiveAvgPool2d"])
        self.assertIn("return_nodes", calls["create_feature_extractor"])
        keywords = l08_explanations.KEYWORDS
        self.assertIn("groups=64", keywords["groups"])
        self.assertIn("H + 2·padding - k + 1", keywords["padding"])
        self.assertIn("7×7 → 5×5", keywords["kernel_size"])
        self.assertIn("in_chans=8", keywords["in_chans"])
        self.assertIn("ceil(8/3) = 3", keywords["in_chans"])
        self.assertIn("3/8", keywords["in_chans"])
        self.assertIn("усреднения остатка нет", keywords["in_chans"])
        self.assertIn("features_only=True", keywords["features_only"])
        self.assertIn("train=False", keywords["train"])
        self.assertIn("10 000", keywords["train"])
        self.assertIn("неполный последний батч", keywords["drop_last"])
        self.assertIn("1e-5", keywords["lr"])
        self.assertIn("0.9", keywords["momentum"])
        self.assertIn("sharey=False", keywords["sharey"])
        self.assertIn("dim=1", keywords["dim"])
        self.assertIn("`weights=True` не используется", keywords["weights"])

    def test_l08_is_registered_as_live_lecture(self):
        self.assertEqual(l08_explanations.INDEX, 7)
        self.assertEqual(set(live.LECTURES), set(range(15)))

    def test_course_explanations_route_and_previous_lectures_regression(self):
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(7)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 60)
        self.assertEqual(set(result["explanations"]), set(self.sources))
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        self.assertEqual(len(module.course_explanations(5)["explanations"]), 149)
        self.assertEqual(len(module.course_explanations(6)["explanations"]), 95)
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


if __name__ == "__main__":
    unittest.main()
