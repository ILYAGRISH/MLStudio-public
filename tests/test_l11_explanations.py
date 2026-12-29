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
    live,
)
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L11ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l11_explanations.sources()
            cls.explanations = l11_explanations.explanations()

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
        self.assertEqual(len(self.sources), 141)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[10]["chapters"]
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(10))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [16, 50, 34, 15, 0, 26])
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
        self.assertEqual(meaningful, 836)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 725)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l11_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l11_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 821)
        tree = ast.parse(Path(l11_explanations.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "EXPLANATIONS":
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в EXPLANATIONS")
        for cell, curated in l11_explanations.EXPLANATIONS.items():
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
        for cell, curated in l11_explanations.EXPLANATIONS.items():
            for i, line in enumerate(self.sources[cell].splitlines()):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                texts = self.texts_for_line(cell, i)
                self.assertIn(hint, texts, f"cell-{cell}, строка {i + 1}")

    def test_normalized_keys_are_bound_and_strip_check_fails_only_due_to_comments_or_prefix(self):
        import re

        cells = (16, 42, 72, 128, 268)
        trivial_misses = {}
        for cell in cells:
            lines = self.sources[cell].splitlines()
            curated = l11_explanations.EXPLANATIONS[cell]
            meaningful = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
            trivial_misses[cell] = sum(1 for line in meaningful if line not in curated)
            if cell != 268:
                normalized = [re.sub(r"\s+#.*$", "", line).rstrip() for line in meaningful]
                self.assertEqual(set(normalized), set(curated), f"cell-{cell}: нормализованные ключи")
                self.assertEqual(len(set(normalized)), len(curated), f"cell-{cell}: число ключей")
            else:
                self.assertIn("model = smp.FPN(", curated)
                self.assertNotIn("model = smp.FPN(\"mit_b0\", in_channels=3, classes=10, encoder_depth=5)", curated)
            for i, line in enumerate(lines):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                matches = [prefix for prefix in curated if value.startswith(prefix)]
                self.assertEqual(len(matches), 1, f"cell-{cell}, строка {i + 1}: {matches}")
                key = matches[0]
                normalized = re.sub(r"\s+#.*$", "", value).rstrip()
                if cell == 268:
                    if key == "model = smp.FPN(":
                        self.assertTrue(normalized.startswith(key), f"cell-268: {key!r}")
                    else:
                        self.assertEqual(key, value, f"cell-268, строка {i + 1}: {key!r}")
                else:
                    self.assertEqual(key, normalized, f"cell-{cell}, строка {i + 1}: {key!r}")
                self.assertIn(curated[key], self.texts_for_line(cell, i), f"cell-{cell}, строка {i + 1}")
        self.assertEqual(trivial_misses, {16: 2, 42: 1, 72: 3, 128: 3, 268: 1})

    def test_original_code_text_is_preserved(self):
        self.assertIn('catIds = coco.getCatIds(catNms=["people"])', self.sources[42])
        self.assertIn("print(\"Predictions for all classes \\n\", mask[:5, :5])", self.sources[72])
        self.assertIn("semantic_seg_person_predict = np.zeros(pil_img.size).astype(bool)", self.sources[144])
        self.assertIn("loss = cross_entropy(class_out, mask_class.float().unsqueeze(0))", self.sources[184])
        self.assertIn('print("IoU Loss", iou_loss(out_classes, float_target.unsqueeze(0)))', self.sources[221])
        self.assertIn("print(mask.shape)  # torch.Size([1, 1, 64, 64])", self.sources[268])
        self.assertIn("transform = A.Transpose(p=1)", self.sources[295])
        self.assertIn("resnet_detector.fc = nn.Sequential(", self.sources[318])
        self.assertIn("return", self.sources[461].splitlines()[15])
        self.assertIn("return", self.sources[524].splitlines()[6])
        self.assertIn("plt.imshow(pil_with_bbox[..., ::-1])  # BGR?", self.sources[471])
        self.assertIn("multimask_output=True,", self.sources[529])

    def test_chapter0_coco_ids_masks_and_boxes(self):
        self.assertLine(16, 1, "21", "cell-16 cow id")
        self.assertLine(16, 4, "87", "cell-16 image count")
        self.assertLine(18, 3, "435206", "cell-18 metadata id")
        self.assertLine(29, 5, "0 до 90", "cell-29 id loop")
        self.assertLine(29, 9, "11", "cell-29 missing positions")
        self.assertLine(32, 1, "индекс", "cell-32 list index vs id")
        self.assertLine(32, 1, "не равен", "cell-32 index not id")
        self.assertLine(32, 2, "id=4", "cell-32 fourth element")
        self.assertLine(33, 5, "12", "cell-33 supercategories")
        self.assertLine(39, 6, "20 sheep", "cell-39 dump category name")
        self.assertLine(42, 1, "person", "cell-42 category name quirk")
        self.assertLine(42, 1, "пустым", "cell-42 empty catIds")
        self.assertLine(42, 11, "869", "cell-42 RLE counts")
        self.assertLine(42, 12, "[240, 320]", "cell-42 RLE size")
        self.assertLine(45, 5, "перезаписывается", "cell-45 unused msk")
        self.assertLine(45, 10, "16", "cell-45 16 masks")
        self.assertLine(48, 9, "COCO", "cell-48 bbox format")
        self.assertLine(48, 12, "(x+w, y+h)", "cell-48 rectangle")

    def test_chapter1_semantic_masks_interpolation_and_fcn(self):
        self.assertLine(60, 23, "(240, 320)", "cell-60 mask HxW")
        self.assertLine(60, 27, "iscrowd=0", "cell-60 person filter")
        self.assertLine(60, 29, "логическое ИЛИ", "cell-60 bool union")
        self.assertLine(72, 5, "[1, 32, 32]", "cell-72 mask shape")
        self.assertLine(72, 7, "1×5×32", "cell-72 slice shape")
        self.assertLine(94, 16, "ближайшего соседа", "cell-94 nearest")
        self.assertLine(94, 17, "билинейной", "cell-94 bilinear")
        self.assertLine(102, 10, "align_corners", "cell-102 nearest no align_corners")
        self.assertLine(102, 12, "align_corners=True", "cell-102 bilinear align_corners")
        self.assertLine(102, 17, "0…1", "cell-102 clamp")
        self.assertLine(105, 3, "32×32 → 64×64", "cell-105 upsample")
        self.assertLine(105, 4, "3 → 16", "cell-105 conv channels")
        self.assertLine(105, 11, "dummy_input.shape", "cell-105 debug f-string")
        self.assertLine(112, 17, "return_indices=True", "cell-112 pool indices")
        self.assertLine(112, 36, "60, 80", "cell-112 indexes shape")
        self.assertLine(112, 39, "120,160", "cell-112 unpool half")
        self.assertLine(112, 45, "240, 320", "cell-112 recovered shape")
        self.assertLine(128, 4, "[1,16,8,8]", "cell-128 downsample shape")
        self.assertLine(128, 5, "16", "cell-128 transpose formula")
        self.assertLine(128, 12, "output_size", "cell-128 explicit output_size")
        self.assertLine(138, 4, "21", "cell-138 classes")
        self.assertLine(138, 4, "135", "cell-138 weights size")
        self.assertLine(138, 7, "FCNHead", "cell-138 aux classifier")
        self.assertLine(138, 7, "1024,256", "cell-138 aux channels")
        self.assertLine(140, 1, "21", "cell-140 class count")
        self.assertLine(140, 17, "15", "cell-140 person index")
        self.assertLine(140, 22, "20", "cell-140 tvmonitor index")
        self.assertLine(142, 15, "ImageNet", "cell-142 normalization")
        self.assertLine(142, 24, "[1,21,240,320]", "cell-142 output shape")
        self.assertLine(144, 2, "[1, 21, 240, 320]", "cell-144 out shape")
        self.assertLine(144, 4, "[240,320]", "cell-144 argmax shape")
        self.assertLine(144, 13, "(320, 240)", "cell-144 transposed placeholder")
        self.assertLine(144, 16, "4×5", "cell-144 grid")
        self.assertLine(144, 18, "класс 20", "cell-144 omitted class")
        self.assertLine(146, 2, "15", "cell-146 person class")
        self.assertLine(146, 4, "float32", "cell-146 numpy dtype")

    def test_chapter1_iou_dice_and_losses(self):
        self.assertLine(158, 4, "TP", "cell-158 overlap")
        self.assertLine(158, 5, "TP + FP + FN", "cell-158 union")
        self.assertLine(161, 1, "0.49", "cell-161 IoU value")
        self.assertLine(163, 8, "[tn, fp, fn, tp]", "cell-163 ravel order")
        self.assertLine(163, 15, "TP / (TP + FP + FN)", "cell-163 manual IoU")
        self.assertLine(165, 4, "0.49", "cell-165 jaccard_score")
        self.assertLine(170, 3, "Dice", "cell-170 F1 equals Dice")
        self.assertLine(170, 4, "2·TP", "cell-170 Dice formula")
        self.assertLine(170, 6, "0.66", "cell-170 F1 value")
        self.assertLine(180, 5, "[1,1,64,64]", "cell-180 target shape")
        self.assertLine(180, 7, "0.7941", "cell-180 BCEWithLogits value")
        self.assertLine(182, 1, "сигмоиду", "cell-182 sigmoid probs")
        self.assertLine(182, 7, "0.7941", "cell-182 BCELoss value")
        self.assertLine(184, 2, "C=1", "cell-184 single class")
        self.assertLine(184, 2, "вырожденный", "cell-184 degenerate CE")
        self.assertLine(184, 3, "tensor(-0.)", "cell-184 zero loss")
        self.assertLine(184, 3, "с двумя логитами", "cell-184 two-logit CE alternative")
        self.assertLine(184, 3, "BCEWithLogitsLoss", "cell-184 BCE alternative")
        self.assertLine(186, 1, "tensor([1.])", "cell-186 softmax one class")
        self.assertLine(186, 1, "вырожденность", "cell-186 degenerate note")
        self.assertLine(198, 4, "[1,3,64,64]", "cell-198 logits shape")
        self.assertLine(198, 4, "1.3865", "cell-198 CE value")
        self.assertLine(201, 1, "permute(0,3,1,2)", "cell-201 one-hot permute")
        self.assertLine(201, 3, "[1, 3, 64, 64]", "cell-201 one-hot shape")
        self.assertLine(205, 5, "0.8063", "cell-205 BCE value")
        self.assertLine(207, 2, "one-hot", "cell-207 float target one-hot")
        self.assertLine(207, 2, "1.3865", "cell-207 CE value")
        self.assertLine(221, 3, "MULTILABEL_MODE", "cell-221 Jaccard mode")
        self.assertLine(221, 4, "view(bs, num_classes, -1)", "cell-221 unsqueeze absorbed")
        self.assertLine(221, 4, "0.7493", "cell-221 Jaccard loss value")
        self.assertLine(228, 4, "0.5991", "cell-228 Dice loss value")

    def test_chapter1_smp_timm_and_augmentations(self):
        self.assertLine(268, 6, "не применяется", "cell-268 unused preprocess_input")
        self.assertLine(268, 10, "10 выходными классами", "cell-268 classes")
        self.assertLine(268, 18, "[1, 10, 64, 64]", "cell-268 actual output shape")
        self.assertLine(268, 18, "неточен", "cell-268 wrong comment")
        self.assertLine(271, 3, "1599", "cell-271 pretrained count")
        self.assertLine(273, 1, "9", "cell-273 mobilenet names")
        self.assertLine(276, 2, "[1, 1000]", "cell-276 timm output")
        self.assertLine(278, 1, "tu-", "cell-278 timm prefix")
        self.assertLine(278, 1, "80", "cell-278 classes")
        self.assertLine(280, 2, "[1, 80, 64, 64]", "cell-280 deeplab output")
        self.assertLine(285, 11, "2×2", "cell-285 comparison grid")
        self.assertLine(285, 24, "внутри функции не вызывается", "cell-285 no show")
        self.assertLine(288, 3, "BGR", "cell-288 cv2 BGR")
        self.assertLine(288, 4, "одноканальное", "cell-288 grayscale mask")
        self.assertLine(290, 1, "(1536, 2048, 3)", "cell-290 image shape")
        self.assertLine(295, 3, "не поворачивает", "cell-295 transpose not rotation")
        self.assertLine(295, 6, "(2048, 1536, 3)", "cell-295 transposed shape")
        self.assertLine(297, 5, "42", "cell-297 seed")
        self.assertLine(297, 6, "одно и то же", "cell-297 same distortion")

    def test_chapter2_single_box_yolo_and_detection_metrics(self):
        self.assertLine(314, 8, "1000", "cell-314 pretrained head")
        self.assertLine(314, 11, "512, 4", "cell-314 new head")
        self.assertLine(316, 5, "нормированных", "cell-316 normalized target")
        self.assertLine(316, 7, "без ограничения", "cell-316 raw logits")
        self.assertLine(316, 8, "0.19780877232551575", "cell-316 MSE value")
        self.assertLine(316, 9, "-0.1924", "cell-316 negative coordinate")
        self.assertLine(318, 2, "AttributeError", "cell-318 rerun caveat")
        self.assertLine(318, 5, "(0,1)", "cell-318 sigmoid range")
        self.assertLine(378, 1, "480×640", "cell-378 letterbox")
        self.assertLine(378, 1, "3 persons, 3 baseball gloves", "cell-378 detections")
        self.assertLine(380, 1, "6", "cell-380 box count")
        self.assertLine(382, 1, "35", "cell-382 glove class")
        self.assertLine(382, 1, "0.9154", "cell-382 top confidence")
        self.assertLine(382, 1, "320×240", "cell-382 original coordinates")
        self.assertLine(383, 5, "[6]", "cell-383 cls shape")
        self.assertLine(383, 7, "[6,4]", "cell-383 bbox shape")
        self.assertLine(385, 2, "35.8930", "cell-385 xywh center x")
        self.assertLine(385, 2, "146.5404", "cell-385 xywh center y")
        self.assertLine(387, 1, "320×240", "cell-387 show output")
        self.assertLine(406, 2, "TP / (TP + FP)", "cell-406 precision formula")
        self.assertLine(406, 9, "0.63636", "cell-406 precision value")
        self.assertLine(406, 12, "0.64", "cell-406 printed precision")
        self.assertLine(406, 13, "0.70", "cell-406 printed recall")
        self.assertLine(412, 3, "thresholds=None", "cell-412 thresholds")
        self.assertLine(412, 5, "score=True", "cell-412 plot")
        self.assertLine(417, 11, "CHW", "cell-417 CHW")
        self.assertLine(417, 13, "xywh", "cell-417 box_convert")
        self.assertLine(417, 21, "60855", "cell-417 apple image")
        self.assertLine(417, 22, "53", "cell-417 apple category")
        self.assertLine(417, 28, "RGB", "cell-417 skimage RGB")
        self.assertLine(417, 33, "53", "cell-417 gt class")
        self.assertLine(420, 9, "np.array", "cell-420 np.array close")
        self.assertLine(420, 12, "pd.DataFrame", "cell-420 DataFrame close")
        self.assertLine(427, 4, "0.6153", "cell-427 IoU first")
        self.assertLine(427, 4, "0.8595", "cell-427 IoU second")
        self.assertLine(429, 1, "по оси 0", "cell-429 max dim")
        self.assertLine(429, 2, "0.6153", "cell-429 max IoU values")
        self.assertLine(433, 1, "0.5", "cell-433 IoU threshold")
        self.assertLine(433, 3, "1.0/0.0", "cell-433 bool promoted")
        self.assertLine(435, 1, "0.7000", "cell-435 confidence tensor")
        self.assertLine(435, 2, "1, 1, 0", "cell-435 label tensor")
        self.assertLine(438, 5, "0.8333", "cell-438 AP formula")
        self.assertLine(438, 5, "0.792", "cell-438 trapezoid caveat")
        self.assertLine(438, 6, "0.83", "cell-438 AP printed")
        self.assertLine(440, 7, "максимум первых", "cell-440 smooth prefix")
        self.assertLine(440, 12, "0.80", "cell-440 sort order")
        self.assertLine(440, 14, "возрастания порогов", "cell-440 sklearn order")
        self.assertLine(440, 17, "recall ≥ r", "cell-440 smoothing caveat")
        self.assertLine(445, 6, "6", "cell-445 threshold count")
        self.assertLine(445, 6, "0.75", "cell-445 max threshold")
        self.assertLine(445, 8, "предсказаний", "cell-445 preds")
        self.assertLine(445, 14, "preds", "cell-445 preds close")
        self.assertLine(445, 14, "target", "cell-445 target close")
        self.assertLine(445, 23, "0.669966995716095", "cell-445 mAP value")

    def test_chapter3_instance_segmentation(self):
        self.assertLine(454, 6, "один и тот же", "cell-454 chained assignment")
        self.assertLine(454, 6, "transform", "cell-454 transform overwritten")
        self.assertLine(456, 8, "0.05", "cell-456 score threshold")
        self.assertLine(456, 8, "0.5", "cell-456 nms threshold")
        self.assertLine(456, 8, "100", "cell-456 max detections")
        self.assertLine(456, 11, "[N,1,240,320]", "cell-456 mask shape")
        self.assertLine(460, 1, "61", "cell-460 detections count")
        self.assertLine(460, 1, "[61, 1, 240, 320]", "cell-460 masks shape")
        self.assertLine(461, 5, "32", "cell-461 grid size")
        self.assertLine(461, 14, "раньше", "cell-461 early exit")
        self.assertLine(461, 22, "первые 32", "cell-461 only 32 of 61")
        self.assertLine(461, 23, "32 осями", "cell-461 output axes")
        self.assertLine(463, 2, "0.5", "cell-463 threshold")
        self.assertLine(467, 1, "2 persons, 3 baseball gloves", "cell-467 yolo seg output")
        self.assertLine(467, 1, "5 против 6", "cell-467 model difference")
        self.assertLine(468, 1, "[5, 480, 640]", "cell-468 masks shape")
        self.assertLine(469, 1, "[5, 480, 640]", "cell-469 masks data shape")
        self.assertLine(471, 2, "BGR", "cell-471 plot BGR")
        self.assertLine(471, 3, "RGB", "cell-471 channel reversal")

    def test_chapter5_owlvit_and_sam(self):
        self.assertLine(487, 7, "google/owlv2-base-patch16-ensemble", "cell-487 processor")
        self.assertLine(493, 5, "batch_size=1", "cell-493 text repeat")
        self.assertLine(493, 3, "автоград", "cell-493 inference_mode")
        self.assertLine(494, 1, "[1, 3600, 4]", "cell-494 boxes shape")
        self.assertLine(494, 2, "[1, 3600, 5]", "cell-494 logits shape")
        self.assertLine(496, 1, "(240, 320)", "cell-496 WH to HW")
        self.assertLine(496, 3, "240, 320", "cell-496 target sizes")
        self.assertLine(497, 2, "0.1", "cell-497 threshold")
        self.assertLine(497, 7, "text_labels", "cell-497 text_labels")
        self.assertLine(497, 7, "0, 0, 3, 4", "cell-497 labels indices")
        self.assertLine(498, 19, "texts", "cell-498 text lookup")
        self.assertLine(498, 21, "xywh=False", "cell-498 xyxy boxes")
        self.assertLine(498, 28, "0.30", "cell-498 displayed scores")
        self.assertLine(500, 2, "0.07", "cell-500 lower threshold")
        self.assertLine(515, 5, "vit_h", "cell-515 SAM registry")
        self.assertLine(515, 5, "1280", "cell-515 ViT-H width")
        self.assertLine(515, 8, "Sam(", "cell-515 printed architecture")
        self.assertLine(520, 1, "10min 4s", "cell-520 CPU timing")
        self.assertLine(520, 5, "список", "cell-520 masks list")
        self.assertLine(522, 1, "predicted_iou=1.0488", "cell-522 mask metadata")
        self.assertLine(524, 8, "убыванию", "cell-524 area sort")
        self.assertLine(524, 19, "прозрачен", "cell-524 alpha init")
        self.assertLine(524, 22, "0.35", "cell-524 mask alpha")
        self.assertLine(524, 23, "перекрывают", "cell-524 paint order")
        self.assertLine(527, 6, "эмбеддинг", "cell-527 set_image embedding")
        self.assertLine(529, 2, "(200, 200)", "cell-529 point coords")
        self.assertLine(529, 3, "фон", "cell-529 point labels")
        self.assertLine(529, 6, "3 маски", "cell-529 multimask")
        self.assertLine(530, 2, "0.98574", "cell-530 scores")
        self.assertLine(532, 5, "0.6", "cell-532 fixed alpha")
        self.assertLine(532, 6, "последние две оси", "cell-532 trailing axes")
        self.assertLine(532, 7, "broadcast", "cell-532 broadcast RGBA")
        self.assertLine(532, 12, "0.98574", "cell-532 best mask")

    def test_shared_call_and_keyword_hints_are_lecture_specific(self):
        calls = l11_explanations.CALLS
        keywords = l11_explanations.KEYWORDS
        self.assertIn("удаляет внешний край", keywords["padding"])
        self.assertIn("нулевую рамку", keywords["padding"])
        self.assertIn("увеличивает разрешение", keywords["stride"])
        self.assertIn("уменьшает пространство", keywords["stride"])
        self.assertIn("MULTICLASS_MODE", keywords["from_logits"])
        self.assertIn("log_softmax", keywords["from_logits"])
        self.assertIn("BINARY_MODE", keywords["from_logits"])
        self.assertIn("MULTILABEL_MODE", keywords["from_logits"])
        self.assertIn("logsigmoid", keywords["from_logits"])
        self.assertIn("False", keywords["from_logits"])
        self.assertNotIn("сама применяет сигмоиду", keywords["from_logits"])
        self.assertIn("не обязательно людей", keywords["iscrowd"])
        self.assertIn("не зависит", keywords["iscrowd"])
        self.assertIn("RLE", keywords["iscrowd"])
        self.assertIn("logsigmoid", calls["JaccardLoss"])
        self.assertIn("log_softmax", calls["JaccardLoss"])
        self.assertIn("get_preprocessing_fn", keywords["pretrained"])
        self.assertIn("timm", keywords["pretrained"])
        self.assertIn("0.07", keywords["threshold"])
        self.assertIn("0.1", keywords["threshold"])
        self.assertIn("np.concatenate", keywords["axis"])
        self.assertNotIn("строки", keywords["axis"])
        self.assertIn("3 маски", keywords["multimask_output"])
        self.assertIn("p=1", keywords["p"])
        self.assertIn("xyxy", keywords["xywh"])
        self.assertIn("удаляет внешний край", calls["ConvTranspose2d"])
        self.assertIn("разреженный", calls["MaxUnpool2d"])
        self.assertIn("view(bs, num_classes, -1)", self.texts_for_line(221, 3)[0])
        self.assertIn("не поворачивает", self.texts_for_line(295, 2)[0])
        self.assertLine(461, 22, "первые 32", "cell-461 line hint")

    def test_l11_is_registered_as_live_lecture_and_routes(self):
        self.assertEqual(l11_explanations.INDEX, 10)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(10)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 141)
        self.assertEqual(set(result["explanations"]), set(self.sources))
        self.assertEqual(len(module.course_explanations(3)["explanations"]), 153)
        self.assertEqual(len(module.course_explanations(4)["explanations"]), 91)
        self.assertEqual(len(module.course_explanations(5)["explanations"]), 149)
        self.assertEqual(len(module.course_explanations(6)["explanations"]), 95)
        self.assertEqual(len(module.course_explanations(7)["explanations"]), 60)
        self.assertEqual(len(module.course_explanations(8)["explanations"]), 111)
        self.assertEqual(len(module.course_explanations(9)["explanations"]), 128)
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
            self.assertEqual(sum(map(len, l10_explanations.explanations().values())), 616)
        self.assertIn("досрочно", explain_cell("def f():\n    return\n", {})[1]["summary"])
        self.assertIn("None", explain_cell("def f():\n    return\n", {})[1]["summary"])
        self.assertIn("прерывает", explain_cell("for x in range(3):\n    break", {})[1]["summary"].lower())


if __name__ == "__main__":
    unittest.main()
