import ast
import importlib
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import l14_explanations, live
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L14ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l14_explanations.sources()
            cls.explanations = l14_explanations.explanations()

    def texts_for_line(self, cell, line):
        group = next(g for g in self.explanations[cell] if g["start"] <= line <= g["end"])
        return [group["summary"]] + group["details"].get(line, [])

    def assertLine(self, cell, line, needle, label):
        line -= 1
        texts = self.texts_for_line(cell, line)
        self.assertTrue(
            any(needle in text for text in texts),
            f"{label}: не найдено {needle!r} в {texts!r}",
        )

    def test_all_cells_and_meaningful_lines_covered(self):
        self.assertEqual(len(self.sources), 79)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[13]["chapters"]
        self.assertEqual([chapter["start"] for chapter in chapters], [2, 3, 14, 49, 195])
        self.assertEqual(
            [chapter["title"] for chapter in chapters],
            [
                "Введение",
                "Мотивация использования Explainability",
                "Объяснимость моделей классического ML",
                "Методы, изучающие отклик модели на изменение входных данных",
                "Градиентные методы",
            ],
        )
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(13))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [0, 0, 12, 34, 33])
        self.assertEqual(len(notebook(13)), 305)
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
        self.assertEqual(meaningful, 638)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 468)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l14_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l14_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 612)
        tree = ast.parse(Path(l14_explanations.__file__).read_text(encoding="utf-8"))
        found = False
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "EXPLANATIONS"
            ):
                found = True
                for cell in node.value.values:
                    keys = [k.value for k in cell.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)), "дубли ключей в EXPLANATIONS")
        self.assertTrue(found)
        for cell, curated in l14_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            groups = self.explanations[cell]
            for prefix, hint in curated.items():
                matches = [
                    i
                    for i, line in enumerate(lines)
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
        for cell, curated in l14_explanations.EXPLANATIONS.items():
            lines = self.sources[cell].splitlines()
            for i, line in enumerate(lines):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                self.assertIn(hint, self.texts_for_line(cell, i), f"cell-{cell}, строка {i + 1}")

    def test_longest_prefix_wins_for_short_structural_lines(self):
        cases = {
            (29, 6, ")"): "apply",
            (29, 19, ")"): "barplot",
            (43, 3, "importances_diagram("): "слева",
            (47, 12, "importances_diagram("): "справа",
            (111, 15, "),"): "v2.Normalize",
            (111, 16, "]"): "v2.Compose",
            (111, 17, ")"): "v2.Compose",
            (115, 17, ")"): "zip",
            (115, 18, ")"): "tuple",
            (206, 14, "),"): "v2.Normalize",
            (206, 15, "]"): "v2.Compose",
            (206, 32, ")"): "v2.Compose",
            (217, 23, 'plt.axis("off")'): "панели",
            (253, 6, "img_t.to(device), target=pred_label_idx, n_steps=200"): "n_steps=200",
            (270, 10, 'interpolation="nearest",'): "nearest",
            (281, 12, 'interpolation="bilinear",'): "bilinear",
            (286, 7, "cam_map = cam(input_tensor=img_t, targets=target)"): "Grad-CAM",
            (289, 7, "cam_map = cam_plus(input_tensor=img_t, targets=target)"): "Grad-CAM++",
        }
        for (cell, line, key), needle in cases.items():
            curated = l14_explanations.EXPLANATIONS[cell]
            selected = next(text for prefix, text in curated.items() if key.startswith(prefix))
            self.assertIn(needle, selected, f"cell-{cell}, строка {line}: {selected!r}")
            self.assertIn(selected, self.texts_for_line(cell, line - 1))

    def test_original_code_text_is_preserved(self):
        self.assertIn("https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/boston_dataset.csv", self.sources[21])
        self.assertIn("linear_importance = pd.DataFrame(", self.sources[28])
        self.assertIn('return transform(img).unsqueeze(0)', self.sources[111])
        self.assertIn('model = models.resnet18(weights="ResNet18_Weights.DEFAULT")', self.sources[113])
        self.assertIn('explanation = explainer.explain_instance(', self.sources[121])
        self.assertIn('x_train, x_test, y_train, y_test = train_test_split(', self.sources[162])
        self.assertIn('explainer = shap.TreeExplainer(model)', self.sources[164])
        self.assertIn('f"Is explanations.data equal x_test: {(explanations.data == x_test.values).all()}"', self.sources[166])
        self.assertIn('model = AutoModelForSeq2SeqLM.from_pretrained(model_name)', self.sources[184])
        self.assertIn('**tokenizer("Hello world!", return_tensors="pt").to(device), max_new_tokens=512', self.sources[187])
        self.assertIn('explainer = shap.Explainer(model, tokenizer, max_new_tokens=512)', self.sources[189])
        self.assertIn('gradients = np.transpose(gradients, (0, 2, 3, 1))[0]', self.sources[217])
        self.assertIn('grads = torch.movedim(grads[0], 1, 3)', self.sources[237])
        self.assertIn('attributions_ig = integrated_gradients.attribute(', self.sources[253])
        self.assertIn('cam_map = F.relu((weight[0] * activation[0]).sum(0)).detach().cpu()', self.sources[278])
        self.assertIn('interpolation="bilinear",', self.sources[281])
        self.assertIn('cam_plus = GradCAMPlusPlus(model=model, target_layers=target_layers)', self.sources[288])

    def test_tabular_explanations_parameters_forms_axes_and_aggregations(self):
        # Boston, линейная модель, лес, impurity decrease и ICE/PD.
        self.assertLine(21, 5, "506", "cell-21 rows")
        self.assertLine(21, 8, "506×13", "cell-21 x shape")
        self.assertLine(29, 14, "нулевая", "cell-29 signed axis")
        self.assertLine(29, 21, "%.2f", "cell-29 labels")
        self.assertLine(31, 1, "модуль", "cell-31 abs coef")
        self.assertLine(41, 1, "уменьшение примеси", "cell-41 impurity decrease")
        self.assertLine(41, 8, "по убыванию", "cell-41 sorting")
        self.assertLine(43, 17, "1300×400", "cell-43 figure")
        self.assertLine(47, 5, "num unique", "cell-47 unique count")
        self.assertLine(47, 8, "%d", "cell-47 integer fmt")
        self.assertLine(60, 4, "15×5", "cell-60 figure")
        self.assertLine(60, 4, "sharey=True", "cell-60 shared y")
        self.assertLine(60, 8, "kind=\"both\"", "cell-60 kind both")
        self.assertLine(60, 12, "50", "cell-60 subsample 50")
        self.assertLine(60, 12, "полному набору", "cell-60 PD uses full dataset")
        self.assertLine(60, 14, "20", "cell-60 grid 20")
        self.assertLine(60, 14, "5–95", "cell-60 percentiles")
        self.assertLine(60, 26, "1500×500", "cell-60 output size")
        # 20 Newsgroups, TF-IDF, NB, LIME text.
        self.assertLine(81, 4, "11 314", "cell-81 train size")
        self.assertLine(81, 5, "7 532", "cell-81 test size")
        self.assertLine(81, 8, "два последних", "cell-81 misc names")
        self.assertLine(83, 5, "lowercase=False", "cell-83 case")
        self.assertLine(83, 16, "weighted", "cell-83 weighted F1")
        self.assertLine(83, 16, "не accuracy", "cell-83 F1 not accuracy")
        self.assertLine(83, 18, "0.835", "cell-83 saved F1")
        self.assertLine(86, 3, "predict_proba", "cell-86 pipeline")
        self.assertLine(90, 5, "seed 42", "cell-90 lime seed")
        self.assertLine(90, 10, "10", "cell-90 num features")
        self.assertLine(90, 11, "[0, 15]", "cell-90 labels")
        self.assertLine(90, 12, "5000", "cell-90 default samples")
        self.assertLine(90, 12, "Ridge", "cell-90 default regressor")
        self.assertLine(92, 1, "0,2532", "cell-92 label 0 weight")
        self.assertLine(92, 1, "Caused", "cell-92 Caused")
        self.assertLine(92, 2, "−0,1745", "cell-92 label 15 weight")
        self.assertLine(92, 2, "разные знаки", "cell-92 signs depend on label")
        self.assertLine(95, 1, "класса 0", "cell-95 label 0")
        self.assertLine(96, 1, "класса 15", "cell-96 label 15")
        # LIME image / ResNet-18.
        self.assertLine(111, 8, "224", "cell-111 resize")
        self.assertLine(111, 25, "0.229", "cell-111 reverse scale")
        self.assertLine(111, 30, "NHWC", "cell-111 permute")
        self.assertLine(111, 40, "[1,3,224,224]", "cell-111 input shape")
        self.assertLine(111, 45, "[224,224,3]", "cell-111 crop shape")
        self.assertLine(113, 7, "ImageNet-1K", "cell-113 pretrained")
        self.assertLine(115, 8, "dim=1", "cell-115 softmax axis")
        self.assertLine(115, 9, "[1,5]", "cell-115 top5 shapes")
        self.assertLine(115, 18, "0.4031", "cell-115 top1 prob")
        self.assertLine(119, 4, "[N,3,224,224]", "cell-119 batch shape")
        self.assertLine(119, 11, "[N,1000]", "cell-119 probs shape")
        self.assertLine(121, 8, "[224,224,3]", "cell-121 image array")
        self.assertLine(121, 9, "uint8", "cell-121 uint8")
        self.assertLine(121, 12, "5", "cell-121 top_labels")
        self.assertLine(121, 13, "чёрный", "cell-121 hide_color")
        self.assertLine(121, 14, "1000", "cell-121 num_samples")
        self.assertLine(123, 2, "German_shepherd", "cell-123 top label")
        self.assertLine(125, 5, "первые два", "cell-125 two labels")
        self.assertLine(125, 7, "positive_only=False", "cell-125 negative clusters")
        self.assertLine(125, 7, "hide_rest=False", "cell-125 keep background")
        # SHAP таблицы и NLP.
        self.assertLine(162, 17, "20%", "cell-162 test fraction")
        self.assertLine(162, 17, "102", "cell-162 test rows")
        self.assertLine(162, 17, "404", "cell-162 train rows")
        self.assertLine(162, 22, "max_depth=4", "cell-162 depth")
        self.assertLine(162, 22, "n_jobs=-1", "cell-162 jobs")
        self.assertLine(162, 23, "не участвуют", "cell-162 test excluded from fit")
        self.assertLine(164, 5, "TreeSHAP", "cell-164 TreeSHAP")
        self.assertLine(164, 6, "102", "cell-164 test explanations")
        self.assertLine(166, 5, "(102, 13)", "cell-166 values shape")
        self.assertLine(166, 6, "(102,)", "cell-166 base shape")
        self.assertLine(166, 9, "True", "cell-166 data equals x_test")
        self.assertLine(168, 4, "первого", "cell-168 first object")
        self.assertLine(171, 2, "max_display=10", "cell-171 waterfall display")
        self.assertLine(171, 2, "800×650", "cell-171 figure")
        self.assertLine(174, 4, "x_test", "cell-174 actually test set")
        self.assertLine(174, 4, "неточен", "cell-174 comment caveat")
        self.assertLine(177, 1, "среднее абсолютное", "cell-177 mean abs SHAP")
        self.assertLine(177, 1, "102", "cell-177 test rows")
        self.assertLine(177, 1, "max_display=10", "cell-177 display default")
        self.assertLine(184, 10, "Helsinki-NLP/opus-mt-en-ru", "cell-184 model name")
        self.assertLine(184, 16, "MarianMTModel", "cell-184 model class")
        self.assertLine(187, 9, "[1,5]", "cell-187 input shape")
        self.assertLine(187, 13, "max_new_tokens=512", "cell-187 generation cap")
        self.assertLine(187, 13, "input_ids", "cell-187 kwargs")
        self.assertLine(187, 13, "не используется", "cell-187 input var unused")
        self.assertLine(189, 8, "PartitionExplainer", "cell-189 explainer type")
        self.assertLine(189, 8, "masker", "cell-189 tokenizer masker")
        self.assertLine(191, 1, "14", "cell-191 token count")
        self.assertLine(191, 1, "SentencePiece", "cell-191 subword tokens")
        self.assertLine(191, 2, "(1, 14, 13)", "cell-191 SHAP shape")
        self.assertLine(193, 2, "клик", "cell-193 interactive details")

    def test_gradient_explanations_methods_parameters_and_aggregation(self):
        self.assertLine(211, 6, "top_inds", "cell-211 top_inds saved")
        self.assertLine(211, 11, "40.3%", "cell-211 saved top1")
        self.assertLine(213, 1, "requires_grad=True", "cell-213 input grad")
        self.assertLine(213, 9, "[1]", "cell-213 selected logit shape")
        self.assertLine(215, 2, "retain_graph=True", "cell-215 retain graph")
        self.assertLine(215, 8, "torch.Size([1, 3, 224, 224])", "cell-215 grad shape")
        self.assertLine(217, 8, "NHWC", "cell-217 transpose")
        self.assertLine(217, 10, "axis=2", "cell-217 sum over RGB")
        self.assertLine(217, 10, "знак", "cell-217 abs loses sign")
        self.assertLine(217, 12, "99-й процентиль", "cell-217 percentile")
        self.assertLine(217, 15, "[0,1]", "cell-217 clip range")
        self.assertLine(217, 21, "не используется", "cell-217 unused parameter")
        self.assertLine(218, 1, "Vanilla Gradient", "cell-218 vanilla map")
        self.assertLine(237, 9, "B,C,H,W", "cell-237 transpose")
        self.assertLine(237, 26, "ones_like", "cell-237 grad_outputs")
        self.assertLine(237, 28, "[B,3,H,W]", "cell-237 movedim")
        self.assertLine(237, 30, "INPUT_OUTPUT_GRADIENTS", "cell-237 contract")
        self.assertLine(239, 8, "nsamples=25", "cell-239 SmoothGrad default samples")
        self.assertLine(239, 8, "0.15", "cell-239 SmoothGrad noise")
        self.assertLine(239, 8, "magnitude=True", "cell-239 squared gradients")
        self.assertLine(239, 11, "серое изображение", "cell-239 grayscale")
        self.assertLine(252, 6, "German_shepherd", "cell-252 label")
        self.assertLine(252, 7, "0.4030769169330597", "cell-252 saved score")
        self.assertLine(253, 6, "n_steps=200", "cell-253 n_steps")
        self.assertLine(253, 6, "среднему цвету ImageNet", "cell-253 zero baseline in normalized space")
        self.assertLine(253, 7, "[1,3,224,224]", "cell-253 attribution shape")
        self.assertLine(254, 1, "перезаписывает", "cell-254 overwritten saliency_map")
        self.assertLine(254, 14, "Integrated Gradients", "cell-254 fourth panel")
        self.assertLine(262, 3, "заменяется", "cell-262 model replaced")
        self.assertLine(262, 5, "11 689 512", "cell-262 total params")
        self.assertLine(262, 5, "44,59", "cell-262 params MB")
        self.assertLine(264, 6, "detach().clone()", "cell-264 hook clone")
        self.assertLine(264, 14, "[B,512,7,7]", "cell-264 layer4 shape")
        self.assertLine(268, 5, "torch.Size([1, 512, 7, 7])", "cell-268 activation shape")
        self.assertLine(270, 9, "extent=(0, 224, 224, 0)", "cell-270 extent")
        self.assertLine(270, 10, "nearest", "cell-270 actual nearest")
        self.assertLine(270, 10, "ошибочно", "cell-270 markdown caveat")
        self.assertLine(272, 12, "38.7%", "cell-272 saved output")
        self.assertLine(272, 12, "отличаются", "cell-272 saved output discrepancy")
        self.assertLine(275, 4, "dim=[2,3]", "cell-275 spatial mean axes")
        self.assertLine(275, 4, "[B,512,1,1]", "cell-275 weight shape")
        self.assertLine(275, 14, "добавляется ещё один хук", "cell-275 hook accumulation")
        self.assertLine(275, 17, "register_full_backward_hook", "cell-275 full backward hook")
        self.assertLine(278, 2, "накапливаются", "cell-278 hook accumulation")
        self.assertLine(278, 7, "накапливаются", "cell-278 parameter grads accumulate")
        self.assertLine(278, 10, "sum(0)", "cell-278 channels sum")
        self.assertLine(278, 10, "ReLU", "cell-278 ReLU")
        self.assertLine(278, 11, "без нормировки", "cell-278 no normalization")
        self.assertLine(280, 12, "nearest", "cell-280 nearest overlay")
        self.assertLine(281, 12, "bilinear", "cell-281 bilinear overlay")
        self.assertLine(285, 3, "layer4", "cell-285 target layer")
        self.assertLine(286, 7, "[1,224,224]", "cell-286 library CAM shape")
        self.assertLine(286, 11, "билинейной", "cell-286 bilinear overlay")
        self.assertLine(288, 1, "второго порядка", "cell-288 Grad-CAM++")
        self.assertLine(289, 7, "Grad-CAM++", "cell-289 library Grad-CAM++ call")

    def test_calls_and_keywords_match_context(self):
        calls = l14_explanations.CALLS
        keywords = l14_explanations.KEYWORDS
        self.assertIn("25", calls["GetSmoothedMask"])
        self.assertIn("0.15", calls["GetSmoothedMask"])
        self.assertIn("max−min", calls["GetSmoothedMask"])
        self.assertIn("TreeSHAP", calls["TreeExplainer"])
        self.assertIn("tree_path_dependent", calls["TreeExplainer"])
        self.assertIn("среднее абсолютное", calls["bar"])
        self.assertIn("exp.abs.mean(0)", calls["bar"])
        self.assertIn("MultinomialNB", keywords["alpha"])
        self.assertIn("imshow", keywords["alpha"])
        self.assertIn("Normalize", keywords["mean"])
        self.assertIn("ImageNet", keywords["mean"])
        self.assertIn("обратных", keywords["mean"])
        self.assertIn("Normalize", keywords["std"])
        self.assertIn("делитель", keywords["std"])
        self.assertIn("классов", keywords["dim"])
        self.assertIn("H и W", keywords["dim"])
        self.assertIn("axis=2", keywords["axis"])
        self.assertIn("RGB", keywords["axis"])
        self.assertIn("LIME", keywords["hide_color"])
        self.assertIn("5000", keywords["num_samples"])
        self.assertIn("взвешивает", keywords["average"])
        self.assertIn("102", keywords["test_size"])
        self.assertIn("11 314", keywords["subset"])
        self.assertIn("7 532", keywords["subset"])
        self.assertIn("5", keywords["top_labels"])
        self.assertIn("исходного изображения", keywords["top_labels"])
        self.assertIn("скрывать", keywords["hide_rest"])
        self.assertIn("ImageNet-1K", keywords["weights"])
        self.assertIn("дюйм", keywords["figsize"])
        self.assertIn("отрицательные", keywords["positive_only"])
        self.assertIn("+1 и -1", keywords["positive_only"])
        self.assertIn("retain_graph", keywords["retain_graph"])
        self.assertIn("retain_grad", keywords["retain_graph"])
        self.assertIn("7,7", keywords["keepdim"])
        self.assertIn("512", keywords["max_new_tokens"])
        self.assertIn("PartitionExplainer", keywords["max_new_tokens"])
        self.assertIn("не доходит", keywords["max_new_tokens"])
        self.assertIn("224×224", keywords["extent"])
        self.assertIn("nearest", keywords["interpolation"])
        self.assertIn("bilinear", keywords["interpolation"])
        self.assertIn("quickshift", keywords["random_seed"])
        self.assertIn("random_state", keywords["random_seed"])
        self.assertIn("TextDomainMapper", keywords["text"])
        self.assertIn("raw_string()", keywords["text"])

    def test_audit_fixes_api_hooks_lime_and_saliency(self):
        # Исправления полного содержательного аудита L14 (23.12.2026).
        self.assertLine(41, 1, "дисперсия/MSE", "cell-41 regression impurity")
        self.assertLine(47, 9, 'fmt="%d"', "cell-47 left fmt")
        self.assertLine(47, 17, "%.2f", "cell-47 right fmt")
        self.assertLine(95, 1, "флаг показа", "cell-95 text kwarg")
        self.assertLine(95, 1, "raw_string()", "cell-95 raw_string")
        self.assertLine(96, 1, "raw_string()", "cell-96 raw_string")
        self.assertLine(121, 6, "масок", "cell-121 random_state masks")
        self.assertLine(121, 15, "quickshift", "cell-121 random_seed segmentation")
        self.assertLine(121, 15, "random_state=42", "cell-121 random_state explainer")
        self.assertLine(125, 6, "-1", "cell-125 mask sign")
        self.assertLine(125, 9, "жёлтым", "cell-125 mark_boundaries")
        self.assertLine(162, 17, "shuffle=True", "cell-162 shuffle default")
        self.assertLine(164, 5, "tree_path_dependent", "cell-164 TreeExplainer default")
        self.assertLine(164, 5, "data=None", "cell-164 no background")
        self.assertLine(164, 5, "cover", "cell-164 path-dependent base")
        self.assertLine(164, 6, "base_value + values", "cell-164 additivity")
        self.assertLine(166, 6, "path-dependent", "cell-166 base value")
        self.assertLine(177, 1, "exp.abs.mean(0)", "cell-177 bar aggregation")
        self.assertLine(177, 1, "Sum of 4 other features", "cell-177 bar tail")
        self.assertLine(187, 9, "</s>", "cell-187 eos token")
        self.assertLine(187, 9, "62517", "cell-187 pad token differs from eos")
        self.assertLine(189, 8, "не доходит", "cell-189 max_new_tokens not used")
        self.assertLine(189, 8, "max_length=512", "cell-189 generation config")
        self.assertLine(193, 2, "base_value", "cell-193 text plot outputs")
        self.assertLine(239, 7, "сырой знаковый", "cell-239 GetMask raw gradients")
        self.assertLine(239, 8, "max(x_value)", "cell-239 noise range")
        self.assertLine(239, 8, "квадраты градиентов", "cell-239 magnitude squares")
        self.assertLine(239, 11, "99-й процентиль", "cell-239 grayscale percentile")
        self.assertLine(239, 12, "clip [0,1]", "cell-239 grayscale clip")
        self.assertLine(264, 1, "фабрика", "cell-264 defaultdict factory")
        self.assertLine(264, 6, "detach()", "cell-264 detach")
        self.assertLine(264, 6, "не копирует", "cell-264 detach no copy")
        self.assertLine(264, 6, "clone()", "cell-264 clone copy")
        self.assertLine(264, 12, "ключи — строки", "cell-264 string keys")
        self.assertLine(264, 12, "а не список", "cell-264 tensor value not list")
        self.assertLine(264, 14, "handle", "cell-264 hook handle")
        self.assertLine(264, 15, "тензор", "cell-264 history value tensor")
        self.assertLine(275, 11, "а не списки", "cell-275 values tensors")
        self.assertLine(275, 17, "не добавляет его в список", "cell-275 assignment not append")
        self.assertLine(278, 2, "а не списки", "cell-278 history values")
        self.assertLine(285, 5, "eval()", "cell-285 GradCAM constructor eval")
        self.assertLine(286, 7, "нормировку", "cell-286 library normalization")
        self.assertLine(286, 7, "scale_cam_image", "cell-286 scale_cam_image")
        self.assertLine(289, 7, "нормированной", "cell-289 GradCAM++ normalization")

    def test_markdown_block_helper_is_reused(self):
        # Блоки Markdown обрабатываются построчно без AST; проверяем, что helper объясняет и падает без подсказки.
        groups = l14_explanations._line_groups("a = 1\n\nb = 2\n", {"a = 1": "первая", "b = 2": "вторая"})
        self.assertEqual([(g["start"], g["end"], g["summary"]) for g in groups], [(0, 0, "первая"), (2, 2, "вторая")])
        with self.assertRaises(ValueError):
            l14_explanations._line_groups("a = 1\n", {})

    def test_explanations_route_and_live_mode(self):
        self.assertEqual(l14_explanations.INDEX, 13)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(13)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 79)
        self.assertEqual(result["explanations"][60], self.explanations[60])
        blocks = module.course_markdown_explanations(13)
        self.assertEqual(set(blocks), {"blocks"})
        self.assertEqual(len(blocks["blocks"]), 2)
        self.assertEqual(blocks["blocks"]["md:73:0"]["explanations"], l14_explanations.markdown_explanations()["md:73:0"])
        for index in (1, 2, 15, 16):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
            with self.assertRaises(HTTPException) as error:
                module.course_markdown_explanations(index)
            self.assertEqual(error.exception.status_code, 404)

    def test_previous_lectures_are_unchanged(self):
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
            l13_explanations,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertEqual(sum(map(len, l04_explanations.explanations().values())), 864)
            self.assertEqual(sum(map(len, l05_explanations.explanations().values())), 529)
            self.assertEqual(sum(map(len, l06_explanations.explanations().values())), 781)
            self.assertEqual(sum(map(len, l07_explanations.explanations().values())), 744)
            self.assertEqual(sum(map(len, l08_explanations.explanations().values())), 336)
            self.assertEqual(sum(map(len, l09_explanations.explanations().values())), 811)
            self.assertEqual(sum(map(len, l10_explanations.explanations().values())), 616)
            self.assertEqual(sum(map(len, l11_explanations.explanations().values())), 725)
            self.assertEqual(sum(map(len, l12_explanations.explanations().values())), 687)
            self.assertEqual(sum(map(len, l13_explanations.explanations().values())), 674)
            self.assertEqual(l13_explanations.markdown_sources(), {})


if __name__ == "__main__":
    unittest.main()
