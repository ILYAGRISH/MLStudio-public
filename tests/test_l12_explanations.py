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
)
from backend.live_explanations import KEYWORDS as COMMON_KEYWORDS, explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L12ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l12_explanations.sources()
            cls.explanations = l12_explanations.explanations()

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
        self.assertEqual(len(self.sources), 98)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[11]["chapters"]
        self.assertEqual([chapter["start"] for chapter in chapters], [2, 26, 138, 227, 314])
        self.assertEqual(
            [chapter["title"] for chapter in chapters],
            [
                "Глубокие нейронные сети как модели обучения представлений",
                "Metric learning",
                "Автоэнкодеры (AE)",
                "Вариационные автоэнкодеры (VAE)",
                "Условные вариационные автоэнкодеры (CVAE)",
            ],
        )
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(11))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [0, 30, 27, 26, 15])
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
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 687)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l12_explanations.EXPLANATIONS), set(self.sources))
        hints = sum(len(items) for items in l12_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 821)
        tree = ast.parse(Path(l12_explanations.__file__).read_text(encoding="utf-8"))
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
        for cell, curated in l12_explanations.EXPLANATIONS.items():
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
        for cell, curated in l12_explanations.EXPLANATIONS.items():
            for i, line in enumerate(self.sources[cell].splitlines()):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                self.assertIn(hint, self.texts_for_line(cell, i), f"cell-{cell}, строка {i + 1}")

    def test_longest_prefix_wins_for_short_structural_lines(self):
        cases = {
            (90, 2, "!mkdir lightning_logs/SiameseNetwork"): "подкаталог эксперимента",
            (157, 19, "padding=1,  # save shape"): "Рамка в 1 пиксель",
            (157, 27, "modules.append(nn.Flatten())  # to vector, size 256 * 2 * 2 = 1024"): "Flatten",
            (157, 28, "modules.append(nn.Linear(256 * 2 * 2, latent_dim))"): "1024 → latent_dim",
            (157, 63, "nn.Conv2d(in_channels=hidden_dims[-1], out_channels=1, kernel_size=5),"): "801",
            (181, 4, "plt.scatter(latent_r[:, 0], latent_r[:, 1], alpha=alpha, s=4)"): "первым двум координатам",
            (285, 17, 'plt.scatter(grid.numpy()[:, 0], grid.numpy()[:, 1], c="k", s=5)'): "чёрные точки",
            (308, 16, ").resize((256, 256))"): "256×256",
            (320, 19, ")  # concatenate latent vector and label embedding"): "torch.cat",
        }
        for (cell, line, key), needle in cases.items():
            curated = l12_explanations.EXPLANATIONS[cell]
            selected = next(text for prefix, text in curated.items() if key.startswith(prefix))
            self.assertIn(needle, selected, f"cell-{cell}, строка {line}: {selected!r}")
            self.assertIn(selected, self.texts_for_line(cell, line - 1))
        # Общие по смыслу ключи `)`, `return x`, `nn.Conv2d(` не должны
        # описывать только одну из ветвей (энкодер или декодер).
        curated157 = l12_explanations.EXPLANATIONS[157]
        self.assertIn("Encoder", curated157["return x"])
        self.assertIn("Decoder", curated157["return x"])
        self.assertIn("энкодере", curated157["nn.Conv2d("])
        self.assertIn("декодере", curated157["nn.Conv2d("])
        self.assertIn("modules.append", curated157[")"])
        self.assertIn("nn.Sequential", curated157[")"])

    def test_original_code_text_is_preserved(self):
        self.assertIn("model.fc = model.classifier[6] = torch.nn.Identity()", self.sources[47])
        self.assertIn("triplet_loss = nn.TripletMarginLoss(margin=1.0, p=2)", self.sources[65])
        self.assertIn("margin=1.0, distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y)", self.sources[67])
        self.assertIn("!wget -qN https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/small_face_dataset.zip", self.sources[71])
        self.assertIn("return path.replace(self.dir, \"\").split(\"/\")[0]", self.sources[76])
        self.assertIn("v2.RandomHorizontalFlip(),", self.sources[78])
        self.assertIn("v2.ToDtype(torch.float32, scale=True),", self.sources[78])
        self.assertIn('"resnet18.a1_in1k", num_classes=embedding_dim, pretrained=False', self.sources[85])
        self.assertIn("self.model.conv1 = nn.Conv2d(", self.sources[85])
        self.assertIn("output_a = torch.nn.functional.normalize(self.model(anchor))", self.sources[85])
        self.assertIn("!pip install -q git+https://github.com/openai/CLIP.git", self.sources[109])
        self.assertIn('input_img = Image.open("/content/test.jpg")', self.sources[110])
        self.assertIn('model, preprocess = clip.load("ViT-B/32", device="cpu")', self.sources[116])
        self.assertIn("chilled_sims = sims.flatten() * 100", self.sources[134])
        self.assertIn("self.linear = nn.Linear(in_features=latent_dim, out_features=1024)", self.sources[157])
        self.assertIn("nn.Conv2d(in_channels=hidden_dims[-1], out_channels=1, kernel_size=5),", self.sources[157])
        self.assertIn("loss = F.mse_loss(F.sigmoid(recon), data)", self.sources[164])
        self.assertIn("train_set, val_set = random_split(train_set, lengths=[50000, 10000])", self.sources[167])
        self.assertIn('base_path = f"/content/lightning_logs/{exp_name}"', self.sources[173])
        self.assertIn("AddGaussianNoise(0.0, 0.10),", self.sources[192])
        self.assertIn('torch.utils.data.Subset(test_noise_set, list(range(64))),', self.sources[192])
        self.assertIn("if latent_dim % 2 != 0:  # check for the parity of the latent space", self.sources[259])
        self.assertIn("kl_loss = torch.mean(-0.5 * torch.sum(log_var - var - mu**2 + 1, dim=1), dim=0)", self.sources[261])
        self.assertIn("loss = self.recon_weight * F.mse_loss(", self.sources[261])
        self.assertIn("recon_weight=0.0)  # bad practice", self.sources[266])
        self.assertIn("total_labels = np.vstack(total_labels)", self.sources[280])
        self.assertIn('grid[:, [0, 1]] = grid[:, [1, 0]]', self.sources[285])
        self.assertIn("self.label_embedding = nn.Embedding(num_embeddings=10, embedding_dim=class_dim)", self.sources[320])
        self.assertIn("recon = self.decoder(sample, labels)", self.sources[322])
        self.assertIn("latent_9_tilted = latent_9_straight - latent_1_straight + latent_1_tilted", self.sources[308])
        self.assertIn("plot_manifold(run_res[\"latent\"], run_res[\"labels\"])", self.sources[327])
        self.assertIn("real = imgs[labels == 2][4:5]", self.sources[344])
        self.assertIn("latent = z * sigma + mu", self.sources[346])

    def test_metric_learning_and_clip_details(self):
        self.assertLine(47, 10, "4096", "cell-47 output size")
        self.assertLine(47, 10, "не использует", "cell-47 unused fc link")
        self.assertLine(47, 16, "eps=1e-6", "cell-47 pairwise distance eps")
        self.assertLine(47, 16, "6.4e-5", "cell-47 eps effect")
        self.assertLine(47, 16, "не строго 0", "cell-47 eps not exact zero")
        self.assertLine(47, 17, "27.89763641357422", "cell-47 saved output")
        self.assertLine(65, 3, "margin=1.0", "cell-65 margin")
        self.assertLine(65, 3, "eps=1e-6", "cell-65 TripletMarginLoss eps")
        self.assertLine(65, 8, "pairwise_distance", "cell-65 pairwise distance")
        self.assertLine(65, 8, "eps=1e-6", "cell-65 distance eps")
        self.assertLine(65, 8, "1.13e-5", "cell-65 equal vectors eps value")
        self.assertLine(65, 9, "1.0251", "cell-65 saved loss")
        self.assertLine(67, 4, "косинусное расстояние", "cell-67 cosine distance")
        self.assertLine(67, 7, "0.9967", "cell-67 saved loss")
        self.assertLine(73, 17, "42", "cell-73 return value")
        self.assertLine(76, 11, ".pgm", "cell-76 index build")
        self.assertLine(76, 67, "копии", "cell-76 copy before remove")
        self.assertLine(76, 56, "метка класса не возвращается", "cell-76 triplet return")
        self.assertLine(78, 10, "горизонтали", "cell-78 horizontal flip")
        self.assertLine(78, 10, "не по вертикали", "cell-78 markdown mismatch")
        self.assertLine(78, 24, "370", "cell-78 train files")
        self.assertLine(78, 25, "30", "cell-78 test files")
        self.assertLine(78, 27, "по 256", "cell-78 train batch")
        self.assertLine(78, 28, "по одной тройке", "cell-78 test batch")
        self.assertLine(80, 11, "в каждом столбце", "cell-80 grid interpretation")
        self.assertLine(85, 9, "случайную инициализацию", "cell-85 pretrained=False")
        self.assertLine(85, 15, "53", "cell-85 conv output size")
        self.assertLine(85, 19, "dim=1", "cell-85 normalize axis")
        self.assertLine(85, 21, "единичной сфере", "cell-85 unit sphere")
        self.assertLine(91, 10, "20 эпох", "cell-91 epochs")
        self.assertLine(91, 12, "11.2M", "cell-91 parameter output")
        self.assertLine(94, 13, "инференса", "cell-94 eval mode")
        self.assertLine(94, 26, "каждая пятая", "cell-94 %5")
        self.assertLine(94, 28, "OK", "cell-94 result heuristic")
        self.assertLine(110, 6, "/content/test.jpg", "cell-110 colab path")
        self.assertLine(110, 7, "399×300", "cell-110 resize output")
        self.assertLine(114, 3, "ViT-B/32", "cell-114 available models")
        self.assertLine(116, 1, "338M", "cell-116 weights download")
        self.assertLine(118, 1, "[1,3,224,224]", "cell-118 image shape")
        self.assertLine(118, 2, "[4,77]", "cell-118 token shape")
        self.assertLine(120, 2, "[1,4]", "cell-120 logits shape")
        self.assertLine(120, 3, "последней оси", "cell-120 softmax axis")
        self.assertLine(123, 1, "[1,512]", "cell-123 image features")
        self.assertLine(123, 2, "[4,512]", "cell-123 text features")
        self.assertLine(126, 1, "10.61422", "cell-126 norm output")
        self.assertLine(126, 1, "не единичной длины", "cell-126 raw norm meaning")
        self.assertLine(128, 3, "dim=1", "cell-128 normalize rows")
        self.assertLine(128, 7, "axis=1", "cell-128 row norms")
        self.assertLine(130, 3, "косинусу угла", "cell-130 dot of unit vectors")
        self.assertLine(130, 5, "0.391", "cell-130 best similarity")
        self.assertLine(130, 5, "0.21", "cell-130 dog similarity")
        self.assertLine(132, 2, "не вероятностей", "cell-132 mislabeled axis")
        self.assertLine(132, 4, "не суммируются", "cell-132 ylabel caveat")
        self.assertLine(134, 2, "фиксированное 100", "cell-134 scaling")
        self.assertLine(134, 2, "exp(model.logit_scale)", "cell-134 actual CLIP scale")
        self.assertLine(134, 2, "log(1/0.07)", "cell-134 CLIP init")
        self.assertLine(134, 2, "не обязан равняться 100", "cell-134 fixed 100 caveat")
        self.assertLine(134, 2, "округлены", "cell-134 rounding before scaling")
        self.assertLine(136, 1, "dim=0", "cell-136 softmax axis")

    def test_autoencoder_architecture_and_loss(self):
        self.assertLine(157, 15, "1 на первом блоке", "cell-157 first conv input")
        self.assertLine(157, 19, "28→14→7→4→2", "cell-157 encoder spatial sizes")
        self.assertLine(157, 28, "2050", "cell-157 linear latent_dim=2 params")
        self.assertLine(157, 42, "3072", "cell-157 decoder linear params")
        self.assertLine(157, 63, "32 − 5 + 1 = 28", "cell-157 final conv output")
        self.assertLine(157, 63, "801", "cell-157 final conv params")
        self.assertLine(157, 72, "сырые логиты", "cell-157 raw decoder logits")
        self.assertLine(159, 7, "390 850", "cell-159 encoder params")
        self.assertLine(159, 7, "None", "cell-159 summary return")
        self.assertLine(159, 11, "391 617", "cell-159 decoder params")
        self.assertLine(159, 11, "782 467", "cell-159 total params")
        self.assertLine(164, 23, "MSE", "cell-164 actual reconstruction loss")
        self.assertLine(164, 23, "BCE", "cell-164 markdown mismatch")
        self.assertLine(164, 23, "сигмоидой", "cell-164 sigmoid before MSE")
        self.assertLine(164, 27, "training_step", "cell-164 shared batch unpack")
        self.assertLine(164, 32, "среднее за эпоху", "cell-164 log on_epoch")
        self.assertLine(164, 46, "пустой тензор", "cell-164 defaultdict factory")
        self.assertLine(164, 52, "сигмоиды", "cell-164 test recon sigmoid")
        self.assertLine(164, 60, "torch.cat", "cell-164 cat latent")
        self.assertLine(166, 8, "нормализации", "cell-166 no normalization")
        self.assertLine(167, 4, "50 000", "cell-167 split 50k")
        self.assertLine(167, 4, "10 000", "cell-167 split 10k")
        self.assertLine(167, 8, "перемешивает", "cell-167 train shuffle")
        self.assertLine(170, 16, "782K", "cell-170 param output")
        self.assertLine(170, 16, "max_epochs=5", "cell-170 epochs")
        self.assertLine(172, 11, "loss", "cell-172 tag filter")
        self.assertLine(172, 12, "сортирует по шагу", "cell-172 sort")
        self.assertLine(173, 3, "/content", "cell-173 colab path")
        self.assertLine(173, 4, "лексикографически", "cell-173 sorting caveat")
        self.assertLine(176, 1, "не логирует", "cell-176 test step no scalar")
        self.assertLine(176, 2, "10 000", "cell-176 result count")
        self.assertLine(178, 6, "N=1", "cell-178 squeeze caveat")
        self.assertLine(178, 19, "gray_r", "cell-178 cmap")
        self.assertLine(178, 25, "сохраняет", "cell-178 savefig branch")
        self.assertLine(182, 1, "10 000", "cell-182 AE manifold count")
        self.assertLine(190, 7, "Клэмпинга", "cell-190 noise unclamped")
        self.assertLine(190, 7, "CPU", "cell-190 noise device")
        self.assertLine(192, 10, "0.10", "cell-192 noise std")
        self.assertLine(192, 17, "64", "cell-192 subset size")
        self.assertLine(192, 17, "заново", "cell-192 noise resampled")
        self.assertLine(214, 1, "пятый", "cell-214 seven index")
        self.assertLine(214, 1, "[1,1,28,28]", "cell-214 input shape")
        self.assertLine(214, 4, "latent_dim=24", "cell-214 current AE")
        self.assertLine(215, 6, "[10,1]", "cell-215 lerp weight shape")
        self.assertLine(215, 8, "логиты", "cell-215 decoder logits")
        self.assertLine(215, 8, "опечатка", "cell-215 iterp_imgs typo")
        self.assertLine(218, 3, "200", "cell-218 gif frames")
        self.assertLine(218, 13, "[200,28,28]", "cell-218 squeezed array")
        self.assertLine(218, 26, "40 мс", "cell-218 duration")
        self.assertLine(218, 27, "бесконечно", "cell-218 loop")

    def test_vae_and_cvae_details(self):
        self.assertLine(259, 3, "чётность", "cell-259 parity check")
        self.assertLine(259, 4, "Exception", "cell-259 exception type")
        self.assertLine(261, 12, "shape[1]", "cell-261 split last axis")
        self.assertLine(261, 19, "exp(0.5", "cell-261 sigma")
        self.assertLine(261, 20, "устройстве", "cell-261 eps device")
        self.assertLine(261, 25, "dim=1", "cell-261 sum over latent")
        self.assertLine(261, 25, "dim=0", "cell-261 mean over batch")
        self.assertLine(261, 36, "не `sample`", "cell-261 raw latent returned")
        self.assertLine(261, 42, "BCE", "cell-261 markdown mismatch")
        self.assertLine(261, 42, "MSE", "cell-261 actual loss")
        self.assertLine(261, 43, "recon_weight=0", "cell-261 weight semantics")
        self.assertLine(266, 7, "recon_weight=0.0", "cell-266 KL-only setup")
        self.assertLine(266, 7, "bad practice", "cell-266 comment")
        self.assertLine(268, 4, "NumPy", "cell-268 split works on numpy")
        self.assertLine(268, 5, "дисперсии", "cell-268 exp log_var")
        self.assertLine(272, 6, "не используется", "cell-272 unused palette")
        self.assertLine(272, 8, "recon_weight=0.0", "cell-272 title")
        self.assertLine(276, 13, "784K", "cell-276 param output")
        self.assertLine(280, 11, "новый случайный шум", "cell-280 resampling")
        self.assertLine(280, 17, "[100000,2]", "cell-280 stacked samples")
        self.assertLine(280, 18, "[10,10000]", "cell-280 vstack labels shape")
        self.assertLine(281, 3, "Разворачивает", "cell-281 flattened labels")
        self.assertLine(285, 4, "[400,2]", "cell-285 grid shape")
        self.assertLine(285, 5, "Меняет два столбца", "cell-285 grid swap")
        self.assertLine(285, 17, "чёрные точки", "cell-285 grid overlay")
        self.assertLine(285, 17, "20×20", "cell-285 grid count")
        self.assertLine(287, 2, "400", "cell-287 decode grid")
        self.assertLine(287, 6, "20×20", "cell-287 plot grid")
        self.assertLine(287, 6, "700×700", "cell-287 figure size")
        self.assertLine(291, 4, "μ", "cell-291 means only")
        self.assertLine(291, 4, "log_var", "cell-291 discarded variance")
        self.assertLine(292, 8, "iterp_imgs", "cell-292 typo preserved")
        self.assertLine(294, 14, "[200,28,28]", "cell-294 gif array")
        self.assertLine(294, 15, "(280, 280)", "cell-294 gif frame size")
        self.assertLine(298, 1, "64", "cell-298 noisy count")
        self.assertLine(300, 4, "размытыми", "cell-300 blurry recon")
        self.assertLine(307, 4, "nines[95]", "cell-307 nine index")
        self.assertLine(307, 5, "ones[70]", "cell-307 straight one")
        self.assertLine(307, 6, "ones[0]", "cell-307 tilted one")
        self.assertLine(308, 1, "[1,1,28,28]", "cell-308 expanded shape")
        self.assertLine(308, 10, "μ(9)", "cell-308 vector arithmetic")
        self.assertLine(309, 1, "7 осей", "cell-309 axes")
        self.assertLine(309, 3, "не используется", "cell-309 unused operator")
        self.assertLine(309, 7, "9 → прямая 1", "cell-309 image order")
        self.assertLine(309, 10, "int(i/2)", "cell-309 operator index")
        self.assertLine(320, 5, "10 векторов", "cell-320 embedding table")
        self.assertLine(320, 5, "40 параметров", "cell-320 embedding params")
        self.assertLine(320, 11, "6", "cell-320 concat input width")
        self.assertLine(320, 18, "dim=1", "cell-320 concat axis")
        self.assertLine(322, 10, "CDecoder", "cell-322 conditional decoder")
        self.assertLine(322, 11, "N(0,1)", "cell-322 standard prior")
        self.assertLine(322, 11, "только в декодер", "cell-322 conditioning only decoder")
        self.assertLine(324, 14, "788K", "cell-324 params")
        self.assertLine(324, 14, "42 модуля", "cell-324 module count")
        self.assertLine(327, 1, "μ", "cell-327 plots mu columns")
        self.assertLine(329, 1, "μ", "cell-329 class 4 mu")
        self.assertLine(330, 1, "μ", "cell-330 class 9 mu")
        self.assertLine(333, 4, "400", "cell-333 grid points")
        self.assertLine(333, 7, "4", "cell-333 label 4")
        self.assertLine(333, 9, "[400,1,28,28]", "cell-333 output shape")
        self.assertLine(335, 1, "9", "cell-335 label 9")
        self.assertLine(344, 1, "64", "cell-344 first batch")
        self.assertLine(344, 2, "[1,1,28,28]", "cell-344 real shape")
        self.assertLine(345, 2, "256×256", "cell-345 display size")
        self.assertLine(345, 2, "PIL.Image.Image", "cell-345 output type")
        self.assertLine(346, 7, "[10,2]", "cell-346 noise shape")
        self.assertLine(346, 8, "[1,2]", "cell-346 broadcast")
        self.assertLine(346, 10, "метки", "cell-346 digit labels")
        self.assertLine(347, 2, "[10,1,28,28]", "cell-347 logits shape")
        self.assertLine(347, 3, "[10,28,28]", "cell-347 squeezed shape")
        self.assertLine(348, 1, "2000×200", "cell-348 figure size")
        self.assertLine(348, 1, "двойки", "cell-348 style transfer")

    def test_followup_eps_normalize_softmax_logit_scale_and_grid(self):
        self.assertLine(80, 11, "заполняет строки последовательно", "cell-80 row-major")
        self.assertLine(80, 11, "3 строки по 8 столбцов", "cell-80 3x8")
        self.assertLine(80, 11, "первые 8 anchor", "cell-80 first row")
        self.assertLine(80, 11, "следующие 8 positive", "cell-80 second row")
        self.assertLine(80, 11, "последние 8 negative", "cell-80 third row")
        self.assertLine(85, 19, "max(||v||₂, eps)", "cell-85 normalize max norm eps")
        self.assertLine(85, 19, "0 < ||v||₂ < eps", "cell-85 tiny norm interval")
        self.assertLine(85, 19, "||v||₂/eps < 1", "cell-85 tiny norm below one")
        self.assertLine(85, 19, "нулевой вектор остаётся нулевым", "cell-85 zero stays zero")
        self.assertLine(85, 21, "0 < ||v||₂ < 1e-12", "cell-85 tiny negative norm interval")
        self.assertLine(85, 21, "нулевой остаётся нулевым", "cell-85 negative zero caveat")
        self.assertLine(85, 23, "0 < ||v||₂ < 1e-12", "cell-85 return tiny norm")
        self.assertLine(85, 23, "не делает вектор единичным", "cell-85 return caveat")
        self.assertLine(85, 23, "cosine_similarity", "cell-85 zero cosine")
        self.assertLine(128, 3, "max(||v||₂, eps)", "cell-128 normalize max norm eps")
        self.assertLine(128, 3, "0 < ||v||₂ < 1e-12", "cell-128 image tiny norm interval")
        self.assertLine(128, 3, "||v||₂/1e-12 < 1", "cell-128 image tiny norm below one")
        self.assertLine(128, 3, "нулевые строки остаются нулевыми", "cell-128 image zero stays zero")
        self.assertLine(128, 4, "0 < ||v||₂ < 1e-12", "cell-128 text tiny norm interval")
        self.assertLine(128, 4, "нулевые строки остаются нулевыми", "cell-128 text zero stays zero")
        self.assertLine(120, 2, "exp(self.logit_scale)", "cell-120 actual CLIP multiplier")
        self.assertLine(120, 3, "не калиброванная вероятность", "cell-120 softmax caveat")
        self.assertLine(134, 2, "exp(model.logit_scale)", "cell-134 actual multiplier")
        self.assertLine(134, 2, "log(1/0.07)", "cell-134 init")
        self.assertLine(134, 2, "exp≈14.29", "cell-134 init exp")
        self.assertLine(134, 2, "не обязан равняться 100", "cell-134 fixed 100 not exact")
        self.assertLine(136, 1, "четырёх заданных вариантов", "cell-136 four candidates")
        self.assertLine(136, 1, "не калиброванная вероятность истинности подписи", "cell-136 not calibration")
        self.assertLine(136, 6, "не являются калиброванной вероятностью истинности подписи", "cell-136 ylabel caveat")

    def test_shared_call_and_keyword_hints_are_lecture_specific(self):
        calls = l12_explanations.CALLS
        keywords = l12_explanations.KEYWORDS
        self.assertIn("margin", calls["TripletMarginLoss"])
        self.assertIn("eps=1e-6", calls["TripletMarginLoss"])
        self.assertIn("pairwise_distance", calls["TripletMarginLoss"])
        self.assertIn("distance_function", calls["TripletMarginWithDistanceLoss"])
        self.assertIn("косинусное расстояние", calls["TripletMarginWithDistanceLoss"])
        self.assertIn("p=2", calls["pairwise_distance"])
        self.assertIn("не нормируются", calls["pairwise_distance"])
        self.assertIn("eps=1e-6", calls["pairwise_distance"])
        self.assertIn("1.13e-5", calls["pairwise_distance"])
        self.assertIn("eps=1e-8", calls["cosine_similarity"])
        self.assertIn("max(||x1||₂, eps)", calls["cosine_similarity"])
        self.assertIn("для нулевого вектора даёт 0", calls["cosine_similarity"])
        self.assertIn("dim=1", calls["cosine_similarity"])
        self.assertIn("L2", calls["normalize"])
        self.assertIn("dim=1", calls["normalize"])
        self.assertIn("max(||v||₂, eps)", calls["normalize"])
        self.assertIn("При `||v||₂ ≥ eps`", calls["normalize"])
        self.assertIn("0 < ||v||₂ < eps", calls["normalize"])
        self.assertIn("||v||₂/eps < 1", calls["normalize"])
        self.assertIn("нулевой вектор остаётся нулевым", calls["normalize"])
        self.assertIn("на единичной сфере не лежит", calls["normalize"])
        self.assertIn("3 строки по 8 столбцов", calls["make_grid"])
        self.assertIn("nrow=8", calls["make_grid"])
        self.assertIn("floor", calls["Conv2d"])
        self.assertIn("nearest", calls["Upsample"])
        self.assertIn("mean", calls["mse_loss"])
        self.assertIn("sigmoid(recon)", calls["mse_loss"])
        self.assertIn("collections", calls["defaultdict"])
        self.assertIn("вероятности", calls["softmax"])
        self.assertIn("косинусное расстояние", keywords["distance_function"])
        self.assertIn("Conv2d", keywords["padding"])
        self.assertNotIn("ConvTranspose", keywords["padding"])
        self.assertNotIn("удаляет внешний край", keywords["padding"])
        self.assertIn("уменьшается примерно вдвое", keywords["stride"])
        self.assertNotIn("увеличивает разрешение", keywords["stride"])
        self.assertIn("позицию новой оси", keywords["axis"])
        self.assertIn("вдоль которой считается норма", keywords["axis"])
        self.assertNotIn("0 относится к строкам", keywords["axis"])
        self.assertNotEqual(keywords["axis"], COMMON_KEYWORDS["axis"])
        self.assertIn("gray_r", keywords["cmap"])
        self.assertIn("tab10", keywords["cmap"])
        self.assertIn("MSE(sigmoid(recon), data)", keywords["recon_weight"])
        self.assertIn("recon_weight=0.0", keywords["kld_weight"])
        self.assertIn("dim", keywords)
        self.assertIn("позицию", keywords["axis"])
        # Проверка контекстных строк для перекрывающихся ключей.
        self.assertIn("энкодере", " ".join(self.texts_for_line(157, 13)))
        self.assertIn("декодере", " ".join(self.texts_for_line(157, 48)))
        self.assertIn("modules.append", " ".join(self.texts_for_line(157, 23)))
        self.assertIn("не по вертикали", " ".join(self.texts_for_line(78, 9)))

    def test_remaining_cells_and_unread_hints_match_sources(self):
        joined = lambda cell, line: " ".join(self.texts_for_line(cell, line - 1))
        # №47: AlexNet предобучена, случайны только входы; dropout активен.
        self.assertIn("предобученной AlexNet", joined(47, 17))
        self.assertIn("активным dropout", joined(47, 17))
        self.assertNotIn("случайной инициализации", joined(47, 17))
        # №157: одна и та же строка Upsample в цикле (2→4→8→16) и в финальном блоке (16→32).
        for line in (48, 62):
            self.assertIn("в трёх блоках цикла 2→4→8→16", joined(157, line))
            self.assertIn("в финальном блоке 16→32", joined(157, line))
        # №214: unsqueeze(0) добавляет ведущую ось батча, а не ось канала.
        self.assertIn("ведущую ось батча", joined(214, 1))
        self.assertNotIn("добавляет ось канала", joined(214, 1))
        # №327: столбцы 0 и 1 — это μ; log_var лежит во второй половине, сэмпл z не строится.
        self.assertIn("столбцы 0 и 1", joined(327, 1))
        self.assertIn("содержит `log_var`", joined(327, 1))
        self.assertIn("не сэмпл `z`", joined(327, 1))
        # Docstring №76: общий summary описывает весь многострочный docstring.
        for cell, line in ((76, 16), (76, 17), (76, 34), (76, 60), (76, 73)):
            summary = next(g["summary"] for g in self.explanations[cell] if g["start"] <= line - 1 <= g["end"])
            self.assertIn("Многострочный docstring", summary)
            self.assertNotIn("Граница docstring", joined(cell, line))
        # shell mkdir без -p печатает ошибку, но не останавливает ячейку.
        for cell, line in ((90, 1), (169, 2), (184, 1), (265, 1), (275, 1), (289, 1), (323, 1)):
            text = joined(cell, line)
            self.assertIn("выведет ошибку", text, f"cell-{cell}: {text}")
            self.assertIn("продолжится", text, f"cell-{cell}: {text}")
            self.assertNotIn("завершится ошибкой", text, f"cell-{cell}: {text}")

    def test_l12_is_registered_as_live_lecture_and_routes(self):
        self.assertEqual(l12_explanations.INDEX, 11)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(11)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 98)
        self.assertEqual(set(result["explanations"]), set(self.sources))
        for index in (3, 4, 5, 6, 7, 8, 9, 10):
            self.assertEqual(
                len(module.course_explanations(index)["explanations"]),
                (153, 91, 149, 95, 60, 111, 128, 141)[index - 3],
            )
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
            self.assertEqual(sum(map(len, l11_explanations.explanations().values())), 725)
        self.assertIn("досрочно", explain_cell("def f():\n    return\n", {})[1]["summary"])
        self.assertIn("None", explain_cell("def f():\n    return\n", {})[1]["summary"])


if __name__ == "__main__":
    unittest.main()
