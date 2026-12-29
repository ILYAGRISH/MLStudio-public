import ast
import importlib
import unittest
import warnings
from pathlib import Path

from fastapi import HTTPException

from backend import l13_explanations, live
from backend.live_explanations import explain_cell


def group_texts(group):
    return [group["summary"]] + [
        text for notes in group["details"].values() for text in notes
    ]


class L13ExplanationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cls.sources = l13_explanations.sources()
            cls.explanations = l13_explanations.explanations()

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
        self.assertEqual(len(self.sources), 93)
        self.assertEqual(set(self.explanations), set(self.sources))
        from backend.app import catalog, notebook

        chapters = catalog()[12]["chapters"]
        self.assertEqual([chapter["start"] for chapter in chapters], [2, 24, 27, 218])
        self.assertEqual(
            [chapter["title"] for chapter in chapters],
            [
                "Общий взгляд на генеративные алгоритмы",
                "Генеративные алгоритмы, основанные на глубоком обучении",
                "Введение  в генеративно-состязательные нейронные сети GAN",
                "Диффузионные модели",
            ],
        )
        bounds = [chapter["start"] for chapter in chapters] + [len(notebook(12))]
        by_chapter = [0] * len(chapters)
        for cell in self.sources:
            for k in range(len(chapters)):
                if bounds[k] <= cell < bounds[k + 1]:
                    by_chapter[k] += 1
                    break
        self.assertEqual(by_chapter, [5, 0, 48, 40])
        self.assertEqual(len(notebook(12)), 371)
        meaningful = 0
        for cell, source in self.sources.items():
            lines = source.splitlines()
            groups = self.explanations[cell]
            if cell == 325:
                # В ячейке 325 только закомментированные команды %load_ext/%tensorboard.
                self.assertEqual(groups, [])
                self.assertTrue(all(not line.strip() or line.strip().startswith("#") for line in lines))
                continue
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
        self.assertEqual(meaningful, 960)
        self.assertEqual(sum(len(groups) for groups in self.explanations.values()), 674)

    def test_every_curated_hint_is_bound_and_keys_unique(self):
        self.assertEqual(set(l13_explanations.EXPLANATIONS), set(self.sources))
        self.assertEqual(l13_explanations.EXPLANATIONS[325], {})
        hints = sum(len(items) for items in l13_explanations.EXPLANATIONS.values())
        self.assertEqual(hints, 905)
        tree = ast.parse(Path(l13_explanations.__file__).read_text(encoding="utf-8"))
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
        for cell, curated in l13_explanations.EXPLANATIONS.items():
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
        for cell, curated in l13_explanations.EXPLANATIONS.items():
            for i, line in enumerate(self.sources[cell].splitlines()):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                hint = next(text for prefix, text in curated.items() if value.startswith(prefix))
                self.assertIn(hint, self.texts_for_line(cell, i), f"cell-{cell}, строка {i + 1}")

    def test_longest_prefix_wins_for_short_structural_lines(self):
        cases = {
            (21, 18, 'data=data, x="X", y="Y", hue="color", palette=cmap, ax=ax[1], legend=False'): "правой оси",
            (21, 9, "data=data,"): "Источник данных",
            (46, 9, "nn.ReLU(),"): "ReLU",
            (88, 26, ")"): "дискриминатора",
            (88, 10, ")  # x,y"): "генератора",
            (104, 10, "):"): "параметров конструктора",
            (104, 41, ").to(self.device)"): "переносит тензор",
            (104, 27, ")"): "torch.optim.Adam",
            (139, 7, "),"): "ConvTranspose2d",
            (139, 10, ")"): "GeneratorBlock.block",
            (139, 29, ")"): "Generator.conv_blocks",
            (303, 17, '"DownBlock2D",'): "Второй down-блок",
            (303, 19, "),"): "down_block_types",
            (312, 4, "plt.plot("): "коэффициент сигнала",
            (312, 3, ")"): "plt.plot",
            (312, 9, "plt.plot()"): "без аргументов",
            (323, 32, "model, optimizer, train_dataloader, lr_scheduler"): "Порядок распаковки",
            (323, 31, "model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare("): "Готовит модель",
            (323, 11, "):"): "заголовок функции",
            (367, 6, "image"): "выводит изображение",
            (367, 5, 'image = pipeline("An image of a cybernetic cat in van Gogh style").images[0]'): "английским текстовым промптом",
        }
        for (cell, line, key), needle in cases.items():
            curated = l13_explanations.EXPLANATIONS[cell]
            selected = next(text for prefix, text in curated.items() if key.startswith(prefix))
            self.assertIn(needle, selected, f"cell-{cell}, строка {line}: {selected!r}")
            self.assertIn(selected, self.texts_for_line(cell, line - 1))

    def test_original_code_text_is_preserved(self):
        self.assertIn("!pip install -q torchmetrics[image] lightning tbparse", self.sources[12])
        self.assertIn("r = np.sqrt(-2 * np.log(u1))", self.sources[19])
        self.assertIn("return np.hstack(", self.sources[42])
        self.assertIn("noise = torch.randn(self.ls, dtype=torch.float)", self.sources[44])
        self.assertIn("return torch.abs(x_fake * x_fake - y_fake).mean()  # average by batch", self.sources[49])
        self.assertIn("dist = torch.cdist(input, self.targets)  # calculate pairwise distances (euc.)", self.sources[52])
        self.assertIn("pl_model = GAN(generator, discriminator)", self.sources[110])
        self.assertIn("self.automatic_optimization = False  # for handmade settings", self.sources[104])
        self.assertIn("loss_gen = self.criterion(disc_label, real_label)  # flip label", self.sources[104])
        self.assertIn("model = torch.hub.load(", self.sources[126])
        self.assertIn("generated_images.clamp(-1, 1) + 1", self.sources[131])
        self.assertIn("block.append(nn.BatchNorm2d(out_channel, 0.8))", self.sources[140])
        self.assertIn("self.init_size = img_size // 2**2", self.sources[139])
        self.assertIn("self.adv_layer = nn.Sequential(nn.Linear(128 * ds_size**2, 1), nn.Sigmoid())", self.sources[140])
        self.assertIn("v2.Pad(2),", self.sources[145])
        self.assertIn("discriminator.apply(add_spectral_norm)", self.sources[156])
        self.assertIn("v2.Normalize(mean=[0.0, 0.0, 0.0], std=[1 / 0.5, 1 / 0.5, 1 / 0.5]),", self.sources[190])
        self.assertIn("weights_only=True,", self.sources[188])
        self.assertIn("test_dataset, batch_size=32, shuffle=False, drop_last=False, num_workers=2", self.sources[194])
        self.assertIn('self.log("IS_real", is_real.item())', self.sources[198])
        self.assertIn("label_emb = nn.Embedding(10, 128)", self.sources[210])
        self.assertIn("scheduler = DDPMScheduler(num_train_timesteps=1000)", self.sources[239])
        self.assertIn("noisy_image = scheduler.add_noise(sample_image, noise, timesteps)", self.sources[245])
        self.assertIn("num_train_timesteps=1000, beta_schedule=\"squaredcos_cap_v2\"", self.sources[252])
        self.assertIn("t = torch.arange(start=1, end=1000, step=1)", self.sources[281])
        self.assertIn("ax = fig.add_subplot(2, 5, i // 100)", self.sources[290])
        self.assertIn("sample = scheduler.step(residual, t, sample).prev_sample", self.sources[291])
        self.assertIn("image_size = 28  # the generated image resolution", self.sources[298])
        self.assertIn("json.dump(dataclasses.asdict(config), f)", self.sources[300])
        self.assertIn("attention_head_dim=8,", self.sources[303])
        self.assertIn("print(\"Output shape:\", model(sample_image, timestep=0).sample.shape)", self.sources[308])
        self.assertIn("num_warmup_steps=len(train_dataloader),", self.sources[317])
        self.assertIn("generator=torch.Generator(device=device).manual_seed(config.seed),", self.sources[319])
        self.assertIn("accelerator.clip_grad_norm_(model.parameters(), 1.0)", self.sources[323])
        self.assertIn("image = mpimg.imread(f\"{config.output_dir}/samples/{config.num_epochs-1:04d}.png\")", self.sources[333])
        self.assertIn('pipeline = DiffusionPipeline.from_pretrained(', self.sources[364])
        self.assertIn('image = pipeline("An image of a cybernetic cat in van Gogh style").images[0]', self.sources[367])

    def test_generative_parameters_forms_axes_and_goals(self):
        # Бокс — Мюллер и наивный генератор.
        self.assertLine(19, 1, "sqrt(-2 ln U1)", "cell-19 radius")
        self.assertLine(19, 4, "X = R cos Θ", "cell-19 x")
        self.assertLine(21, 5, "двумя осями", "cell-21 subplots")
        self.assertLine(44, 15, "[3840,2]", "cell-44 dataset shape")
        self.assertLine(44, 26, "[1]", "cell-44 noise shape")
        self.assertLine(46, 12, "(x,y)", "cell-46 generator output")
        self.assertLine(52, 7, "[B,3840]", "cell-52 cdist shape")
        self.assertLine(52, 8, "ближайшей настоящей", "cell-52 min axis")
        self.assertLine(63, 7, "1000", "cell-63 generated length")
        self.assertLine(63, 8, "len(pairs)", "cell-63 truncation to real count")
        self.assertLine(63, 19, "x∈[-1.1,1.1]", "cell-63 axis limits")
        self.assertLine(54, 10, "обычный тензор", "cell-54 targets is not buffer")
        self.assertLine(54, 10, "не зарегистрированный буфер", "cell-54 targets not buffer wording")
        self.assertLine(104, 39, "latent_dim=100", "cell-104 reused for DCGAN noise dim")
        self.assertLine(140, 10, "не `momentum`", "cell-140 BatchNorm positional eps")

        # GAN для параболы.
        self.assertLine(88, 2, "latent_space=10, hidden_dim=50", "cell-88 dimensions")
        self.assertLine(104, 12, "вручную", "cell-104 manual steps")
        self.assertLine(104, 16, "BCELoss", "cell-104 BCE")
        self.assertLine(104, 77, "0.5", "cell-104 averaged disc loss")
        self.assertLine(104, 86, "Переворот", "cell-104 flip label")
        self.assertLine(104, 87, "накапливаются", "cell-104 generator gradients in D")
        self.assertLine(104, 68, "без графа автограда", "cell-104 fake no grad")
        self.assertLine(108, 13, "lr=3e-4", "cell-108 defaults")
        self.assertLine(110, 1, "те же", "cell-110 same generator objects")

        # Внешний DCGAN zoo.
        self.assertLine(128, 1, "120", "cell-128 input channels")
        self.assertLine(130, 1, "21", "cell-130 decision channels")
        self.assertLine(131, 10, "[-1,1]", "cell-131 clamp range")
        self.assertLine(131, 11, "[0,1]", "cell-131 normalization")

        # DCGAN на Fashion-MNIST.
        self.assertLine(135, 4, "β1=0.5", "cell-135 beta1")
        self.assertLine(135, 7, "32×32", "cell-135 image size")
        self.assertLine(139, 6, "2H", "cell-139 stride formula")
        self.assertLine(139, 20, "8", "cell-139 init_size")
        self.assertLine(139, 21, "8192", "cell-139 linear size")
        self.assertLine(140, 10, "eps", "cell-140 BatchNorm second arg eps")
        self.assertLine(140, 10, "0.8", "cell-140 eps value")
        self.assertLine(140, 30, "32 // 16 = 2", "cell-140 ds_size")
        self.assertLine(140, 31, "128·2·2 = 512", "cell-140 adv layer input")
        self.assertLine(143, 6, "nrow=10", "cell-143 grid row")
        self.assertLine(143, 6, "минимуму и максимуму", "cell-143 normalize")
        self.assertLine(145, 13, "32×32", "cell-145 Pad")
        self.assertLine(145, 16, "[-1,1]", "cell-145 Normalize")
        self.assertLine(146, 3, "безусловный", "cell-146 not cGAN yet")
        self.assertLine(155, 6, "на месте", "cell-155 spectral_norm in place")
        self.assertLine(155, 6, "module.training", "cell-155 power iteration only in training")
        self.assertLine(155, 6, "eval", "cell-155 eval uses stored u,v")
        self.assertLine(155, 6, "n_power_iterations=1", "cell-155 default power iterations")
        self.assertLine(156, 10, "в `eval` — нет", "cell-156 spectral norm eval")
        self.assertLine(140, 10, "а не `momentum`", "cell-140 BatchNorm eps vs momentum")
        self.assertLine(132, 1, "2400×300", "cell-132 saved figure size")
        self.assertLine(156, 10, "дискриминатора", "cell-156 only discriminator")

        # Внешняя CIFAR-10 DCGAN и метрики.
        self.assertLine(188, 6, "weights_only", "cell-188 weights_only")
        self.assertLine(190, 8, "x/2", "cell-190 first Normalize")
        self.assertLine(190, 9, "x/2 + 0.5", "cell-190 second Normalize")
        self.assertLine(190, 13, "[16,100,1,1]", "cell-190 noise shape")
        self.assertLine(194, 3, "[0,1]", "cell-194 no Normalize")
        self.assertLine(194, 10, "16", "cell-194 last batch")
        self.assertLine(198, 22, "64", "cell-198 FID_64")
        self.assertLine(198, 25, "2048", "cell-198 FID_2048")
        self.assertLine(198, 36, "uint8", "cell-198 IS input")
        self.assertLine(198, 39, "последний батч", "cell-198 self.fake overwritten")
        self.assertLine(198, 48, "mean, std", "cell-198 IS compute tuple")
        self.assertLine(201, 6, "37.375", "cell-201 saved FID_2048")
        self.assertLine(200, 1, "lightning_logs", "cell-200 default Lightning log dir")
        self.assertLine(131, 8, "64,64", "cell-131 zoo generator output shape")
        self.assertLine(210, 3, "128", "cell-210 embedding dim")

    def test_diffusion_parameters_schedules_and_metrics(self):
        self.assertLine(239, 3, "линейное", "cell-239 linear default")
        self.assertLine(241, 1, "beta_end=0.02", "cell-241 repr")
        self.assertLine(245, 23, "sqrt(ᾱ_t)", "cell-245 add_noise formula")
        self.assertLine(245, 23, "0.913", "cell-245 alpha_bar at t=90")
        self.assertLine(245, 20, "t = 0, 10, …, 90", "cell-245 timesteps")
        self.assertLine(250, 3, "произведение", "cell-250 alphas_cumprod")
        self.assertLine(250, 11, "4.0e-5", "cell-250 final alpha_bar")
        self.assertLine(252, 2, "0.492", "cell-252 cosine alpha_bar at 500")
        self.assertLine(253, 7, "0.999", "cell-253 cosine cap")
        self.assertLine(253, 7, "ниже", "cell-253 cosine below linear")
        self.assertLine(253, 7, "889", "cell-253 cosine beta intersection left")
        self.assertLine(253, 7, "890", "cell-253 cosine beta intersection right")
        self.assertLine(253, 13, "0.492", "cell-253 cosine alpha_hat at 500")
        self.assertLine(253, 13, "2.4e-9", "cell-253 cosine alpha_hat at 999")
        self.assertLine(264, 4, "safetensors", "cell-264 weights format")
        self.assertLine(266, 1, "sample_size=256", "cell-266 config")
        self.assertLine(266, 1, "AttnDownBlock2D", "cell-266 down attention")
        self.assertLine(273, 1, "time_emb_proj", "cell-273 time embedding projection")
        self.assertLine(281, 3, "999", "cell-281 arange count")
        self.assertLine(281, 4, "[999,128]", "cell-281 embedding shape")
        self.assertLine(290, 3, "i//100", "cell-290 grid position")
        self.assertLine(291, 7, "x_T", "cell-291 initial noise")
        self.assertLine(291, 15, "google/ddpm-cat-256", "cell-291 scheduler config")
        self.assertLine(291, 15, "линейное", "cell-291 loaded linear schedule")
        self.assertLine(291, 15, "beta_start=0.0001", "cell-291 beta start")
        self.assertLine(291, 15, "beta_end=0.02", "cell-291 beta end")
        self.assertLine(298, 11, "warmup-шагов равно 500", "cell-298 config field vs actual")
        self.assertLine(291, 18, "999", "cell-291 reverse starts at 999")
        self.assertLine(291, 24, "x_t → x_{t-1}", "cell-291 reverse step")
        self.assertLine(298, 4, "поля", "cell-298 dataclass fields")
        self.assertLine(298, 11, "500", "cell-298 warmup field")
        self.assertLine(298, 21, "через класс", "cell-298 class attrs")
        self.assertLine(300, 5, "{}", "cell-300 empty JSON")
        self.assertLine(303, 14, "4 головы", "cell-303 attention heads")
        self.assertLine(303, 18, "7×7", "cell-303 AttnDown resolution")
        self.assertLine(303, 23, "28×28", "cell-303 AttnUp resolution")
        self.assertLine(305, 1, "1→32", "cell-305 conv_in")
        self.assertLine(307, 2, "[1, 1, 28, 28]", "cell-307 input shape")
        self.assertLine(308, 1, "[1, 1, 28, 28]", "cell-308 output shape")
        self.assertLine(310, 2, "squaredcos_cap_v2", "cell-310 cosine scheduler")
        self.assertLine(312, 2, "sqrt(ᾱ_t)", "cell-312 signal coefficient")
        self.assertLine(312, 5, "sqrt(1-ᾱ_t)", "cell-312 noise coefficient")
        self.assertLine(312, 9, "ничего не рисует", "cell-312 empty plt.plot")
        self.assertLine(315, 3, "MSE", "cell-315 loss")
        self.assertLine(315, 6, "1.1921", "cell-315 saved loss")
        self.assertLine(317, 10, "469", "cell-317 warmup steps")
        self.assertLine(317, 13, "9380", "cell-317 scheduled steps")
        self.assertLine(317, 13, "4690", "cell-317 actual steps")
        self.assertLine(319, 11, "42", "cell-319 eval seed")
        self.assertLine(319, 15, "10×10", "cell-319 grid")
        self.assertLine(319, 22, "0000.png", "cell-319 filename format")
        self.assertLine(319, 22, "0009.png", "cell-319 actual saved filename")
        self.assertLine(319, 11, "scheduler.step", "cell-319 generator also used in scheduler")
        self.assertLine(323, 14, "fp16", "cell-323 mixed precision")
        self.assertLine(323, 23, "AttributeError", "cell-323 missing hub_model_id")
        self.assertLine(323, 61, "x_t", "cell-323 add_noise")
        self.assertLine(323, 53, "0…999", "cell-323 timestep range")
        self.assertLine(323, 66, "MSE", "cell-323 noise MSE")
        self.assertLine(323, 69, "1.0", "cell-323 clip norm")
        self.assertLine(323, 71, "каждом батче", "cell-323 scheduler per batch")
        self.assertLine(323, 93, "0009.png", "cell-323 saved sample name")
        self.assertLine(328, 12, "step", "cell-328 remove step tag")
        self.assertLine(328, 24, "loss", "cell-328 two panels")
        self.assertLine(328, 33, "логарифмическую", "cell-328 log y")
        self.assertLine(330, 4, "закомментирована", "cell-330 no training")
        self.assertLine(333, 5, "0009.png", "cell-333 reads 0009")
        self.assertLine(335, 1, "loss", "cell-335 log plot")
        self.assertLine(362, 3, "291", "cell-362 device redefined")
        self.assertLine(366, 1, "AutoencoderKL", "cell-366 VAE component")
        self.assertLine(367, 5, "num_inference_steps=50", "cell-367 requested PNDM steps")
        self.assertLine(367, 5, "51", "cell-367 actual U-Net calls")
        self.assertLine(367, 5, "skip_prk_steps=True", "cell-367 PNDM config")
        self.assertLine(367, 5, "961", "cell-367 duplicated PNDM timestep")
        self.assertLine(367, 5, "7.5", "cell-367 guidance")
        self.assertLine(367, 5, "512×512", "cell-367 resolution")
        self.assertLine(367, 6, "512x512", "cell-367 output PIL size")

    def test_calls_and_keywords_match_context(self):
        calls = l13_explanations.CALLS
        keywords = l13_explanations.KEYWORDS
        self.assertIn("add_noise", calls)
        self.assertIn("x_0", calls["add_noise"])
        self.assertIn("на месте", calls["spectral_norm"])
        self.assertIn("module.training", calls["spectral_norm"])
        self.assertIn("eval", calls["spectral_norm"])
        self.assertIn("alphas_cumprod", calls["DDPMScheduler"])
        self.assertIn("eps", calls["BatchNorm2d"])
        self.assertIn("64, 192, 768 или 2048", keywords["feature"])
        self.assertIn("0.5", keywords["mean"])
        self.assertIn("не вычитает", keywords["mean"])
        self.assertIn("std=2", keywords["mean"])
        self.assertNotIn("mean=0` делит", keywords["mean"])
        self.assertIn("accelerator.log", keywords["step"])
        self.assertIn("pd.DataFrame", keywords["data"])
        self.assertIn("torch.min", keywords["dim"])
        self.assertIn("safetensors", keywords["use_safetensors"])
        self.assertIn("469", keywords["num_warmup_steps"])
        self.assertIn("4690", keywords["num_training_steps"])
        self.assertIn("16", keywords["drop_last"])
        self.assertIn("1000", keywords["num_train_timesteps"])
        self.assertIn("squaredcos_cap_v2", keywords["beta_schedule"])
        self.assertIn("max_epochs=0", keywords["max_epochs"])
        self.assertIn("BCELoss", keywords["dtype"])
        self.assertIn("100", keywords["nz"])
        self.assertIn("100", keywords["batch_size"])
        self.assertIn("1e-3", keywords["lr"])
        self.assertIn("(0.5, 0.999)", keywords["betas"])
        self.assertIn("ParabolaDS", keywords["noise_in_place"])

    def test_delete_statement_is_supported_by_static_ast(self):
        group = explain_cell("del model", {})[0]
        self.assertIn("del model", group["summary"])
        self.assertEqual(group["start"], 0)
        self.assertEqual(group["end"], 0)
        # Явная подсказка ячейки 131 заменяет общее описание.
        self.assertLine(131, 13, "Удаляет ссылку", "cell-131 del model")

    def test_explanations_route_and_live_mode(self):
        self.assertEqual(l13_explanations.INDEX, 12)
        self.assertEqual(set(live.LECTURES), set(range(15)))
        module = importlib.import_module("backend.app")
        paths = [getattr(route, "path", "") for route in module.app.routes]
        self.assertIn("/api/course/{index}/explanations", paths)
        self.assertIn("/api/course/{index}/markdown-explanations", paths)
        self.assertLess(
            paths.index("/api/course/{index}/markdown-explanations"),
            paths.index("/api/course/{index}/{chapter}"),
        )
        result = module.course_explanations(12)
        self.assertEqual(set(result), {"explanations"})
        self.assertEqual(len(result["explanations"]), 93)
        self.assertEqual(result["explanations"][104], self.explanations[104])
        self.assertEqual(result["explanations"][325], [])
        self.assertEqual(module.course_markdown_explanations(12), {"blocks": {}})
        for index in (1, 2, 15, 16):
            with self.assertRaises(HTTPException) as error:
                module.course_explanations(index)
            self.assertEqual(error.exception.status_code, 404)
        for index in (1, 2, 15, 16):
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
            self.assertEqual(len(l12_explanations.markdown_sources()), 1)


if __name__ == "__main__":
    unittest.main()
