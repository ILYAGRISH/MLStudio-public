import io
import math
import re
import tempfile
import time
import unittest
import zipfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "storage" / "datasets" / "bbc" / "raw" / "bbc-fulltext.zip"
CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
TOKEN_RE = re.compile(r"[a-z0-9]+")
SKIP_TORCH = "PyTorch не установлен; запустите тесты в .venv-nn"
SKIP_REAL = "Нет PyTorch или архива storage/datasets/bbc/raw/bbc-fulltext.zip"


def base_config(**overrides):
    cfg = dict(
        architecture="news",
        hidden=32,
        heads=2,
        length=32,
        epochs=1,
        rate=0.003,
        seed=42,
        positions=True,
    )
    cfg.update(overrides)
    return cfg


def synthetic_text(category, index, tail=""):
    """A 34+ token document whose first 32 tokens uniquely identify it."""
    first = (
        ["headline", category, f"{category}doc{index}"]
        + [f"{category}head{k}" for k in range(8)]
        + [f"{category}doc{index}word{k}" for k in range(21)]
    )
    assert len(first) == 32
    rest = [f"{category}only{index}mark", f"{category}sharedtopic"]
    if tail:
        rest.append(tail)
    return " ".join(first + rest)


def make_synthetic_archive(path, per_class=12):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bbc/", b"")
        for category in CLASSES:
            for index in range(per_class):
                text = synthetic_text(category, index)
                archive.writestr(f"bbc/{category}/{index:03d}.txt", text.encode("latin1"))
            duplicate = synthetic_text(category, 0, tail=f"{category}duptail")
            archive.writestr(f"bbc/{category}/999.txt", duplicate.encode("latin1"))


def recursive_types(value):
    if isinstance(value, dict):
        result = {"dict"}
        for key, item in value.items():
            if not isinstance(key, str):
                result.add("key:" + type(key).__name__)
            result |= recursive_types(item)
        return result
    if isinstance(value, (list, tuple)):
        result = {type(value).__name__}
        for item in value:
            result |= recursive_types(item)
        return result
    return {type(value).__name__}


def manual_tfidf(inputs, labels, vocab_size):
    """Independent float64 implementation of smooth-IDF + normalized centroids."""
    rows = inputs.tolist()
    counts = []
    for row in rows:
        vector = [0.0] * vocab_size
        for token_id in row:
            if token_id >= 2:
                vector[token_id] += 1.0
        counts.append(vector)
    documents = len(counts)
    document_frequency = [
        sum(1 for vector in counts if vector[column] > 0)
        for column in range(vocab_size)
    ]
    idf = [
        (math.log((1.0 + documents) / (1.0 + document_frequency[column])) + 1.0)
        if column >= 2 else 0.0
        for column in range(vocab_size)
    ]
    vectors = []
    for vector in counts:
        weighted = [vector[column] * idf[column] for column in range(vocab_size)]
        norm = math.sqrt(sum(value * value for value in weighted))
        vectors.append([value / norm if norm else 0.0 for value in weighted])
    label_list = labels.tolist()
    centroids = []
    for class_index in range(5):
        members = [vectors[row] for row, label in enumerate(label_list)
                   if label == class_index]
        centroid = [
            sum(vector[column] for vector in members) / len(members)
            if members else 0.0
            for column in range(vocab_size)
        ]
        norm = math.sqrt(sum(value * value for value in centroid))
        centroids.append([value / norm if norm else 0.0 for value in centroid])
    return idf, centroids


def manual_cosine_scores(tokens, vocab, idf, centroids):
    counts = [0.0] * len(idf)
    for token in tokens:
        token_id = vocab.get(token)
        if token_id is not None and token_id >= 2:
            counts[token_id] += 1.0
    vector = [counts[index] * idf[index] for index in range(len(idf))]
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return [sum(vector[column] * centroid[column] for column in range(len(idf)))
            for centroid in centroids]


def fake_scores(macro_f1, accuracy=0.5):
    matrix = [[0] * 5 for _ in range(5)]
    matrix[0][0] = 1
    return {
        "transformer": {"accuracy": accuracy, "macro_f1": macro_f1, "confusion": matrix},
        "tfidf": {"accuracy": 0.4, "macro_f1": 0.3, "confusion": [row[:] for row in matrix]},
    }


@unittest.skipIf(torch is None, SKIP_TORCH)
class NewsModelUnitTests(unittest.TestCase):
    def test_config_validation_and_model_structure(self):
        from backend import news_model as news

        normalized = news.validate_config(base_config(hidden=64, heads=4, length=96,
                                                       rate=0.02, seed=1_000_000))
        self.assertEqual(set(normalized), {
            "architecture", "hidden", "heads", "length", "epochs", "rate", "seed",
            "positions"})
        self.assertEqual(normalized["architecture"], "news")
        self.assertEqual(normalized["rate"], 0.02)

        cases = [
            ({"architecture": "char"}, "architecture"),
            ({"hidden": 48}, "hidden"),
            ({"hidden": True}, "hidden"),
            ({"heads": 3}, "heads"),
            ({"length": 48}, "length"),
            ({"epochs": 0}, "epochs"),
            ({"epochs": 26}, "epochs"),
            ({"rate": 0.00001}, "rate"),
            ({"rate": 0.021}, "rate"),
            ({"rate": True}, "rate"),
            ({"seed": -1}, "seed"),
            ({"seed": 1_000_001}, "seed"),
            ({"positions": 1}, "positions"),
            ({"positions": "true"}, "positions"),
        ]
        for overrides, needle in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(news.NewsError) as caught:
                    news.validate_config(base_config(**overrides))
                self.assertIn(needle, str(caught.exception))
        missing = base_config()
        missing.pop("heads")
        with self.assertRaises(news.NewsError) as caught:
            news.validate_config(missing)
        self.assertIn("heads", str(caught.exception))

        cfg = base_config(hidden=32, heads=4, length=64, positions=True)
        news.configure_cpu(7)
        self.assertEqual(torch.get_num_threads(), 2)
        model = news.build_model(cfg, 50)
        self.assertIsInstance(model, torch.nn.Module)
        attention = [module for module in model.modules()
                     if isinstance(module, torch.nn.MultiheadAttention)]
        self.assertEqual(len(attention), 1)
        self.assertEqual(attention[0].dropout, 0.0)
        self.assertFalse(any(isinstance(module, torch.nn.Dropout)
                             for module in model.modules()))
        self.assertTrue(any(isinstance(module, torch.nn.LayerNorm)
                            for module in model.modules()))
        self.assertTrue(all(parameter.device.type == "cpu"
                            for parameter in model.parameters()))
        self.assertTrue(any("position" in name for name, _ in model.named_parameters()))

        without_positions = news.build_model(dict(cfg, positions=False), 50)
        self.assertFalse(any("position" in name
                             for name, _ in without_positions.named_parameters()))
        self.assertLess(sum(p.numel() for p in without_positions.parameters()),
                        sum(p.numel() for p in model.parameters()))

        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor([[2, 3, 4, 0, 0]], dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (1, 5))
        self.assertTrue(torch.isfinite(logits).all())

    def test_padding_mask_and_predict_attention(self):
        from backend import news_model as news

        vocab = {"<pad>": 0, "<unk>": 1}
        words = ["alpha", "beta", "gamma", "delta", "match", "news", "sport",
                 "tech", "business", "politics"]
        for index, word in enumerate(words, start=2):
            vocab[word] = index
        cfg = base_config(hidden=32, heads=2, length=32, positions=True)
        news.configure_cpu(21)
        model = news.build_model(cfg, len(vocab))
        model.eval()

        real_ids = [2, 3, 4, 5, 6]
        padded = torch.tensor([real_ids + [0] * (32 - len(real_ids))], dtype=torch.long)
        unpadded = torch.tensor([real_ids], dtype=torch.long)
        with torch.no_grad():
            logits_padded, weights_padded = model(padded, need_attention=True)
            logits_short, weights_short = model(unpadded, need_attention=True)
        self.assertEqual(tuple(weights_padded.shape), (1, 2, 32, 32))
        self.assertEqual(tuple(weights_short.shape), (1, 2, 5, 5))
        self.assertTrue(torch.allclose(logits_padded, logits_short, atol=1e-6))
        self.assertTrue(torch.allclose(weights_padded[:, :, :5, :5], weights_short,
                                       atol=1e-6))
        # PAD keys receive exactly zero attention from real queries.
        self.assertEqual(float(weights_padded[:, :, :5, 5:].abs().max()), 0.0)
        self.assertTrue(torch.allclose(weights_padded[:, :, :5, :5].sum(dim=-1),
                                       torch.ones(1, 2, 5), atol=1e-6))

        # Fit a tiny valid baseline using all five classes.
        train_ids = torch.zeros((5, 32), dtype=torch.long)
        train_ids[0, :3] = torch.tensor([2, 3, 4])
        train_ids[1, :2] = torch.tensor([5, 6])
        train_ids[2, 0] = 7
        train_ids[3, :2] = torch.tensor([8, 9])
        train_ids[4, :2] = torch.tensor([10, 11])
        baseline = news._fit_tfidf(train_ids, torch.arange(5), len(vocab))

        first = (["alpha", "beta", "unknownword", "sport"]
                 + ["news", "match"] * 14)
        self.assertEqual(len(first), 32)
        full_tokens = TOKEN_RE.findall(
            (" ".join(first) + " extraone extratwo").lower())
        result = news.predict(model, vocab, baseline, cfg,
                              " ".join(first) + " extraone extratwo")
        self.assertEqual(result["tokens"], full_tokens[:32])
        self.assertEqual(result["total"], 34)
        self.assertEqual(result["known"], 31)  # unknownword + two tail tokens
        self.assertNotIn("<pad>", result["tokens"])
        self.assertEqual(len(result["transformer"]), 5)
        self.assertAlmostEqual(sum(result["transformer"]), 1.0, places=6)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in result["transformer"]))
        self.assertEqual(len(result["tfidf"]), 5)
        expected_tfidf = manual_cosine_scores(
            result["tokens"], vocab, baseline["idf"].tolist(),
            baseline["centroids"].tolist())
        for actual, expected in zip(result["tfidf"], expected_tfidf):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(len(result["attention"]), 2)
        for row in result["attention"]:
            self.assertEqual(len(row), 32)
            self.assertAlmostEqual(sum(row), 1.0, places=6)
            self.assertTrue(all(value >= 0.0 for value in row))

        # Attention equals raw MHA weights averaged over real queries/keys only.
        actual_ids = torch.tensor(
            [[vocab.get(token, 1) for token in result["tokens"]]], dtype=torch.long)
        with torch.no_grad():
            _, raw_weights = model(actual_ids, need_attention=True)
        expected_attention = raw_weights[0, :, :32, :32].mean(dim=1)
        expected_attention = expected_attention / expected_attention.sum(
            dim=-1, keepdim=True).clamp_min(1e-12)
        self.assertTrue(torch.allclose(torch.tensor(result["attention"]),
                                       expected_attention, atol=1e-6))

        # Tokens after the length limit do not change the prediction.
        longer = news.predict(model, vocab, baseline, cfg,
                              " ".join(first) + " extraone extratwo extra_three")
        self.assertEqual(longer["total"], 36)  # extra_three -> extra, three
        self.assertEqual(longer["tokens"], result["tokens"])
        self.assertEqual(longer["known"], result["known"])
        for key in ("transformer", "tfidf", "attention"):
            if key == "attention":
                self.assertEqual(longer[key], result[key])
            else:
                for left, right in zip(longer[key], result[key]):
                    self.assertAlmostEqual(left, right, places=6)

        short = news.predict(model, vocab, baseline, cfg, "alpha unknownword match")
        self.assertEqual(short["tokens"], ["alpha", "unknownword", "match"])
        self.assertEqual(short["total"], 3)
        self.assertEqual(short["known"], 2)
        self.assertEqual(len(short["attention"]), 2)
        for row in short["attention"]:
            self.assertEqual(len(row), 3)
            self.assertAlmostEqual(sum(row), 1.0, places=6)

        unknown = news.predict(model, vocab, baseline, cfg, "zzz qqq")
        self.assertEqual(unknown["known"], 0)
        self.assertEqual(unknown["tfidf"], [0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(unknown["transformer"]), 1.0, places=6)

        empty = news.predict(model, vocab, baseline, cfg, "!!! --- ... %")
        self.assertEqual(empty["tokens"], [])
        self.assertEqual(empty["total"], 0)
        self.assertEqual(empty["known"], 0)
        self.assertEqual(len(empty["transformer"]), 5)
        self.assertAlmostEqual(sum(empty["transformer"]), 1.0, places=6)
        self.assertEqual(empty["tfidf"], [0.0] * 5)
        self.assertEqual(empty["attention"], [[], []])

        # Model mode is preserved by predict.
        model.train()
        news.predict(model, vocab, baseline, cfg, "alpha beta")
        self.assertTrue(model.training)
        model.eval()
        news.predict(model, vocab, baseline, cfg, "alpha beta")
        self.assertFalse(model.training)

    def test_classification_metrics(self):
        from backend import news_model as news

        metrics = news.classification_metrics([0, 0, 1, 1, 2], [0, 1, 1, 2, 2])
        self.assertEqual(metrics["confusion"], [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        expected_f1 = (2.0 / 3.0 + 0.5 + 2.0 / 3.0) / 5.0
        self.assertAlmostEqual(metrics["macro_f1"], expected_f1)
        self.assertTrue(all(isinstance(row, list) and all(
            isinstance(value, int) and not isinstance(value, bool) for value in row)
            for row in metrics["confusion"]))
        self.assertIsInstance(metrics["accuracy"], float)
        self.assertIsInstance(metrics["macro_f1"], float)

        empty = news.classification_metrics([], [])
        self.assertEqual(empty["accuracy"], 0.0)
        self.assertEqual(empty["macro_f1"], 0.0)
        self.assertEqual(empty["confusion"], [[0] * 5 for _ in range(5)])

        with self.assertRaises(news.NewsError):
            news.classification_metrics([0, 1], [0])
        with self.assertRaises(news.NewsError):
            news.classification_metrics([5], [0])

    def test_demo_keeps_first_best_and_never_evaluates_test(self):
        from backend import news_model as news

        fake_data = {
            "vocab": {"<pad>": 0, "<unk>": 1, "alpha": 2},
            "train": {}, "validation": {}, "test": {},
        }
        cfg = base_config(epochs=3, rate=0.001, seed=1)
        first = fake_scores(0.6)
        tied = fake_scores(0.6, accuracy=0.9)
        lower = fake_scores(0.5)

        calls = []

        def fake_evaluate(model, data, passed_cfg, split):
            calls.append(split)
            return [first, tied, lower][len(calls) - 1]

        output = io.StringIO()
        with mock.patch.object(news, "prepare", return_value=fake_data), \
                mock.patch.object(news, "train_epoch", side_effect=[0.5, 0.4, 0.3]), \
                mock.patch.object(news, "evaluate", side_effect=fake_evaluate), \
                redirect_stdout(output):
            result = news.demo(cfg, "unused.zip")
        self.assertIs(result, first)
        self.assertEqual(calls, ["validation", "validation", "validation"])
        self.assertIn("лучшая эпоха 01", output.getvalue())
        self.assertIn("tfidf", output.getvalue())

        calls.clear()
        scores = [fake_scores(0.5), fake_scores(0.7), fake_scores(0.6)]
        output = io.StringIO()
        with mock.patch.object(news, "prepare", return_value=fake_data), \
                mock.patch.object(news, "train_epoch", side_effect=[0.5, 0.4, 0.3]), \
                mock.patch.object(
                    news, "evaluate",
                    side_effect=lambda model, data, passed_cfg, split: (
                        calls.append(split) or scores[len(calls) - 1])), \
                redirect_stdout(output):
            result = news.demo(cfg, "unused.zip")
        self.assertIs(result, scores[1])
        self.assertIn("лучшая эпоха 02", output.getvalue())
        self.assertNotIn("test", calls)


@unittest.skipIf(torch is None, SKIP_TORCH)
class NewsSyntheticArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archive = self.root / "mini-bbc.zip"
        make_synthetic_archive(self.archive)

    def tearDown(self):
        self.temporary.cleanup()

    def test_dedup_split_isolation_and_serializable_baseline(self):
        from backend import news_model as news

        cfg = base_config(hidden=32, heads=2, length=96, seed=3, positions=True)
        data = news.prepare(cfg, self.archive)
        self.assertEqual(set(data), {
            "train", "validation", "test", "vocab", "classes", "sizes", "baseline"})
        self.assertEqual(data["classes"], CLASSES)
        self.assertEqual(data["sizes"], {"train": 40, "validation": 5, "test": 15})
        self.assertEqual(sum(data["sizes"].values()), 60)
        self.assertLessEqual(len(data["vocab"]), news.MAX_VOCAB)
        self.assertEqual(data["vocab"]["<pad>"], 0)
        self.assertEqual(data["vocab"]["<unk>"], 1)
        self.assertEqual(set(data["vocab"].values()),
                         set(range(len(data["vocab"]))))

        for split in ("train", "validation", "test"):
            part = data[split]
            self.assertEqual(set(part), {"input_ids", "labels"})
            self.assertEqual(tuple(part["input_ids"].shape),
                             (data["sizes"][split], 96))
            self.assertEqual(tuple(part["labels"].shape), (data["sizes"][split],))
            self.assertTrue(bool((part["input_ids"][:, :32] > 0).all()))
            self.assertTrue(bool((part["input_ids"][:, 34:] == 0).all()))
            self.assertTrue(bool((part["labels"] >= 0).all()))
            self.assertTrue(bool((part["labels"] < 5).all()))

        records = news._load_unique_records(self.archive)
        train_indices, validation_indices, test_indices = news._stratified_split(records)
        self.assertEqual(len(records), 60)
        self.assertEqual([len(train_indices), len(validation_indices), len(test_indices)],
                         [40, 5, 15])

        def marker(path):
            match = re.search(r"bbc/([^/]+)/(\d+)\.txt$", path)
            return f"{match.group(1)}only{int(match.group(2))}mark"

        train_markers = {marker(records[index]["path"]) for index in train_indices}
        validation_markers = {marker(records[index]["path"])
                              for index in validation_indices}
        test_markers = {marker(records[index]["path"]) for index in test_indices}
        self.assertEqual(len(train_markers), 40)
        self.assertEqual(len(validation_markers), 5)
        self.assertEqual(len(test_markers), 15)
        self.assertTrue(train_markers <= set(data["vocab"]))
        self.assertFalse(validation_markers & set(data["vocab"]))
        self.assertFalse(test_markers & set(data["vocab"]))
        for category in CLASSES:
            self.assertNotIn(f"{category}duptail", data["vocab"])

        expected_idf, expected_centroids = manual_tfidf(
            data["train"]["input_ids"], data["train"]["labels"], len(data["vocab"]))
        baseline = data["baseline"]
        self.assertEqual(set(baseline), {"idf", "centroids"})
        self.assertEqual(tuple(baseline["idf"].shape), (len(data["vocab"]),))
        self.assertEqual(tuple(baseline["centroids"].shape), (5, len(data["vocab"])))
        self.assertTrue(torch.allclose(baseline["idf"],
                                       torch.tensor(expected_idf, dtype=torch.float32),
                                       atol=1e-5))
        self.assertTrue(torch.allclose(baseline["centroids"],
                                       torch.tensor(expected_centroids, dtype=torch.float32),
                                       atol=1e-5))
        self.assertEqual(float(baseline["idf"][0]), 0.0)
        self.assertEqual(float(baseline["idf"][1]), 0.0)
        for class_index in range(5):
            norm = float(baseline["centroids"][class_index].norm())
            self.assertAlmostEqual(norm, 1.0, places=5)

        allowed = {"Tensor", "str", "int", "float", "bool", "list", "dict", "NoneType"}
        self.assertTrue(recursive_types(baseline) <= allowed)
        saved = self.root / "baseline.pt"
        torch.save(baseline, saved)
        loaded = torch.load(saved, weights_only=True)
        self.assertEqual(set(loaded), {"idf", "centroids"})
        self.assertTrue(torch.equal(loaded["idf"], baseline["idf"]))
        self.assertTrue(torch.equal(loaded["centroids"], baseline["centroids"]))
        prepared_path = self.root / "prepared.pt"
        torch.save(data, prepared_path)
        loaded_data = torch.load(prepared_path, weights_only=True)
        self.assertEqual(loaded_data["sizes"], data["sizes"])
        self.assertTrue(torch.equal(loaded_data["test"]["input_ids"],
                                    data["test"]["input_ids"]))

        # Dedup and split do not depend on cfg.length; cfg.seed never moves rows.
        short_cfg = base_config(length=32, seed=999, positions=False)
        short = news.prepare(short_cfg, self.archive)
        self.assertEqual(short["sizes"], data["sizes"])
        for split in ("train", "validation", "test"):
            self.assertTrue(torch.equal(short[split]["labels"], data[split]["labels"]))
        seeded = news.prepare(dict(short_cfg, seed=12345, positions=True), self.archive)
        self.assertEqual(seeded["sizes"], short["sizes"])
        self.assertEqual(seeded["vocab"], short["vocab"])
        for split in ("train", "validation", "test"):
            self.assertTrue(torch.equal(seeded[split]["labels"], short[split]["labels"]))
            self.assertTrue(torch.equal(seeded[split]["input_ids"],
                                        short[split]["input_ids"]))
        self.assertTrue(torch.equal(seeded["baseline"]["idf"], short["baseline"]["idf"]))
        self.assertTrue(torch.equal(seeded["baseline"]["centroids"],
                                    short["baseline"]["centroids"]))

    def test_training_evaluate_and_predict_consistency(self):
        from backend import news_model as news

        cfg = base_config(hidden=32, heads=2, length=64, rate=0.005, seed=5,
                          positions=True)
        data = news.prepare(cfg, self.archive)
        news.configure_cpu(cfg["seed"])
        model = news.build_model(cfg, len(data["vocab"]))
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["rate"])
        self.assertTrue(model.training)
        loss = news.train_epoch(model, optimizer, data, cfg, 1)
        self.assertIsInstance(loss, float)
        self.assertTrue(math.isfinite(loss))
        self.assertGreater(loss, 0.0)

        validation = news.evaluate(model, data, cfg, "validation")
        self.assertEqual(set(validation), {"transformer", "tfidf"})
        for name in ("transformer", "tfidf"):
            self.assertEqual(set(validation[name]),
                             {"accuracy", "macro_f1", "confusion"})
            self.assertGreaterEqual(validation[name]["accuracy"], 0.0)
            self.assertLessEqual(validation[name]["accuracy"], 1.0)
            self.assertGreaterEqual(validation[name]["macro_f1"], 0.0)
            self.assertLessEqual(validation[name]["macro_f1"], 1.0)
            self.assertEqual(len(validation[name]["confusion"]), 5)
            self.assertEqual(sum(map(sum, validation[name]["confusion"])),
                             data["sizes"]["validation"])
        self.assertTrue(model.training)  # evaluate restores the mode

        model.eval()
        with torch.no_grad():
            transformer_pred = model(data["validation"]["input_ids"]).argmax(dim=1)
        labels = data["validation"]["labels"]
        expected_transformer = news.classification_metrics(labels, transformer_pred)
        self.assertEqual(validation["transformer"], expected_transformer)

        scores = news._tfidf_scores(data["validation"]["input_ids"], data["baseline"])
        expected_tfidf = news.classification_metrics(labels, scores.argmax(dim=1))
        self.assertEqual(validation["tfidf"], expected_tfidf)
        evaluation = news.evaluate(model, data, cfg, "validation")
        self.assertFalse(model.training)  # model started in eval mode
        self.assertEqual(evaluation, validation)

        with self.assertRaises(news.NewsError):
            news.evaluate(model, data, cfg, "unknown")

        long_text = " ".join(
            [synthetic_text("sport", 0), "zzzunknown"] + ["headline alpha beta"] * 20)
        all_tokens = TOKEN_RE.findall(long_text.lower())
        result = news.predict(model, data["vocab"], data["baseline"], cfg, long_text)
        self.assertEqual(result["tokens"], all_tokens[:64])
        self.assertEqual(result["total"], len(all_tokens))
        self.assertGreater(result["total"], 64)
        self.assertEqual(result["known"],
                         sum(1 for token in result["tokens"]
                             if token in data["vocab"]))
        self.assertEqual(len(result["transformer"]), 5)
        self.assertAlmostEqual(sum(result["transformer"]), 1.0, places=6)
        expected_cosine = manual_cosine_scores(
            result["tokens"], data["vocab"], data["baseline"]["idf"].tolist(),
            data["baseline"]["centroids"].tolist())
        for actual, expected in zip(result["tfidf"], expected_cosine):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(len(result["attention"]), cfg["heads"])
        for row in result["attention"]:
            self.assertEqual(len(row), 64)
            self.assertAlmostEqual(sum(row), 1.0, places=6)
            self.assertTrue(all(value >= 0.0 for value in row))


@unittest.skipUnless(torch is not None and ARCHIVE.exists(), SKIP_REAL)
class NewsBBCRealTests(unittest.TestCase):
    def test_real_bbc_dedup_split_isolation_and_baseline(self):
        from backend import news_model as news

        with zipfile.ZipFile(ARCHIVE) as archive:
            documents = [name for name in archive.namelist()
                         if news.DOCUMENT_PATTERN.match(name)]
        self.assertEqual(len(documents), 2225)

        cfg = base_config(hidden=32, heads=2, length=64, seed=11, positions=True)
        data = news.prepare(cfg, ARCHIVE)
        self.assertEqual(data["classes"], CLASSES)
        self.assertEqual(data["sizes"], {"train": 1469, "validation": 313, "test": 320})
        self.assertEqual(sum(data["sizes"].values()), 2102)
        self.assertLessEqual(len(data["vocab"]), 8000)
        self.assertEqual(len(data["vocab"]), 8000)
        for split, size in data["sizes"].items():
            self.assertEqual(tuple(data[split]["input_ids"].shape), (size, 64))
            self.assertEqual(tuple(data[split]["labels"].shape), (size,))
            counts = torch.bincount(data[split]["labels"], minlength=5).tolist()
            self.assertEqual(sum(counts), size)
            self.assertTrue(all(count > 0 for count in counts))

        records = news._load_unique_records(ARCHIVE)
        self.assertEqual(len(records), 2102)
        train_indices, validation_indices, test_indices = news._stratified_split(records)
        self.assertEqual([len(train_indices), len(validation_indices), len(test_indices)],
                         [1469, 313, 320])
        # Every class keeps floor(70%) / floor(15%) / remainder; totals are fixed.
        per_class = Counter(record["category"] for record in records)
        self.assertEqual(per_class, {
            "business": 501, "entertainment": 365, "politics": 399,
            "sport": 502, "tech": 335,
        })
        train_counts = Counter(records[index]["category"] for index in train_indices)
        validation_counts = Counter(
            records[index]["category"] for index in validation_indices)
        test_counts = Counter(records[index]["category"] for index in test_indices)
        for category in CLASSES:
            total = per_class[category]
            expected_train = int(total * 0.70)
            expected_validation = int(total * 0.15)
            expected_test = total - expected_train - expected_validation
            self.assertEqual(train_counts[category], expected_train)
            self.assertEqual(validation_counts[category], expected_validation)
            self.assertEqual(test_counts[category], expected_test)
            self.assertAlmostEqual(train_counts[category] / total, 0.70, delta=0.01)
            self.assertAlmostEqual(validation_counts[category] / total, 0.15, delta=0.01)
            self.assertAlmostEqual(test_counts[category] / total, 0.15, delta=0.01)

        length = cfg["length"]
        train_tokens, validation_tokens, test_tokens = set(), set(), set()
        for index in train_indices:
            train_tokens.update(records[index]["tokens"][:length])
        for index in validation_indices:
            validation_tokens.update(records[index]["tokens"][:length])
        for index in test_indices:
            test_tokens.update(records[index]["tokens"][:length])
        validation_only = validation_tokens - train_tokens
        test_only = test_tokens - train_tokens
        self.assertTrue(validation_only)
        self.assertTrue(test_only)
        self.assertFalse(validation_only & set(data["vocab"]))
        self.assertFalse(test_only & set(data["vocab"]))

        other = news.prepare(dict(cfg, seed=987654), ARCHIVE)
        self.assertEqual(other["sizes"], data["sizes"])
        self.assertEqual(other["vocab"], data["vocab"])
        self.assertEqual(set(other["baseline"]), {"idf", "centroids"})
        for split in ("train", "validation", "test"):
            self.assertTrue(torch.equal(other[split]["input_ids"],
                                        data[split]["input_ids"]))
            self.assertTrue(torch.equal(other[split]["labels"], data[split]["labels"]))
        self.assertTrue(torch.equal(other["baseline"]["idf"],
                                    data["baseline"]["idf"]))
        self.assertTrue(torch.equal(other["baseline"]["centroids"],
                                    data["baseline"]["centroids"]))

        baseline = data["baseline"]
        self.assertTrue(torch.isfinite(baseline["idf"]).all())
        self.assertTrue(torch.isfinite(baseline["centroids"]).all())
        self.assertEqual(float(baseline["idf"][0]), 0.0)
        self.assertEqual(float(baseline["idf"][1]), 0.0)
        self.assertTrue(bool((baseline["idf"][2:] >= 1.0).all()))
        for class_index in range(5):
            self.assertAlmostEqual(float(baseline["centroids"][class_index].norm()),
                                   1.0, places=5)

        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "baseline.pt"
            torch.save(baseline, saved)
            loaded = torch.load(saved, weights_only=True)
        self.assertEqual(set(loaded), {"idf", "centroids"})
        self.assertTrue(torch.equal(loaded["idf"], baseline["idf"]))
        self.assertTrue(torch.equal(loaded["centroids"], baseline["centroids"]))
        allowed = {"Tensor", "str", "int", "float", "bool", "list", "dict", "NoneType"}
        self.assertTrue(recursive_types(loaded) <= allowed)

    def test_real_bbc_training_reproducible_evaluation_and_predict(self):
        from backend import news_model as news

        cfg = base_config(hidden=32, heads=2, length=64, epochs=1, rate=0.005,
                          seed=123, positions=True)
        data = news.prepare(cfg, ARCHIVE)

        def run_once():
            news.configure_cpu(cfg["seed"])
            model = news.build_model(cfg, len(data["vocab"]))
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["rate"])
            started = time.perf_counter()
            loss = news.train_epoch(model, optimizer, data, cfg, 1)
            elapsed = time.perf_counter() - started
            validation = news.evaluate(model, data, cfg, "validation")
            test = news.evaluate(model, data, cfg, "test")
            return loss, elapsed, model, validation, test

        loss_one, elapsed, model_one, validation_one, test_one = run_once()
        loss_two, _elapsed, model_two, validation_two, test_two = run_once()
        self.assertEqual(loss_one, loss_two)
        self.assertGreater(loss_one, 0.0)
        self.assertTrue(math.isfinite(loss_one))
        self.assertLess(elapsed, 15.0)
        for name, tensor in model_one.state_dict().items():
            self.assertTrue(torch.equal(tensor, model_two.state_dict()[name]), name)
        self.assertEqual(validation_one, validation_two)
        self.assertEqual(test_one, test_two)

        for evaluation, split in ((validation_one, "validation"), (test_one, "test")):
            self.assertEqual(set(evaluation), {"transformer", "tfidf"})
            for name in ("transformer", "tfidf"):
                metrics = evaluation[name]
                self.assertEqual(set(metrics), {"accuracy", "macro_f1", "confusion"})
                self.assertGreaterEqual(metrics["accuracy"], 0.0)
                self.assertLessEqual(metrics["accuracy"], 1.0)
                self.assertGreaterEqual(metrics["macro_f1"], 0.0)
                self.assertLessEqual(metrics["macro_f1"], 1.0)
                matrix = metrics["confusion"]
                self.assertEqual(len(matrix), 5)
                self.assertTrue(all(len(row) == 5 for row in matrix))
                self.assertTrue(all(isinstance(value, int) and not isinstance(value, bool)
                                    for row in matrix for value in row))
                self.assertEqual(sum(map(sum, matrix)), data["sizes"][split])
        # The honest train-only TF-IDF baseline is strong on real BBC.
        self.assertGreater(validation_one["tfidf"]["accuracy"], 0.85)
        self.assertGreater(test_one["tfidf"]["accuracy"], 0.85)
        self.assertGreater(test_one["transformer"]["accuracy"], 0.20)

        text = (
            "business shares rose after the company reported strong quarterly profit "
            * 8
        ) + " zzzunknownword"
        all_tokens = TOKEN_RE.findall(text.lower())
        result = news.predict(model_one, data["vocab"], data["baseline"], cfg, text)
        self.assertEqual(result["tokens"], all_tokens[:64])
        self.assertEqual(result["total"], len(all_tokens))
        self.assertGreater(result["total"], 64)
        self.assertEqual(result["known"],
                         sum(1 for token in result["tokens"]
                             if token in data["vocab"]))
        self.assertNotIn("<pad>", result["tokens"])
        self.assertEqual(len(result["transformer"]), 5)
        self.assertAlmostEqual(sum(result["transformer"]), 1.0, places=6)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in result["transformer"]))
        expected_cosine = manual_cosine_scores(
            result["tokens"], data["vocab"], data["baseline"]["idf"].tolist(),
            data["baseline"]["centroids"].tolist())
        for actual, expected in zip(result["tfidf"], expected_cosine):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(len(result["attention"]), cfg["heads"])
        for row in result["attention"]:
            self.assertEqual(len(row), 64)
            self.assertAlmostEqual(sum(row), 1.0, places=6)
            self.assertTrue(all(value >= 0.0 for value in row))

    def test_real_bbc_demo_selects_best_validation_without_test(self):
        from backend import news_model as news

        cfg = base_config(hidden=32, heads=2, length=32, epochs=2, rate=0.005,
                          seed=42, positions=True)
        recorded = []
        original_evaluate = news.evaluate

        def recording_evaluate(model, data, passed_cfg, split):
            result = original_evaluate(model, data, passed_cfg, split)
            recorded.append((split, result))
            return result

        output = io.StringIO()
        with mock.patch.object(news, "evaluate", side_effect=recording_evaluate), \
                redirect_stdout(output):
            result = news.demo(cfg, ARCHIVE)
        printed = output.getvalue()
        self.assertEqual(len(recorded), cfg["epochs"])
        self.assertEqual([split for split, _score in recorded], ["validation"] * cfg["epochs"])
        best = None
        for _split, scores in recorded:
            if best is None or (scores["transformer"]["macro_f1"]
                                > best["transformer"]["macro_f1"]):
                best = scores
        self.assertEqual(result, best)
        self.assertEqual(set(result), {"transformer", "tfidf"})
        self.assertIn("transformer", printed)
        self.assertIn("tfidf", printed)
        self.assertIn("validation", printed)
        self.assertIn("лучшая эпоха", printed)
        self.assertEqual(printed.count("эпоха 0"), 3)  # two epochs + final best line


if __name__ == "__main__":
    unittest.main()
