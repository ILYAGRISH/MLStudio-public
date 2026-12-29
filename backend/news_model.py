"""Self-contained L10 news classifier: tiny Transformer encoder vs TF-IDF.

The module is intentionally standalone: it uses only the Python standard
library and PyTorch on CPU.  It can be copied as a single .py file and never
runs code or touches files at import time.

Data (BBC full-text archive):
  * entries bbc/<category>/NNN.txt are read as latin1, headline included;
  * tokens are re.findall('[a-z0-9]+', text.lower());
  * duplicate documents are removed by their first 32 tokens, independently
    of cfg;
  * the stratified 70/15/15 split uses a fixed seed 42, independently of
    cfg['seed'];
  * vocabulary (at most 8000 entries including <pad>/<unk>) and TF-IDF are fit
    on the training split only; all splits use the first cfg['length'] tokens.

Model:
  token embedding + optional learned positions -> one
  nn.MultiheadAttention layer with PAD key mask -> residual + LayerNorm ->
  position-wise FFN -> residual + LayerNorm -> masked mean -> linear head.
  Dropout is zero everywhere.

TF-IDF baseline:
  smooth IDF = log((1 + N) / (1 + df)) + 1, raw term counts, L2-normalized
  documents, class centroids = mean of normalized class documents, each
  centroid L2-normalized; prediction is the maximum cosine score.
"""
import math
import os
import random
import re
import zipfile
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1
MAX_VOCAB = 8000
HIDDEN_SIZES = (32, 64)
HEAD_SIZES = (2, 4)
LENGTH_SIZES = (32, 64, 96)
EPOCHS_MIN = 1
EPOCHS_MAX = 25
RATE_MIN = 0.0001
RATE_MAX = 0.02
SEED_MIN = 0
SEED_MAX = 1_000_000
BATCH_SIZE = 64
THREADS = 2
DEDUP_TOKENS = 32
SPLIT_SEED = 42
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
DOCUMENT_PATTERN = re.compile(r"^bbc/([^/]+)/(\d+)\.txt$")
CONFIG_FIELDS = ("architecture", "hidden", "heads", "length", "epochs",
                 "rate", "seed", "positions")


class NewsError(ValueError):
    """Expected user, configuration, or data error."""


def _integer(source, name, low, high, where="cfg"):
    if name not in source:
        raise NewsError(f"В {where} нет поля {name}.")
    value = source[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NewsError(f"Поле {name} должно быть целым числом.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise NewsError(f"Поле {name} должно быть целым числом.")
        value = int(value)
    if not low <= value <= high:
        raise NewsError(f"Поле {name} должно быть от {low} до {high}.")
    return int(value)


def _number(source, name, low, high, where="cfg"):
    if name not in source:
        raise NewsError(f"В {where} нет поля {name}.")
    value = source[name]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise NewsError(f"Поле {name} должно быть числом.")
    value = float(value)
    if not low <= value <= high:
        raise NewsError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def validate_config(raw):
    """Validate cfg and return a normalized dictionary with the public fields."""
    if not isinstance(raw, dict):
        raise NewsError("Параметры должны быть словарём.")
    missing = [name for name in CONFIG_FIELDS if name not in raw]
    if missing:
        raise NewsError("В параметрах нет полей: " + ", ".join(missing) + ".")
    architecture = raw["architecture"]
    if not isinstance(architecture, str) or architecture.strip().lower() != "news":
        raise NewsError('Поле architecture должно быть "news".')

    hidden = _integer(raw, "hidden", min(HIDDEN_SIZES), max(HIDDEN_SIZES))
    if hidden not in HIDDEN_SIZES:
        raise NewsError("Поле hidden должно быть одним из: 32, 64.")
    heads = _integer(raw, "heads", min(HEAD_SIZES), max(HEAD_SIZES))
    if heads not in HEAD_SIZES:
        raise NewsError("Поле heads должно быть одним из: 2, 4.")
    length = _integer(raw, "length", min(LENGTH_SIZES), max(LENGTH_SIZES))
    if length not in LENGTH_SIZES:
        raise NewsError("Поле length должно быть одним из: 32, 64, 96.")
    epochs = _integer(raw, "epochs", EPOCHS_MIN, EPOCHS_MAX)
    rate = _number(raw, "rate", RATE_MIN, RATE_MAX)
    seed = _integer(raw, "seed", SEED_MIN, SEED_MAX)
    positions = raw["positions"]
    if not isinstance(positions, bool):
        raise NewsError("Поле positions должно быть true или false.")
    return {
        "architecture": "news",
        "hidden": hidden,
        "heads": heads,
        "length": length,
        "epochs": epochs,
        "rate": rate,
        "seed": seed,
        "positions": positions,
    }


def configure_cpu(seed):
    """Force deterministic two-thread CPU execution and seed PyTorch."""
    torch.set_num_threads(THREADS)
    value = int(seed) % (2 ** 63 - 1)
    torch.manual_seed(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def _archive_entries(path):
    """Return [(relative_path, category, tokens)] sorted by path."""
    path = os.fspath(path)
    if not os.path.exists(path):
        raise NewsError(f"Архив BBC не найден: {path}")
    entries = []
    if os.path.isdir(path):
        has_categories = any(os.path.isdir(os.path.join(path, name)) for name in CLASSES)
        root = path if has_categories else os.path.join(path, "bbc")
        for category in CLASSES:
            folder = os.path.join(root, category)
            if not os.path.isdir(folder):
                continue
            for filename in os.listdir(folder):
                if not re.fullmatch(r"\d+\.txt", filename):
                    continue
                full = os.path.join(folder, filename)
                with open(full, "rb") as handle:
                    text = handle.read().decode("latin1")
                relative = f"bbc/{category}/{filename}"
                entries.append((relative, category, _tokenize(text)))
    else:
        try:
            archive = zipfile.ZipFile(path)
        except zipfile.BadZipFile as exc:
            raise NewsError(f"Файл не является zip-архивом BBC: {path}") from exc
        with archive:
            names = []
            for name in archive.namelist():
                match = DOCUMENT_PATTERN.match(name)
                if match and match.group(1) in CLASSES:
                    names.append(name)
            names.sort()
            for name in names:
                category = name.split("/")[1]
                text = archive.read(name).decode("latin1")
                entries.append((name, category, _tokenize(text)))
    entries.sort(key=lambda item: item[0])
    return entries


def _load_unique_records(path):
    """Read BBC documents and drop duplicates by the first 32 tokens."""
    records = []
    seen = set()
    for relative, category, tokens in _archive_entries(path):
        key = tuple(tokens[:DEDUP_TOKENS])
        if key in seen:
            continue
        seen.add(key)
        records.append({"path": relative, "category": category, "tokens": tokens})
    return records


def _stratified_split(records, seed=SPLIT_SEED):
    """Deterministic per-class 70/15/15 split; seed is fixed at 42."""
    generator = random.Random(int(seed))
    train, validation, test = [], [], []
    for category in CLASSES:
        indices = [index for index, record in enumerate(records)
                   if record["category"] == category]
        generator.shuffle(indices)
        total = len(indices)
        if total == 0:
            continue
        n_train = int(total * 0.70)
        n_validation = int(total * 0.15)
        # Small synthetic corpora still keep all three splits non-empty.
        if total >= 3:
            n_train = max(1, min(total - 2, n_train))
            n_validation = max(1, min(total - n_train - 1, n_validation))
        train.extend(indices[:n_train])
        validation.extend(indices[n_train:n_train + n_validation])
        test.extend(indices[n_train + n_validation:])
    return sorted(train), sorted(validation), sorted(test)


def _build_vocab(train_token_lists):
    """Build a frequency-ordered vocabulary from training tokens only."""
    counts = Counter()
    for tokens in train_token_lists:
        counts.update(tokens)
    limit = max(0, MAX_VOCAB - 2)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for index, (word, _count) in enumerate(ordered, start=2):
        vocab[word] = index
    return vocab


def _encode_records(indices, records, vocab, length):
    size = len(indices)
    input_ids = torch.zeros((size, length), dtype=torch.long)
    labels = torch.zeros(size, dtype=torch.long)
    category_to_index = {name: index for index, name in enumerate(CLASSES)}
    for row, record_index in enumerate(indices):
        record = records[record_index]
        tokens = record["tokens"][:length]
        ids = [vocab.get(token, UNK_ID) for token in tokens]
        if ids:
            input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels[row] = category_to_index[record["category"]]
    return {"input_ids": input_ids, "labels": labels}


def _document_counts(input_ids, vocab_size):
    """Dense per-document counts of known word ids (ids >= 2)."""
    ids = input_ids.to(dtype=torch.long)
    if ids.dim() != 2:
        raise NewsError("input_ids должны быть матрицей [документы, длина].")
    batch, _steps = ids.shape
    visible = ids >= 2
    if bool(visible.any()):
        if int(ids[visible].max().item()) >= vocab_size:
            raise NewsError("В данных есть id слова вне словаря.")
    counts = torch.zeros((batch, vocab_size), dtype=torch.float32)
    if batch == 0 or not bool(visible.any()):
        return counts
    rows = torch.arange(batch, dtype=torch.long).unsqueeze(1).expand_as(ids)
    counts.index_put_(
        (rows[visible], ids[visible]),
        torch.ones(int(visible.sum().item()), dtype=torch.float32),
        accumulate=True,
    )
    return counts


def _normalize_rows(matrix):
    norms = matrix.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    return matrix / norms


def _tfidf_vectors_from_counts(counts, idf):
    return _normalize_rows(counts * idf.unsqueeze(0))


def _fit_tfidf(input_ids, labels, vocab_size):
    """Fit smooth-IDF TF-IDF and normalized class centroids on train only."""
    counts = _document_counts(input_ids, vocab_size)
    documents = counts.shape[0]
    if documents == 0:
        raise NewsError("Обучающая выборка пуста.")
    document_frequency = (counts > 0).sum(dim=0).to(dtype=torch.float32)
    idf = torch.log((1.0 + documents) / (1.0 + document_frequency)) + 1.0
    idf[:2] = 0.0
    vectors = _tfidf_vectors_from_counts(counts, idf)

    centroids = torch.zeros((len(CLASSES), vocab_size), dtype=torch.float32)
    for class_index in range(len(CLASSES)):
        mask = labels == class_index
        if bool(mask.any()):
            centroids[class_index] = vectors[mask].mean(dim=0)
    centroids = _normalize_rows(centroids)
    # Only tensors: the dictionary survives torch.load(weights_only=True).
    return {
        "idf": idf,
        "centroids": centroids,
    }


def prepare(cfg, path):
    """Load BBC archive, deduplicate, split, build vocab and fit TF-IDF."""
    cfg = validate_config(cfg)
    records = _load_unique_records(path)
    if not records:
        raise NewsError("В архиве BBC не найдено документов bbc/<category>/NNN.txt.")
    train_indices, validation_indices, test_indices = _stratified_split(records)
    if not train_indices:
        raise NewsError("Обучающая выборка пуста.")

    length = cfg["length"]
    train_tokens = [records[index]["tokens"][:length] for index in train_indices]
    vocab = _build_vocab(train_tokens)

    splits = {
        "train": _encode_records(train_indices, records, vocab, length),
        "validation": _encode_records(validation_indices, records, vocab, length),
        "test": _encode_records(test_indices, records, vocab, length),
    }
    baseline = _fit_tfidf(splits["train"]["input_ids"],
                          splits["train"]["labels"], len(vocab))
    return {
        "train": splits["train"],
        "validation": splits["validation"],
        "test": splits["test"],
        "vocab": vocab,
        "classes": list(CLASSES),
        "sizes": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "baseline": baseline,
    }


class NewsTransformer(nn.Module):
    """Compact single-layer Transformer encoder for five news categories."""

    def __init__(self, vocab_size, hidden, heads, length, positions):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.length = int(length)
        self.use_positions = bool(positions)
        self.pad_id = PAD_ID

        self.embedding = nn.Embedding(self.vocab_size, self.hidden,
                                      padding_idx=PAD_ID)
        self.position = (nn.Embedding(self.length, self.hidden)
                         if self.use_positions else None)
        self.attention = nn.MultiheadAttention(
            self.hidden, self.heads, dropout=0.0, batch_first=True)
        self.norm1 = nn.LayerNorm(self.hidden)
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden, self.hidden * 4),
            nn.GELU(),
            nn.Linear(self.hidden * 4, self.hidden),
        )
        self.norm2 = nn.LayerNorm(self.hidden)
        self.head = nn.Linear(self.hidden, len(CLASSES))

    def forward(self, input_ids, need_attention=False):
        if input_ids.dim() != 2:
            raise NewsError("input_ids должны быть матрицей [batch, длина].")
        _batch, steps = input_ids.shape
        if steps > self.length:
            raise NewsError(
                f"Длина последовательности {steps} больше допустимой {self.length}.")
        padding_mask = input_ids.eq(self.pad_id)

        x = self.embedding(input_ids)
        if self.position is not None:
            positions = torch.arange(steps, dtype=torch.long,
                                     device=input_ids.device)
            x = x + self.position(positions).unsqueeze(0)

        attended, weights = self.attention(
            x, x, x,
            key_padding_mask=padding_mask,
            need_weights=need_attention,
            average_attn_weights=False,
        )
        x = self.norm1(x + attended)
        x = self.norm2(x + self.ffn(x))

        visible = (~padding_mask).unsqueeze(-1).to(dtype=x.dtype)
        pooled = (x * visible).sum(dim=1) / visible.sum(dim=1).clamp_min(1.0)
        logits = self.head(pooled)
        if need_attention:
            return logits, weights
        return logits


def build_model(cfg, vocab_size):
    cfg = validate_config(cfg)
    if (isinstance(vocab_size, bool) or not isinstance(vocab_size, (int, float))
            or not math.isfinite(vocab_size) or int(vocab_size) != vocab_size
            or int(vocab_size) < 2):
        raise NewsError("Число слов словаря должно быть целым числом не меньше 2.")
    return NewsTransformer(
        int(vocab_size), cfg["hidden"], cfg["heads"], cfg["length"],
        cfg["positions"])


def _epoch_seed(seed, epoch):
    return (int(seed) * 1_000_003 + int(epoch) * 97_409) % (2 ** 63 - 1)


def _training_part(data):
    if not isinstance(data, dict):
        raise NewsError("Данные должны быть словарём из prepare().")
    if "train" in data:
        return data["train"]
    if "input_ids" in data and "labels" in data:
        return data
    raise NewsError("В данных нет обучающей выборки train.")


def train_epoch(model, optimizer, data, cfg, epoch):
    """Run one deterministic epoch and return the mean cross-entropy loss."""
    cfg = validate_config(cfg)
    if (isinstance(epoch, bool) or not isinstance(epoch, (int, float))
            or not math.isfinite(epoch) or int(epoch) != epoch or int(epoch) < 1):
        raise NewsError("Номер эпохи должен быть целым числом, начиная с 1.")
    epoch = int(epoch)
    part = _training_part(data)
    inputs = part["input_ids"]
    labels = part["labels"]
    total = int(inputs.shape[0])
    if total == 0:
        raise NewsError("Обучающая выборка пуста.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(_epoch_seed(cfg["seed"], epoch))
    order = torch.randperm(total, generator=generator)

    model.train()
    total_loss = 0.0
    seen = 0
    for start in range(0, total, BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        batch_inputs = inputs[indices]
        batch_labels = labels[indices]
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_inputs)
        loss = F.cross_entropy(logits, batch_labels)
        value = float(loss.item())
        if not math.isfinite(value):
            raise NewsError("Значение функции потерь стало нечисловым. "
                            "Проверьте параметры обучения.")
        loss.backward()
        optimizer.step()
        count = int(batch_labels.shape[0])
        total_loss += value * count
        seen += count
    return float(total_loss / seen)


def classification_metrics(labels, predictions, n_classes=len(CLASSES)):
    """Return accuracy, macro F1 (all classes) and an integer confusion matrix."""
    true_values = [int(value) for value in labels]
    predicted_values = [int(value) for value in predictions]
    if len(true_values) != len(predicted_values):
        raise NewsError("Число истинных и предсказанных меток не совпадает.")
    matrix = [[0] * int(n_classes) for _ in range(int(n_classes))]
    for truth, guess in zip(true_values, predicted_values):
        if not 0 <= truth < n_classes or not 0 <= guess < n_classes:
            raise NewsError("Метка класса вне допустимого диапазона.")
        matrix[truth][guess] += 1
    total = len(true_values)
    accuracy = (sum(matrix[i][i] for i in range(n_classes)) / total
                if total else 0.0)
    f1_values = []
    for class_index in range(n_classes):
        true_positive = matrix[class_index][class_index]
        false_positive = sum(matrix[row][class_index]
                             for row in range(n_classes)
                             if row != class_index)
        false_negative = sum(matrix[class_index][column]
                             for column in range(n_classes)
                             if column != class_index)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(2.0 * true_positive / denominator if denominator else 0.0)
    macro_f1 = sum(f1_values) / n_classes if n_classes else 0.0
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion": matrix,
    }


def _tfidf_scores(input_ids, baseline):
    """Cosine scores [batch, classes] for token-id rows and a fitted baseline."""
    if not isinstance(baseline, dict) or "idf" not in baseline or "centroids" not in baseline:
        raise NewsError("baseline должен содержать idf и centroids.")
    idf = baseline["idf"].detach().to(dtype=torch.float32, device="cpu")
    centroids = baseline["centroids"].detach().to(dtype=torch.float32, device="cpu")
    vocab_size = int(idf.shape[0])
    scores = []
    chunk = 256
    for start in range(0, int(input_ids.shape[0]), chunk):
        ids = input_ids[start:start + chunk]
        counts = _document_counts(ids, vocab_size)
        vectors = _tfidf_vectors_from_counts(counts, idf)
        scores.append(vectors @ centroids.t())
    if scores:
        return torch.cat(scores, dim=0)
    return torch.zeros((0, int(centroids.shape[0])), dtype=torch.float32)


def _split_part(data, split):
    if split not in ("train", "validation", "test"):
        raise NewsError("split должен быть train, validation или test.")
    if not isinstance(data, dict) or split not in data:
        raise NewsError(f"В данных нет выборки {split}.")
    return data[split]


def _batched_predictions(model, inputs):
    predictions = []
    with torch.no_grad():
        for start in range(0, int(inputs.shape[0]), BATCH_SIZE):
            logits = model(inputs[start:start + BATCH_SIZE])
            predictions.append(logits.argmax(dim=1))
    if predictions:
        return torch.cat(predictions, dim=0)
    return torch.zeros(0, dtype=torch.long)


def evaluate(model, data, cfg, split):
    """Evaluate Transformer and TF-IDF on one split without touching others."""
    cfg = validate_config(cfg)
    part = _split_part(data, split)
    inputs = part["input_ids"]
    labels = part["labels"]
    if "baseline" not in data:
        raise NewsError("В данных нет baseline.")
    baseline = data["baseline"]

    was_training = model.training
    model.eval()
    try:
        transformer_predictions = _batched_predictions(model, inputs)
    finally:
        model.train(was_training)

    idf_scores = _tfidf_scores(inputs, baseline)
    tfidf_predictions = idf_scores.argmax(dim=1) if int(inputs.shape[0]) else torch.zeros(0, dtype=torch.long)

    truth = labels.tolist()
    transformer = classification_metrics(truth, transformer_predictions.tolist())
    tfidf = classification_metrics(truth, tfidf_predictions.tolist())
    return {"transformer": transformer, "tfidf": tfidf}


def predict(model, vocab, baseline, cfg, text):
    """Classify one raw text; return visible tokens, probabilities and attention."""
    cfg = validate_config(cfg)
    if not isinstance(vocab, dict):
        raise NewsError("vocab должен быть словарём.")
    if not isinstance(text, str):
        raise NewsError("Текст для predict должен быть строкой.")
    length = cfg["length"]
    all_tokens = _tokenize(text)
    total = len(all_tokens)
    tokens = all_tokens[:length]
    known = sum(1 for token in tokens
                if token in vocab and int(vocab[token]) >= 2)
    ids = [int(vocab.get(token, UNK_ID)) for token in tokens]

    input_ids = torch.zeros((1, length), dtype=torch.long)
    if ids:
        input_ids[0, :len(ids)] = torch.tensor(ids, dtype=torch.long)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if not tokens:
                transformer = [1.0 / len(CLASSES)] * len(CLASSES)
                attention = [[] for _ in range(cfg["heads"])]
            else:
                logits, weights = model(input_ids, need_attention=True)
                transformer = [float(value) for value in
                               torch.softmax(logits[0].to(dtype=torch.float32),
                                             dim=0).tolist()]
                visible = len(tokens)
                # weights: [1, heads, query, key]; keep real tokens only.
                per_head = weights[0, :, :visible, :visible].to(dtype=torch.float32)
                averaged = per_head.mean(dim=1)
                averaged = averaged / averaged.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                attention = [[float(value) for value in row]
                             for row in averaged.tolist()]
    finally:
        model.train(was_training)

    tfidf_row = _tfidf_scores(input_ids, baseline)[0]
    tfidf = [float(value) for value in tfidf_row.tolist()]
    return {
        "tokens": list(tokens),
        "total": int(total),
        "known": int(known),
        "transformer": transformer,
        "tfidf": tfidf,
        "attention": attention,
    }


def demo(cfg, path):
    """Train on train, select by validation Transformer macro F1, never test."""
    cfg = validate_config(cfg)
    data = prepare(cfg, path)
    configure_cpu(cfg["seed"])
    model = build_model(cfg, len(data["vocab"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["rate"])

    best_score = None
    best_epoch = 0
    best_evaluation = None
    for epoch in range(1, cfg["epochs"] + 1):
        loss = train_epoch(model, optimizer, data, cfg, epoch)
        scores = evaluate(model, data, cfg, "validation")
        transformer = scores["transformer"]
        tfidf = scores["tfidf"]
        print(
            f"эпоха {epoch:02d}/{cfg['epochs']:02d}: loss={loss:.4f} | "
            f"validation transformer acc={transformer['accuracy']:.4f} "
            f"macro_f1={transformer['macro_f1']:.4f} | "
            f"tfidf acc={tfidf['accuracy']:.4f} "
            f"macro_f1={tfidf['macro_f1']:.4f}",
            flush=True,
        )
        score = transformer["macro_f1"]
        # Strict comparison keeps the first epoch when macro F1 ties.
        if best_score is None or score > best_score:
            best_score = score
            best_epoch = epoch
            best_evaluation = scores

    transformer = best_evaluation["transformer"]
    tfidf = best_evaluation["tfidf"]
    print(
        f"лучшая эпоха {best_epoch:02d}: validation transformer "
        f"acc={transformer['accuracy']:.4f} macro_f1={transformer['macro_f1']:.4f} | "
        f"tfidf acc={tfidf['accuracy']:.4f} macro_f1={tfidf['macro_f1']:.4f}",
        flush=True,
    )
    return best_evaluation
