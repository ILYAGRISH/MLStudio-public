"""Autonomous character-level GRU language model (L09).

This file intentionally has no relative imports and no dependency on the rest of
the project: it can be exported as standalone source and executed by a caller.
It uses PyTorch on CPU only and never reads or writes files.

Model: Embedding(16) -> single-layer GRU(batch_first=True) -> Linear(V).
Training uses the whole user text (no holdout), splitting it into overlapping
windows of context+1 characters with stride=context.  Every window teaches the
model to predict every next character inside it, and the final short window is
kept as well.
"""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

TEXT_MIN = 80
TEXT_MAX = 6000
ALPHABET_MAX = 128
CONTEXT_SIZES = (8, 16, 32)
HIDDEN_SIZES = (32, 64, 128)
EPOCHS_MIN = 1
EPOCHS_MAX = 150
RATE_MIN = 0.0001
RATE_MAX = 0.05
SEED_MAX = 1_000_000
EMBEDDING_SIZE = 16
BATCH_SIZE = 32
TOP_COUNT = 8
PROMPT_MAX = 100
GENERATE_LENGTH_MAX = 300
TEMPERATURE_MIN = 0.1
TEMPERATURE_MAX = 2.0
EXAMPLE_LENGTH = 120
EXAMPLE_TEMPERATURE = 0.8
CONFIG_FIELDS = ("architecture", "text", "context", "hidden", "epochs", "rate", "seed")


class CharError(Exception):
    """Expected user/config error: shown without a traceback by the worker."""


def configure_cpu(seed):
    """Force deterministic single-thread CPU execution."""
    torch.set_num_threads(1)
    value = int(seed) % (2 ** 63 - 1)
    torch.manual_seed(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _integer(source, name, low, high, where="config.json"):
    if name not in source:
        raise CharError(f"В {where} нет поля {name}.")
    value = source[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CharError(f"Поле {name} должно быть целым числом.")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise CharError(f"Поле {name} должно быть целым числом.")
        value = int(value)
    if not low <= value <= high:
        raise CharError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def _number(source, name, low, high, where="config.json"):
    if name not in source:
        raise CharError(f"В {where} нет поля {name}.")
    value = source[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CharError(f"Поле {name} должно быть числом.")
    value = float(value)
    if not low <= value <= high:
        raise CharError(f"Поле {name} должно быть от {low} до {high}.")
    return value


def validate_config(raw):
    """Validate config.json content and return a normalized configuration."""
    if not isinstance(raw, dict):
        raise CharError("config.json должен содержать JSON-объект с параметрами.")
    missing = [name for name in CONFIG_FIELDS if name not in raw]
    if missing:
        raise CharError("В config.json нет полей: " + ", ".join(missing) + ".")
    architecture = raw["architecture"]
    if not isinstance(architecture, str) or architecture.strip().lower() != "char":
        raise CharError('Поле architecture должно быть "char".')

    text = raw["text"]
    if not isinstance(text, str):
        raise CharError("Поле text должно быть строкой.")
    length = len(text)
    if not TEXT_MIN <= length <= TEXT_MAX:
        raise CharError(f"Длина текста должна быть от {TEXT_MIN} до {TEXT_MAX} символов "
                        f"(сейчас {length}).")
    distinct = len(set(text))
    if distinct > ALPHABET_MAX:
        raise CharError(f"В тексте должно быть не более {ALPHABET_MAX} различных символов "
                        f"(сейчас {distinct}).")

    context = _integer(raw, "context", min(CONTEXT_SIZES), max(CONTEXT_SIZES))
    if context not in CONTEXT_SIZES:
        raise CharError("Поле context должно быть одним из: 8, 16, 32.")
    hidden = _integer(raw, "hidden", min(HIDDEN_SIZES), max(HIDDEN_SIZES))
    if hidden not in HIDDEN_SIZES:
        raise CharError("Поле hidden должно быть одним из: 32, 64, 128.")
    epochs = _integer(raw, "epochs", EPOCHS_MIN, EPOCHS_MAX)
    rate = _number(raw, "rate", RATE_MIN, RATE_MAX)
    seed = _integer(raw, "seed", 0, SEED_MAX)
    return dict(architecture="char", text=text, context=context, hidden=hidden,
                epochs=epochs, rate=rate, seed=seed)


def validate_generation(alphabet, raw):
    """Validate the UTF-8 JSON request for --generate."""
    where = "stdin"
    if not isinstance(raw, dict):
        raise CharError("JSON во входных данных должен быть объектом.")
    missing = [name for name in ("prompt", "temperature", "length", "seed") if name not in raw]
    if missing:
        raise CharError("Во входных данных нет полей: " + ", ".join(missing) + ".")
    prompt = raw["prompt"]
    if not isinstance(prompt, str):
        raise CharError("Поле prompt должно быть строкой.")
    if not 1 <= len(prompt) <= PROMPT_MAX:
        raise CharError(f"Длина prompt должна быть от 1 до {PROMPT_MAX} символов.")
    known = set(alphabet)
    unknown = sorted(set(prompt) - known)
    if unknown:
        shown = ", ".join(repr(char) for char in unknown[:5])
        raise CharError("В prompt есть символы не из алфавита: " + shown + ".")
    temperature = _number(raw, "temperature", TEMPERATURE_MIN, TEMPERATURE_MAX, where)
    length = _integer(raw, "length", 1, GENERATE_LENGTH_MAX, where)
    seed = _integer(raw, "seed", 0, SEED_MAX, where)
    return dict(prompt=prompt, temperature=temperature, length=length, seed=seed)


def alphabet_of(text):
    """Return the sorted string of distinct characters of the corpus."""
    return "".join(sorted(set(text)))


def encode_mapping(alphabet):
    return {char: index for index, char in enumerate(alphabet)}


def make_windows(text, context):
    """Build overlapping char windows covering every next-char target once.

    Each window has at most context input characters and the same number of
    next-character targets.  Adjacent windows share their boundary character,
    and the final (possibly short) window is included.
    """
    stoi = encode_mapping(alphabet_of(text))
    windows = []
    total = len(text)
    start = 0
    while start < total - 1:
        piece = text[start:min(start + context + 1, total)]
        if len(piece) < 2:
            break
        inputs = [stoi[char] for char in piece[:-1]]
        targets = [stoi[char] for char in piece[1:]]
        windows.append((inputs, targets))
        start += context
    return windows


def epoch_generator(seed, epoch):
    generator = torch.Generator()
    generator.manual_seed((int(seed) * 1_000_003 + int(epoch)) % (2 ** 63 - 1))
    return generator


def collate(windows, indices, pad_index=0):
    batch = len(indices)
    longest = max(len(windows[index][0]) for index in indices)
    inputs = torch.full((batch, longest), pad_index, dtype=torch.long)
    targets = torch.full((batch, longest), -100, dtype=torch.long)
    for row, index in enumerate(indices):
        source, target = windows[index]
        size = len(source)
        inputs[row, :size] = torch.tensor(source, dtype=torch.long)
        targets[row, :size] = torch.tensor(target, dtype=torch.long)
    return inputs, targets


class CharModel(nn.Module):
    def __init__(self, vocab_size, hidden):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBEDDING_SIZE)
        self.gru = nn.GRU(EMBEDDING_SIZE, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, inputs):
        embedded = self.embedding(inputs)
        output, _ = self.gru(embedded)
        return self.head(output)


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def build_model(vocab_size, hidden):
    return CharModel(vocab_size, hidden)


def build_optimizer(model, cfg):
    return torch.optim.Adam(model.parameters(), lr=cfg["rate"])


def train_epoch(model, optimizer, windows, cfg, epoch, vocab_size):
    """One deterministic epoch over shuffled overlapping windows."""
    model.train()
    order = torch.randperm(len(windows), generator=epoch_generator(cfg["seed"], epoch)).tolist()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(order), BATCH_SIZE):
        batch_indices = order[start:start + BATCH_SIZE]
        inputs, targets = collate(windows, batch_indices)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1),
                               ignore_index=-100)
        value = float(loss.item())
        if not math.isfinite(value):
            raise CharError("Значение функции потерь стало нечисловым. Проверьте параметры обучения.")
        tokens = int((targets != -100).sum().item())
        loss.backward()
        optimizer.step()
        total_loss += value * tokens
        total_tokens += tokens
    if total_tokens == 0:
        raise CharError("Не удалось собрать обучающие окна из текста.")
    return total_loss / total_tokens


def generate_text(model, alphabet, prompt, temperature, length, seed, context):
    """Sample exactly `length` characters after `prompt`.

    Every step feeds only the last `context` characters of the current prefix.
    Returns (continuation, top) where top are the sorted top-8 probabilities
    immediately after the prompt, already adjusted for temperature.
    """
    stoi = encode_mapping(alphabet)
    vocab_size = len(alphabet)
    model.eval()
    history = [stoi[char] for char in prompt]
    generated = []
    top = None
    generator = torch.Generator()
    generator.manual_seed(int(seed) % (2 ** 63 - 1))
    with torch.inference_mode():
        for step in range(length):
            window = history[-context:]
            inputs = torch.tensor([window], dtype=torch.long)
            logits = model(inputs)[0, -1].float() / float(temperature)
            probabilities = torch.softmax(logits, dim=0)
            if step == 0:
                order = sorted(range(vocab_size),
                               key=lambda index: (-float(probabilities[index]), index))
                top = [dict(char=alphabet[index], prob=float(probabilities[index]))
                       for index in order[:min(TOP_COUNT, vocab_size)]]
            index = int(torch.multinomial(probabilities, 1, generator=generator).item())
            generated.append(alphabet[index])
            history.append(index)
    return "".join(generated), top


def example_for(model, cfg, alphabet=None):
    """Generate a deterministic example that starts with the first text char."""
    alphabet = alphabet or alphabet_of(cfg["text"])
    prompt = cfg["text"][0]
    continuation, _ = generate_text(model, alphabet, prompt, EXAMPLE_TEMPERATURE,
                                    EXAMPLE_LENGTH, cfg["seed"], cfg["context"])
    return prompt + continuation


def state_digest(state_dict):
    """Stable SHA-256 digest over model tensor names, shapes and raw values."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf8"))
        digest.update(str(tuple(tensor.shape)).encode("utf8"))
        digest.update(str(tensor.dtype).encode("utf8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def demo(cfg):
    """Train on cfg['text'] and generate an example without touching files."""
    if not isinstance(cfg, dict):
        raise CharError("Параметры demo должны быть словарём.")
    raw = dict(cfg)
    raw.setdefault("architecture", "char")
    normalized = validate_config(raw)
    alphabet = alphabet_of(normalized["text"])
    windows = make_windows(normalized["text"], normalized["context"])
    configure_cpu(normalized["seed"])
    model = build_model(len(alphabet), normalized["hidden"])
    optimizer = build_optimizer(model, normalized)
    history = []
    for epoch in range(1, normalized["epochs"] + 1):
        loss = train_epoch(model, optimizer, windows, normalized, epoch, len(alphabet))
        history.append(dict(epoch=int(epoch), loss=float(loss)))
    example = example_for(model, normalized, alphabet)
    return dict(device="cpu", history=history, params=count_parameters(model),
                alphabet=alphabet, example=example)
