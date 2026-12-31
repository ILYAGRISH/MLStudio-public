"""Standalone RU->EN attention seq2seq adapter for ML Studio L10 #19-59.

This is an educational CLOSED-VOCABULARY analog, NOT the course model, NOT the
author's s2s.py / eng_rus_vocab.txt / logs.zip / weights.  The default runtime
uses only numeric NPZ weights (no pickle, np.load(..., allow_pickle=False)) and
our own vocabulary JSON.  No network, no training, no original notebook code.

API:
    bundle = load_npz()  # fixed storage path + tools/l10_attention_vocab.json
    result = bundle.translate("я рад что у тебя все получилось")
    words, raw_scores = evaluate(encoder, decoder, sentence, input_lang, output_lang)

`evaluate` returns greedy decoded words (ending with "<EOS>" when generated) and
raw attention scores shaped [1, 10, source_tokens_including_EOS], matching the
semantics of bundled cells #36/#48/#55.  Use attention_probabilities(raw) for
row-normalized softmax weights.  Input outside the small vocabulary is rejected;
nothing is looked up from stored examples.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_TOKEN = 0
SOS_TOKEN = 0
EOS_TOKEN = 1
EOS_TEXT = "<EOS>"
MAX_LENGTH = 10
HIDDEN_SIZE = 512
EXPECTED_ENCODER_KEYS = (
    "embedding.weight",
    "gru.weight_ih_l0",
    "gru.weight_hh_l0",
    "gru.bias_ih_l0",
    "gru.bias_hh_l0",
)
EXPECTED_DECODER_KEYS = (
    "embedding.weight",
    "gru.weight_ih_l0",
    "gru.weight_hh_l0",
    "gru.bias_ih_l0",
    "gru.bias_hh_l0",
    "attention.Wa.weight",
    "attention.Wa.bias",
    "attention.Ua.weight",
    "attention.Ua.bias",
    "attention.Va.weight",
    "attention.Va.bias",
    "out.weight",
    "out.bias",
)

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
DEFAULT_VOCAB = _HERE / "l10_attention_vocab.json"
DEFAULT_NPZ = _ROOT / "storage" / "live" / "L10" / "mlstudio_attention_analog" / "weights.npz"


class AdapterError(ValueError):
    """Expected user-facing validation error."""


@dataclass
class Language:
    name: str
    word2index: dict[str, int]
    index2word: dict[int, str]
    n_words: int

    @classmethod
    def from_payload(cls, payload: dict) -> "Language":
        # JSON object keys are strings; internal maps are ints.
        index2word = {int(k): str(v) for k, v in payload["index2word"].items()}
        word2index = {str(k): int(v) for k, v in payload["word2index"].items()}
        n_words = int(payload["n_words_including_specials"])
        if n_words != len(index2word) or n_words != len(word2index):
            raise AdapterError("Неконсистентный словарь в vocab.json.")
        if index2word.get(SOS_TOKEN) != "<SOS>" or index2word.get(EOS_TOKEN) != "<EOS>":
            raise AdapterError("Ожидаются специальные токены 0=<SOS>, 1=<EOS>.")
        return cls(str(payload["name"]), word2index, index2word, n_words)

    def sentence_to_ids(self, sentence: str, add_eos: bool = True) -> list[int]:
        if not isinstance(sentence, str):
            raise AdapterError("Вход должен быть строкой.")
        if not sentence.strip():
            raise AdapterError("Пустой ввод не переводится.")
        if "\n" in sentence or "\r" in sentence or "\t" in sentence:
            raise AdapterError("Ввод должен быть одной строкой без переводов строк/табуляции.")
        words = sentence.split()
        if add_eos and len(words) + 1 > MAX_LENGTH:
            raise AdapterError(
                f"Слишком длинный ввод: {len(words)} слов; максимум {MAX_LENGTH - 1} слов (+EOS)."
            )
        unknown = [word for word in words if word not in self.word2index]
        if unknown:
            raise AdapterError(
                "Слова вне закрытого словаря: " + ", ".join(repr(x) for x in unknown[:8])
            )
        ids = [self.word2index[word] for word in words]
        if add_eos:
            ids.append(EOS_TOKEN)
        return ids

    def tensor_from_sentence(self, sentence: str) -> torch.Tensor:
        ids = self.sentence_to_ids(sentence, add_eos=True)
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


class EncoderRNN(nn.Module):
    """Identical shape to bundled cell #27."""

    def __init__(self, input_size, hidden_size, dropout_p=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, input):
        embedded = self.dropout(self.embedding(input))
        output, hidden = self.gru(embedded)
        return output, hidden


class BahdanauAttention(nn.Module):
    """Identical shape/semantics to bundled cell #36; returns raw scores."""

    def __init__(self, hidden_size):
        super().__init__()
        self.Wa = nn.Linear(hidden_size, hidden_size)
        self.Ua = nn.Linear(hidden_size, hidden_size)
        self.Va = nn.Linear(hidden_size, 1)

    def forward(self, query, keys):
        scores = self.Va(torch.tanh(self.Wa(query) + self.Ua(keys)))
        scores = scores.squeeze(2).unsqueeze(1)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)
        return context, scores


class AttnDecoderRNN(nn.Module):
    """Identical shape/semantics to bundled cell #36 (max_length=10)."""

    def __init__(self, hidden_size, output_size, dropout_p=0.1):
        super().__init__()
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.attention = BahdanauAttention(hidden_size)
        self.gru = nn.GRU(2 * hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, encoder_outputs, encoder_hidden, target_tensor=None):
        batch_size = encoder_outputs.size(0)
        device = encoder_outputs.device
        decoder_input = torch.empty(batch_size, 1, dtype=torch.long, device=device).fill_(SOS_TOKEN)
        decoder_hidden = encoder_hidden
        decoder_outputs = []
        attentions = []
        for step in range(MAX_LENGTH):
            decoder_output, decoder_hidden, attn_weights = self.forward_step(
                decoder_input, decoder_hidden, encoder_outputs
            )
            decoder_outputs.append(decoder_output)
            attentions.append(attn_weights)
            if target_tensor is not None:
                decoder_input = target_tensor[:, step].unsqueeze(1)
            else:
                _, topi = decoder_output.topk(1)
                decoder_input = topi.squeeze(-1).detach()
        decoder_outputs = torch.cat(decoder_outputs, dim=1)
        decoder_outputs = F.log_softmax(decoder_outputs, dim=-1)
        attentions = torch.cat(attentions, dim=1)
        return decoder_outputs, decoder_hidden, attentions

    def forward_step(self, input, hidden, encoder_outputs):
        embedded = self.dropout(self.embedding(input))
        query = hidden.permute(1, 0, 2)
        context, attn_weights = self.attention(query, encoder_outputs)
        input_gru = torch.cat((embedded, context), dim=2)
        output, hidden = self.gru(input_gru, hidden)
        output = self.out(output)
        return output, hidden, attn_weights


def attention_probabilities(attentions: torch.Tensor) -> torch.Tensor:
    return F.softmax(attentions, dim=-1)


@dataclass
class ModelBundle:
    encoder: EncoderRNN
    decoder: AttnDecoderRNN
    input_lang: Language
    output_lang: Language
    metadata: dict

    def translate(self, sentence: str) -> dict:
        words, raw_all = evaluate(
            self.encoder, self.decoder, sentence, self.input_lang, self.output_lang
        )
        n = len(words)
        raw = raw_all[0, :n, :].detach().cpu()
        probs = attention_probabilities(raw)
        src_ids = self.input_lang.sentence_to_ids(sentence, add_eos=True)
        pred_ids = [self.output_lang.word2index[w] if w != EOS_TEXT else EOS_TOKEN for w in words]
        return {
            "source_text": sentence,
            "source_words": sentence.split(),
            "source_token_ids": src_ids,
            "predicted_words": words,
            "predicted_token_ids": pred_ids,
            "predicted_text": " ".join(words),
            "ended_with_eos": bool(words and words[-1] == EOS_TEXT),
            "raw_scores": raw.tolist(),
            "probabilities": probs.tolist(),
            "attention_all_steps_shape": list(raw_all.shape),
        }


def _validate_state_keys(state: dict, where: str) -> None:
    keys = set(state)
    expected = ({"encoder." + k for k in EXPECTED_ENCODER_KEYS}
                | {"decoder." + k for k in EXPECTED_DECODER_KEYS})
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        raise AdapterError(f"{where}: неожиданный набор ключей; missing={missing}, extra={extra}")


def _build_bundle(state: dict, input_lang: Language, output_lang: Language, metadata: dict) -> ModelBundle:
    state = {k: torch.as_tensor(v, dtype=torch.float32).cpu() for k, v in state.items()}
    _validate_state_keys(state, "state_dict")
    encoder_sd = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    decoder_sd = {k[len("decoder."):]: v for k, v in state.items() if k.startswith("decoder.")}
    if set(encoder_sd) != set(EXPECTED_ENCODER_KEYS) or set(decoder_sd) != set(EXPECTED_DECODER_KEYS):
        raise AdapterError("state_dict: неверные префиксы encoder./decoder. или состав ключей.")
    encoder = EncoderRNN(input_lang.n_words, HIDDEN_SIZE)
    decoder = AttnDecoderRNN(HIDDEN_SIZE, output_lang.n_words)
    encoder.load_state_dict(encoder_sd, strict=True)
    decoder.load_state_dict(decoder_sd, strict=True)
    encoder.eval()
    decoder.eval()
    return ModelBundle(encoder, decoder, input_lang, output_lang, metadata)


def load_languages(vocab_path=DEFAULT_VOCAB) -> tuple[Language, Language, dict]:
    obj = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if obj.get("schema") != "mlstudio.l10.attention_verified.vocab.v1":
        raise AdapterError("Неожиданная схема vocab.json.")
    if int(obj.get("max_length", 0)) != MAX_LENGTH or int(obj.get("hidden_size", 0)) != HIDDEN_SIZE:
        raise AdapterError("vocab.json: неожиданные max_length/hidden_size.")
    if obj.get("special_tokens") != {"SOS": 0, "PAD": 0, "EOS": 1}:
        raise AdapterError("vocab.json: неожиданные специальные токены.")
    input_lang = Language.from_payload(obj["source_russian"])
    output_lang = Language.from_payload(obj["target_english"])
    return input_lang, output_lang, obj


def load_npz(weights_path=DEFAULT_NPZ, vocab_path=DEFAULT_VOCAB) -> ModelBundle:
    """Load numeric-only NPZ weights; allow_pickle=False guarantees no pickle."""
    input_lang, output_lang, vocab_obj = load_languages(vocab_path)
    with np.load(Path(weights_path), allow_pickle=False) as npz:
        state = {}
        for name in npz.files:
            arr = np.asarray(npz[name])
            if arr.dtype.kind not in ("f", "i", "u"):
                raise AdapterError(f"weights.npz: нечисловой массив {name} ({arr.dtype}).")
            state[name] = torch.from_numpy(arr.astype(np.float32, copy=True))
    meta = {
        "format": "npz_numeric_no_pickle",
        "weights": str(Path(weights_path).name),
        "vocab": str(Path(vocab_path).name),
        "hidden_size": HIDDEN_SIZE,
        "max_length": MAX_LENGTH,
        "source": "ML Studio own trained educational analog (not course original)",
        "model_file": vocab_obj.get("model", {}),
    }
    return _build_bundle(state, input_lang, output_lang, meta)


def load_checkpoint_weights_only(ckpt_path, vocab_path=DEFAULT_VOCAB) -> ModelBundle:
    """Verification-only loader for our own checkpoint; torch.load(weights_only=True)."""
    input_lang, output_lang, vocab_obj = load_languages(vocab_path)
    obj = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "state_dict" not in obj or "epoch" not in obj:
        raise AdapterError("best.ckpt: ожидались ключи epoch и state_dict.")
    if set(obj["state_dict"]) != {
        "encoder." + k for k in EXPECTED_ENCODER_KEYS
    } | {"decoder." + k for k in EXPECTED_DECODER_KEYS}:
        raise AdapterError("best.ckpt: неожиданный состав state_dict.")
    state = {str(k): v for k, v in obj["state_dict"].items()}
    if not all(torch.is_tensor(v) and v.is_floating_point() for v in state.values()):
        raise AdapterError("best.ckpt: state_dict должен содержать только float-тензоры.")
    meta = {
        "format": "torch_checkpoint_weights_only",
        "epoch_stored_zero_based": int(obj["epoch"]),
        "hidden_size": HIDDEN_SIZE,
        "max_length": MAX_LENGTH,
        "source": "ML Studio own trained educational analog (not course original)",
        "model_file": vocab_obj.get("model", {}),
    }
    return _build_bundle(state, input_lang, output_lang, meta)


def evaluate(encoder, decoder, sentence: str, input_lang: Language, output_lang: Language):
    """Greedy decode; returns (words, raw attention scores [1, 10, source_len])."""
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        device = next(encoder.parameters()).device
        input_tensor = input_lang.tensor_from_sentence(sentence).to(device)
        encoder_outputs, encoder_hidden = encoder(input_tensor)
        decoder_outputs, _decoder_hidden, attentions = decoder(encoder_outputs, encoder_hidden)
        _topv, topi = decoder_outputs.topk(1)
        decoded_words: list[str] = []
        for step in range(MAX_LENGTH):
            token = int(topi[0, step, 0].item())
            if token == EOS_TOKEN:
                decoded_words.append(EOS_TEXT)
                break
            decoded_words.append(output_lang.index2word[token])
        return decoded_words, attentions.detach().cpu()
