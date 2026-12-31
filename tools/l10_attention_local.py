# -*- coding: utf-8 -*-
"""Standalone local CLI for the ML Studio L10 Attention educational analog.

This is NOT the course model, NOT the original s2s.py / eng_rus_vocab.txt /
logs.zip.  It uses only fixed repository files:
  * tools/l10_attention_vocab.json (small own vocabulary),
  * storage/live/L10/mlstudio_attention_analog/weights.npz (manual local install,
    fixed path, SHA-256 verified before loading; no downloader or URL).

Weights are loaded as numeric NPZ with allow_pickle=False (no pickle).  No
network, training, notebook cells or user-supplied weight paths are accepted.
The static frontend viewer works without this file; this CLI is an optional
local scenario for translating a new phrase from the closed vocabulary.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = Path(__file__).resolve().with_name("l10_attention_vocab.json")
WEIGHTS_PATH = ROOT / "storage" / "live" / "L10" / "mlstudio_attention_analog" / "weights.npz"
EXPECTED_WEIGHTS_BYTES = 16854583
EXPECTED_WEIGHTS_SHA256 = "2dc697a5d2ae917265c10ad273d4065f9b93c7606980f95ccca6acb51f33ba49"
EXPECTED_VOCAB_SHA256 = "98836652281088d1e6c567116213935eca86e2b4e89d3cdf5cc3e6af54a781a4"
EXAMPLE = "я рад что у тебя все получилось"
PATH_DISPLAY = r"storage\live\L10\mlstudio_attention_analog\weights.npz"


class CliError(RuntimeError):
    """Expected user-facing CLI failure."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_vocab() -> None:
    if not VOCAB_PATH.is_file():
        raise CliError("Не найден tools/l10_attention_vocab.json; локальный сценарий недоступен.")
    # JSON is line-ending neutral: hash canonical LF bytes (CRLF checkout on Windows is valid).
    raw = VOCAB_PATH.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != EXPECTED_VOCAB_SHA256:
        raise CliError("Файл tools/l10_attention_vocab.json не совпал по SHA-256; запуск остановлен.")


def verify_weights() -> None:
    if not WEIGHTS_PATH.is_file():
        raise CliError(
            "Локальные веса не установлены. Этот файл не входит в поставку и не публикуется на GitHub: "
            "инструкция только для владельца заранее полученного проверенного weights.npz. "
            f"Положите его вручную по пути {PATH_DISPLAY} (16 854 583 Б, SHA-256 {EXPECTED_WEIGHTS_SHA256}). "
            "Загрузчика и URL нет. Просмотр в L10 работает и без него."
        )
    size = WEIGHTS_PATH.stat().st_size
    if size != EXPECTED_WEIGHTS_BYTES:
        raise CliError(
            f"Файл {PATH_DISPLAY} имеет неверный размер ({size} Б вместо {EXPECTED_WEIGHTS_BYTES} Б); "
            "веса не загружены."
        )
    digest = _sha256_file(WEIGHTS_PATH)
    if digest != EXPECTED_WEIGHTS_SHA256:
        raise CliError(
            f"Файл {PATH_DISPLAY} не прошёл проверку SHA-256 ({digest}); "
            "веса не загружены. Нужен только проверенный файл из инструкции."
        )


def _print_vocab(adapter) -> None:
    input_lang, output_lang, _ = adapter.load_languages(VOCAB_PATH)
    source_words = [w for i, w in sorted(input_lang.index2word.items()) if i > 1]
    target_words = [w for i, w in sorted(output_lang.index2word.items()) if i > 1]
    print("Закрытый словарь (без служебных токенов):")
    print(f"RU ({len(source_words)}): " + ", ".join(source_words))
    print(f"EN ({len(target_words)}): " + ", ".join(target_words))
    print("Служебные токены: <SOS>=0, <EOS>=1; максимум 9 русских слов + <EOS>.")
    print("Пример: " + EXAMPLE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m tools.l10_attention_local",
        description=(
            "Отдельный локальный учебный Attention-переводчик ML Studio (не авторская модель, "
            "не Lightning/BLEU). Закрытый словарь, до 9 слов + <EOS>; веса — только вручную "
            "установленный weights.npz с проверкой SHA-256."
        ),
    )
    parser.add_argument("sentence", nargs="?", help="фраза на русском из закрытого словаря")
    parser.add_argument("--vocab", action="store_true", help="показать словарь и пример")
    parser.add_argument("--attention", action="store_true", help="показать top-3 вероятности внимания по строкам")
    args = parser.parse_args(argv)

    try:
        verify_vocab()
        if args.vocab:
            # Import after the cheap file checks; --vocab still needs the adapter classes/schema.
            from tools import l10_attention_adapter as adapter
            _print_vocab(adapter)
            return 0
        if not args.sentence:
            print("Укажите фразу из закрытого словаря, например:")
            print(f'  .\\.venv-live\\Scripts\\python.exe -B -m tools.l10_attention_local "{EXAMPLE}"')
            print("Подсказка: --vocab покажет список слов и пример; --attention покажет внимание.")
            print("Просмотр 8 сохранённых примеров в L10 не требует этих весов и запуска.")
            return 0
        verify_weights()
        from tools import l10_attention_adapter as adapter
        bundle = adapter.load_npz(WEIGHTS_PATH, VOCAB_PATH)
        result = bundle.translate(args.sentence)
    except CliError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        # AdapterError is expected for OOV/length/format; keep the CLI free of tracebacks.
        name = type(exc).__name__
        if name == "AdapterError":
            print(f"Ошибка ввода: {exc}", file=sys.stderr)
            return 2
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2

    print("RU: " + result["source_text"])
    print("EN: " + result["predicted_text"])
    print("EOS: " + ("да" if result["ended_with_eos"] else "нет (достигнут лимит 10 шагов)"))
    print("Токены: " + " ".join(result["predicted_words"]))
    if args.attention:
        print("Внимание (строка — токен перевода; top-3 слова входа):")
        source_tokens = result["source_words"] + ["<EOS>"]
        for row_token, row in zip(result["predicted_words"], result["probabilities"]):
            top = sorted(enumerate(row), key=lambda item: item[1], reverse=True)[:3]
            pretty = ", ".join(
                f"{source_tokens[i]} {value:.6f}".replace(".", ",") for i, value in top
            )
            print(f"  {row_token}: {pretty}")
        print("Внимание — не достоверность перевода.")
    else:
        print("Подсказка: добавьте --attention для вероятностей внимания.")
    print("Это учебный аналог ML Studio на шаблонных данных, не авторская модель и не общий переводчик.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
