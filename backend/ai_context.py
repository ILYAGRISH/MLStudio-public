"""AI-05: personalization, token estimation and assembled request messages.

Kept in one module so the chat endpoint, /chat/state and tests share the
exact same semantics for local and cloud profiles.

Token estimate is intentionally deterministic and approximate:
- quarter-token units per Unicode code point:
  * ASCII letters, digits and whitespace (space, tab, LF, CR): 1 unit;
  * other ASCII punctuation/control characters: 2 units;
  * non-ASCII characters (Cyrillic, Greek, Latin extended, CJK, ...): 2 units;
  * emoji/symbols (U+2600..U+27BF, U+FE00..U+FE0F, U+200D, U+1F000+): 4 units.
- text tokens = ceil(units / 4);
- every message adds MESSAGE_OVERHEAD_TOKENS = 4 tokens for role framing.
This is an estimate, not a tokenizer guarantee and not actual provider usage.
The JS mirror lives in frontend/src/aiContext.ts and is tested on the same
Unicode/Cyrillic/emoji vectors.
"""
import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict

MESSAGE_OVERHEAD_TOKENS = 4
CONTEXT_MAX_ITEMS = 12
CONTEXT_MAX_CONTENT_CHARS = 8000
CONTEXT_MAX_TOTAL_CHARS = 24000

PYTHON_LEVEL_LABELS = {
    "beginner": "начинающий",
    "basic": "базовый",
    "confident": "уверенный",
    "advanced": "продвинутый",
}
ML_LEVEL_LABELS = dict(PYTHON_LEVEL_LABELS)
LANGUAGE_LABELS = {
    "auto": "как в языке вопроса",
    "ru": "русский",
    "en": "английский",
}
DETAIL_LABELS = {
    "brief": "кратко",
    "medium": "средне",
    "detailed": "подробно",
}
HINT_LABELS = {
    "auto": "по необходимости",
    "more": "чаще",
    "off": "не использовать",
}


class Personalization(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    python_level: Literal["beginner", "basic", "confident", "advanced"] = "basic"
    ml_level: Literal["beginner", "basic", "confident", "advanced"] = "basic"
    language: Literal["auto", "ru", "en"] = "auto"
    detail: Literal["brief", "medium", "detailed"] = "medium"
    analogies: Literal["auto", "more", "off"] = "auto"
    math: Literal["auto", "more", "off"] = "auto"
    examples: Literal["auto", "more", "off"] = "auto"


def default_personalization() -> Personalization:
    return Personalization()


def build_instruction(personalization: Personalization) -> str:
    """Visible server-generated system instruction for AI-05 requests."""
    lines = [
        "Ты — ИИ-помощник ML Studio по интерактивному курсу из 15 лекций (L01–L15).",
        "Ты не видишь всю лекцию целиком: отвечай по существу, опираясь только на переданный контекст и вопрос пользователя. "
        "Не выдумывай содержимое лекции, кода, выводов или файлов, которых нет в контексте.",
        "Не запускай и не изменяй код; если предлагаешь код или исправление, приводи его только текстом.",
        "",
        "Персонализация ответа:",
        f"- Уровень Python: {PYTHON_LEVEL_LABELS[personalization.python_level]}.",
        f"- Уровень ML: {ML_LEVEL_LABELS[personalization.ml_level]}.",
        f"- Язык ответа: {LANGUAGE_LABELS[personalization.language]}.",
        f"- Подробность: {DETAIL_LABELS[personalization.detail]}.",
        f"- Аналогии: {HINT_LABELS[personalization.analogies]}.",
        f"- Математика: {HINT_LABELS[personalization.math]}.",
        f"- Примеры: {HINT_LABELS[personalization.examples]}.",
    ]
    return "\n".join(lines)


def instruction_hash(personalization: Personalization) -> str:
    return hashlib.sha256(build_instruction(personalization).encode("utf8")).hexdigest()


def _unit_weight(cp: int) -> int:
    if cp == 0x200D or 0xFE00 <= cp <= 0xFE0F or 0x2600 <= cp <= 0x27BF or cp >= 0x1F000:
        return 4
    if cp > 0x7F:
        return 2
    if 48 <= cp <= 57 or 65 <= cp <= 90 or 97 <= cp <= 122 or cp in (32, 9, 10, 13):
        return 1
    return 2


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    units = sum(_unit_weight(ord(ch)) for ch in text)
    return (units + 3) // 4


def estimate_messages_tokens(messages) -> int:
    return sum(MESSAGE_OVERHEAD_TOKENS + estimate_tokens(message["content"]) for message in messages)


def render_final_user_message(context, question: str) -> str:
    if not context:
        return question
    blocks = []
    for index, item in enumerate(context, 1):
        header = f"[{index}] {item['title']}"
        source = (item.get("source") or "").strip()
        if source:
            header += f" — {source}"
        blocks.append(f"{header}\n{item['content']}")
    return "Контекст:\n\n" + "\n\n".join(blocks) + "\n\nВопрос:\n" + question


def build_outbound_messages(history, context, question: str, instruction: str):
    messages = []
    if instruction:
        messages.append({"role": "system", "content": instruction})
    messages.extend({"role": message["role"], "content": message["content"]} for message in history)
    messages.append({"role": "user", "content": render_final_user_message(context, question)})
    return messages
