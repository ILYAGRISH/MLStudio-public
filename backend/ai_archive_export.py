"""AI-06.1: детерминированный экспорт диалога архива в Markdown.

Чистая функция :func:`export_markdown` работает только со словарём ``detail``:
не читает диск, сеть, настройки и секреты и не изменяет вход.

Правила экспорта:
- используется только явный белый список полей; служебные id, identity,
  ключи, логи, токены доступа и неизвестные поля не выводятся;
- вопросы, ответы, формулы и разметка сохраняются, незакрытые ограды кода
  в вопросах и ответах закрываются в конце соответствующего текста, поэтому
  следующие разделы не попадают внутрь блока кода;
- вложения (контекст) выводятся точными снимками в ограде, которая длиннее
  любой серии обратных кавычек внутри снимка;
- узнаваемые ключи API и абсолютные служебные пути маскируются только в
  обычном тексте и метаданных. Код (fenced и inline), формулы и содержимое
  вложений не изменяются: это точные снимки, которые пользователь проверяет сам.
"""
from __future__ import annotations

import re

__all__ = ["export_markdown"]

LECTURE_LABELS = {index: f"L{index + 1:02d}" for index in range(15)}
MODE_LABELS = {"local": "локальный", "cloud": "облачный"}
KIND_LABELS = {
    "selection": "выделение",
    "fragment": "фрагмент",
    "glossary": "определение из справочника",
}
SECRET_MASK = "[секрет скрыт]"
PATH_MASK = "[путь скрыт]"

_WARNING = "\n".join(
    [
        "> **Внимание: личные данные.** Текст вопросов, ответов и вложений — это ваши",
        "> собственные данные, и он может содержать личную или конфиденциальную",
        "> информацию. Проверьте файл перед тем, как передавать, публиковать или",
        "> отправлять его кому-либо. Распознаваемые ключи API и абсолютные служебные",
        "> пути в обычном тексте заменены заглушками; код, формулы и вложения",
        "> сохранены как точные снимки и автоматически не проверяются.",
    ]
)

_FENCE_OPEN = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_WS = re.compile(r"\s+")

# Служебные пути: только явные абсолютные формы, чтобы не портить дроби и URL.
_PATH_BODY = r"""[^\s`"'<>|()\[\]{}]+"""
_FILE_URL_RE = re.compile(rf"\bfile://{_PATH_BODY}", re.IGNORECASE)
_WIN_OR_UNC_RE = re.compile(rf"(?<![\w:/])(?:[A-Za-z]:[\\/]|\\\\){_PATH_BODY}")
_POSIX_PATH_RE = re.compile(
    rf"(?<![\w:/])/(?:home|users|root|tmp|var|etc|opt|srv|mnt|media|private|app|"
    rf"workspace|workspaces|data|projects?|usr|bin|lib|proc|dev|volumes)/{_PATH_BODY}",
    re.IGNORECASE,
)

# Узнаваемые секреты API: известные префиксы, JWT, Bearer и явные пары ключ=значение.
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9._~+/=-]{16,})")
_SECRET_RES = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\b(?:gsk_|hf_|github_pat_|glpat-)[A-Za-z0-9_-]{16,}"),
    re.compile(r"\b(?:gh[pousr]_|xox[abprs]-)[A-Za-z0-9-]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)
_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"secret[_-]?key|password|passwd|token)"
    r"(\s*[:=]\s*)([\"']?)([A-Za-z0-9._~+/=-]{12,})\3"
)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _replace_path(match: re.Match) -> str:
    raw = match.group(0)
    core = raw.rstrip(".,;:!?")
    if not core:
        return raw
    return PATH_MASK + raw[len(core):]


def _mask_plain(text: str) -> str:
    if not text:
        return text
    text = _FILE_URL_RE.sub(_replace_path, text)
    text = _WIN_OR_UNC_RE.sub(_replace_path, text)
    text = _POSIX_PATH_RE.sub(_replace_path, text)
    text = _BEARER_RE.sub(lambda m: f"{m.group(1)} {SECRET_MASK}", text)
    for pattern in _SECRET_RES:
        text = pattern.sub(SECRET_MASK, text)
    text = _ASSIGNMENT_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}{SECRET_MASK}{m.group(3)}",
        text,
    )
    return text


def _is_escaped(text: str, index: int) -> bool:
    count = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        count += 1
        index -= 1
    return count % 2 == 1


def _find_code_span_end(line: str, start: int, run: int) -> int | None:
    token = "`" * run
    pos = start
    while True:
        pos = line.find(token, pos)
        if pos == -1:
            return None
        end = pos + run
        if (pos == 0 or line[pos - 1] != "`") and (end == len(line) or line[end] != "`"):
            return pos
        pos = end


def _find_single_dollar_end(line: str, start: int) -> int | None:
    index = start
    while index < len(line):
        if line[index] == "$" and not _is_escaped(line, index):
            if (
                index > start
                and not line[index - 1].isspace()
                and (index + 1 >= len(line) or not line[index + 1].isdigit())
            ):
                return index
        index += 1
    return None


def _mask_inline(line: str) -> str:
    """Маскирует обычный текст строки, не трогая код и формулы в нём."""
    out: list[str] = []
    length = len(line)
    plain_start = 0
    index = 0

    def flush(end: int) -> None:
        nonlocal plain_start
        if end > plain_start:
            out.append(_mask_plain(line[plain_start:end]))
        plain_start = end

    while index < length:
        char = line[index]
        if char == "`":
            end = index
            while end < length and line[end] == "`":
                end += 1
            run = end - index
            close = _find_code_span_end(line, end, run)
            if close is not None:
                flush(index)
                out.append(line[index:close + run])
                index = close + run
                plain_start = index
                continue
            index = end
            continue
        if char == "$":
            if _is_escaped(line, index):
                index += 1
                continue
            if index + 1 < length and line[index + 1] == "$":
                close = line.find("$$", index + 2)
                flush(index)
                if close == -1:
                    out.append(line[index:])
                    index = length
                else:
                    out.append(line[index:close + 2])
                    index = close + 2
                plain_start = index
                continue
            if index + 1 >= length or line[index + 1].isspace():
                index += 1
                continue
            close = _find_single_dollar_end(line, index + 1)
            if close is not None:
                flush(index)
                out.append(line[index:close + 1])
                index = close + 1
                plain_start = index
                continue
            index += 1
            continue
        if char == "\\" and index + 1 < length and line[index + 1] in "([":
            close_token = "\\)" if line[index + 1] == "(" else "\\]"
            close = line.find(close_token, index + 2)
            flush(index)
            if close == -1:
                out.append(line[index:])
                index = length
            else:
                out.append(line[index:close + 2])
                index = close + 2
            plain_start = index
            continue
        index += 1
    flush(length)
    return "".join(out)


def _fence_opening(line: str) -> str | None:
    match = _FENCE_OPEN.match(line)
    if not match:
        return None
    fence = match.group(2)
    if fence[0] == "`" and "`" in match.group(3):
        return None
    return fence


def _closing_fence_re(fence: str) -> re.Pattern:
    return re.compile(rf"^ {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*$")


def _math_block_end(line: str):
    stripped = line.strip()
    if stripped.startswith("$$") and "$$" not in stripped[2:]:
        return lambda candidate: "$$" in candidate
    if stripped.startswith("\\[") and "\\]" not in stripped[2:]:
        return lambda candidate: "\\]" in candidate
    match = re.match(r"^\\begin\{([A-Za-z*]+)\}", stripped)
    if match:
        token = f"\\end{{{match.group(1)}}}"
        if token not in stripped:
            return lambda candidate: token in candidate
    return None


def _mask_text(text: str) -> str:
    """Маскирует текст, сохраняя fenced-код, inline-код и формулы дословно."""
    text = _normalize_newlines(text)
    lines = text.split("\n")
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        fence = _fence_opening(line)
        if fence is not None:
            out.append(line)
            index += 1
            closing = _closing_fence_re(fence)
            while index < len(lines):
                out.append(lines[index])
                matched = bool(closing.match(lines[index]))
                index += 1
                if matched:
                    break
            continue
        block_end = _math_block_end(line)
        if block_end is not None:
            out.append(line)
            index += 1
            while index < len(lines):
                out.append(lines[index])
                matched = block_end(lines[index])
                index += 1
                if matched:
                    break
            continue
        out.append(_mask_inline(line))
        index += 1
    return "\n".join(out)


def _balance_fences(text: str) -> str:
    """Закрывает незакрытую fenced-ограду в конце текста, не меняя содержимое."""
    open_fence: str | None = None
    closing: re.Pattern | None = None
    for line in text.split("\n"):
        if open_fence is None:
            fence = _fence_opening(line)
            if fence is not None:
                open_fence = fence
                closing = _closing_fence_re(fence)
        elif closing is not None and closing.match(line):
            open_fence = None
            closing = None
    if open_fence is None:
        return text
    suffix = "" if text.endswith("\n") else "\n"
    return text + suffix + open_fence[0] * len(open_fence)


def _render_markdown(value) -> str:
    if not isinstance(value, str):
        return ""
    text = _mask_text(value)
    if not text.strip():
        return ""
    return _balance_fences(text)


def _clean_line(value) -> str:
    if not isinstance(value, str) or not value:
        return ""
    return _WS.sub(" ", _mask_text(value)).strip()


def _snapshot(content: str) -> str:
    """Точный снимок в fenced-блоке с оградой длиннее любой серии ` внутри."""
    longest = max((len(run) for run in re.findall(r"`+", content)), default=0)
    fence = "`" * max(3, longest + 1)
    body = content if content.endswith("\n") else content + "\n"
    return f"{fence}text\n{body}{fence}"


def _lecture_label(value) -> str:
    if type(value) is int:
        return LECTURE_LABELS.get(value, "")
    return ""


def _uint(value) -> bool:
    return type(value) is int and value >= 0


def _place_label(place, lecture: str) -> str:
    if not isinstance(place, dict):
        return "не указано"
    parts: list[str] = []
    if lecture:
        parts.append(lecture)
    chapter = place.get("chapter")
    cell = place.get("cell")
    line = place.get("line")
    if _uint(chapter):
        parts.append(f"раздел {chapter + 1}")
    if _uint(cell):
        parts.append(f"ячейка {cell}")
    if _uint(line):
        parts.append(f"строка {line}")
    return ", ".join(parts) if parts else "не указано"


def _context_lines(turn: dict) -> list[str]:
    raw = turn.get("context")
    if not isinstance(raw, list):
        return []
    items = [item for item in raw if isinstance(item, dict)]
    if not items:
        return []
    lines = ["**Вложения (контекст):**"]
    for number, item in enumerate(items, 1):
        kind_raw = item.get("kind")
        kind = KIND_LABELS.get(kind_raw, "вложение") if isinstance(kind_raw, str) else "вложение"
        header = f"**{number}. {kind[:1].upper() + kind[1:]}**"
        title = _clean_line(item.get("title"))
        if title:
            header += f" — {title}"
        source = _clean_line(item.get("source"))
        if source:
            header += f" · источник: {source}"
        content = item.get("content")
        snapshot = _snapshot(_normalize_newlines(content) if isinstance(content, str) else "")
        lines.append(header)
        lines.append(snapshot)
    return lines


def export_markdown(detail: dict) -> str:
    """Возвращает читаемый Markdown-снимок сохранённого диалога.

    ``detail`` — словарь из локального архива; лишние поля игнорируются.
    """
    if not isinstance(detail, dict):
        detail = {}

    title = _clean_line(detail.get("title")) or "Без названия"
    lecture = _lecture_label(detail.get("lecture"))

    raw_turns = detail.get("turns")
    turns = [item for item in raw_turns if isinstance(item, dict)] if isinstance(raw_turns, list) else []
    favorites = sum(1 for turn in turns if turn.get("favorite") is True)

    meta = [f"- **Лекция:** {lecture or 'не указана'}"]
    profile = _clean_line(detail.get("profile_name"))
    if profile:
        meta.append(f"- **Профиль:** {profile}")
    model = _clean_line(detail.get("model"))
    if model:
        meta.append(f"- **Модель:** {model}")
    mode = _clean_line(detail.get("mode"))
    if mode:
        meta.append(f"- **Режим:** {MODE_LABELS.get(mode.casefold(), mode)}")
    created_at = _clean_line(detail.get("created_at"))
    if created_at:
        meta.append(f"- **Создан:** {created_at}")
    updated_at = _clean_line(detail.get("updated_at"))
    if updated_at:
        meta.append(f"- **Обновлён:** {updated_at}")
    meta.append(f"- **Пар вопрос — ответ:** {len(turns)} · **в избранном:** {favorites}")

    parts = [f"# Диалог: {title}", _WARNING, "\n".join(meta)]

    if not turns:
        parts.append("_Сохранённых реплик нет._")

    for number, turn in enumerate(turns, 1):
        question = _render_markdown(turn.get("question")) or "_(вопрос не сохранён)_"
        answer = _render_markdown(turn.get("answer")) or "_(ответ не сохранён)_"
        block = [f"## {number}. Вопрос", question, "### Ответ", answer]

        favorite = "да" if turn.get("favorite") is True else "нет"
        turn_meta = [
            f"**Место:** {_place_label(turn.get('place'), lecture)}",
            f"**Избранное:** {favorite}",
        ]
        turn_created = _clean_line(turn.get("created_at"))
        if turn_created:
            turn_meta.append(f"**Дата:** {turn_created}")
        status = _clean_line(turn.get("status"))
        if status and status != "done":
            turn_meta.append(f"**Статус:** {status}")
        block.append("\n\n".join(turn_meta))

        context = _context_lines(turn)
        if context:
            block.append("\n\n".join(context))
        parts.append("\n\n".join(block))

    return "\n\n".join(parts) + "\n"
