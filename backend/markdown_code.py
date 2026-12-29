"""Статическое извлечение fenced-блоков кода из Markdown без исполнения.

Блоки разбираются построчным автоматом по правилам CommonMark для
fenced code blocks (до трёх пробелов отступа, ``` или ~~~, закрывающая
ограда не короче открывающей). Глобальный split по ``` не используется:
внутри блока могут быть свои ограды, а закрывающая строка ищется только
после открывающей.
"""
from dataclasses import dataclass
import re

_OPEN = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_PYTHON = {"python", "py", "python3"}


@dataclass(frozen=True)
class FencedBlock:
    index: int
    language: str
    code: str
    start_line: int
    end_line: int


def _language(info: str) -> str:
    parts = info.strip().split()
    if not parts:
        return ""
    name = parts[0].lower()
    if name.startswith("{.") and name.endswith("}"):
        name = name[2:-1].lower()
    return name


def fenced_blocks(source: str) -> list[FencedBlock]:
    """Возвращает fenced-блоки markdown-ячейки в порядке появления."""
    lines = source.splitlines()
    blocks: list[FencedBlock] = []
    i = 0
    while i < len(lines):
        match = _OPEN.match(lines[i])
        if not match or (match.group(2)[0] == "`" and "`" in match.group(3)):
            i += 1
            continue
        indent = len(match.group(1))
        fence = match.group(2)
        char = fence[0]
        length = len(fence)
        language = _language(match.group(3))
        start = i
        i += 1
        content: list[str] = []
        closing = re.compile(rf"^ {{0,3}}{re.escape(char)}{{{length},}}[ \t]*$")
        while i < len(lines) and not closing.match(lines[i]):
            raw = lines[i]
            strip = 0
            while strip < indent and strip < len(raw) and raw[strip] == " ":
                strip += 1
            content.append(raw[strip:])
            i += 1
        end = i if i < len(lines) else len(lines) - 1
        blocks.append(FencedBlock(len(blocks), language, "\n".join(content), start, end))
        i += 1
    return blocks


def python_fenced_blocks(source: str) -> list[FencedBlock]:
    """Python-блоки ячейки с нумерацией только среди Python-блоков."""
    result: list[FencedBlock] = []
    for block in fenced_blocks(source):
        if block.language in _PYTHON:
            result.append(
                FencedBlock(len(result), block.language, block.code, block.start_line, block.end_line)
            )
    return result


def block_id(cell: int, index: int) -> str:
    """Стабильный id блока; строка с префиксом не пересекается с id ячеек-чисел."""
    return f"md:{cell}:{index}"
