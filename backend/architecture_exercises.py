"""L08 architecture exercises over small channel counts and matrices.

Reports carry only task inputs: Inception branch widths, the residual block
matrices with the highlighted cell, and grouped convolution parameters.
Answer keys are derived from the passed report at grading time and are never
included in the payload sent to the client. No PyTorch, datasets or files are
involved.
"""

TASKS = ("concat", "residual-block", "groups")

# concat: Inception branches with equal spatial size, concatenated by channels
BRANCHES = (
    ("1×1 свёртка", 16),
    ("3×3 свёртка", 24),
    ("5×5 свёртка", 8),
    ("Пулинг 3×3 + 1×1", 12),
)

# residual-block: y = ReLU(x + F(x)) at one highlighted element
INPUT = [
    [1, -2, 3],
    [4, 1, -1],
    [0, 2, 5],
]
RESIDUAL = [
    [0, 1, -2],
    [2, 3, 1],
    [-1, 2, 1],
]
CELL = dict(row=1, col=1)

# groups: Conv2d(in=16, out=16, kernel=3, groups=4, bias=False), weights of one group
IN_CHANNELS = 16
OUT_CHANNELS = 16
KERNEL = 3
GROUPS = 4
BIAS = False


def _grid(source):
    return [list(row) for row in source]


def _literal(grid):
    lines = [", ".join(str(value) for value in row) for row in grid]
    return "[\n" + ",\n".join("    [" + line + "]" for line in lines) + ",\n]"


def _concat_code():
    values = ", ".join(str(channels) for _, channels in BRANCHES)
    return (f"channels = [{values}]\n"
            "print(sum(channels))\n")


def _residual_code():
    row, col = CELL["row"], CELL["col"]
    return ("x = %s\n"
            "residual = %s\n"
            "row, col = %d, %d\n"
            "value = x[row][col] + residual[row][col]\n"
            "print(max(0, value))\n"
            % (_literal(INPUT), _literal(RESIDUAL), row, col))


def _groups_code():
    return (f"in_channels, out_channels = {IN_CHANNELS}, {OUT_CHANNELS}\n"
            f"kernel, groups = {KERNEL}, {GROUPS}\n"
            "per_group_in = in_channels // groups\n"
            "per_group_out = out_channels // groups\n"
            "weights = per_group_in * per_group_out * kernel * kernel\n"
            "print(weights)\n")


def report(key):
    """Build a deterministic L08 report with no answer key."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "concat":
        return dict(kind="architecture", task=key,
                    branches=[dict(name=name, channels=channels) for name, channels in BRANCHES],
                    code=_concat_code())
    if key == "residual-block":
        return dict(kind="architecture", task=key, x=_grid(INPUT), residual=_grid(RESIDUAL),
                    cell=dict(CELL), code=_residual_code())
    return dict(kind="architecture", task=key, in_channels=IN_CHANNELS,
                out_channels=OUT_CHANNELS, kernel=KERNEL, groups=GROUPS, bias=BIAS,
                code=_groups_code())


def _concat_answer(report):
    branches = report["branches"]
    values = [int(branch["channels"]) for branch in branches]
    expected = sum(values)
    parts = " + ".join(str(value) for value in values)
    why = (f"Конкатенация по оси каналов складывает каналы всех ветвей: {parts} = {expected}. "
           "Высота и ширина карт при этом не меняются — ветви должны совпадать по пространственному "
           "размеру, а их каналы просто выстраиваются друг за другом.")
    return expected, why


def _residual_answer(report):
    cell = report["cell"]
    row, col = int(cell["row"]), int(cell["col"])
    first = int(report["x"][row][col])
    second = int(report["residual"][row][col])
    total = first + second
    expected = max(0, total)
    if total < 0:
        relu = f"Сумма отрицательна, поэтому ReLU заменяет её нулём: max(0, {total}) = 0."
    else:
        relu = f"Сумма неотрицательна, поэтому ReLU оставляет её без изменений: max(0, {total}) = {total}."
    why = (f"В выделенной ячейке (строка {row + 1}, столбец {col + 1}) X = {first}, F(X) = {second}. "
           f"X + F(X) = {first} + ({second}) = {total}. {relu}")
    return expected, why


def _groups_answer(report):
    in_channels = int(report["in_channels"])
    out_channels = int(report["out_channels"])
    kernel = int(report["kernel"])
    groups = int(report["groups"])
    per_group_in = in_channels // groups
    per_group_out = out_channels // groups
    weights = per_group_in * per_group_out * kernel * kernel
    why = (f"При groups = {groups} каналы делятся на {groups} независимых групп: одной группе "
           f"достаётся {in_channels} / {groups} = {per_group_in} входных и {out_channels} / {groups} = "
           f"{per_group_out} выходных каналов. Ядро {kernel}×{kernel} даёт {kernel * kernel} весов на "
           f"каждую пару «входной — выходной» канал. Веса одной группы: {per_group_in}·{per_group_out}·"
           f"{kernel}·{kernel} = {weights}. Смещения в число весов не входят"
           + (", bias = False." if not report.get("bias", False) else "."))
    return weights, why


def _answer(key, report):
    if key == "concat":
        return _concat_answer(report)
    if key == "residual-block":
        return _residual_answer(report)
    return _groups_answer(report)


def grade(exercise_id, reports, answer, hint=""):
    """Compare a non-negative integer answer with a key derived from the passed report."""
    if exercise_id not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, hint
    report = reports[0] if isinstance(reports, (list, tuple)) else reports
    expected, why = _answer(exercise_id, report)
    if value == expected:
        return True, why
    return False, hint
