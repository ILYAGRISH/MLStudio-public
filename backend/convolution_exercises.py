"""L06 convolution exercises over small integer matrices.

Reports carry only the task inputs: the image, the kernel, the highlighted
window and the convolution parameters. The expected answer is derived from the
report at grading time and is never included in the payload sent to the client.
No PyTorch, datasets or files are involved.
"""

TASKS = ("convsum", "stride", "pooling")

CONV_IMAGE = [
    [0, 0, 1, 0, 0],
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0],
]
CONV_KERNEL = [
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1],
]
STRIDE_IMAGE = [
    [3, 1, 4, 1, 5, 9, 2],
    [6, 5, 3, 5, 8, 9, 7],
    [9, 3, 2, 3, 8, 4, 6],
    [2, 6, 4, 3, 3, 8, 3],
    [3, 2, 7, 9, 5, 0, 2],
    [8, 8, 4, 1, 9, 7, 1],
    [6, 9, 3, 9, 9, 3, 7],
]
STRIDE_KERNEL = [
    [1, 0, -1],
    [2, 0, -2],
    [1, 0, -1],
]
POOL_IMAGE = [
    [1, 4, 2, 0],
    [5, 9, 3, 7],
    [6, 2, 8, 4],
    [0, 1, 5, 3],
]


def _grid(source):
    return [list(row) for row in source]


def _literal(grid):
    lines = [", ".join(str(value) for value in row) for row in grid]
    return "[\n" + ",\n".join("    [" + line + "]" for line in lines) + ",\n]"


def _convsum_code():
    return ("image = %s\n"
            "kernel = %s\n"
            "row, col, size = 0, 0, 3\n"
            "region = [line[col:col + size] for line in image[row:row + size]]\n"
            "print(\"Выделенная область:\")\n"
            "for line in region:\n"
            "    print(line)\n"
            "print(\"Ядро:\")\n"
            "for line in kernel:\n"
            "    print(line)\n"
            "print(\"Свёртка в PyTorch: сумма произведений region[i][j] * kernel[i][j].\")\n"
            % (_literal(CONV_IMAGE), _literal(CONV_KERNEL)))


def _stride_code():
    return ("width = %d\n"
            "kernel = %d\n"
            "stride = %d\n"
            "padding = %d\n"
            "print(f\"Вход {width}×{width}, ядро {kernel}×{kernel}, шаг {stride}, padding {padding}.\")\n"
            "print(\"Ширина выхода = (width + 2 * padding - kernel) // stride + 1.\")\n"
            % (len(STRIDE_IMAGE[0]), len(STRIDE_KERNEL[0]), 2, 1))


def _pooling_code():
    return ("matrix = %s\n"
            "row, col, size = 1, 1, 2\n"
            "window = [line[col:col + size] for line in matrix[row:row + size]]\n"
            "print(\"Окно 2×2:\")\n"
            "for line in window:\n"
            "    print(line)\n"
            "print(\"Max-pooling берёт наибольшее значение окна.\")\n"
            % _literal(POOL_IMAGE))


def report(key):
    """Build a deterministic L06 report from the bundled integer matrices."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "convsum":
        return dict(kind="convolution", task=key, image=_grid(CONV_IMAGE), kernel=_grid(CONV_KERNEL),
                    window=dict(row=0, col=0, size=3), stride=1, padding=0, code=_convsum_code())
    if key == "stride":
        return dict(kind="convolution", task=key, image=_grid(STRIDE_IMAGE), kernel=_grid(STRIDE_KERNEL),
                    window=None, stride=2, padding=1, code=_stride_code())
    return dict(kind="convolution", task=key, image=_grid(POOL_IMAGE), kernel=None,
                window=dict(row=1, col=1, size=2), stride=2, padding=0, code=_pooling_code())


def _answer(key, report):
    if key == "convsum":
        image, kernel, window = report["image"], report["kernel"], report["window"]
        row, col, size = int(window["row"]), int(window["col"]), int(window["size"])
        total, terms = 0, []
        for i in range(size):
            for j in range(size):
                value, weight = image[row + i][col + j], kernel[i][j]
                total += value * weight
                terms.append(f"{value}·{weight}")
        why = (f"Попарные произведения: {' + '.join(terms)} = {total}. "
               "PyTorch выполняет свёртку как скользящее скалярное произведение без разворота ядра.")
        return total, why
    if key == "stride":
        width = len(report["image"][0])
        kernel = len(report["kernel"][0])
        stride, padding = int(report["stride"]), int(report["padding"])
        expected = (width + 2 * padding - kernel) // stride + 1
        why = (f"Ширина входа {width}, ядро {kernel}, шаг {stride}, padding {padding}. "
               f"⌊({width} + 2·{padding} − {kernel}) / {stride}⌋ + 1 = {expected}.")
        return expected, why
    window = report["window"]
    row, col, size = int(window["row"]), int(window["col"]), int(window["size"])
    values = [report["image"][row + i][col + j] for i in range(size) for j in range(size)]
    expected = max(values)
    why = (f"В окне {size}×{size} значения: {', '.join(str(value) for value in values)}. "
           f"Наибольшее — {expected}.")
    return expected, why


def grade(exercise_id, reports, answer, hint=""):
    """Compare an integer answer with a key derived from the passed report."""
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
