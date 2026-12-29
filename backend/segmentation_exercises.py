"""L11 segmentation and detection exercises over masks, NMS boxes and greedy matching.

Reports carry only task inputs: two binary masks on a small grid, candidate
boxes with confidence scores and an IoU threshold, or ground-truth boxes with
detections for greedy unique matching. Answer keys are derived from the passed
report at grading time and are never included in the payload sent to the
client. No PyTorch, datasets or files are involved.
"""

from decimal import Decimal, ROUND_HALF_UP
import json

TASKS = ("mask-iou", "dice", "nms", "detection-recall")

# mask-iou: 6x6 binary masks, answer is IoU in whole percent
IOU_GT = [
    [0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 0],
]
IOU_PRED = [
    [0, 0, 0, 1, 1, 0],
    [0, 0, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0, 0],
]

# dice: a different pair of 6x6 masks, answer is Dice in whole percent
DICE_GT = [
    [0, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 0, 0],
    [0, 0, 1, 1, 1, 0],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 0],
]
DICE_PRED = [
    [1, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0],
    [0, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 1, 0],
]

# nms: six single-class boxes in a deliberately unsorted order, torchvision xyxy
NMS_BOXES = (
    dict(id="C", x1=16, y1=14, x2=54, y2=54, score=0.80),
    dict(id="A", x1=10, y1=10, x2=50, y2=50, score=0.93),
    dict(id="F", x1=16, y1=58, x2=46, y2=86, score=0.58),
    dict(id="B", x1=60, y1=10, x2=100, y2=50, score=0.86),
    dict(id="E", x1=20, y1=60, x2=48, y2=88, score=0.64),
    dict(id="D", x1=64, y1=16, x2=102, y2=54, score=0.72),
)
NMS_THRESHOLD = 0.5
NMS_WIDTH = 110
NMS_HEIGHT = 96

# detection-recall: four GT objects, five detections, greedy unique matching
DETECTION_GT = (
    dict(id="G1", x1=10, y1=10, x2=50, y2=50),
    dict(id="G2", x1=60, y1=10, x2=100, y2=50),
    dict(id="G3", x1=10, y1=60, x2=50, y2=100),
    dict(id="G4", x1=60, y1=60, x2=100, y2=100),
)
DETECTION_PREDICTIONS = (
    dict(id="P1", x1=12, y1=12, x2=50, y2=50, score=0.82),
    dict(id="P5", x1=80, y1=72, x2=100, y2=92, score=0.63),
    dict(id="P3", x1=16, y1=14, x2=54, y2=54, score=0.91),
    dict(id="P2", x1=68, y1=12, x2=100, y2=50, score=0.88),
    dict(id="P4", x1=12, y1=66, x2=50, y2=100, score=0.74),
)
DETECTION_THRESHOLD = 0.5
DETECTION_WIDTH = 110
DETECTION_HEIGHT = 108


def _pct(numerator, denominator):
    if denominator <= 0:
        return 0
    value = Decimal(numerator) * 100 / Decimal(denominator)
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _ratio_text(numerator, denominator):
    if denominator <= 0:
        return "0"
    value = Decimal(numerator) / Decimal(denominator)
    return format(value, ".4f").replace(".", ",")


def _grid_literal(grid):
    rows = ",\n".join("    " + json.dumps([int(value) for value in row]) for row in grid)
    return "[\n" + rows + ",\n]"


def _record_literal(records):
    lines = ",\n".join("    " + json.dumps(dict(record), ensure_ascii=False) for record in records)
    return "[\n" + lines + ",\n]"


def _mask_iou_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "gt = %s\n"
            "pred = %s\n"
            "tp = fp = fn = 0\n"
            "for row_gt, row_pred in zip(gt, pred):\n"
            "    for truth, guess in zip(row_gt, row_pred):\n"
            "        if truth and guess:\n"
            "            tp += 1\n"
            "        elif guess:\n"
            "            fp += 1\n"
            "        elif truth:\n"
            "            fn += 1\n"
            "union = tp + fp + fn\n"
            "answer = 0 if union == 0 else int((Decimal(tp) * 100 / Decimal(union)).quantize(\n"
            "    Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_grid_literal(IOU_GT), _grid_literal(IOU_PRED)))


def _dice_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "gt = %s\n"
            "pred = %s\n"
            "intersection = 0\n"
            "for row_gt, row_pred in zip(gt, pred):\n"
            "    for truth, guess in zip(row_gt, row_pred):\n"
            "        if truth and guess:\n"
            "            intersection += 1\n"
            "total = sum(sum(row) for row in gt) + sum(sum(row) for row in pred)\n"
            "answer = 0 if total == 0 else int((Decimal(2 * intersection) * 100 / Decimal(total)).quantize(\n"
            "    Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_grid_literal(DICE_GT), _grid_literal(DICE_PRED)))


def _nms_code():
    return ("boxes = %s\n"
            "threshold = %s\n\n"
            "def iou(a, b):\n"
            "    ix1 = max(a[\"x1\"], b[\"x1\"])\n"
            "    iy1 = max(a[\"y1\"], b[\"y1\"])\n"
            "    ix2 = min(a[\"x2\"], b[\"x2\"])\n"
            "    iy2 = min(a[\"y2\"], b[\"y2\"])\n"
            "    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)\n"
            "    area_a = max(0, a[\"x2\"] - a[\"x1\"]) * max(0, a[\"y2\"] - a[\"y1\"])\n"
            "    area_b = max(0, b[\"x2\"] - b[\"x1\"]) * max(0, b[\"y2\"] - b[\"y1\"])\n"
            "    union = area_a + area_b - inter\n"
            "    return inter / union if union > 0 else 0.0\n\n"
            "remaining = sorted(boxes, key=lambda box: box[\"score\"], reverse=True)\n"
            "kept = []\n"
            "while remaining:\n"
            "    best = remaining.pop(0)\n"
            "    kept.append(best)\n"
            "    remaining = [box for box in remaining if iou(best, box) <= threshold]\n"
            "print(len(kept))\n"
            % (_record_literal(NMS_BOXES), NMS_THRESHOLD))


def _detection_recall_code():
    return ("from decimal import Decimal, ROUND_HALF_UP\n\n"
            "gt = %s\n"
            "predictions = %s\n"
            "threshold = %s\n\n"
            "def iou(a, b):\n"
            "    ix1 = max(a[\"x1\"], b[\"x1\"])\n"
            "    iy1 = max(a[\"y1\"], b[\"y1\"])\n"
            "    ix2 = min(a[\"x2\"], b[\"x2\"])\n"
            "    iy2 = min(a[\"y2\"], b[\"y2\"])\n"
            "    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)\n"
            "    area_a = max(0, a[\"x2\"] - a[\"x1\"]) * max(0, a[\"y2\"] - a[\"y1\"])\n"
            "    area_b = max(0, b[\"x2\"] - b[\"x1\"]) * max(0, b[\"y2\"] - b[\"y1\"])\n"
            "    union = area_a + area_b - inter\n"
            "    return inter / union if union > 0 else 0.0\n\n"
            "matched = set()\n"
            "tp = 0\n"
            "for prediction in sorted(predictions, key=lambda box: box[\"score\"], reverse=True):\n"
            "    best_id, best_iou = None, None\n"
            "    for truth in gt:\n"
            "        if truth[\"id\"] in matched:\n"
            "            continue\n"
            "        value = iou(prediction, truth)\n"
            "        if value >= threshold and (best_iou is None or value > best_iou):\n"
            "            best_id, best_iou = truth[\"id\"], value\n"
            "    if best_id is not None:\n"
            "        matched.add(best_id)\n"
            "        tp += 1\n"
            "answer = 0 if not gt else int((Decimal(tp) * 100 / Decimal(len(gt))).quantize(\n"
            "    Decimal(\"1\"), rounding=ROUND_HALF_UP))\n"
            "print(answer)\n"
            % (_record_literal(DETECTION_GT), _record_literal(DETECTION_PREDICTIONS),
               DETECTION_THRESHOLD))


def report(key):
    """Build a deterministic L11 report with no answer key."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "mask-iou":
        return dict(kind="segmentation", task=key, height=len(IOU_GT), width=len(IOU_GT[0]),
                    gt=[list(row) for row in IOU_GT], pred=[list(row) for row in IOU_PRED],
                    code=_mask_iou_code())
    if key == "dice":
        return dict(kind="segmentation", task=key, height=len(DICE_GT), width=len(DICE_GT[0]),
                    gt=[list(row) for row in DICE_GT], pred=[list(row) for row in DICE_PRED],
                    code=_dice_code())
    if key == "nms":
        return dict(kind="segmentation", task=key, iou_threshold=NMS_THRESHOLD,
                    width=NMS_WIDTH, height=NMS_HEIGHT,
                    boxes=[dict(box) for box in NMS_BOXES], code=_nms_code())
    return dict(kind="segmentation", task=key, iou_threshold=DETECTION_THRESHOLD,
                width=DETECTION_WIDTH, height=DETECTION_HEIGHT,
                gt=[dict(box) for box in DETECTION_GT],
                predictions=[dict(box) for box in DETECTION_PREDICTIONS],
                code=_detection_recall_code())


def _mask_counts(gt, pred):
    rows_gt = list(gt)
    rows_pred = list(pred)
    width = max((len(row) for row in rows_gt), default=0)
    height = max(len(rows_gt), len(rows_pred))
    tp = fp = fn = 0
    for row in range(height):
        line_gt = rows_gt[row] if row < len(rows_gt) else []
        line_pred = rows_pred[row] if row < len(rows_pred) else []
        for col in range(max(width, len(line_gt), len(line_pred))):
            truth = bool(line_gt[col]) if col < len(line_gt) else False
            guess = bool(line_pred[col]) if col < len(line_pred) else False
            if truth and guess:
                tp += 1
            elif guess:
                fp += 1
            elif truth:
                fn += 1
    return tp, fp, fn, tp + fp + fn


def _mask_iou_answer(report):
    tp, fp, fn, union = _mask_counts(report["gt"], report["pred"])
    expected = _pct(tp, union)
    if union == 0:
        return 0, ("Обе маски пусты: пересечение и объединение равны 0 пикселей, "
                   "поэтому IoU = 0.")
    true_count = tp + fn
    pred_count = tp + fp
    why = (f"Истинная маска занимает {true_count} пикселей, предсказанная — {pred_count}, "
           f"пересечение — {tp}. Тогда TP = {tp}, FP = {pred_count} − {tp} = {fp}, "
           f"FN = {true_count} − {tp} = {fn}, а объединение = TP + FP + FN = {union}. "
           f"IoU = {tp} / {union} ≈ {_ratio_text(tp, union)}, в целых процентах: {expected}.")
    return expected, why


def _dice_answer(report):
    tp, fp, fn, union = _mask_counts(report["gt"], report["pred"])
    true_count = tp + fn
    pred_count = tp + fp
    denominator = true_count + pred_count
    expected = _pct(2 * tp, denominator)
    if denominator == 0:
        return 0, ("Обе маски пусты: числитель и знаменатель Dice равны 0, "
                   "поэтому коэффициент Dice = 0.")
    why = (f"Площадь истинной маски |A| = {true_count}, предсказанной |B| = {pred_count}, "
           f"их пересечение |A ∩ B| = {tp}. Dice = 2·{tp} / ({true_count} + {pred_count}) = "
           f"{2 * tp} / {denominator} ≈ {_ratio_text(2 * tp, denominator)}, в целых процентах: "
           f"{expected}. Через ошибки это 2·TP / (2·TP + FP + FN) = {2 * tp} / "
           f"({2 * tp} + {fp} + {fn}); Dice мягче IoU, который дал бы {_ratio_text(tp, union)}.")
    return expected, why


def _iou(box_a, box_b):
    ax1, ay1 = float(box_a["x1"]), float(box_a["y1"])
    ax2, ay2 = float(box_a["x2"]), float(box_a["y2"])
    bx1, by1 = float(box_b["x1"]), float(box_b["y1"])
    bx2, by2 = float(box_b["x2"]), float(box_b["y2"])
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _decimal(value, digits=3):
    return format(Decimal(value), f".{digits}f").replace(".", ",")


def _nms_answer(report):
    boxes = list(report.get("boxes", []))
    threshold = float(report.get("iou_threshold", 0.5))
    remaining = sorted(boxes, key=lambda box: float(box["score"]), reverse=True)
    kept = []
    steps = []
    while remaining:
        best = remaining.pop(0)
        kept.append(best)
        removed = []
        left = []
        for box in remaining:
            value = _iou(best, box)
            if value > threshold:
                removed.append(f"{box['id']} (IoU {_decimal(Decimal(str(value)))})")
            else:
                left.append(box)
        score = _decimal(Decimal(str(best["score"])), 2)
        if removed:
            steps.append(f"{best['id']} ({score}) подавляет " + ", ".join(removed))
        else:
            steps.append(f"{best['id']} ({score}) никого не подавляет")
        remaining = left
    expected = len(kept)
    if not boxes:
        return 0, "Список рамок пуст: после NMS остаётся 0 рамок."
    trace = "; ".join(steps)
    survivor_ids = ", ".join(str(box["id"]) for box in kept)
    why = (f"Сортируем рамки по убыванию уверенности и идём сверху вниз; на каждом шаге "
           f"выбранная рамка удаляет оставшиеся с IoU строго больше {_decimal(Decimal(str(threshold)), 2)}. "
           f"{trace}. В итоге остаётся рамок: {expected} ({survivor_ids}).")
    return expected, why


def _detection_recall_answer(report):
    gt = list(report.get("gt", []))
    predictions = list(report.get("predictions", []))
    threshold = float(report.get("iou_threshold", 0.5))
    if not gt:
        return 0, "Истинных объектов нет, полнота не определена: 0."
    order = sorted(predictions, key=lambda box: float(box["score"]), reverse=True)
    matched = set()
    tp = 0
    steps = []
    for prediction in order:
        best_id = None
        best_value = None
        for truth in gt:
            if truth["id"] in matched:
                continue
            value = _iou(prediction, truth)
            if value >= threshold and (best_value is None or value > best_value):
                best_id, best_value = truth["id"], value
        score = _decimal(Decimal(str(prediction["score"])), 2)
        if best_id is not None:
            matched.add(best_id)
            tp += 1
            steps.append(f"{prediction['id']} ({score}) → {best_id} "
                         f"(IoU {_decimal(Decimal(str(best_value)))}) — TP")
        else:
            best_any_id, best_any = None, -1.0
            for truth in gt:
                value = _iou(prediction, truth)
                if value > best_any:
                    best_any_id, best_any = truth["id"], value
            if best_any_id in matched and best_any >= threshold:
                detail = f"лучший GT {best_any_id} уже сопоставлен (IoU {_decimal(Decimal(str(best_any)))})"
            else:
                detail = f"максимальный IoU {_decimal(Decimal(str(best_any)))} < {_decimal(Decimal(str(threshold)), 2)}"
            steps.append(f"{prediction['id']} ({score}) — FP: {detail}")
    fn = len(gt) - tp
    expected = _pct(tp, len(gt))
    trace = "; ".join(steps) if steps else "предсказаний нет"
    why = (f"Перебираем рамки по убыванию уверенности, каждая рамка ищет лучший ещё не "
           f"занятый GT с IoU ≥ {_decimal(Decimal(str(threshold)), 2)}: " + trace +
           f". Уникально сопоставлено TP = {tp} из {len(gt)} объектов, FN = {fn}. "
           f"Recall = TP / (TP + FN) = {tp} / {len(gt)} = {_ratio_text(tp, len(gt))}, "
           f"в целых процентах: {expected}.")
    return expected, why


def _answer(key, report):
    if key == "mask-iou":
        return _mask_iou_answer(report)
    if key == "dice":
        return _dice_answer(report)
    if key == "nms":
        return _nms_answer(report)
    return _detection_recall_answer(report)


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
