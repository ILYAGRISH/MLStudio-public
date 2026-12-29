/* L11 — «Сегментация и детектирование»: математика детекции.
   IoU, жадный NMS, взаимно однозначное сопоставление, PR-кривая и 101-точечная AP. */

export const IMG = {
  width: 500,
  height: 399,
  photoId: 60855,
  photoSrc: '/api/l11/photos/60855',
  cls: 53,
  clsName: 'apple',
  clsRu: 'яблоко',
} as const

export const MIN_BOX = 8
export const DEFAULT_CONF = 0.5
export const DEFAULT_IOU_MATCH = 0.5
export const DEFAULT_IOU_NMS = 0.5

/** Пороги COCO AP@[.50:.95]. */
export const IOU_THRESHOLDS: number[] = Array.from({ length: 10 }, (_, i) => Math.round((0.5 + i * 0.05) * 100) / 100)

export interface Box {
  id: string
  x: number
  y: number
  w: number
  h: number
  conf?: number
  cls: number
}

/* ---------- Эталонные данные из лекции (яч. 417–421) ---------- */

export const LECTURE_GT: Box[] = [
  { id: 'g1', x: 269.44, y: 61.96, w: 154.91, h: 161.48, cls: 53 },
  { id: 'g2', x: 24.26, y: 208.04, w: 177.04, h: 176.13, cls: 53 },
]

export const LECTURE_PRED: Box[] = [
  { id: 'p1', x: 290, y: 50, w: 170, h: 160, conf: 0.7, cls: 53 },
  { id: 'p2', x: 10, y: 200, w: 190, h: 180, conf: 0.8, cls: 53 },
  { id: 'p3', x: 310, y: 250, w: 120, h: 130, conf: 0.75, cls: 53 },
]

/** Пример с дублями: к каждой удачной рамке добавлена почти совпадающая копия с меньшим confidence. */
export const DUPLICATE_PRED: Box[] = [
  ...LECTURE_PRED.map((b) => ({ ...b })),
  { id: 'p4', x: 300, y: 58, w: 170, h: 160, conf: 0.63, cls: 53 },
  { id: 'p5', x: 20, y: 208, w: 190, h: 180, conf: 0.72, cls: 53 },
]

export const cloneBoxes = (boxes: Box[]): Box[] => boxes.map((b) => ({ ...b }))

/* ---------- Форматирование ---------- */

export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—'
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}

/** Число для <input type="number">: без хвостовых нулей и без Unicode-минуса. */
export function inputNum(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return ''
  return String(Number(v.toFixed(digits)))
}

export function round2(v: number): number {
  return Math.round(v * 100) / 100
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v))
}

/** Геометрия для XYWH → XYXY и ограничение рамки пределами изображения. */
export function fitBox(x: number, y: number, w: number, h: number) {
  const cw = clamp(w, MIN_BOX, IMG.width)
  const ch = clamp(h, MIN_BOX, IMG.height)
  return {
    x: clamp(x, 0, IMG.width - cw),
    y: clamp(y, 0, IMG.height - ch),
    w: cw,
    h: ch,
  }
}

/* ---------- IoU и пересечение ---------- */

export interface XYXY {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface IntersectionDetail {
  a: XYXY
  b: XYXY
  /** Координаты пересечения (x2/y2 могут быть левее/выше x1/y1, если пересечения нет). */
  ix1: number
  iy1: number
  ix2: number
  iy2: number
  iw: number
  ih: number
  inter: number
  areaA: number
  areaB: number
  union: number
  iou: number
  overlap: boolean
}

export function toXYXY(b: Box): XYXY {
  return { x1: b.x, y1: b.y, x2: b.x + b.w, y2: b.y + b.h }
}

export function intersect(a: Box, b: Box): IntersectionDetail {
  const A = toXYXY(a)
  const B = toXYXY(b)
  const ix1 = Math.max(A.x1, B.x1)
  const iy1 = Math.max(A.y1, B.y1)
  const ix2 = Math.min(A.x2, B.x2)
  const iy2 = Math.min(A.y2, B.y2)
  const iw = Math.max(0, ix2 - ix1)
  const ih = Math.max(0, iy2 - iy1)
  const inter = iw * ih
  const areaA = Math.max(0, a.w) * Math.max(0, a.h)
  const areaB = Math.max(0, b.w) * Math.max(0, b.h)
  const union = areaA + areaB - inter
  const iou = union > 0 ? inter / union : 0
  return { a: A, b: B, ix1, iy1, ix2, iy2, iw, ih, inter, areaA, areaB, union, iou, overlap: inter > 0 }
}

export function iou(a: Box, b: Box): number {
  return intersect(a, b).iou
}

export function iouMatrix(gt: Box[], preds: Box[]): IntersectionDetail[][] {
  return gt.map((g) => preds.map((p) => intersect(g, p)))
}

/* ---------- Сортировка и жадный NMS ---------- */

/** По убыванию confidence; при равенстве — в исходном порядке (как argsort stable). */
export function sortPreds(preds: Box[]): Box[] {
  return preds
    .map((b, i) => ({ b, i }))
    .sort((u, v) => (v.b.conf ?? 0) - (u.b.conf ?? 0) || u.i - v.i)
    .map((x) => x.b)
}

export interface NmsSuppressed {
  predId: string
  iou: number
}

export interface NmsStep {
  step: number
  keptId: string
  conf: number
  suppressed: NmsSuppressed[]
}

export interface NmsResult {
  enabled: boolean
  threshold: number
  /** Все прогнозы по убыванию confidence. */
  sorted: Box[]
  /** Выжившие после NMS (или все, если NMS выключен), по убыванию confidence. */
  kept: Box[]
  suppressed: Record<string, { byId: string; iou: number }>
  steps: NmsStep[]
}

export function runNms(preds: Box[], threshold: number, enabled: boolean): NmsResult {
  const sorted = sortPreds(preds)
  if (!enabled) {
    return { enabled: false, threshold, sorted, kept: sorted, suppressed: {}, steps: [] }
  }
  let remaining = sorted.map((_, i) => i)
  const kept: Box[] = []
  const suppressed: Record<string, { byId: string; iou: number }> = {}
  const steps: NmsStep[] = []
  while (remaining.length) {
    const pick = remaining[0]
    remaining = remaining.slice(1)
    const picked = sorted[pick]
    const sup: NmsSuppressed[] = []
    const next: number[] = []
    for (const idx of remaining) {
      const cand = sorted[idx]
      const v = iou(picked, cand)
      if (picked.cls === cand.cls && v > threshold) {
        suppressed[cand.id] = { byId: picked.id, iou: v }
        sup.push({ predId: cand.id, iou: v })
      } else {
        next.push(idx)
      }
    }
    remaining = next
    kept.push(picked)
    steps.push({ step: steps.length + 1, keptId: picked.id, conf: picked.conf ?? 0, suppressed: sup })
  }
  return { enabled: true, threshold, sorted, kept, suppressed, steps }
}

/* ---------- Взаимно однозначное сопоставление ---------- */

export interface MatchRow {
  predId: string
  conf: number
  rank: number
  status: 'TP' | 'FP'
  gtId: string | null
  gtIndex: number | null
  /** IoU с выбранным GT для TP или лучший IoU (с любым GT) для FP. */
  iou: number
  bestIou: number
  bestGtIndex: number | null
  reason: string
}

export interface PrPoint {
  predId: string
  rank: number
  conf: number
  isTp: boolean
  tp: number
  fp: number
  fn: number
  precision: number
  recall: number
  gtId: string | null
  gtIndex: number | null
  iou: number
}

export interface MatchResult {
  rows: MatchRow[]
  tp: number
  fp: number
  fn: number
  precision: number
  recall: number
  matchedGtIds: string[]
  freeGtIds: string[]
  /** Накопленные TP/FP/FN, Precision и Recall после каждой рамки в порядке убывания score. */
  pr: PrPoint[]
}

/**
 * Жадное сопоставление: прогнозы уже отсортированы по убыванию score.
 * Каждый прогноз получает лучший СВОБОДНЫЙ GT того же класса с IoU >= threshold.
 */
export function greedyMatch(gt: Box[], orderedPreds: Box[], threshold: number): MatchResult {
  const used = new Set<string>()
  const usedBy: Record<string, string> = {}
  let tp = 0
  let fp = 0
  const rows: MatchRow[] = []
  const pr: PrPoint[] = []
  const thrText = threshold.toFixed(2)

  orderedPreds.forEach((p, idx) => {
    let bestFree: { g: Box; gi: number; iou: number } | null = null
    let bestAny: { g: Box; gi: number; iou: number } | null = null
    for (let gi = 0; gi < gt.length; gi++) {
      const g = gt[gi]
      if (g.cls !== p.cls) continue
      const v = iou(g, p)
      if (bestAny === null || v > bestAny.iou + 1e-12) bestAny = { g, gi, iou: v }
      if (!used.has(g.id) && (bestFree === null || v > bestFree.iou + 1e-12)) bestFree = { g, gi, iou: v }
    }

    let row: MatchRow
    if (bestFree && bestFree.iou >= threshold - 1e-12) {
      used.add(bestFree.g.id)
      usedBy[bestFree.g.id] = p.id
      tp += 1
      row = {
        predId: p.id,
        conf: p.conf ?? 0,
        rank: idx + 1,
        status: 'TP',
        gtId: bestFree.g.id,
        gtIndex: bestFree.gi,
        iou: bestFree.iou,
        bestIou: bestAny ? bestAny.iou : bestFree.iou,
        bestGtIndex: bestAny ? bestAny.gi : bestFree.gi,
        reason: `совпала с GT${bestFree.gi + 1}: IoU ${fmt(bestFree.iou)} ≥ ${thrText}`,
      }
    } else {
      fp += 1
      let reason: string
      if (!bestAny) {
        reason = 'на фото нет GT того же класса'
      } else if (bestAny.iou < threshold - 1e-12) {
        reason =
          bestAny.iou <= 0
            ? `пересечения с GT нет: max IoU ${fmt(0)} < ${thrText}`
            : `лучший IoU ${fmt(bestAny.iou)} с GT${bestAny.gi + 1} < ${thrText}`
      } else {
        const byId = usedBy[bestAny.g.id]
        const byNote = byId ? '' : 'рамкой с большим score'
        reason = `GT${bestAny.gi + 1} уже занят${byNote} (IoU ${fmt(bestAny.iou)} ≥ ${thrText})`
      }
      row = {
        predId: p.id,
        conf: p.conf ?? 0,
        rank: idx + 1,
        status: 'FP',
        gtId: null,
        gtIndex: null,
        iou: bestAny ? bestAny.iou : 0,
        bestIou: bestAny ? bestAny.iou : 0,
        bestGtIndex: bestAny ? bestAny.gi : null,
        reason,
      }
    }
    rows.push(row)
    pr.push({
      predId: p.id,
      rank: idx + 1,
      conf: p.conf ?? 0,
      isTp: row.status === 'TP',
      tp,
      fp,
      fn: Math.max(0, gt.length - tp),
      precision: tp / (tp + fp),
      recall: gt.length ? tp / gt.length : 0,
      gtId: row.gtId,
      gtIndex: row.gtIndex,
      iou: row.iou,
    })
  })

  return {
    rows,
    tp,
    fp,
    fn: Math.max(0, gt.length - tp),
    precision: tp + fp > 0 ? tp / (tp + fp) : 0,
    recall: gt.length ? tp / gt.length : 0,
    matchedGtIds: gt.filter((g) => used.has(g.id)).map((g) => g.id),
    freeGtIds: gt.filter((g) => !used.has(g.id)).map((g) => g.id),
    pr,
  }
}

/* ---------- PR-кривая и AP со 101-точечной интерполяцией ---------- */

export interface EnvelopeStep {
  from: number
  to: number
  precision: number
}

export interface PrCurve {
  points: PrPoint[]
  /** Ступени интерполированной точности p_interp(r) = max precision при recall >= r. */
  steps: EnvelopeStep[]
  /** 101 значение precision для recall = 0.00, 0.01, …, 1.00 (0, если recall недостижим). */
  samples: number[]
  ap: number
  maxRecall: number
}

/** 101-точечная интерполяция COCO: AP = (1/101) * Σ_{r=0..1} max{p_i : recall_i >= r}. */
export function prCurve(match: MatchResult, gtCount: number): PrCurve {
  const points = match.pr
  const recalls = points.map((p) => p.recall)
  const precisions = points.map((p) => p.precision)
  const samples: number[] = []
  for (let k = 0; k <= 100; k++) {
    const r = k / 100
    let best = 0
    let found = false
    for (let i = 0; i < recalls.length; i++) {
      if (recalls[i] + 1e-12 >= r) {
        found = true
        if (precisions[i] > best) best = precisions[i]
      }
    }
    samples.push(found ? best : 0)
  }
  const ap = samples.reduce((s, v) => s + v, 0) / 101

  const uniq: number[] = []
  for (const r of recalls) {
    if (!uniq.length || Math.abs(r - uniq[uniq.length - 1]) > 1e-12) uniq.push(r)
  }
  const steps: EnvelopeStep[] = []
  if (uniq.length) {
    let prev = 0
    for (const q of uniq) {
      let best = 0
      for (let i = 0; i < recalls.length; i++) {
        if (recalls[i] + 1e-12 >= q && precisions[i] > best) best = precisions[i]
      }
      steps.push({ from: prev, to: q, precision: best })
      prev = q
    }
  }
  const maxRecall = gtCount > 0 && recalls.length ? recalls[recalls.length - 1] : 0
  return { points, steps, samples, ap, maxRecall }
}

export interface ApRow {
  threshold: number
  ap: number
  tp: number
  fp: number
  fn: number
  curve: PrCurve
  match: MatchResult
}

/** AP для набора порогов IoU; прогнозы — все выжившие после NMS, по убыванию score. */
export function evaluateThresholds(gt: Box[], orderedKept: Box[], thresholds: number[] = IOU_THRESHOLDS): ApRow[] {
  return thresholds.map((threshold) => {
    const match = greedyMatch(gt, orderedKept, threshold)
    const curve = prCurve(match, gt.length)
    return { threshold, ap: curve.ap, tp: match.tp, fp: match.fp, fn: match.fn, curve, match }
  })
}

export function meanOf(values: number[]): number {
  return values.length ? values.reduce((s, v) => s + v, 0) / values.length : 0
}

/* ---------- Генерация автономного Python-скрипта ---------- */

export interface PythonState {
  gt: Box[]
  preds: Box[]
  conf: number
  iouMatch: number
  nmsOn: boolean
  iouNms: number
}

const pyBox = (b: Box) => `(${inputNum(b.x, 2)}, ${inputNum(b.y, 2)}, ${inputNum(b.w, 2)}, ${inputNum(b.h, 2)})`

export function buildPython(state: PythonState): string {
  const { gt, preds, conf, iouMatch, nmsOn, iouNms } = state
  const gtRows = gt.length
    ? gt.map((b, i) => `    {"id": "GT${i + 1}", "box": ${pyBox(b)}, "cls": ${b.cls}},`).join('\n')
    : ''
  const predRows = preds.length
    ? preds
        .map((b, i) => `    {"id": "P${i + 1}", "box": ${pyBox(b)}, "score": ${inputNum(b.conf ?? 0, 4)}, "cls": ${b.cls}},`)
        .join('\n')
    : ''
  return `# -*- coding: utf-8 -*-
"""L11 - Detection: IoU, greedy NMS, matching, PR curve and 101-point AP.

Autonomous script (standard library only). Generated from the current state of
the ML Studio page #lab/l11/detection. Photo: COCO 60855 (500 x 399), class 53 (apple).
Run: python L11-detection.py
"""
IMAGE = (500, 399)

# Ground-truth boxes from COCO annotations, XYWH (x, y, width, height).
GT = [
${gtRows}
]

# Lecture predictions, XYWH + confidence + class. Boxes are illustrative (manual).
PRED = [
${predRows}
]

CONF_THRESHOLD = ${inputNum(conf, 4)}   # operating point only; does NOT affect AP
IOU_MATCH = ${inputNum(iouMatch, 4)}     # operating-point matching threshold
NMS_ON = ${nmsOn ? 'True' : 'False'}
IOU_NMS = ${inputNum(iouNms, 4)}
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def iou_detail(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def sort_preds(preds):
    # confidence descending; ties keep the original order
    return [p for _, p in sorted(enumerate(preds), key=lambda t: (-t[1]["score"], t[0]))]


def run_nms(preds):
    sorted_preds = sort_preds(preds)
    if not NMS_ON:
        return sorted_preds, sorted_preds, [], {}
    remaining = list(sorted_preds)
    kept, steps, suppressed = [], [], {}
    while remaining:
        picked = remaining.pop(0)
        sup, rest = [], []
        for cand in remaining:
            v = iou_detail(picked["box"], cand["box"])
            if picked["cls"] == cand["cls"] and v > IOU_NMS:
                suppressed[cand["id"]] = (picked["id"], v)
                sup.append((cand["id"], v))
            else:
                rest.append(cand)
        remaining = rest
        kept.append(picked)
        steps.append((picked, sup))
    return sorted_preds, kept, steps, suppressed


def match(gt, preds, iou_thr):
    used, rows = set(), []
    tp = fp = 0
    for p in preds:
        best_free = None
        best_any = None
        for gi, g in enumerate(gt):
            if g["cls"] != p["cls"]:
                continue
            v = iou_detail(g["box"], p["box"])
            if best_any is None or v > best_any[1] + 1e-12:
                best_any = (gi, v)
            if gi not in used and (best_free is None or v > best_free[1] + 1e-12):
                best_free = (gi, v)
        if best_free is not None and best_free[1] >= iou_thr - 1e-12:
            used.add(best_free[0])
            tp += 1
            rows.append((p, "TP", best_free[0], best_free[1]))
        else:
            fp += 1
            gid, v = best_any if best_any is not None else (None, 0.0)
            rows.append((p, "FP", None, v, gid))
    fn = max(0, len(gt) - tp)
    return rows, tp, fp, fn


def pr_and_ap(gt_count, rows):
    tp = fp = 0
    points = []
    for rank, row in enumerate(rows, 1):
        is_tp = row[1] == "TP"
        tp += int(is_tp)
        fp += int(not is_tp)
        recall = tp / gt_count if gt_count else 0.0
        precision = tp / (tp + fp)
        points.append((row[0]["score"], is_tp, recall, precision))
    samples = []
    for k in range(101):
        r = k / 100.0
        eligible = [prec for _, _, rec, prec in points if rec + 1e-12 >= r]
        samples.append(max(eligible) if eligible else 0.0)
    return points, sum(samples) / 101.0, samples


# 1. IoU matrix: rows = GT, columns = predictions in the original order.
print("IoU matrix (rows = GT, cols = P):")
for gi, g in enumerate(GT):
    vals = "  ".join(f"{iou_detail(g['box'], p['box']):.4f}" for p in PRED)
    print(f"  GT{gi + 1}: {vals}")

# 2. Sort predictions by confidence and apply greedy NMS.
sorted_preds, kept_preds, nms_steps, suppressed = run_nms(PRED)
print("\\nSorted predictions by confidence:")
for rank, p in enumerate(sorted_preds, 1):
    print(f"  {rank}. {p['id']}: conf={p['score']:.2f}")

if NMS_ON:
    print(f"\\nGreedy NMS (IoU > {IOU_NMS:.2f} suppresses):")
    for step_no, (picked, sup) in enumerate(nms_steps, 1):
        print(f"  step {step_no}: keep {picked['id']} (conf={picked['score']:.2f})")
        if not sup:
            print("    nothing suppressed")
        for cid, v in sup:
            print(f"    suppress {cid}: IoU={v:.4f} > {IOU_NMS:.2f}")
    survivors = kept_preds
else:
    print("\\nNMS is OFF: all predictions are kept.")
    survivors = sorted_preds
print("  kept P: " + ", ".join(p["id"] for p in survivors))

# 3. Operating point: confidence threshold after NMS, then one-to-one matching.
op_preds = [p for p in survivors if p["score"] >= CONF_THRESHOLD]
op_rows, tp, fp, fn = match(GT, op_preds, IOU_MATCH)
print(f"\\nOperating point: conf >= {CONF_THRESHOLD:.2f}, IoU match >= {IOU_MATCH:.2f}")
for rank, row in enumerate(op_rows, 1):
    p = row[0]
    if row[1] == "TP":
        print(f"  {rank}. {p['id']}: conf={p['score']:.2f} -> TP (GT{row[2] + 1}, IoU={row[3]:.4f})")
    else:
        print(f"  {rank}. {p['id']}: conf={p['score']:.2f} -> FP (best IoU={row[3]:.4f})")
matched_gt = {row[2] for row in op_rows if row[1] == "TP"}
for gi in range(len(GT)):
    if gi not in matched_gt:
        print(f"  FN: GT{gi + 1} not matched")
precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / len(GT) if GT else 0.0
print(f"  TP={tp} FP={fp} FN={fn} Precision={precision:.4f} Recall={recall:.4f}")

# 4. PR curve and AP@0.50 (all NMS survivors, confidence threshold is not applied).
rows50, _, _, _ = match(GT, survivors, 0.5)
points, ap50, _ = pr_and_ap(len(GT), rows50)
print("\\nRanked list for AP@0.50 (all NMS survivors):")
for rank, (score, is_tp, rec, prec) in enumerate(points, 1):
    print(f"  {rank}. conf={score:.2f} {'TP' if is_tp else 'FP'} recall={rec:.3f} precision={prec:.3f}")
print(f"AP@0.50 (101-point interpolation) = {ap50:.4f}")
print(f"  confidence threshold does not change AP: {CONF_THRESHOLD:.2f} is only the operating point")

# 5. AP for IoU thresholds 0.50, 0.55, ..., 0.95 and their mean.
print("\\nAP by IoU threshold (101-point interpolation):")
ap_values = []
for thr in IOU_THRESHOLDS:
    rows_t, _, _, _ = match(GT, survivors, thr)
    _, ap_t, _ = pr_and_ap(len(GT), rows_t)
    ap_values.append(ap_t)
    print(f"  AP@{thr:.2f} = {ap_t:.4f}")
print(f"AP@[0.50:0.95] = {sum(ap_values) / len(ap_values):.4f} (mean over 10 IoU thresholds, one class)")
print("mAP over classes: average AP over classes; only class 53 (apple) is present here,")
print("so the class-average equals AP. This is different from averaging over IoU thresholds.")
`
}
