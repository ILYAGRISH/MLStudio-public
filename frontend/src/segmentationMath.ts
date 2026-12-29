/* L11 — бинарная сегментация: ручные маски, порог, метрики и потери. */

export const EPS = 1e-7
export const BRUSH_P = 0.9
export const THRESHOLD_STEPS = [0.3, 0.5, 0.7, 0.9]

export type Tool = 'select' | 'brush' | 'eraser'
export type PresetId = 'l11' | 'road' | 'falseAlarm' | 'blank'
export type CellType = 'TP' | 'FP' | 'FN' | 'TN'

export type Preset = {
  id: PresetId
  name: string
  hint: string
  rows: number
  cols: number
  y: number[]
  p: number[]
  cell: number
}

const zeros = (n: number) => Array.from({ length: n }, () => 0)

export const PRESETS: Preset[] = [
  {
    id: 'l11',
    name: 'L11 · 4×4',
    hint: 'Пример из лекции, яч. 215: p — уверенности, y — целевая маска (нижние две строки). При θ = 0.50 маска совпадает с эталоном, но p < 1 дают soft IoU ≈ 0.881.',
    rows: 4,
    cols: 4,
    y: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    p: [
      0.01, 0.03, 0.02, 0.02,
      0.05, 0.12, 0.09, 0.07,
      0.89, 0.85, 0.88, 0.91,
      0.99, 0.97, 0.95, 0.97,
    ],
    cell: 8, // строка 3, столбец 1
  },
  {
    id: 'road',
    name: 'Дорога · 8×8',
    hint: 'Граница дороги смазана: p около порога дают FP и FN. Подвигайте θ и посмотрите на компромисс precision/recall.',
    rows: 8,
    cols: 8,
    y: [
      0, 0, 0, 1, 1, 0, 0, 0,
      0, 0, 1, 1, 1, 1, 0, 0,
      0, 0, 1, 1, 1, 1, 0, 0,
      0, 1, 1, 1, 1, 1, 1, 0,
      0, 1, 1, 1, 1, 1, 1, 0,
      1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1,
    ],
    p: [
      0.04, 0.61, 0.18, 0.92, 0.88, 0.55, 0.05, 0.03,
      0.05, 0.22, 0.71, 0.95, 0.93, 0.42, 0.22, 0.04,
      0.04, 0.09, 0.64, 0.91, 0.89, 0.74, 0.31, 0.05,
      0.06, 0.58, 0.86, 0.96, 0.94, 0.82, 0.44, 0.12,
      0.07, 0.47, 0.83, 0.93, 0.92, 0.79, 0.63, 0.10,
      0.41, 0.88, 0.92, 0.95, 0.93, 0.87, 0.84, 0.57,
      0.62, 0.91, 0.94, 0.97, 0.95, 0.90, 0.89, 0.76,
      0.74, 0.82, 0.90, 0.93, 0.91, 0.85, 0.80, 0.38,
    ],
    cell: 13, // строка 2, столбец 6 — FN при θ = 0.50
  },
  {
    id: 'falseAlarm',
    name: 'Ложная тревога · 8×8',
    hint: 'В эталоне объекта нет, но модель уверенно «нашла» пятно справа. При θ = 0.50 это FP и precision = 0; при θ = 0.70 обе маски пусты, и IoU становится 1 по соглашению 0/0.',
    rows: 8,
    cols: 8,
    y: zeros(64),
    p: [
      0.01, 0.02, 0.03, 0.02, 0.01, 0.04, 0.08, 0.05,
      0.02, 0.03, 0.05, 0.04, 0.02, 0.12, 0.58, 0.47,
      0.01, 0.02, 0.04, 0.03, 0.03, 0.21, 0.66, 0.54,
      0.02, 0.04, 0.06, 0.05, 0.04, 0.16, 0.61, 0.39,
      0.01, 0.03, 0.05, 0.06, 0.04, 0.09, 0.24, 0.14,
      0.02, 0.02, 0.04, 0.05, 0.03, 0.06, 0.12, 0.08,
      0.01, 0.03, 0.03, 0.04, 0.02, 0.05, 0.09, 0.06,
      0.02, 0.02, 0.03, 0.03, 0.02, 0.04, 0.07, 0.05,
    ],
    cell: 22, // строка 3, столбец 7 — FP при θ = 0.50
  },
  {
    id: 'blank',
    name: 'Чистый лист · 8×8',
    hint: 'Пустые маски: y = 0 и p = 0. При θ = 0.50 обе маски пусты (0/0 → 1), и soft-оценки тоже 0/0 → 1. Нарисуйте объект кистью — или включите ластик и рисуйте p.',
    rows: 8,
    cols: 8,
    y: zeros(64),
    p: zeros(64),
    cell: 27, // строка 4, столбец 4
  },
]

export const getPreset = (id: PresetId): Preset => PRESETS.find((item) => item.id === id) ?? PRESETS[0]

export const TYPE_MEANING: Record<CellType, string> = {
  TP: 'верно найденный объект',
  FP: 'ложная тревога: объект предсказан, а в эталоне фон',
  FN: 'пропуск: объект есть в эталоне, но p ниже порога',
  TN: 'верно отнесённый к фону пиксель',
}

export type SegResult = {
  n: number
  pred: number[]
  cells: CellType[]
  tp: number
  fp: number
  fn: number
  tn: number
  posGt: number
  posPred: number
  gtEmpty: boolean
  predEmpty: boolean
  masksEmpty: boolean
  iou: number
  iouZero: boolean
  dice: number
  diceZero: boolean
  precision: number
  precisionDefined: boolean
  recall: number
  recallDefined: boolean
  sumY: number
  sumP: number
  inter: number
  softUnion: number
  softUnionZero: boolean
  softIou: number
  jaccardLoss: number
  softDice: number
  softDiceZero: boolean
  diceLoss: number
  bce: number
  bceSum: number
  terms: number[]
}

/**
 * Считает бинарные метрики при пороге threshold (M_i = 1 при p_i >= threshold)
 * и soft-оценки по вероятностям p без порога.
 * Соглашение о 0/0: IoU, Dice, soft IoU и soft Dice при пустых масках равны 1.
 */
export function computeSeg(y: number[], p: number[], threshold: number): SegResult {
  const n = y.length
  const pred = new Array<number>(n)
  const cells = new Array<CellType>(n)
  const terms = new Array<number>(n)
  let tp = 0
  let fp = 0
  let fn = 0
  let tn = 0
  let sumY = 0
  let sumP = 0
  let inter = 0
  let bceSum = 0

  for (let i = 0; i < n; i++) {
    const t = y[i] ? 1 : 0
    const v = p[i]
    const m = v >= threshold ? 1 : 0
    pred[i] = m
    if (t && m) {
      tp++
      cells[i] = 'TP'
    } else if (!t && m) {
      fp++
      cells[i] = 'FP'
    } else if (t && !m) {
      fn++
      cells[i] = 'FN'
    } else {
      tn++
      cells[i] = 'TN'
    }
    sumY += t
    sumP += v
    inter += v * t
    const q = Math.min(1 - EPS, Math.max(EPS, v))
    const term = -(t * Math.log(q) + (1 - t) * Math.log(1 - q))
    terms[i] = term
    bceSum += term
  }

  const iouDen = tp + fp + fn
  const diceDen = 2 * tp + fp + fn
  const iouZero = iouDen === 0
  const diceZero = diceDen === 0
  const precisionDefined = tp + fp > 0
  const recallDefined = tp + fn > 0
  const softUnion = sumP + sumY - inter
  const softUnionZero = softUnion <= 0
  const softDiceDen = sumP + sumY
  const softDiceZero = softDiceDen === 0
  const softIou = softUnionZero ? 1 : inter / softUnion
  const softDice = softDiceZero ? 1 : (2 * inter) / softDiceDen

  return {
    n,
    pred,
    cells,
    tp,
    fp,
    fn,
    tn,
    posGt: tp + fn,
    posPred: tp + fp,
    gtEmpty: tp + fn === 0,
    predEmpty: tp + fp === 0,
    masksEmpty: iouZero,
    iou: iouZero ? 1 : tp / iouDen,
    iouZero,
    dice: diceZero ? 1 : (2 * tp) / diceDen,
    diceZero,
    precision: precisionDefined ? tp / (tp + fp) : 0,
    precisionDefined,
    recall: recallDefined ? tp / (tp + fn) : 0,
    recallDefined,
    sumY,
    sumP,
    inter,
    softUnion,
    softUnionZero,
    softIou,
    jaccardLoss: 1 - softIou,
    softDice,
    softDiceZero,
    diceLoss: 1 - softDice,
    bce: bceSum / n,
    bceSum,
    terms,
  }
}

/** Число с фиксированным количеством знаков после точки; «—» для неопределённых значений. */
export function fmt(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return '—'
  const s = value.toFixed(digits)
  return Number(s) === 0 ? (0).toFixed(digits) : s
}

const pyGrid = (values: number[], rows: number, cols: number): string => {
  const lines: string[] = []
  for (let r = 0; r < rows; r++) {
    const row = values.slice(r * cols, (r + 1) * cols).map((v) => String(Number(v.toFixed(4))))
    lines.push('    [' + row.join(', ') + '],')
  }
  return '[\n' + lines.join('\n') + '\n]'
}

/** Автономный Python-скрипт (только стандартный math) для текущих масок, порога и ячейки. */
export function buildPython(
  y: number[],
  p: number[],
  rows: number,
  cols: number,
  threshold: number,
  cell: number,
): string {
  const cellRow = Math.floor(cell / cols)
  const cellCol = cell % cols
  const theta = Number(threshold.toFixed(2))
  return `# L11 · Бинарная сегментация: метрики и потери для текущих масок.
# y и p заданы вручную (готовый пример или рисунок) — модель не обучается.
# Запуск: python L11-segmentation.py (нужен только стандартный модуль math).
import math

# y — эталон (0/1), p — вероятности модели в [0, 1].
Y = ${pyGrid(y, rows, cols)}
P = ${pyGrid(p, rows, cols)}
THETA = ${theta}  # пиксель считается объектом, если p >= THETA
CELL = (${cellRow}, ${cellCol})  # выбранная ячейка: (строка, столбец), 0-индексация
EPS = 1e-7

ROWS, COLS = len(Y), len(Y[0])
N = ROWS * COLS
y = [v for row in Y for v in row]
p = [v for row in P for v in row]

# 1. Порог превращает вероятности p в бинарную маску M (M_i = 1 при p_i >= THETA).
M = [1 if v >= THETA else 0 for v in p]
TP = sum(1 for t, m in zip(y, M) if t == 1 and m == 1)
FP = sum(1 for t, m in zip(y, M) if t == 0 and m == 1)
FN = sum(1 for t, m in zip(y, M) if t == 1 and m == 0)
TN = sum(1 for t, m in zip(y, M) if t == 0 and m == 0)

# 2. Бинарные метрики. При пустых масках (0/0) считаем IoU = Dice = 1.
iou_den = TP + FP + FN
dice_den = 2 * TP + FP + FN
iou = TP / iou_den if iou_den else 1.0
dice = 2 * TP / dice_den if dice_den else 1.0
precision = TP / (TP + FP) if TP + FP else None  # 0/0 -> не определено
recall = TP / (TP + FN) if TP + FN else None     # 0/0 -> не определено

# 3. Region-based (soft): вероятности p входят напрямую, без порога.
sum_y = sum(y)
sum_p = sum(p)
inter = sum(t * v for t, v in zip(y, p))         # |A ∩ B| = Σ p·y
union = sum_p + sum_y - inter                    # |A ∪ B|
soft_iou = inter / union if union else 1.0
jaccard_loss = 1.0 - soft_iou
soft_dice = 2 * inter / (sum_p + sum_y) if (sum_p + sum_y) else 1.0
dice_loss = 1.0 - soft_dice

# 4. Distribution-based: BCE по вероятностям, p клиппится в [EPS, 1 - EPS].
terms = []
for t, v in zip(y, p):
    q = min(max(v, EPS), 1.0 - EPS)
    terms.append(-(t * math.log(q) + (1 - t) * math.log(1.0 - q)))
bce = sum(terms) / N


def show(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


print("L11 · бинарная сегментация: маски заданы вручную, обучение не выполняется")
print(f"Сетка {ROWS}x{COLS}, порог theta = {THETA:.2f}: M = 1 при p >= theta; пикселей объекта: {sum(M)}")
print(f"Матрица ошибок: TP = {TP}, FP = {FP}, FN = {FN}, TN = {TN}")
print(f"IoU = {show(iou)}; Dice = {show(dice)}; Precision = {show(precision)}; Recall = {show(recall)}")
print(f"Soft IoU = {show(soft_iou)}; Jaccard loss = {show(jaccard_loss)}; Soft Dice = {show(soft_dice)}; Dice loss = {show(dice_loss)}")
print(f"BCE = {show(bce, 4)} (клиппинг p в [1e-7, 1 - 1e-7])")

r, c = CELL
i = r * COLS + c
kind = "TP" if y[i] and M[i] else "FP" if M[i] else "FN" if y[i] else "TN"
print(f"Ячейка ({r + 1}, {c + 1}): y = {y[i]}, p = {p[i]:.2f}, M = {M[i]} -> {kind}; BCE_i = {terms[i]:.4f}")

if iou_den == 0:
    print("Обе маски пусты: IoU и Dice считаем равными 1 (0/0).")
if precision is None:
    print("TP + FP = 0: precision не определено (0/0), в отчётах обычно 0.")
if recall is None:
    print("TP + FN = 0: recall не определено (0/0), в отчётах обычно 0.")
`
}
