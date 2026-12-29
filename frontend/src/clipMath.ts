/* L12 · CLIP: учебная математика. Векторы признаков заданы вручную — это не обученная сеть. */

export type Vec = number[]
export type SearchDir = 't2i' | 'i2t'

export const FEATURES = ['спорт', 'еда', 'животное', 'пейзаж'] as const
export const FEATURE_COLORS = ['#6847ee', '#b86e00', '#0f9b73', '#2563eb']
export const BATCH = 3
export const DEFAULT_SCALE = 5
export const SCALE_MIN = 1
export const SCALE_MAX = 100
export const VALUE_STEP = 0.05

export interface Photo {
  id: number
  url: string
  title: string
  short: string
  vec: Vec
}

export interface Caption {
  label: string
  short: string
  vec: Vec
}

/* Три настоящих фото COCO (L11) и четыре подписи; признаки: спорт, еда, животное, пейзаж. */
export const PHOTOS: Photo[] = [
  { id: 448263, url: '/api/l11/photos/448263', title: 'Бейсбол', short: 'бейсбол', vec: [0.95, 0.05, 0.05, 0.50] },
  { id: 60855, url: '/api/l11/photos/60855', title: 'Фрукты', short: 'фрукты', vec: [0.05, 0.95, 0.05, 0.30] },
  { id: 435206, url: '/api/l11/photos/435206', title: 'Скот на берегу', short: 'скот', vec: [0.05, 0.10, 0.95, 0.80] },
]

export const CAPTIONS: Caption[] = [
  { label: 'бейсбольный матч', short: 'бейсбол', vec: [0.95, 0.05, 0.10, 0.10] },
  { label: 'спелые фрукты', short: 'фрукты', vec: [0.05, 0.95, 0.05, 0.10] },
  { label: 'коровы на берегу', short: 'скот', vec: [0.05, 0.05, 0.95, 0.40] },
  { label: 'горный пейзаж', short: 'пейзаж', vec: [0.05, 0.05, 0.05, 0.95] },
]

export const INITIAL_IMAGES: Vec[] = PHOTOS.map((p) => [...p.vec])
export const INITIAL_TEXTS: Vec[] = CAPTIONS.map((c) => [...c.vec])
export const cloneVecs = (list: Vec[]): Vec[] => list.map((v) => [...v])

const EPS = 1e-12

export const dot = (a: Vec, b: Vec) => a.reduce((s, x, i) => s + x * b[i], 0)
export const norm = (a: Vec) => Math.sqrt(dot(a, a))

export function normalize(a: Vec): Vec {
  const n = norm(a)
  return n < EPS ? a.map(() => 0) : a.map((x) => x / n)
}

export function cosine(a: Vec, b: Vec): number {
  return dot(normalize(a), normalize(b))
}

export function softmax(logits: number[]): number[] {
  if (!logits.length) return []
  const m = Math.max(...logits)
  const ex = logits.map((z) => Math.exp(z - m))
  const sum = ex.reduce((s, x) => s + x, 0)
  return ex.map((x) => (sum > 0 ? x / sum : 0))
}

export function logSoftmax(logits: number[]): number[] {
  const m = Math.max(...logits)
  const lse = m + Math.log(logits.reduce((s, z) => s + Math.exp(z - m), 0))
  return logits.map((z) => z - lse)
}

export function similarityMatrix(images: Vec[], texts: Vec[]): number[][] {
  return images.map((im) => texts.map((tx) => cosine(im, tx)))
}

export interface Rank {
  index: number
  sim: number
  logit: number
  prob: number
}

function rankBy(sims: number[], scale: number): Rank[] {
  const logits = sims.map((s) => scale * s)
  const probs = softmax(logits)
  return sims
    .map((sim, index) => ({ index, sim, logit: logits[index], prob: probs[index] }))
    .sort((a, b) => b.prob - a.prob || b.sim - a.sim || a.index - b.index)
}

export const rankImages = (sims: number[][], textIdx: number, scale: number) =>
  rankBy(sims.map((row) => row[textIdx]), scale)

export const rankTexts = (sims: number[][], imageIdx: number, scale: number) => rankBy(sims[imageIdx], scale)

export interface ZeroShot {
  ranking: Rank[]
  probs: number[]
  pred: number
  count: number
}

/** Zero-shot по строке близостей фото: softmax только по выбранным подписям. */
export function zeroShot(simsRow: number[], labels: boolean[], scale: number): ZeroShot {
  const chosen = simsRow.map((_, j) => j).filter((j) => labels[j])
  const probs = simsRow.map(() => 0)
  if (!chosen.length) return { ranking: [], probs, pred: -1, count: 0 }
  const ranking = rankBy(chosen.map((j) => simsRow[j]), scale).map((r) => ({ ...r, index: chosen[r.index] }))
  ranking.forEach((r) => (probs[r.index] = r.prob))
  return { ranking, probs, pred: ranking[0].index, count: chosen.length }
}

export interface ZeroShotScore {
  correct: number
  total: number
  preds: number[]
}

export function zeroShotAccuracy(sims: number[][], labels: boolean[], scale: number): ZeroShotScore {
  const total = Math.min(BATCH, sims.length)
  const preds: number[] = []
  let correct = 0
  for (let i = 0; i < total; i++) {
    const z = zeroShot(sims[i], labels, scale)
    preds.push(z.pred)
    if (z.pred === i && labels[i]) correct++
  }
  return { correct, total, preds }
}

export interface BatchLoss {
  logits: number[][]
  rows: number[]
  cols: number[]
  rowMean: number
  colMean: number
  total: number
}

/** Симметричная контрастивная потеря CLIP на батче пар (фото i ↔ подпись i). */
export function contrastiveBatch(sims: number[][], scale: number): BatchLoss {
  const n = Math.min(BATCH, sims.length, sims[0]?.length ?? 0)
  const logits = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => scale * sims[i][j]))
  const rows = logits.map((row, i) => -logSoftmax(row)[i])
  const cols = Array.from({ length: n }, (_, j) => -logSoftmax(logits.map((row) => row[j]))[j])
  const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length)
  const rowMean = mean(rows)
  const colMean = mean(cols)
  return { logits, rows, cols, rowMean, colMean, total: (rowMean + colMean) / 2 }
}

export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—'
  const s = v.toFixed(digits)
  return (Number(s) === 0 ? (0).toFixed(digits) : s).replace('-', '−')
}

export const fmtLoss = (v: number) => (v > 0 && v < 0.00005 ? '< 0.0001' : fmt(v, 4))

export interface PythonState {
  images: Vec[]
  texts: Vec[]
  scale: number
  dir: SearchDir
  textQuery: number
  imageQuery: number
  zeroPhoto: number
  zeroLabels: boolean[]
}

/** Автономный Python-скрипт (только stdlib; при наличии torch — сверка формул). */
export function buildPython(st: PythonState): string {
  const num = (v: number) => v.toFixed(2)
  const vec = (v: Vec) => `[${v.map(num).join(', ')}]`
  const matrix = (name: string, rows: Vec[], comments: string[]) =>
    `${name} = [\n${rows.map((v, i) => `    ${vec(v)},  # ${comments[i]}`).join('\n')}\n]`
  const scale = Number(st.scale.toFixed(2))
  const labels = `[${st.zeroLabels.map((b) => (b ? 'True' : 'False')).join(', ')}]`
  const dir = st.dir === 't2i' ? 'text->image' : 'image->text'
  return `# -*- coding: utf-8 -*-
"""L12 · CLIP (учебная демонстрация): воспроизведение расчёта из ML Studio.

Векторы признаков ниже заданы вручную — это не обученная нейросеть CLIP.
Скрипт использует только стандартную библиотеку Python; если установлен
torch, в конце дополнительно сверяет ручные формулы с F.normalize,
F.softmax и F.cross_entropy.
"""

import math

FEATURES = ${JSON.stringify([...FEATURES])}
PHOTOS = ${JSON.stringify(PHOTOS.map((p) => p.title))}
CAPTIONS = ${JSON.stringify(CAPTIONS.map((c) => c.label))}
BATCH = ${BATCH}
SCALE = ${scale.toFixed(1)}  # s = 1 / tau
${matrix('IMAGES', st.images, PHOTOS.map((p) => p.title))}
${matrix('TEXTS', st.texts, CAPTIONS.map((c) => c.label))}
SEARCH_DIR = "${dir}"  # или "image->text"
TEXT_QUERY = ${st.textQuery}  # индекс подписи для поиска (0..${CAPTIONS.length - 1})
IMAGE_QUERY = ${st.imageQuery}  # индекс фото для поиска (0..${PHOTOS.length - 1})
ZS_PHOTO = ${st.zeroPhoto}  # фото для zero-shot
ZS_LABELS = ${labels}  # выбранные подписи-классы


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def normalize(a):
    n = norm(a)
    return [0.0] * len(a) if n < 1e-12 else [x / n for x in a]


def cosine(a, b):
    return dot(normalize(a), normalize(b))


def softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def log_softmax(z):
    m = max(z)
    lse = m + math.log(sum(math.exp(x - m) for x in z))
    return [x - lse for x in z]


def mean(xs):
    return sum(xs) / len(xs)


def f3(x):
    s = f"{x:.3f}"
    if s == "-0.000":
        s = "0.000"
    return s.replace("-", "−")


def f4(x):
    if 0.0 < x < 0.00005:
        return "< 0.0001"
    s = f"{x:.4f}"
    return "0.0000" if s == "-0.0000" else s


def fmt_vec(v, digits=2):
    return "[" + ", ".join(f"{x:.{digits}f}" for x in v) + "]"


# 1. Нормировка и матрица косинусных близостей
norm_images = [normalize(v) for v in IMAGES]
norm_texts = [normalize(v) for v in TEXTS]
sims = [[dot(im, tx) for tx in norm_texts] for im in norm_images]

print("Векторы (учебные, заданы вручную):")
for name, vec, nv in zip(PHOTOS, IMAGES, norm_images):
    print(f"  фото  {name:<16} {fmt_vec(vec)} -> {fmt_vec(nv)}  (||v|| = {norm(vec):.3f})")
for name, vec, nv in zip(CAPTIONS, TEXTS, norm_texts):
    print(f"  текст «{name}» {fmt_vec(vec)} -> {fmt_vec(nv)}  (||v|| = {norm(vec):.3f})")

print()
print(f"Матрица cos(фото, подпись), s = {SCALE:g}, tau = {1.0 / SCALE:.2f}:")
for j, c in enumerate(CAPTIONS):
    print(f"  Т{j + 1} — «{c}»")
print(" " * 24 + "".join(f"{'Т' + str(j + 1):>11}" for j in range(len(CAPTIONS))))
for i, name in enumerate(PHOTOS):
    print(f"Ф{i + 1}. {name:<16}" + "".join(f"{f3(x):>11}" for x in sims[i]))

# 2. Поиск в обе стороны: softmax(s * cos)
if SEARCH_DIR == "text->image":
    q = TEXT_QUERY
    scores = [sims[i][q] for i in range(len(PHOTOS))]
    probs = softmax([SCALE * x for x in scores])
    order = sorted(range(len(PHOTOS)), key=lambda i: (-probs[i], -scores[i], i))
    print()
    print(f"Поиск: текст «{CAPTIONS[q]}» -> фото")
    for place, i in enumerate(order, 1):
        print(f"  {place}. {PHOTOS[i]:<16} cos = {f3(scores[i])}  z = {f3(SCALE * scores[i]):>7}  p = {f3(probs[i])}")
else:
    q = IMAGE_QUERY
    scores = sims[q][:]
    probs = softmax([SCALE * x for x in scores])
    order = sorted(range(len(CAPTIONS)), key=lambda j: (-probs[j], -scores[j], j))
    print()
    print(f"Поиск: фото «{PHOTOS[q]}» -> текст")
    for place, j in enumerate(order, 1):
        print(f"  {place}. «{CAPTIONS[j]}»  cos = {f3(scores[j])}  z = {f3(SCALE * scores[j]):>7}  p = {f3(probs[j])}")

# 3. Zero-shot: softmax по выбранному набору подписей
def zero_shot(row, labels):
    idx = [j for j, on in enumerate(labels) if on]
    if not idx:
        return [], -1
    p = softmax([SCALE * row[j] for j in idx])
    pairs = [(idx[k], p[k]) for k in range(len(idx))]
    pairs.sort(key=lambda t: (-t[1], -row[t[0]], t[0]))
    return pairs, pairs[0][0]


print()
print(f"Zero-shot, фото «{PHOTOS[ZS_PHOTO]}», подписей в наборе: {sum(ZS_LABELS)}")
pairs, pred = zero_shot(sims[ZS_PHOTO], ZS_LABELS)
for j, p in pairs:
    mark = " <- argmax" if j == pred else ""
    print(f"  «{CAPTIONS[j]}»  cos = {f3(sims[ZS_PHOTO][j])}  p = {f3(p)}{mark}")
correct = 0
for i in range(BATCH):
    _, pi = zero_shot(sims[i], ZS_LABELS)
    ok = pi == i and ZS_LABELS[i]
    correct += int(ok)
    who = f"«{CAPTIONS[pi]}»" if pi >= 0 else "нет подписей"
    print(f"  фото «{PHOTOS[i]}» -> {who}  {'верно' if ok else 'ошибка'}")
print(f"Точность zero-shot: {correct} / {BATCH}")

# 4. Симметричная контрастивная потеря на батче из BATCH пар
n = BATCH
Z = [[SCALE * sims[i][j] for j in range(n)] for i in range(n)]
row_losses = [-log_softmax(Z[i])[i] for i in range(n)]
col_losses = [-log_softmax([Z[i][j] for i in range(n)])[j] for j in range(n)]
row_mean = mean(row_losses)
col_mean = mean(col_losses)
total = 0.5 * (row_mean + col_mean)
print()
print("Симметричная контрастивная потеря (батч: фото i <-> подпись i, i = 1..3):")
print("  Z (логиты s * cos):")
for i in range(n):
    print("    " + "".join(f"{Z[i][j]:>9.3f}" for j in range(n)))
print("  L фото->текст по парам: " + ", ".join(f4(x) for x in row_losses) + f"  среднее = {f4(row_mean)}")
print("  L текст->фото по парам: " + ", ".join(f4(x) for x in col_losses) + f"  среднее = {f4(col_mean)}")
print(f"  L = 0.5 * (L_фото->текст + L_текст->фото) = {f4(total)}")

# 5. Необязательная сверка с torch
try:
    import torch
    import torch.nn.functional as F

    ti = torch.tensor(IMAGES, dtype=torch.float64)
    tt = torch.tensor(TEXTS, dtype=torch.float64)
    tsims = F.normalize(ti, dim=1) @ F.normalize(tt, dim=1).T
    assert torch.allclose(tsims, torch.tensor(sims, dtype=torch.float64), atol=1e-12)
    zt = torch.tensor(Z, dtype=torch.float64)
    targets = torch.arange(n)
    trow = F.cross_entropy(zt, targets, reduction="none")
    tcol = F.cross_entropy(zt.T, targets, reduction="none")
    ttotal = 0.5 * (trow.mean() + tcol.mean())
    assert torch.allclose(trow, torch.tensor(row_losses, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(tcol, torch.tensor(col_losses, dtype=torch.float64), atol=1e-12)
    assert abs(ttotal.item() - total) < 1e-12
    if SEARCH_DIR == "text->image":
        tprobs = F.softmax(SCALE * tsims[:, TEXT_QUERY], dim=0)
    else:
        tprobs = F.softmax(SCALE * tsims[IMAGE_QUERY, :], dim=0)
    assert torch.allclose(tprobs, torch.tensor(probs, dtype=torch.float64), atol=1e-12)
    print()
    print("Сверка с torch (F.normalize, F.softmax, F.cross_entropy): расчёт совпал (atol = 1e-12).")
except ImportError:
    print()
    print("torch не установлен — сверка пропущена, ручной расчёт выше самодостаточен.")

print()
print("Напоминание: векторы и подписи учебные, модель не обучалась — это не настоящий CLIP.")
`
}
