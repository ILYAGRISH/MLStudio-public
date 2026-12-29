/* L10: учебное внимание трансформера (self / cross, 1–2 головы).
   Эмбеддинги и веса W_Q, W_K, W_V — детерминированные, заданы вручную для демонстрации,
   это НЕ обученная модель. Все числа на странице считаются по формулам:
   Q = X·W_Qᵀ, K = X·W_Kᵀ, V = X·W_Vᵀ, scores = Q·Kᵀ/√d_head, α = softmax(scores + маска), out = α·V. */

export type Mode = 'self' | 'cross'
export type HeadCount = 1 | 2

export const D_MODEL = 4
export const MIN_WORDS = 2
export const MAX_WORDS = 10
export const DEFAULT_SELF_TEXT = 'кот тихо спит на коврике'
export const DEFAULT_CROSS_QUERY = 'кот спит'
export const DEFAULT_CROSS_SOURCE = 'the cat is sleeping'

/* ---------- Форматирование чисел (как в Python-скрипте) ---------- */

export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—'
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}

/** Число без хвостовых нулей: 2, −0.4, 0. */
export function num(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return '—'
  const r = Number(v.toFixed(digits))
  return String(Object.is(r, -0) ? 0 : r).replace('-', '−')
}

/** Слагаемое в сумме: отрицательное берётся в скобки. */
export function paren(v: number, digits = 3): string {
  const s = fmt(v, digits)
  return v < 0 ? `(${s})` : s
}

/** Вектор в строчку: (1.234; −0.567; 0.000; 0.111). */
export function vec(v: number[], digits = 3): string {
  return `(${v.map((x) => fmt(x, digits)).join('; ')})`
}

/* ---------- Токены и пресеты ---------- */

const cleanWord = (w: string) => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '')

export function parseWords(text: string): string[] {
  return text
    .trim()
    .split(/\s+/)
    .map(cleanWord)
    .filter(Boolean)
}

export function tokenize(text: string): string[] {
  return parseWords(text).slice(0, MAX_WORDS)
}

export type SelfPreset = { id: string; name: string; hint: string; text: string; row: number; col: number }
export type CrossPreset = {
  id: string
  name: string
  hint: string
  query: string
  source: string
  row: number
  col: number
}

export const SELF_PRESETS: SelfPreset[] = [
  {
    id: 'mat',
    name: 'Кот на коврике',
    hint: 'Выберите «спит» и сравните вес слова «кот» в двух головах.',
    text: DEFAULT_SELF_TEXT,
    row: 2,
    col: 0,
  },
  {
    id: 'mom',
    name: 'Мама мыла раму',
    hint: '5 слов: существо, действие, предмет, предлог и место.',
    text: 'мама мыла раму в саду',
    row: 1,
    col: 2,
  },
  {
    id: 'story',
    name: 'Кот и пёс',
    hint: '7 слов: включите маску будущего и посмотрите, кто кому виден.',
    text: 'кот увидел пса потому что он устал',
    row: 5,
    col: 2,
  },
  {
    id: 'girl',
    name: 'Девочка и книга',
    hint: '5 слов: «читает» ищет, кто читает и что именно.',
    text: 'девочка читает книгу в саду',
    row: 1,
    col: 2,
  },
]

export const CROSS_PRESETS: CrossPreset[] = [
  {
    id: 'translate',
    name: 'Перевод',
    hint: 'Два запроса и четыре ключа. Сравните веса «sleeping» и «cat» для запроса «спит».',
    query: 'кот спит',
    source: 'the cat is sleeping',
    row: 1,
    col: 1,
  },
  {
    id: 'long',
    name: 'Короткий запрос',
    hint: '2 → 6 слов: каждый запрос видит все слова источника.',
    query: 'кот спит',
    source: 'рыжий кот сладко спит на коврике',
    row: 1,
    col: 1,
  },
  {
    id: 'dialog',
    name: 'Она открыла дверь',
    hint: 'Три запроса и пять ключей. Как меняются веса для слов «она» и «открыла»?',
    query: 'она открыла дверь',
    source: 'мама открыла дверь в саду',
    row: 0,
    col: 0,
  },
]

export const DEFAULT_SELF_PRESET = SELF_PRESETS[0].id
export const DEFAULT_CROSS_PRESET = CROSS_PRESETS[0].id

/* ---------- Детерминированные учебные эмбеддинги ---------- */

/* Оси учебного эмбеддинга (d_model = 4):
   0 — живое существо / кто, 1 — действие / что делает,
   2 — место или предмет / где, что, 3 — служебное слово / связка. */
const LEXICON: Record<string, number> = {}
const addWords = (dim: number, words: string) => {
  for (const w of words.split(/\s+/)) {
    const key = normalizeWord(w)
    if (key) LEXICON[key] = dim
  }
}
function normalizeWord(w: string) {
  return w.toLowerCase().replace(/ё/g, 'е')
}
addWords(
  0,
  'кот кошка коты пёс пес псы пса собака собаку мама маму папа девочка девочку мальчик мальчика он она оно они кто я ты мы вы студент студентка птица птицу рыба рыбу cat cats dog dogs he she it they who i we you boy girl man woman child student bird fish',
)
addWords(
  1,
  'спит спят спал бежит бегут ест едят ела видит видят увидел увидела увидели открыла открыл открыли мыла мыл мыли устал устала устали читает читают читал любит любят сидит сидят лежит лежат играет играют sleeping sleeps sleep ran runs run sees see saw opened open washed tired reads read loves love sits sit lies lie plays play eating eats',
)
addWords(
  2,
  'коврик коврике коврика дверь окно окне рама раму рамы стол столе стола дом доме дома сад саду сада пол полу постель постели книга книгу книге книжку мат mats door doors window windows frame table tables house home garden gardens floor bed book books',
)
addWords(
  3,
  'на в во под над и а но не с со к по за из от до у о об потому что чтобы когда как это же ли бы the a an is are was were and but not in on at to of with because that this',
)

function fnv1a(s: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h >>> 0
}

function jitter(key: string, dims: number): number[] {
  let s = (fnv1a(key || '?') ^ 0x9e3779b9) >>> 0
  const out: number[] = []
  for (let d = 0; d < dims; d++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    out.push((s / 0xffffffff) * 2 - 1)
  }
  return out
}

const round2 = (v: number) => {
  const r = Math.round(v * 100) / 100
  return Object.is(r, -0) ? 0 : r
}

/** Учебный эмбеддинг слова: одна «смысловая» ось + маленький детерминированный шум.
    Незнакомое слово получает только детерминированный шум по хэшу. */
export function embedToken(token: string): number[] {
  const key = normalizeWord(cleanWord(token))
  const cat = LEXICON[key]
  const jit = jitter(key, D_MODEL)
  if (cat !== undefined) {
    return jit.map((j, d) => round2((d === cat ? 2.0 : 0) + 0.2 * j))
  }
  return jit.map((j) => round2(0.8 * j))
}

/* ---------- Синусоидальное позиционное кодирование ---------- */

/** PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d)). */
export function positionalEncoding(length: number, dModel = D_MODEL): number[][] {
  const rows: number[][] = []
  for (let pos = 0; pos < length; pos++) {
    const row = new Array<number>(dModel).fill(0)
    for (let i = 0; i < dModel / 2; i++) {
      const angle = pos / Math.pow(10000, (2 * i) / dModel)
      row[2 * i] = Math.sin(angle)
      row[2 * i + 1] = Math.cos(angle)
    }
    rows.push(row)
  }
  return rows
}

/* ---------- Учебные веса проекций ---------- */

export type ProjectionWeights = { WQ: number[][]; WK: number[][]; WV: number[][] }

/* Одна голова (d_head = 4): «ролевая» голова — q и k равны x, поэтому слова
   притягиваются к словам той же роли (существо ↔ существо, действие ↔ действие…). */
const W1: ProjectionWeights = {
  WQ: [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ],
  WK: [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ],
  WV: [
    [0.9, 0.1, -0.2, 0.1],
    [-0.1, 0.9, 0.2, 0.0],
    [0.1, -0.2, 0.9, 0.2],
    [0.2, 0.1, -0.1, 0.9],
  ],
}

/* Две головы (d_head = 2). Строки W — это строки блоков Q, K, V:
   первые 2 строки — голова 1, следующие 2 — голова 2.
   Голова 1 ищет слова своей роли (кто/что и действие/место).
   Голова 2 — «реляционная»: действие (запрос) смотрит на существо (ключ),
   а место/служебное слово — на место. */
const W2: ProjectionWeights = {
  WQ: [
    [1.0, 0.0, 0.5, 0.0],
    [0.0, 1.0, 0.0, 0.5],
    [0.4, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.8, 0.6],
  ],
  WK: [
    [1.0, 0.0, 0.5, 0.0],
    [0.0, 1.0, 0.0, 0.5],
    [1.0, 0.3, 0.0, 0.0],
    [0.0, 0.0, 0.9, 0.4],
  ],
  WV: [
    [0.9, 0.0, 0.1, 0.0],
    [0.0, 0.9, 0.0, 0.1],
    [0.8, 0.1, 0.2, 0.0],
    [0.0, 0.2, 0.8, 0.1],
  ],
}

export function projectionWeights(heads: HeadCount): ProjectionWeights {
  return heads === 1 ? W1 : W2
}

export const HEAD_META: Record<number, { name: string; short: string; essence: string }> = {
  0: { name: 'Голова 1 · ролевая', short: 'Голова 1', essence: 'слова одной роли смотрят друг на друга' },
  1: { name: 'Голова 2 · реляционная', short: 'Голова 2', essence: 'действие ищет существо, место — место' },
}

/* ---------- Прямой проход внимания ---------- */

export type HeadResult = {
  index: number
  dh: number
  Q: number[][]
  K: number[][]
  V: number[][]
  /** Сырые оценки q·k/√d_head (до маски и softmax). */
  scores: number[][]
  /** true — позиция запрещена маской будущего. */
  blocked: boolean[][]
  /** e^{score} для разрешённых позиций, 0 для запрещённых. */
  exps: number[][]
  /** Сумма e^{score} по разрешённым ключам строки. */
  rowSums: number[]
  /** Веса softmax (0 для запрещённых позиций). */
  weights: number[][]
  /** Выход головы для каждого запроса: nq × dh. */
  out: number[][]
}

export type AttentionResult = {
  mode: Mode
  causal: boolean
  heads: number
  dHead: number
  qTokens: string[]
  kvTokens: string[]
  E_q: number[][]
  E_kv: number[][]
  PE_q: number[][]
  PE_kv: number[][]
  X_q: number[][]
  X_kv: number[][]
  WQ: number[][]
  WK: number[][]
  WV: number[][]
  headList: HeadResult[]
  /** Склейка выходов голов: nq × d_model. */
  concatOut: number[][]
}

const dot = (a: number[], b: number[]) => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}

/** Y = X · Wᵀ, где X: (n × dIn), W: (dOut × dIn). */
function project(X: number[][], W: number[][]): number[][] {
  return X.map((x) => W.map((row) => dot(row, x)))
}

const addVec = (a: number[], b: number[]) => a.map((x, i) => x + b[i])

export type AttentionOptions = {
  mode: Mode
  qTokens: string[]
  kvTokens: string[]
  heads: HeadCount
  pos: boolean
  mask: boolean
}

export function runAttention(opts: AttentionOptions): AttentionResult {
  const self = opts.mode === 'self'
  const qTokens = opts.qTokens
  const kvTokens = self ? opts.qTokens : opts.kvTokens
  const nq = qTokens.length
  const nk = kvTokens.length
  const causal = self && opts.mask
  const dHead = D_MODEL / opts.heads
  const w = projectionWeights(opts.heads)

  const E_q = qTokens.map(embedToken)
  const E_kv = kvTokens.map(embedToken)
  const PE_q = positionalEncoding(nq, D_MODEL)
  const PE_kv = positionalEncoding(nk, D_MODEL)
  const X_q = opts.pos ? E_q.map((e, i) => addVec(e, PE_q[i])) : E_q
  const X_kv = opts.pos ? E_kv.map((e, j) => addVec(e, PE_kv[j])) : E_kv

  const scale = 1 / Math.sqrt(dHead)
  const headList: HeadResult[] = []

  for (let h = 0; h < opts.heads; h++) {
    const rows = w.WQ.slice(h * dHead, (h + 1) * dHead)
    const rowsK = w.WK.slice(h * dHead, (h + 1) * dHead)
    const rowsV = w.WV.slice(h * dHead, (h + 1) * dHead)
    const Q = project(X_q, rows)
    const K = project(X_kv, rowsK)
    const V = project(X_kv, rowsV)

    const scores: number[][] = []
    const blocked: boolean[][] = []
    const exps: number[][] = []
    const rowSums: number[] = []
    const weights: number[][] = []
    const out: number[][] = []

    for (let i = 0; i < nq; i++) {
      const sc: number[] = []
      const bl: boolean[] = []
      const ex: number[] = []
      let denom = 0
      for (let j = 0; j < nk; j++) {
        const s = dot(Q[i], K[j]) * scale
        const isBlocked = causal && j > i
        sc.push(s)
        bl.push(isBlocked)
        const e = isBlocked ? 0 : Math.exp(s)
        ex.push(e)
        denom += e
      }
      // веса softmax: ex / denom; у запрещённых маской ex = 0, поэтому вес тоже 0
      const wt = ex.map((e, j) => (bl[j] ? 0 : e / denom))
      const o = new Array<number>(dHead).fill(0)
      for (let j = 0; j < nk; j++) {
        if (wt[j] === 0) continue
        for (let d = 0; d < dHead; d++) o[d] += wt[j] * V[j][d]
      }
      scores.push(sc)
      blocked.push(bl)
      exps.push(ex)
      rowSums.push(denom)
      weights.push(wt)
      out.push(o)
    }
    headList.push({ index: h, dh: dHead, Q, K, V, scores, blocked, exps, rowSums, weights, out })
  }

  const concatOut = Array.from({ length: nq }, (_, i) => headList.flatMap((h) => h.out[i]))

  return {
    mode: opts.mode,
    causal,
    heads: opts.heads,
    dHead,
    qTokens,
    kvTokens,
    E_q,
    E_kv,
    PE_q,
    PE_kv,
    X_q,
    X_kv,
    WQ: w.WQ,
    WK: w.WK,
    WV: w.WV,
    headList,
    concatOut,
  }
}

/* ---------- Мелкие помощники для интерфейса ---------- */

/** Индекс ключа с максимальным весом в строке (без учёта маски). */
export function topKey(head: HeadResult, row: number): number {
  let best = 0
  for (let j = 1; j < head.weights[row].length; j++) {
    if (head.weights[row][j] > head.weights[row][best]) best = j
  }
  return best
}

/** Энтропия распределения внимания строки (в битах) — насколько оно размазано. */
export function rowEntropy(head: HeadResult, row: number): number {
  let h = 0
  for (const w of head.weights[row]) {
    if (w > 1e-12) h -= w * Math.log2(w)
  }
  return h
}

export function numberOfVisible(head: HeadResult, row: number): number {
  return head.blocked[row].filter((b) => !b).length
}

export function norm(v: number[]): number {
  return Math.sqrt(v.reduce((s, x) => s + x * x, 0))
}

/** Нормализованный адрес ячейки: строка может быть длиннее числа слов. */
export function clampIndex(v: number, length: number): number {
  return Math.min(length - 1, Math.max(0, v))
}

/* ---------- Генератор самостоятельного Python-скрипта (torch) ---------- */

const pyNum = (v: number) => {
  const r = Number(v.toFixed(6))
  return String(Object.is(r, -0) ? 0 : r)
}
const pyVec = (values: number[]) => '[' + values.map(pyNum).join(', ') + ']'
const pyMatrix = (rows: number[][]) => '[\n' + rows.map((row) => '    [' + row.map(pyNum).join(', ') + '],').join('\n') + '\n]'
const pyWords = (words: string[]) => '[' + words.map((w) => JSON.stringify(w)).join(', ') + ']'

export type PythonOptions = {
  heads: HeadCount
  pos: boolean
  row: number
  col: number
  head: number
}

export function buildPython(res: AttentionResult, opts: PythonOptions): string {
  const row = Math.min(Math.max(opts.row, 0), res.qTokens.length - 1) + 1
  const col = Math.min(Math.max(opts.col, 0), res.kvTokens.length - 1) + 1
  const head = Math.min(Math.max(opts.head, 0), res.heads - 1) + 1
  const self = res.mode === 'self'

  return `# L10. Внимание трансформера (${self ? 'self-attention' : 'cross-attention'}) на PyTorch.
# УЧЕБНАЯ МОДЕЛЬ: эмбеддинги и веса W_Q, W_K, W_V заданы вручную и детерминированно,
# это НЕ обученная модель — скрипт нужен, чтобы сверить формулы страницы #lab/l10 с torch.
# Настройки совпадают с текущими настройками страницы.
# Запуск из папки ML Studio: .venv-nn\\Scripts\\python.exe L10-attention.py
import math
import sys

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODE = "${res.mode}"
TOKENS_Q = ${pyWords(res.qTokens)}  # запросы (в self-attention это те же слова)
TOKENS_KV = ${pyWords(res.kvTokens)}  # ключи и значения (в cross-attention — слова источника)
USE_POS = ${opts.pos ? 'True' : 'False'}  # синусоидальная позиция
CAUSAL = ${res.causal ? 'True' : 'False'}  # маска будущего (только self-attention)
HEADS = ${opts.heads}
D_MODEL = ${D_MODEL}
ROW = ${row}  # выбранный запрос (1..L)
COL = ${col}  # выбранный ключ (1..S)
HEAD = ${head}  # выбранная голова (1..HEADS)

# Учебные эмбеддинги (d_model = 4): ось роли + детерминированный шум.
# Оси: 0 — существо, 1 — действие, 2 — место/предмет, 3 — служебное слово.
E_Q = ${pyMatrix(res.E_q)}

E_KV = ${pyMatrix(res.E_kv)}

# Учебные матрицы проекций (d_model × d_model). Строки — выходные координаты.
# При HEADS = 2 блоки делятся на головы подряд: первые d_head строк — голова 1 и т. д.
W_Q = ${pyMatrix(res.WQ)}

W_K = ${pyMatrix(res.WK)}

W_V = ${pyMatrix(res.WV)}


def sinusoidal_pe(length, d_model):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""
    pe = torch.zeros(length, d_model, dtype=torch.float64)
    pos = torch.arange(length, dtype=torch.float64).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float64) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


e_q = torch.tensor(E_Q, dtype=torch.float64)
e_kv = torch.tensor(E_KV, dtype=torch.float64)
x_q = e_q + (sinusoidal_pe(len(TOKENS_Q), D_MODEL) if USE_POS else 0.0)
x_kv = e_kv + (sinusoidal_pe(len(TOKENS_KV), D_MODEL) if USE_POS else 0.0)
w_q = torch.tensor(W_Q, dtype=torch.float64)
w_k = torch.tensor(W_K, dtype=torch.float64)
w_v = torch.tensor(W_V, dtype=torch.float64)
dq, dk = len(TOKENS_Q), len(TOKENS_KV)
dh = D_MODEL // HEADS

# Маска будущего: True = смотреть на этот ключ нельзя (верхний треугольник без диагонали).
causal_mask = torch.triu(torch.ones(dq, dk, dtype=torch.bool), diagonal=1) if CAUSAL else torch.zeros(dq, dk, dtype=torch.bool)

q_heads, k_heads, v_heads, score_heads, weight_heads, out_heads = [], [], [], [], [], []
for h in range(HEADS):
    block = slice(h * dh, (h + 1) * dh)
    q = x_q @ w_q[block].T  # (dq, dh)
    k = x_kv @ w_k[block].T  # (dk, dh)
    v = x_kv @ w_v[block].T  # (dk, dh)
    scores = q @ k.T / math.sqrt(dh)  # (dq, dk)
    masked_scores = scores.masked_fill(causal_mask, float("-inf"))
    weights = torch.softmax(masked_scores, dim=-1)
    weights = torch.where(causal_mask, torch.zeros_like(weights), weights)
    out = weights @ v  # (dq, dh)
    q_heads.append(q)
    k_heads.append(k)
    v_heads.append(v)
    score_heads.append(scores)
    weight_heads.append(weights)
    out_heads.append(out)

manual_out = torch.cat(out_heads, dim=-1)  # склейка голов: (dq, d_model)


def f3(value):
    s = f"{float(value):.3f}"
    if s == "-0.000":
        s = "0.000"
    return s.replace("-", "−")


def vec(t):
    return "(" + "; ".join(f3(x) for x in t.tolist()) + ")"


print(f"Режим: {MODE} | голов: {HEADS} | d_model: {D_MODEL} | d_head: {dh}")
print(f"Позиционное кодирование: {'вкл' if USE_POS else 'выкл'} | маска будущего: {'вкл' if CAUSAL else 'выкл'}")
print("Запросы:", " ".join(TOKENS_Q))
print("Ключи:  ", " ".join(TOKENS_KV))

for h in range(HEADS):
    print(f"\\n=== Голова {h + 1} ===")
    print("Матрица внимания α (строки — запросы, столбцы — ключи):")
    print(" " * 12 + "".join(f"{t[:9]:>11}" for t in TOKENS_KV))
    for i, token in enumerate(TOKENS_Q):
        cells = "".join(f"{f3(x):>11}" for x in weight_heads[h][i].tolist())
        print(f"{i + 1:>2}. {token[:8]:<8}{cells}")

i = min(max(ROW, 1), dq) - 1
j = min(max(COL, 1), dk) - 1
hh = min(max(HEAD, 1), HEADS) - 1
print(f"\\nПодробный расчёт: запрос {i + 1} «{TOKENS_Q[i]}», ключ {j + 1} «{TOKENS_KV[j]}», голова {hh + 1}")
print(f"  x_q = {vec(x_q[i])}  (эмбеддинг {'+ PE' if USE_POS else 'без PE'})")

for h in range(HEADS):
    q = q_heads[h]
    k = k_heads[h]
    v = v_heads[h]
    weights = weight_heads[h]
    print(f"\\n  Голова {h + 1} (d_head = {dh}):")
    print(f"    q_{i + 1} = x_q·W_Qᵀ = {vec(q[i])}")
    print("    ключ | k_j | q·k_j | s = q·k_j/√d | e^s | α")
    for jj in range(dk):
        raw = torch.dot(q[i], k[jj]).item()
        s = score_heads[h][i, jj].item()
        if causal_mask[i, jj]:
            print(f"    {jj + 1}. {TOKENS_KV[jj]:<8} | {vec(k[jj])} | {f3(raw)} | {f3(s)} | запрещено маской → α = 0")
        else:
            e = math.exp(s)
            print(f"    {jj + 1}. {TOKENS_KV[jj]:<8} | {vec(k[jj])} | {f3(raw)} | {f3(s)} | {f3(e)} | {f3(weights[i, jj].item())}")
    denom = sum(math.exp(score_heads[h][i, jj].item()) for jj in range(dk) if not causal_mask[i, jj])
    if causal_mask[i, j]:
        print(f"    α_{i + 1},{j + 1} = 0: ключ «{TOKENS_KV[j]}» запрещён маской будущего")
    else:
        s = score_heads[h][i, j].item()
        print(
            f"    α_{i + 1},{j + 1} = e^s / Σe^s = {f3(math.exp(s))} / {f3(denom)} = {f3(weights[i, j].item())}"
        )
    terms = " + ".join(
        f"{f3(weights[i, jj].item())}·{vec(v[jj])}" for jj in range(dk) if not causal_mask[i, jj]
    )
    print(f"    выход головы {h + 1} = Σ α·v = {terms}")
    print(f"                      = {vec(out_heads[h][i])}")

print(f"\\n  Итоговый выход (склейка голов) = {vec(manual_out[i])}")

# --- Сверка с настоящим torch.nn.MultiheadAttention ---
# in_proj_weight = [W_Q; W_K; W_V], выходная проекция — единичная матрица (в демо её нет).
torch.backends.mha.set_fastpath_enabled(False)
mha = nn.MultiheadAttention(embed_dim=D_MODEL, num_heads=HEADS, dropout=0.0, bias=True, batch_first=True)
mha = mha.to(torch.float64)
with torch.no_grad():
    mha.in_proj_weight.copy_(torch.cat([w_q, w_k, w_v], dim=0))
    mha.in_proj_bias.zero_()
    mha.out_proj.weight.copy_(torch.eye(D_MODEL, dtype=torch.float64))
    mha.out_proj.bias.zero_()
    ref_out, ref_weights = mha(
        x_q.unsqueeze(0),
        x_kv.unsqueeze(0),
        x_kv.unsqueeze(0),
        attn_mask=causal_mask if CAUSAL else None,
        need_weights=True,
        average_attn_weights=False,
    )
ref_out = ref_out.squeeze(0)
assert torch.allclose(ref_out, manual_out, atol=1e-6), "выход разошёлся с nn.MultiheadAttention"
for h in range(HEADS):
    assert torch.allclose(ref_weights[0, h], weight_heads[h], atol=1e-6), f"веса головы {h + 1} разошлись с nn.MultiheadAttention"
print("\\nСверка с torch.nn.MultiheadAttention: выход и веса совпали (allclose, atol=1e-6).")
print("Напоминание: эмбеддинги и веса учебные, детерминированные — модель не обучалась.")
`
}
